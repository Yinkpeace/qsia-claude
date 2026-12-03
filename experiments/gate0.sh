#!/usr/bin/env bash
# Gate 0 (PLAN_2026-12-01.md §4.5): budget headroom and placement headroom with decoder-only finetuning
# on the frozen clean backbones.  Resumable: runs whose eval.csv exists are skipped.
#
# Usage (repo root, conda env active, preferably inside tmux):
#   bash experiments/gate0.sh antmaze-large-navigate-v0
#   WORKERS=6 SEEDS="0 1" BUDGETS="5000 10000 20000 50000 100000" bash experiments/gate0.sh cube-double-play-v0
#   REGIME=joint bash experiments/gate0.sh scene-play-v0        # secondary regime (all modules updated)
#   SMOKE=1 bash experiments/gate0.sh antmaze-large-navigate-v0  # 300 steps, 2 episodes, one budget
#
# Environment variables (defaults in brackets):
#   LAB        labeled split [${ENV}-100k.npz]          BUDGETS  label counts ["5000 10000 20000 50000 100000"]
#   MASKS      random mask seeds ["0 1 2"]              SEEDS    backbone seeds ["0 1"]
#   PLACEMENT  add cluster_holdout + kcenter_z arms at PLACE_N labels [1]     PLACE_N [10000]
#   CEILING    add a full-label arm on ${ENV}.npz (all 1M actions) [0]
#   REGIME     decoder | lowlevel | joint | mixed [decoder]     STEPS [10000]   EVAL_EPISODES [50]   WORKERS [4]
#              mixed = two-batch joint: high-level losses on HL [${ENV}-900k.npz], BC on the labelled file (--hl_dataset)
#   TRAINABLE  optional --trainable_modules list for the mixed regime (attribution), e.g. low_actor_flow,intention_rep,state_rep,high_critic,high_value
#   TAG        run-name tag [REGIME]; set it when TRAINABLE is used, e.g. TAG=mixed_critic
#   EVAL_WORKERS  CPU evaluation processes per run [10]
#   GROUP      run group under exp/offlinerl-finetune [gate0]          CKPT_DIR [checkpoints]
#   SAVE       write params_<step>.pkl per run (80 MB; needed only for later probes on finetuned decoders) [1]
set -euo pipefail
ENV=${1:?env name, e.g. antmaze-large-navigate-v0}
LAB=${LAB:-${ENV}-100k.npz}
BUDGETS=${BUDGETS:-"5000 10000 20000 50000 100000"}
MASKS=${MASKS:-"0 1 2"}
SEEDS=${SEEDS:-"0 1"}
PLACEMENT=${PLACEMENT:-1}
PLACE_N=${PLACE_N:-10000}
CEILING=${CEILING:-0}
REGIME=${REGIME:-decoder}
STEPS=${STEPS:-10000}
EVAL_INTERVAL=${EVAL_INTERVAL:-$STEPS}   # evaluate every EVAL_INTERVAL steps (must divide STEPS)
PLACE_PER_BACKBONE=${PLACE_PER_BACKBONE:-1}   # 1: z-based placement masks computed with each backbone seed (suffix -b<seed>)
EVAL_EPISODES=${EVAL_EPISODES:-50}
WORKERS=${WORKERS:-4}
EVAL_WORKERS=${EVAL_WORKERS:-10}   # CPU processes per run for evaluation; keep WORKERS*EVAL_WORKERS below the core count
GROUP=${GROUP:-gate0}
CKPT_DIR=${CKPT_DIR:-checkpoints}
SMOKE=${SMOKE:-0}
SAVE=${SAVE:-1}          # SAVE=0: do not write params_<step>.pkl (80 MB per run)
if [ "$SMOKE" = "1" ]; then STEPS=300; EVAL_INTERVAL=300; EVAL_EPISODES=2; BUDGETS="10000"; MASKS="0"; SEEDS="0"; PLACEMENT=0; CEILING=0; GROUP=${GROUP}_smoke; fi

export WANDB_MODE=${WANDB_MODE:-disabled}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# On a headless machine without a display: export MUJOCO_GL=egl (only needed when video_episodes > 0)
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
PYTHON=${PYTHON:-python}
DATA=${DATA:-$HOME/.ogbench/data}

AGENT_ARGS=""
case "$ENV" in cube-*|scene-*|puzzle-*) AGENT_ARGS="--agent.subgoal_steps=10";; esac
case "$ENV" in antmaze-giant*|humanoidmaze*) AGENT_ARGS="$AGENT_ARGS --agent.discount=0.995";; esac
case "$REGIME" in
  decoder)  REGIME_ARGS="--trainable_modules=low_actor_flow";;
  lowlevel) REGIME_ARGS="--trainable_modules=low_actor_flow,intention_rep,state_rep";;  # intention_rep shares state_rep
  joint)    REGIME_ARGS="";;
  mixed)    REGIME_ARGS="--hl_dataset=${HL:-${ENV}-900k.npz}"
            [ -n "${TRAINABLE:-}" ] && REGIME_ARGS="$REGIME_ARGS --trainable_modules=$TRAINABLE";;
  *) echo "unknown REGIME $REGIME"; exit 1;;
esac
TAG=${TAG:-$REGIME}
short=$(echo "$ENV" | cut -d- -f1-2 | tr -d '-')
LAB_BASE=${LAB%.npz}
mkdir -p logs/$GROUP

# ---- 1. masks -------------------------------------------------------------------------------------------------
for n in $BUDGETS; do for m in $MASKS; do
  f=$DATA/${LAB_BASE}-n${n}-random-m${m}.npz
  [ -f "$f" ] || $PYTHON make_label_mask.py -n $LAB --budget_n $n --mode random --mask_seed $m --clip_budget
done; done
place_file () {  # $1 mode, $2 backbone seed -> mask file name
  if [ "$PLACE_PER_BACKBONE" = "1" ]; then echo "${LAB_BASE}-n${PLACE_N}-$1-m0-b$2.npz"; else echo "${LAB_BASE}-n${PLACE_N}-$1-m0.npz"; fi
}
if [ "$PLACEMENT" = "1" ]; then
  for mode in cluster_holdout kcenter_z; do
    if [ "$PLACE_PER_BACKBONE" = "1" ]; then
      for sd in $SEEDS; do
        f=$DATA/$(place_file $mode $sd)
        [ -f "$f" ] || $PYTHON make_label_mask.py -n $LAB --budget_n $PLACE_N --mode $mode --mask_seed 0 --tag b$sd \
            --restore_path $CKPT_DIR/${ENV}__clean__qsia__sd$sd --restore_epoch 900000 --save_z
      done
    else
      f=$DATA/$(place_file $mode 0)
      [ -f "$f" ] || $PYTHON make_label_mask.py -n $LAB --budget_n $PLACE_N --mode $mode --mask_seed 0 \
          --restore_path $CKPT_DIR/${ENV}__clean__qsia__sd0 --restore_epoch 900000 --save_z
    fi
  done
fi

# ---- 2. job list ----------------------------------------------------------------------------------------------
JOBS=logs/$GROUP/jobs_${short}_${TAG}.txt; : > $JOBS
add_job () {  # $1 = dataset file name, $2 = arm tag, $3 = backbone seed
  local exp="${short}_${TAG}_$2_sd$3"
  if [ -f exp/offlinerl-finetune/$GROUP/$exp/eval.csv ]; then return; fi
  echo "$PYTHON main_finetune.py --env_name=$ENV --train_dataset=$1 --agent=agents/qsia.py $AGENT_ARGS $REGIME_ARGS \
    --restore_path=$CKPT_DIR/${ENV}__clean__qsia__sd$3 --restore_epoch=900000 --seed=$3 \
    --offline_steps=$STEPS --eval_interval=$EVAL_INTERVAL --save_interval=$STEPS --eval_at_start=False --eval_episodes=$EVAL_EPISODES --video_episodes=0 \
    --eval_workers=$EVAL_WORKERS \
    --save_agent=$( [ "$SAVE" = "1" ] && echo True || echo False ) \
    --run_group=$GROUP --exp_name=$exp > logs/$GROUP/$exp.log 2>&1" >> $JOBS
}
for sd in $SEEDS; do
  for n in $BUDGETS; do for m in $MASKS; do add_job ${LAB_BASE}-n${n}-random-m${m}.npz n${n}_random_m${m} $sd; done; done
  if [ "$PLACEMENT" = "1" ]; then
    add_job $(place_file cluster_holdout $sd) n${PLACE_N}_clusterholdout_m0 $sd
    add_job $(place_file kcenter_z $sd) n${PLACE_N}_kcenter_m0 $sd
  fi
  if [ "$CEILING" = "1" ]; then add_job ${ENV}.npz ceiling_full $sd; fi
done
echo "$(date '+%F %T') $(wc -l < $JOBS) jobs queued in $JOBS (regime=$REGIME tag=$TAG, workers=$WORKERS, steps=$STEPS, eval every $EVAL_INTERVAL)"

# ---- 3. run ---------------------------------------------------------------------------------------------------
xargs -P $WORKERS -I CMD bash -c CMD < $JOBS
echo "done. collect with: $PYTHON experiments/collect_results.py $GROUP"
