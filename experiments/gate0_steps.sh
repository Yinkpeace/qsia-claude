#!/usr/bin/env bash
# Gate 0 follow-up: is the decoder-only gap to joint finetuning a training-length effect or a frozen-backbone ceiling?
# Queues, in this order (each env x backbone seeds 0,1; 250 eval episodes with parallel evaluation):
#   A1  joint    lab-100k        10k steps   (reference for the published numbers, now with 250 episodes)
#   B   decoder  {full, lab-100k} 100k steps, eval every 25k
#   C   lowlevel {full, lab-100k} 100k steps, eval every 25k
#   D   decoder+lowlevel  n10000 random m0   100k steps, eval every 25k   (budget headroom at long training)
#   A2  joint    lab-100k        100k steps, eval every 25k
# Resumable: a job whose eval.csv exists is skipped.  Usage: bash experiments/gate0_steps.sh
set -euo pipefail
ENVS=${ENVS:-"antmaze-large-navigate-v0 cube-double-play-v0 scene-play-v0"}
SEEDS=${SEEDS:-"0 1"}
LONG=${LONG:-100000}
EVAL_EVERY=${EVAL_EVERY:-25000}
EVAL_EPISODES=${EVAL_EPISODES:-50}
WORKERS=${WORKERS:-3}
EVAL_WORKERS=${EVAL_WORKERS:-24}
GROUP=${GROUP:-gate0_steps}
CKPT_DIR=${CKPT_DIR:-checkpoints}
DATA=${DATA:-$HOME/.ogbench/data}
export WANDB_MODE=${WANDB_MODE:-disabled}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
PYTHON=${PYTHON:-python}
mkdir -p logs/$GROUP
JOBS=logs/$GROUP/jobs.txt; : > $JOBS

regime_args () { case "$1" in
  decoder)  echo "--trainable_modules=low_actor_flow";;
  lowlevel) echo "--trainable_modules=low_actor_flow,intention_rep,state_rep";;
  joint)    echo "";;
  *) echo "unknown regime $1" >&2; exit 1;; esac; }

add_job () {  # $1 env, $2 regime, $3 dataset file, $4 arm tag, $5 steps, $6 eval_interval, $7 seed
  local env=$1 regime=$2 ds=$3 arm=$4 steps=$5 ev=$6 sd=$7
  local short; short=$(echo "$env" | cut -d- -f1-2 | tr -d '-')
  local agent_args=""
  case "$env" in cube-*|scene-*|puzzle-*) agent_args="--agent.subgoal_steps=10";; esac
  case "$env" in antmaze-giant*|humanoidmaze*) agent_args="$agent_args --agent.discount=0.995";; esac
  local exp="${short}_${regime}_${arm}_s$((steps/1000))k_sd${sd}"
  if [ -f exp/offlinerl-finetune/$GROUP/$exp/eval.csv ]; then return; fi
  echo "$PYTHON main_finetune.py --env_name=$env --train_dataset=$ds --agent=agents/qsia.py $agent_args $(regime_args $regime) \
    --restore_path=$CKPT_DIR/${env}__clean__qsia__sd$sd --restore_epoch=900000 --seed=$sd \
    --offline_steps=$steps --eval_interval=$ev --save_interval=$steps --eval_at_start=False \
    --eval_episodes=$EVAL_EPISODES --video_episodes=0 --eval_workers=$EVAL_WORKERS --save_agent=True \
    --run_group=$GROUP --exp_name=$exp > logs/$GROUP/$exp.log 2>&1" >> $JOBS
}

for env in $ENVS; do
  lab=${env}-100k.npz
  mask=${env}-100k-n10000-random-m0.npz
  [ -f $DATA/$mask ] || $PYTHON make_label_mask.py -n $lab --budget_n 10000 --mode random --mask_seed 0
  for sd in $SEEDS; do add_job $env joint $lab lab100k 10000 10000 $sd; done
done
for env in $ENVS; do for sd in $SEEDS; do
  add_job $env decoder ${env}.npz full $LONG $EVAL_EVERY $sd
  add_job $env decoder ${env}-100k.npz lab100k $LONG $EVAL_EVERY $sd
done; done
for env in $ENVS; do for sd in $SEEDS; do
  add_job $env lowlevel ${env}.npz full $LONG $EVAL_EVERY $sd
  add_job $env lowlevel ${env}-100k.npz lab100k $LONG $EVAL_EVERY $sd
done; done
for env in $ENVS; do for sd in $SEEDS; do
  add_job $env decoder  ${env}-100k-n10000-random-m0.npz n10000_random_m0 $LONG $EVAL_EVERY $sd
  add_job $env lowlevel ${env}-100k-n10000-random-m0.npz n10000_random_m0 $LONG $EVAL_EVERY $sd
done; done
for env in $ENVS; do for sd in $SEEDS; do add_job $env joint ${env}-100k.npz lab100k $LONG $EVAL_EVERY $sd; done; done

echo "$(date '+%F %T') $(wc -l < $JOBS) jobs queued in $JOBS (workers=$WORKERS, eval_workers=$EVAL_WORKERS)"
xargs -P $WORKERS -I CMD bash -c CMD < $JOBS
echo "$(date '+%F %T') all done"
