#!/usr/bin/env bash
# Pretrain additional clean QSIA backbones (same flags as the stage1_e0 seeds 0/1 in checkpoints/*/flags.json):
# 900k steps on the action-free -900k split (identical to the exo_clean-af split), saved under
# exp/action-free-pretraining/stage1_e0/<env>__clean__qsia__sd<seed>/ and copied into checkpoints/.
# Resumable: skips a seed whose params_900000.pkl exists.
#
# Usage (repo root, conda env active, tmux/nohup):
#   bash experiments/pretrain_seeds.sh                       # seeds 2 3 4, three environments, 3 concurrent jobs
#   SEEDS="2" ENVS="antmaze-large-navigate-v0" bash experiments/pretrain_seeds.sh
set -uo pipefail
SEEDS=${SEEDS:-"2 3 4"}
ENVS=${ENVS:-"antmaze-large-navigate-v0 cube-double-play-v0 scene-play-v0"}
MAX_JOBS=${MAX_JOBS:-3}
STEPS=${STEPS:-900000}
GROUP=${GROUP:-stage1_e0}
PYTHON=${PYTHON:-python}
export WANDB_MODE=${WANDB_MODE:-disabled}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
mkdir -p logs/pretrain checkpoints

run_job () {  # env seed
  local env=$1 seed=$2 name="${1}__clean__qsia__sd${2}"
  local dir="exp/action-free-pretraining/$GROUP/$name" log="logs/pretrain/$name.log"
  local extra=""
  case "$env" in cube-*|scene-*|puzzle-*) extra="--agent.subgoal_steps=10";; esac
  case "$env" in antmaze-giant*|humanoidmaze*) extra="$extra --agent.discount=0.995";; esac
  if [ ! -f "$dir/params_${STEPS}.pkl" ]; then
    echo "[$(date '+%F %T')] start $name"
    rm -rf "$dir"
    $PYTHON main_pretrain.py --run_group=$GROUP --exp_name=$name --seed=$seed --dataset_name=${env}-900k.npz \
      --agent=agents/qsia.py --agent.pretrain=True --offline_steps=$STEPS --save_interval=$STEPS --log_interval=10000 \
      $extra > "$log" 2>&1 || { echo "[$(date '+%F %T')] FAIL $name (see $log)"; return 1; }
    echo "[$(date '+%F %T')] done $name"
  else
    echo "[skip] $name exists"
  fi
  mkdir -p "checkpoints/$name" && cp "$dir/params_${STEPS}.pkl" "$dir/flags.json" "$dir/train.csv" "checkpoints/$name/" \
    && echo "copied $name to checkpoints/"
}
submit () { while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do wait -n; done; run_job "$@" & }

for seed in $SEEDS; do for env in $ENVS; do submit "$env" "$seed"; done; done
wait
echo "[$(date '+%F %T')] all pretraining jobs finished"
ls checkpoints/
