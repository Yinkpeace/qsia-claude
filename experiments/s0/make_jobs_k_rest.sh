#!/usr/bin/env bash
# The K arms of S2-core and S4 (PLAN_2026-12-07.md §6) that S0 does not already cover, 34 runs, same protocol as S0
# (QSIA low-level regime, W1: --val_frac=0.1) but evaluated only at the final step and the selected one:
#   cube-double / scene x {id100k, noisy100k, sig10k} x backbones 2-4                       (18 runs, S2-core)
#   antmaze-large x {id100k, explore100k} x backbones 0-4, {id10k, explore10k} x backbones 2-4  (16 runs, S4)
# The other 36 K-arm runs are S0's (group s0): same label files, backbones, seeds and protocol.
# STEPS is the low-level step cap fixed at G0 (20000 if the cap rule holds, else 50000).
# Usage (repo root, conda env qsia; after G0):
#   STEPS=20000 bash experiments/s0/make_jobs_k_rest.sh      # writes experiments/s0/jobs_k_rest.tsv
#   setsid nohup python experiments/server/run_queue.py experiments/s0/jobs_k_rest.tsv --gpus 0 --per_gpu 6 \
#       --cpus 0-39,64-103 --logdir logs/k_rest > logs/k_rest_queue.log 2>&1 < /dev/null &
# CPU budget on the RTX 5090 machine: at most 80 logical CPUs (user, 2026-12-07). --cpus 0-39,64-103 is 40 whole
# physical cores. RAM is the tighter limit: a run with 12 evaluation workers peaks near 17 GB (S0, 12-07: 8 at a time
# ran the 125 GB machine out of memory). So 6 runs at a time, 12 workers each (72 of the 80 CPUs), and each job
# reserves 36 GB (6 runs leave at most about 31 GB free, 5 runs about 45), so the queue never starts a 7th. The worker count does not change results: episode seeds depend
# only on the chunk index (utils/parallel_eval.py make_jobs).
set -euo pipefail
cd "$(dirname "$0")/../.."
STEPS=${STEPS:?set STEPS to the G0 cap, 20000 or 50000}
OUT=experiments/s0/jobs_k_rest.tsv
DATA=${DATA:-$HOME/.ogbench/data}
EVAL_WORKERS=${EVAL_WORKERS:-12}
GROUP=${GROUP:-k_rest}
: > $OUT

add () {  # $1 env, $2 cell tag, $3 label file, $4 backbone seed
  local env=$1 cell=$2 lab=$3 bb=$4 short args=""
  short=$(echo "$env" | cut -d- -f1-2 | tr -d '-')
  case "$env" in cube-*|scene-*) args=" --agent.subgoal_steps=10";; esac
  local name=${short}_K_${cell}_m0_sd${bb}
  [ -f "$DATA/$lab" ] || { echo "missing label file $DATA/$lab" >&2; exit 1; }
  [ -f "checkpoints/${env}__clean__qsia__sd${bb}/params_900000.pkl" ] || { echo "missing backbone ${env} sd${bb}" >&2; exit 1; }
  printf '%s\t%s\t%s\n' "$name" 36 "python main_finetune.py --env_name=$env --train_dataset=$lab --agent=agents/qsia.py$args \
--trainable_modules=low_actor_flow,intention_rep,state_rep --restore_path=checkpoints/${env}__clean__qsia__sd${bb} \
--restore_epoch=900000 --seed=$bb --offline_steps=$STEPS --eval_steps=$STEPS --eval_episodes=50 --video_episodes=0 \
--eval_workers=$EVAL_WORKERS --require_gpu=True --save_agent=False --val_frac=0.1 --val_seed=0 --run_group=$GROUP \
--exp_name=$name" >> $OUT
}
lab_of () {  # $1 env, $2 cell -> label file
  local env=$1 noisy=${1/play/noisy}
  case "$2" in
    id10k)       echo "${env}-100k-n10000-random-m0.npz";;
    id100k)      echo "${env}-100k-n100000-random-m0.npz";;
    noisy100k)   echo "${noisy}-100k-n100000-random-m0.npz";;
    sig10k)      echo "${env}-100k-anoise0p2-n10000-random-m0.npz";;
    explore10k)  echo "antmaze-large-explore-v0-100k-n10000-random-m0.npz";;
    explore100k) echo "antmaze-large-explore-v0-100k-n100000-random-m0.npz";;
  esac
}

# Longest evaluations first (antmaze episodes run to 1000 steps, scene 750, cube 500).
A=antmaze-large-navigate-v0
for bb in 0 1 2 3 4; do for cell in id100k explore100k; do add $A $cell $(lab_of $A $cell) $bb; done; done
for bb in 2 3 4; do for cell in id10k explore10k; do add $A $cell $(lab_of $A $cell) $bb; done; done
for bb in 2 3 4; do for env in scene-play-v0 cube-double-play-v0; do
  for cell in id100k noisy100k sig10k; do add $env $cell $(lab_of $env $cell) $bb; done
done; done
echo "$(wc -l < $OUT) jobs written to $OUT (steps $STEPS)"
