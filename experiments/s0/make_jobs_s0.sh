#!/usr/bin/env bash
# S0 (PLAN_2026-12-07.md §6): early-stopping protocol check for the K arms (QSIA low-level regime), 36 runs.
#   cube-double / scene x {id10k, id100k, noisy10k, noisy100k, sig10k (sigma 0.2)} x backbones 0-1   (20 runs)
#   cube-double / scene x {id10k, noisy10k} x backbones 2-4                                          (12 runs)
#   antmaze-large x {id10k, explore10k} x backbones 0-1                                              ( 4 runs)
# Every run: 50k steps, protocol W1 (--val_frac=0.1: 10% of the labels held out by whole trajectories, dense held-out
# validation, best.pkl/final.pkl, run_meta.json), closed-loop evaluation (5 tasks x 50 episodes) at 500, 1k, 2k, 3k,
# 5k, 10k, 25k and 50k steps and at the selected step. Read out with experiments/s0/readout_s0.py.
# Usage (repo root, conda env qsia):
#   bash experiments/s0/make_jobs_s0.sh            # writes experiments/s0/jobs_s0.tsv
#   setsid nohup python experiments/server/run_queue.py experiments/s0/jobs_s0.tsv --gpus 0 --per_gpu 8 \
#       --logdir logs/s0 > logs/s0_queue.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=experiments/s0/jobs_s0.tsv
DATA=${DATA:-$HOME/.ogbench/data}
EVAL_WORKERS=${EVAL_WORKERS:-12}
STEPS=50000
EVAL_STEPS=500,1000,2000,3000,5000,10000,25000,50000
GROUP=${GROUP:-s0}
: > $OUT

add () {  # $1 env, $2 cell tag, $3 label file, $4 backbone seed
  local env=$1 cell=$2 lab=$3 bb=$4 short args=""
  short=$(echo "$env" | cut -d- -f1-2 | tr -d '-')
  case "$env" in cube-*|scene-*) args=" --agent.subgoal_steps=10";; esac
  local name=${short}_K_${cell}_m0_sd${bb}
  [ -f "$DATA/$lab" ] || { echo "missing label file $DATA/$lab" >&2; exit 1; }
  [ -f "checkpoints/${env}__clean__qsia__sd${bb}/params_900000.pkl" ] || { echo "missing backbone ${env} sd${bb}" >&2; exit 1; }
  printf '%s\t%s\t%s\n' "$name" 10 "python main_finetune.py --env_name=$env --train_dataset=$lab --agent=agents/qsia.py$args \
--trainable_modules=low_actor_flow,intention_rep,state_rep --restore_path=checkpoints/${env}__clean__qsia__sd${bb} \
--restore_epoch=900000 --seed=$bb --offline_steps=$STEPS --eval_steps=$EVAL_STEPS --eval_episodes=50 --video_episodes=0 \
--eval_workers=$EVAL_WORKERS --require_gpu=True --save_agent=False --val_frac=0.1 --val_seed=0 --run_group=$GROUP \
--exp_name=$name" >> $OUT
}
lab_of () {  # $1 env, $2 cell -> label file
  local env=$1 noisy=${1/play/noisy}
  case "$2" in
    id10k)      echo "${env}-100k-n10000-random-m0.npz";;
    id100k)     echo "${env}-100k-n100000-random-m0.npz";;
    noisy10k)   echo "${noisy}-100k-n10000-random-m0.npz";;
    noisy100k)  echo "${noisy}-100k-n100000-random-m0.npz";;
    sig10k)     echo "${env}-100k-anoise0p2-n10000-random-m0.npz";;
    explore10k) echo "antmaze-large-explore-v0-100k-n10000-random-m0.npz";;
  esac
}

# Longest evaluations first (antmaze episodes run to 1000 steps, scene 750, cube 500).
A=antmaze-large-navigate-v0
for bb in 0 1; do for cell in id10k explore10k; do add $A $cell $(lab_of $A $cell) $bb; done; done
for bb in 0 1; do for env in scene-play-v0 cube-double-play-v0; do
  for cell in id10k id100k noisy10k noisy100k sig10k; do add $env $cell $(lab_of $env $cell) $bb; done
done; done
for bb in 2 3 4; do for env in scene-play-v0 cube-double-play-v0; do
  for cell in id10k noisy10k; do add $env $cell $(lab_of $env $cell) $bb; done
done; done
echo "$(wc -l < $OUT) jobs written to $OUT"
