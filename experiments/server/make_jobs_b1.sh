#!/usr/bin/env bash
# Batch 1 (v3) job list: HIQL-pix K fine-tunes (PLAN_2026-12-07 P1, K arm): PIX_ENV [visual-cube-double; visual-scene for
# batch 1b, user 12-11], {id10k, noisy10k} at
# mask m0, backbones seeds 0-3, the state HIQL-K protocol (trainable low actor, 50k steps, closed-loop eval at 50k with
# 50 episodes per task, held-out split val_frac 0.1) with the pixel backbone's settings (impala_small, batch 256,
# p_aug 0.5, actor_subgoal_steps 10). 8 jobs -> $JOBS_DIR/jobs_pixk.tsv.
# Each backbone is taken from checkpoints/<name>/ or exp/action-free-pretraining/hiqlpix_pt/<name>/, whichever has a
# params_500000.pkl with the md5 in backbones_b1.txt (the RTX 5090 machine's copy); none -> exit 1.
# Environment: JOBS_DIR [logs/server_b1/jobs], PIXFT_MEM_GB [18] (RAM reserved per job), EVAL_WORKERS [8].
set -euo pipefail
P=${PIX_ENV:-visual-cube-double}
case $P in visual-cube-double) short=vcube ;; visual-scene) short=vscene ;; *) echo "unknown PIX_ENV $P"; exit 1 ;; esac
J=${JOBS_DIR:-logs/server_b1/jobs}; mkdir -p "$J"
MEM=${PIXFT_MEM_GB:-18}; EW=${EVAL_WORKERS:-8}; T=$'\t'
: > "$J/jobs_pixk.tsv"
for s in 0 1 2 3; do
  n=$P-play-v0__hiqlpix__sd$s
  want=$(awk -v f="$n/params_500000.pkl" '$3 == f {print $2}' experiments/server/backbones_b1.txt)
  bb=""
  for d in checkpoints/$n exp/action-free-pretraining/hiqlpix_pt/$n; do
    if [ -f $d/params_500000.pkl ] && [ "$(md5sum < $d/params_500000.pkl | cut -d' ' -f1)" = "$want" ]; then bb=$d; break; fi
  done
  [ -n "$bb" ] || { echo "no copy of $n/params_500000.pkl with md5 $want (looked in checkpoints/ and exp/action-free-pretraining/hiqlpix_pt/)"; exit 1; }
  echo "backbone sd$s: $bb"
  for cell in id10k noisy10k; do
    lab=$P-play-v0-100k-n10000-random-m0.npz
    [ $cell = noisy10k ] && lab=$P-noisy-v0-100k-n10000-random-m0.npz
    name=${short}_HK_${cell}_m0_sd$s
    echo "${name}${T}${MEM}${T}python main_finetune.py --env_name=$P-play-v0 --train_dataset=$lab --agent=agents/hiql.py --agent.encoder=impala_small --agent.batch_size=256 --agent.p_aug=0.5 --agent.actor_subgoal_steps=10 --trainable_modules=low_actor --restore_path=$bb --restore_epoch=500000 --seed=$s --offline_steps=50000 --eval_steps=50000 --eval_episodes=50 --video_episodes=0 --eval_workers=$EW --require_gpu=True --save_agent=False --val_frac=0.1 --val_seed=0 --eval_selected=False --run_group=p1_hiqlpix --exp_name=$name" >> "$J/jobs_pixk.tsv"
  done
done
wc -l "$J/jobs_pixk.tsv"
