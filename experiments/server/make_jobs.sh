#!/usr/bin/env bash
# Writes the server job lists (tab-separated: name, RAM to reserve in GB, command) into $JOBS_DIR
# (default experiments/server/jobs; run_all.sh uses logs/server/jobs). PIX_MEM_GB [18] and STATE_MEM_GB [6] set the RAM
# column (run_all.sh sets them from the peak RAM measured in smoke); the commands do not depend on them.
# All jobs are pretraining runs with existing code (no evaluation, no EGL needed). Outputs land in
# exp/action-free-pretraining/<group>/<name>/ (params_*.pkl, flags.json, train.csv).
#   jobs_pixel.tsv  HIQL pixel backbones (PLAN_2026-12-07 tier P1): visual cube-double + scene, seeds 0-3, 500k steps
#   jobs_state.tsv  QSIA confirmatory backbones 5-9 (S9), HIQL state backbones 0-4 (S5), HIQL-GCLAOM 0-4 (S5)
set -euo pipefail
cd "$(dirname "$0")/../.."
J=${JOBS_DIR:-experiments/server/jobs}; mkdir -p "$J"
PM=${PIX_MEM_GB:-18}; SM=${STATE_MEM_GB:-6}
P="python main_pretrain.py --log_interval=10000"
T=$'\t'

: > "$J/jobs_pixel.tsv"
for env in visual-cube-double-play-v0 visual-scene-play-v0; do for s in 0 1 2 3; do
  n="${env}__hiqlpix__sd${s}"
  echo "${n}${T}${PM}${T}$P --run_group=hiqlpix_pt --exp_name=$n --seed=$s --dataset_name=${env}-900k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.encoder=impala_small --agent.batch_size=256 --agent.p_aug=0.5 --agent.actor_subgoal_steps=10 --offline_steps=500000 --save_interval=100000" >> "$J/jobs_pixel.tsv"
done; done

: > "$J/jobs_state.tsv"
for env in cube-double-play-v0 scene-play-v0; do for s in 5 6 7 8 9; do
  n="${env}__clean__qsia__sd${s}"
  echo "${n}${T}${SM}${T}$P --run_group=stage1_e0 --exp_name=$n --seed=$s --dataset_name=${env}-900k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.subgoal_steps=10 --offline_steps=900000 --save_interval=900000" >> "$J/jobs_state.tsv"
done; done
for env in antmaze-large-navigate-v0 cube-double-play-v0 scene-play-v0; do for s in 0 1 2 3 4; do
  x=""; case $env in cube-*|scene-*) x="--agent.actor_subgoal_steps=10";; esac
  n="${env}__hiql__sd${s}"
  echo "${n}${T}${SM}${T}$P --run_group=hiql_pt --exp_name=$n --seed=$s --dataset_name=${env}-900k.npz --agent=agents/hiql.py --agent.pretrain=True $x --offline_steps=900000 --save_interval=900000" >> "$J/jobs_state.tsv"
done; done
for env in cube-double-play-v0 scene-play-v0; do for s in 0 1 2 3 4; do
  n="${env}__hiqlgclaom__sd${s}"
  echo "${n}${T}${SM}${T}$P --run_group=gclaom_pt --exp_name=$n --seed=$s --dataset_name=${env}-900k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.subgoal_steps=10 --offline_steps=900000 --save_interval=900000" >> "$J/jobs_state.tsv"
done; done
wc -l "$J"/jobs_*.tsv
