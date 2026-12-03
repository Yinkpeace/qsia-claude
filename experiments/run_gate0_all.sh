#!/usr/bin/env bash
# Run the full Gate 0 grid (decoder-only regime) for the three environments, then collect results.
# Usage (repo root, conda env active, inside tmux or nohup):  bash experiments/run_gate0_all.sh
# Sizing for this machine (64 cores / 128 threads, 125 GB RAM): 3 concurrent runs x 24 evaluation workers
# (about 1 GB RSS each).  Override with WORKERS / EVAL_WORKERS.
set -uo pipefail
export WORKERS=${WORKERS:-3} EVAL_WORKERS=${EVAL_WORKERS:-24} CEILING=${CEILING:-1} GROUP=${GROUP:-gate0}
ENVS=${ENVS:-"antmaze-large-navigate-v0 cube-double-play-v0 scene-play-v0"}
mkdir -p logs
for env in $ENVS; do
  echo "=== $(date '+%F %T') start $env (group $GROUP)"
  bash experiments/gate0.sh $env
  echo "=== $(date '+%F %T') done $env"
done
python experiments/collect_results.py $GROUP
echo "=== $(date '+%F %T') all done"
