#!/usr/bin/env bash
# Gate 0 grid in the low-level regime (decoder + intention_rep + state_rep trainable), chosen after the step sweep
# (results/GATE0_2026-12-02.md): 50k steps, evaluated at 25k and 50k, backbone seeds 0-4, two random masks per budget,
# placement masks computed per backbone, ceiling arm.  Manipulation first (that is where headroom appeared), antmaze last.
# Usage: bash experiments/run_gate0_lowlevel.sh   (resumable; finished runs are skipped)
set -euo pipefail
cd "$(dirname "$0")/.."
export REGIME=${REGIME:-lowlevel} STEPS=${STEPS:-50000} EVAL_INTERVAL=${EVAL_INTERVAL:-25000}
export SEEDS=${SEEDS:-"0 1 2 3 4"} MASKS=${MASKS:-"0 1"} BUDGETS=${BUDGETS:-"5000 10000 20000 50000 100000"}
export PLACEMENT=1 PLACE_PER_BACKBONE=1 CEILING=${CEILING:-1} SAVE=${SAVE:-1}
export WORKERS=${WORKERS:-3} EVAL_WORKERS=${EVAL_WORKERS:-24} EVAL_EPISODES=${EVAL_EPISODES:-50}
export GROUP=${GROUP:-gate0_lowlevel}
for env in ${ENVS:-cube-double-play-v0 scene-play-v0 antmaze-large-navigate-v0}; do
  echo "=== $(date '+%F %T') $env"
  bash experiments/gate0.sh $env
done
echo "=== $(date '+%F %T') all done"
python experiments/collect_results.py $GROUP
python experiments/collect_steps.py $GROUP
