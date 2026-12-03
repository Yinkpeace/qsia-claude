#!/usr/bin/env bash
# Provenance ladder in the mixed regime (two-batch joint): high-level losses on the target's action-free 900k split,
# low-level BC on the labelled source file.  This is the joint finetune that keeps the label-provenance question clean
# (the single-batch joint regime retrains the high level on the source data; results/LADDER_2026-12-04.md).
#   1. in-domain reference: antmaze-large-navigate labels, 10k and 100k, 2 masks, 5 backbones    -> group gate0_mixed
#   2. the antmaze sources of sources.txt (regime "joint"), same grid                              -> groups ladder_<source>
# Runs have "mixed" in the name, so they coexist with the joint and lowlevel runs of the same groups.  Resumable.
# Usage:  nohup bash experiments/ship/run_ladder_mixed.sh > logs/ladder_mixed.log 2>&1 &
#         WAIT_PID=<pid> ...   # start only after that process exits;  BLOCKS="ref" or "ladder" to run one part
set -euo pipefail
cd "$(dirname "$0")/../.."
BLOCKS=${BLOCKS:-"ref ladder"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
NCPU=$(nproc)
export WORKERS=${WORKERS:-4}
export EVAL_WORKERS=${EVAL_WORKERS:-$(( NCPU / WORKERS / 5 * 4 ))}
[ "$EVAL_WORKERS" -lt 4 ] && export EVAL_WORKERS=4
[ "$EVAL_WORKERS" -gt 24 ] && export EVAL_WORKERS=24
export EVAL_EPISODES=${EVAL_EPISODES:-50} PLACEMENT=0 SAVE=${SAVE:-1} STEPS=${STEPS:-50000} EVAL_INTERVAL=${EVAL_INTERVAL:-25000}
export WANDB_MODE=${WANDB_MODE:-disabled}
if [ -n "${WAIT_PID:-}" ]; then
  echo "$(date '+%F %T') waiting for pid $WAIT_PID to exit"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
echo "$(date '+%F %T') ladder mixed: blocks=$BLOCKS workers=$WORKERS eval_workers=$EVAL_WORKERS cores=$NCPU"
GROUPS_RUN=""
if [[ " $BLOCKS " == *" ref "* ]]; then
  echo "=== $(date '+%F %T') mixed in-domain reference group=gate0_mixed"
  REGIME=mixed BUDGETS="10000 100000" MASKS="0 1" SEEDS="$SEEDS" CEILING=0 GROUP=gate0_mixed \
    bash experiments/gate0.sh antmaze-large-navigate-v0
  GROUPS_RUN="$GROUPS_RUN gate0_mixed"
fi
if [[ " $BLOCKS " == *" ladder "* ]]; then
  while read -r src target regime lab; do
    [ -z "$src" ] && continue
    [ "$regime" = joint ] || continue
    group=ladder_$(echo "$src" | tr -d '-')
    echo "=== $(date '+%F %T') $src -> $target (mixed) group=$group"
    LAB=$lab REGIME=mixed BUDGETS="10000 100000" MASKS="0 1" SEEDS="$SEEDS" CEILING=0 GROUP=$group \
      bash experiments/gate0.sh "$target"
    GROUPS_RUN="$GROUPS_RUN $group"
  done < experiments/ship/sources.txt
fi
echo "=== $(date '+%F %T') done; collecting"
for g in $GROUPS_RUN; do python experiments/collect_results.py $g; python experiments/collect_steps.py $g; done
