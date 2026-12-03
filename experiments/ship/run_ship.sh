#!/usr/bin/env bash
# The "ship-now" package: every job block that needs no feedback from other results.  Resumable (finished runs are skipped).
#   A. provenance ladder at matched budget: 6 sources x {10k, 100k} labels x 2 masks x 5 backbones  (~120 runs)
#   B. antmaze budget ladder in the joint regime: 5 budgets x 2 masks x 5 backbones + ceiling          (~55 runs)
#   C. H6 confirmation: joint finetune on the 100k split, cube and scene, backbones 2-4                 (6 runs)
# Usage (after SHIP.md steps 1-3):   bash experiments/ship/run_ship.sh            # all blocks
#                                    BLOCKS="A" bash experiments/ship/run_ship.sh # one block
set -euo pipefail
cd "$(dirname "$0")/../.."
BLOCKS=${BLOCKS:-"A B C"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
NCPU=$(nproc)
export WORKERS=${WORKERS:-4}
export EVAL_WORKERS=${EVAL_WORKERS:-$(( NCPU / WORKERS / 5 * 4 ))}   # ~80 % of the cores shared by the concurrent runs
[ "$EVAL_WORKERS" -lt 4 ] && export EVAL_WORKERS=4
[ "$EVAL_WORKERS" -gt 24 ] && export EVAL_WORKERS=24
export EVAL_EPISODES=${EVAL_EPISODES:-50} PLACEMENT=0 SAVE=${SAVE:-1} STEPS=${STEPS:-50000}
export WANDB_MODE=${WANDB_MODE:-disabled}
echo "$(date '+%F %T') ship: blocks=$BLOCKS workers=$WORKERS eval_workers=$EVAL_WORKERS cores=$NCPU"
GROUPS_RUN=""

if [[ " $BLOCKS " == *" A "* ]]; then
  python experiments/ship/prepare_sources.py
  while read -r src target regime lab; do
    [ -z "$src" ] && continue
    ev=25000; [ "$regime" = joint ] && ev=10000          # joint peaks early on manipulation; keep the 10k point
    group=ladder_$(echo "$src" | tr -d '-')
    echo "=== $(date '+%F %T') A: $src -> $target ($regime) group=$group"
    LAB=$lab REGIME=$regime BUDGETS="10000 100000" MASKS="0 1" SEEDS="$SEEDS" CEILING=0 EVAL_INTERVAL=$ev GROUP=$group \
      bash experiments/gate0.sh "$target"
    GROUPS_RUN="$GROUPS_RUN $group"
  done < experiments/ship/sources.txt
fi

if [[ " $BLOCKS " == *" B "* ]]; then
  echo "=== $(date '+%F %T') B: antmaze joint budget ladder"
  REGIME=joint BUDGETS="5000 10000 20000 50000 100000" MASKS="0 1" SEEDS="$SEEDS" CEILING=1 EVAL_INTERVAL=10000 GROUP=gate0_joint \
    bash experiments/gate0.sh antmaze-large-navigate-v0
  GROUPS_RUN="$GROUPS_RUN gate0_joint"
fi

if [[ " $BLOCKS " == *" C "* ]]; then
  echo "=== $(date '+%F %T') C: H6 joint on the 100k split, cube and scene, backbones 2-4"
  for env in cube-double-play-v0 scene-play-v0; do
    REGIME=joint BUDGETS="100000" MASKS="0" SEEDS="2 3 4" CEILING=0 EVAL_INTERVAL=10000 GROUP=h6_joint \
      bash experiments/gate0.sh $env
  done
  GROUPS_RUN="$GROUPS_RUN h6_joint"
fi

echo "=== $(date '+%F %T') all blocks done; collecting"
for g in $GROUPS_RUN; do python experiments/collect_results.py $g; python experiments/collect_steps.py $g; done
echo "bring back: results/*.csv and exp/offlinerl-finetune/{$(echo $GROUPS_RUN | tr ' ' ',')}/ (eval.csv, train.csv, flags.json, frozen_check.json; params_*.pkl optional)"
