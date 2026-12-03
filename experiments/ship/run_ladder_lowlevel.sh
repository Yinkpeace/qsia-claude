#!/usr/bin/env bash
# Provenance ladder, low-level regime, for the sources whose run_ship.sh regime was "joint" (the antmaze sources).
# Why: main_finetune.py samples every loss from --train_dataset, so a joint finetune on a cross-source label file
# retrains the high-level (value, critic, dynamics, subgoal policy) on the *source* data, not on the target's
# action-free data.  Explore and medium labels then score exactly 0 (2026-12-03 ladder_* groups).  The low-level
# regime keeps the pretrained high-level fixed and lets only low_actor_flow, intention_rep and state_rep see the
# labels: that is the label-provenance question with everything else held equal.  In-domain reference:
# results/gate0_lowlevel.csv (antmazelarge_lowlevel_n{10000,100000}_random_m{0,1}_sd{0..4}).
# Resumable; runs land in the same ladder_<source> groups as the joint runs, with "lowlevel" in the run name.
# Usage:  nohup bash experiments/ship/run_ladder_lowlevel.sh > logs/ladder_lowlevel.log 2>&1 &
#         WAIT_PID=<pid of run_ship.sh> ...  # start only after that process exits
set -euo pipefail
cd "$(dirname "$0")/../.."
SEEDS=${SEEDS:-"0 1 2 3 4"}
NCPU=$(nproc)
export WORKERS=${WORKERS:-4}
export EVAL_WORKERS=${EVAL_WORKERS:-$(( NCPU / WORKERS / 5 * 4 ))}
[ "$EVAL_WORKERS" -lt 4 ] && export EVAL_WORKERS=4
[ "$EVAL_WORKERS" -gt 24 ] && export EVAL_WORKERS=24
export EVAL_EPISODES=${EVAL_EPISODES:-50} PLACEMENT=0 SAVE=${SAVE:-1} STEPS=${STEPS:-50000}
export WANDB_MODE=${WANDB_MODE:-disabled}
if [ -n "${WAIT_PID:-}" ]; then
  echo "$(date '+%F %T') waiting for pid $WAIT_PID to exit"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
echo "$(date '+%F %T') ladder lowlevel: workers=$WORKERS eval_workers=$EVAL_WORKERS cores=$NCPU"
GROUPS_RUN=""
while read -r src target regime lab; do
  [ -z "$src" ] && continue
  [ "$regime" = joint ] || continue          # the lowlevel sources already ran as lowlevel in run_ship.sh
  group=ladder_$(echo "$src" | tr -d '-')
  echo "=== $(date '+%F %T') $src -> $target (lowlevel) group=$group"
  LAB=$lab REGIME=lowlevel BUDGETS="10000 100000" MASKS="0 1" SEEDS="$SEEDS" CEILING=0 EVAL_INTERVAL=25000 GROUP=$group \
    bash experiments/gate0.sh "$target"
  GROUPS_RUN="$GROUPS_RUN $group"
done < experiments/ship/sources.txt
echo "=== $(date '+%F %T') done; collecting"
for g in $GROUPS_RUN; do python experiments/collect_results.py $g; python experiments/collect_steps.py $g; done
