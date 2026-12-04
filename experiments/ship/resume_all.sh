#!/usr/bin/env bash
# Resume every queued block after an interruption (GPU driver reload, crash, reboot).  All launchers skip runs that
# already have eval.csv, so this is safe to run as often as needed.  Order: ship package (block A cube/scene noisy,
# B, C) -> low-level antmaze ladder -> mixed antmaze ladder.  Refuses to start without a working GPU backend.
# Usage (repo root, conda env active):  nohup bash experiments/ship/resume_all.sh > logs/resume_all.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
python - <<'PY'
import jax, sys
b = jax.default_backend()
print('JAX backend:', b, jax.devices())
sys.exit(0 if b != 'cpu' else 1)
PY
echo "$(date '+%F %T') resume: ship package"
bash experiments/ship/run_ship.sh
echo "$(date '+%F %T') resume: low-level antmaze ladder"
bash experiments/ship/run_ladder_lowlevel.sh
echo "$(date '+%F %T') resume: mixed antmaze ladder"
bash experiments/ship/run_ladder_mixed.sh
echo "$(date '+%F %T') resume: everything done"
