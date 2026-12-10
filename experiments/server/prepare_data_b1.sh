#!/usr/bin/env bash
# Batch 1 (v3) data: what the HIQL-pix K fine-tunes need, checked against the RTX 5090 machine ($HASHES, default
# data_hashes_b1.txt). PIX_ENV [visual-cube-double] picks the env (visual-scene for batch 1b).
#   - downloads $PIX_ENV-{play,noisy}-v0 (+ val); play is usually there from the 12-07 package;
#   - cuts their 900k/100k splits with split_dataset.py -p 10 -l 1001 (the recipe of every other split; a damaged or
#     incomplete split is cut again);
#   - draws the m0 label masks (make_label_mask.py --budget_n 10000 --mode random --mask_seed 0 --clip_budget);
#   - checks downloads (md5) and splits and masks (array contents) against data_hashes_b1.txt. Any mismatch exits 1.
# Needs ~15 GB free disk and ~25 GB RAM while cutting. Usage (repo root, env active): bash experiments/server/prepare_data_b1.sh
set -euo pipefail
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE-1}   # never ~/.local (set it empty only where the env itself relies on ~/.local)
D=~/.ogbench/data
P=${PIX_ENV:-visual-cube-double}
HASHES=${HASHES:-experiments/server/data_hashes_b1.txt}
for e in $P-play-v0 $P-noisy-v0; do
  ok=0
  if [ -f $D/$e-900k.npz ] && [ -f $D/$e-100k.npz ]; then
    # exit 0: complete; 3: damaged or inconsistent (cut again); anything else (e.g. numpy missing): stop, delete nothing
    rc=0; python - "$D/$e.npz" "$D/$e-900k.npz" "$D/$e-100k.npz" <<'PY' || rc=$?
import sys, zipfile
import numpy as np
raw, a, b = sys.argv[1:]
try:
    for p in (a, b):
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None, p
    na, nb = (np.load(p)['terminals'].shape[0] for p in (a, b))
    assert na + nb == np.load(raw)['terminals'].shape[0] and np.load(a)['terminals'][-1] > 0
except (AssertionError, zipfile.BadZipFile, OSError, ValueError, KeyError) as e:
    print(f'damaged: {type(e).__name__}: {e}')
    sys.exit(3)
PY
    case $rc in
      0) ok=1; echo "$e: splits exist and are complete" ;;
      3) echo "$e: cutting the splits again"; rm -f $D/$e-900k.npz $D/$e-100k.npz ;;
      *) echo "$e: the split check could not run (exit $rc); nothing deleted"; exit 1 ;;
    esac
  fi
  [ $ok -eq 1 ] || timeout 4h python split_dataset.py -n $e.npz -p 10 -l 1001   # downloads $e.npz and -val first if needed
  m=$D/$e-100k-n10000-random-m0.npz
  [ -f $m ] || python make_label_mask.py -n $e-100k.npz --budget_n 10000 --mode random --mask_seed 0 --clip_budget
done
python experiments/server/data_hashes.py --check $HASHES
echo "batch data ready ($P, $HASHES)"
