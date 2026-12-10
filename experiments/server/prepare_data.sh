#!/usr/bin/env bash
# Downloads OGBench data and cuts the 900k (action-free) / 100k (labelled) positional splits into ~/.ogbench/data, then
# checks them:
#   - every split is a complete npz (CRC of every member), the two splits add up to the download's rows, and the
#     900k split ends at an episode boundary; a damaged split (e.g. an interrupted earlier run) is deleted and cut again;
#   - state splits match the RTX 5090 machine's array contents, downloads match its file md5s
#     (experiments/server/data_hashes.txt; compression can differ between machines, arrays cannot);
#   - the visual splits' content hashes are printed for the record.
# Any remaining problem exits 1. Downloads have a 4 h limit each (a stalled transfer fails instead of hanging; a rerun
# is safe). Needs ~25 GB free disk and ~25 GB RAM while cutting a visual split. The first run takes ~30-60 min.
# Usage (repo root, env active): bash experiments/server/prepare_data.sh
set -euo pipefail
export PYTHONNOUSERSITE=1
D=~/.ogbench/data
ENVS="antmaze-large-navigate-v0 cube-double-play-v0 scene-play-v0 visual-cube-double-play-v0 visual-scene-play-v0"

split_ok () {  # $1 env name: prints a reason and returns 1 if its splits are missing, damaged or inconsistent
  python - "$D/$1.npz" "$D/$1-900k.npz" "$D/$1-100k.npz" <<'PY'
import os, sys, zipfile
import numpy as np
raw, a, b = sys.argv[1:]
try:
    for p in (a, b):
        assert os.path.exists(p), f'{os.path.basename(p)} missing'
        with zipfile.ZipFile(p) as z:
            bad = z.testzip()
        assert bad is None, f'{os.path.basename(p)}: corrupt member {bad}'
    na, nb = (np.load(p)['terminals'].shape[0] for p in (a, b))
    n = np.load(raw)['terminals'].shape[0]
    assert na + nb == n and na > nb > 0, f'rows {na} + {nb} != {n}'
    assert np.load(a)['terminals'][-1] > 0, '900k split does not end at an episode boundary'
except Exception as e:
    print(f'not ok: {type(e).__name__}: {e}')
    sys.exit(3)
print(f'ok ({na} + {nb} rows)')
PY
}

for e in $ENVS; do
  if [ -f $D/${e}-900k.npz ] && [ -f $D/${e}-100k.npz ]; then
    rc=0; split_ok $e || rc=$?
    if [ $rc -eq 0 ]; then echo "$e: splits exist and are complete"; continue; fi
    # only a split the check found damaged (exit 3) is deleted; a check that could not run stops instead
    [ $rc -eq 3 ] || { echo "$e: the split check could not run (exit $rc); nothing deleted"; exit 1; }
    echo "$e: cutting the splits again"; rm -f $D/${e}-900k.npz $D/${e}-100k.npz
  fi
  timeout 4h python split_dataset.py -n ${e}.npz -p 10      # downloads ${e}.npz and ${e}-val.npz first if needed
  split_ok $e || { echo "$e: the new splits failed the check"; exit 1; }
done
timeout 4h python -c "import ogbench; ogbench.download_datasets(['visual-cube-double-play-v0', 'visual-scene-play-v0'])"
python experiments/server/data_hashes.py --check experiments/server/data_hashes.txt
echo "content hashes of the visual splits (not checked: never cut on the RTX 5090 machine; kept for the record):"
python experiments/server/data_hashes.py --content visual-cube-double-play-v0-900k.npz visual-cube-double-play-v0-100k.npz \
  visual-scene-play-v0-900k.npz visual-scene-play-v0-100k.npz
ls -la $D/visual-*-900k.npz $D/visual-*-100k.npz
echo "data ready"
