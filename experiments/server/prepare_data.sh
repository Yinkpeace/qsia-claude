#!/usr/bin/env bash
# Downloads OGBench data and cuts the 900k (action-free) / 100k (labelled) positional splits into ~/.ogbench/data, then
# checks them against the RTX 5090 machine's copies (experiments/server/data_hashes.txt):
#   - state splits: array contents (they are regenerated here, and compression can differ between machines);
#   - downloaded files: file md5.
# Any mismatch or missing file exits 1. Re-running is cheap: existing splits are kept.
# Needs ~40 GB free disk and ~30 GB RAM (a visual split holds 900k 64x64x3 frames). The first run takes ~30-60 min.
# Usage (repo root, env active): bash experiments/server/prepare_data.sh
set -euo pipefail
export PYTHONNOUSERSITE=1
D=~/.ogbench/data
for e in antmaze-large-navigate-v0 cube-double-play-v0 scene-play-v0 visual-cube-double-play-v0 visual-scene-play-v0; do
  if [ -f $D/${e}-900k.npz ] && [ -f $D/${e}-100k.npz ]; then echo "$e: splits exist"; continue; fi
  python split_dataset.py -n ${e}.npz -p 10      # downloads ${e}.npz and ${e}-val.npz first if needed
done
python -c "import ogbench; ogbench.download_datasets(['visual-cube-double-play-v0', 'visual-scene-play-v0'])"
python experiments/server/data_hashes.py --check experiments/server/data_hashes.txt
ls -la $D/visual-*-900k.npz $D/visual-*-100k.npz
echo "data ready"
