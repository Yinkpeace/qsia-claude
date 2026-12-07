#!/usr/bin/env bash
# Downloads OGBench data and cuts the 900k (action-free) / 100k (labelled) positional splits into ~/.ogbench/data.
# State splits must match the md5s below (they are the ones the 15 existing backbones were trained on).
# Visual splits use the same rule; their md5s are compared against this machine's copies (printed for the record).
# Needs ~40 GB free disk and ~30 GB RAM (the visual split loads 1M 64x64x3 frames). Takes ~30-60 min.
# Usage (repo root, env active): bash experiments/server/prepare_data.sh
set -euo pipefail
export PYTHONNOUSERSITE=1
for e in antmaze-large-navigate-v0 cube-double-play-v0 scene-play-v0 visual-cube-double-play-v0 visual-scene-play-v0; do
  python split_dataset.py -n ${e}.npz -p 10
done
python -c "import ogbench; ogbench.download_datasets(['visual-cube-double-play-v0', 'visual-scene-play-v0'])"  # also fetches -val files
cd ~/.ogbench/data
cat > /tmp/qsia_state_md5.txt <<'MD5'
99d2590248537922026e66cd1ee3ac1e  antmaze-large-navigate-v0-900k.npz
bac2a883679aacd5c7b216e4e62a7728  antmaze-large-navigate-v0-100k.npz
be68676cd8e0a0bb3fd663a5930bdc25  cube-double-play-v0-900k.npz
2f62ee2e1d650149870ad32f32b46c16  cube-double-play-v0-100k.npz
b5500b21409bdc795882d2f444e4fd02  scene-play-v0-900k.npz
bc3d1e117e5febfc08ccc0496a64b2cd  scene-play-v0-100k.npz
MD5
md5sum -c /tmp/qsia_state_md5.txt
md5sum visual-*-900k.npz visual-*-100k.npz
echo "data ready; next: bash experiments/server/smoke.sh"
