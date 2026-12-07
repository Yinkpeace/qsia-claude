#!/usr/bin/env bash
# One-time environment setup on a Linux server with NVIDIA GPUs (CUDA-12-capable driver, >= 570 for Blackwell).
# Creates conda env `qsia` from requirements-lock.txt minus torch and the CUDA-13 wheels (not needed by JAX).
# Usage (repo root): bash experiments/server/setup_server.sh
set -euo pipefail
export PYTHONNOUSERSITE=1            # never pick up packages from ~/.local
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q '^qsia ' || conda create -y -n qsia python=3.10
conda activate qsia
grep -vE '^(torch|torchvision|triton)==' requirements-lock.txt | grep -vE '^nvidia-[A-Za-z0-9-]+==' > /tmp/qsia_req.txt
grep -E '^nvidia-[A-Za-z0-9-]+-cu12==' requirements-lock.txt >> /tmp/qsia_req.txt
pip install -r /tmp/qsia_req.txt
python -s -c "import numpy, jax; print('numpy', numpy.__version__, numpy.__file__); print('jax', jax.__version__, jax.devices())"
echo "setup done; next: bash experiments/server/prepare_data.sh"
