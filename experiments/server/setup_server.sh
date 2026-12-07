#!/usr/bin/env bash
# One-time environment setup on a Linux x86_64 server (glibc >= 2.28, e.g. Ubuntu 20.04+ / RHEL 8+) with NVIDIA GPUs
# and a CUDA-12-capable driver (>= 570 for Blackwell). Creates the conda env $QSIA_ENV (default qsia_server, so an
# existing env is never changed) with Python 3.10 from conda-forge (no Anaconda Terms-of-Service prompt), then installs
# requirements-lock.txt with pip, without torch and with the CUDA-12 nvidia wheels only. Re-running reuses the env.
# Usage (repo root): bash experiments/server/setup_server.sh
set -euo pipefail
export PYTHONNOUSERSITE=1            # never pick up packages from ~/.local
unset PYTHONPATH
ENV_NAME=${QSIA_ENV:-qsia_server}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^${ENV_NAME} " || conda create -y -n "$ENV_NAME" --override-channels -c conda-forge python=3.10
conda activate "$ENV_NAME"
REQ=$(mktemp); trap 'rm -f "$REQ"' EXIT
grep -vE '^(torch|torchvision|triton)==' requirements-lock.txt | grep -vE '^nvidia-[A-Za-z0-9-]+==' > "$REQ"
grep -E '^nvidia-[A-Za-z0-9-]+-cu12==' requirements-lock.txt >> "$REQ"
pip install -r "$REQ"
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -s -c "import numpy, jax; print('numpy', numpy.__version__, numpy.__file__); print('jax', jax.__version__, jax.__file__)"
echo "setup done in env $ENV_NAME; next: bash experiments/server/prepare_data.sh"
