#!/usr/bin/env bash
# Batch 1 (v3) checks before the queue, ~10 min. Exits 1 if a hard check fails:
#   T1 nvidia-smi lists the GPUs; T2 the env's numpy/jax are imported and JAX runs on the first GPU;
#   T3 EGL rendering works (hard here: fine-tunes evaluate closed loop on rendered frames);
#   T4 the pixel K job type on every GPU in GPUS: 300 steps, held-out split, evaluation (2 episodes per task, 2 workers)
#      that must write eval.csv. A GPU that fails is left out (logs/smoke_b1/gpus_ok lists the rest).
# Usage (repo root, env active, after make_jobs_b1.sh): GPUS=0,1 JOBS_DIR=logs/server_b1/jobs bash experiments/server/smoke_b1.sh
set -uo pipefail
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE-1} WANDB_MODE=disabled XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_GL=egl
unset PYTHONPATH
out=logs/smoke_${BATCH:-b1}; rm -rf $out; mkdir -p $out
P=${PIX_ENV:-visual-cube-double}
fails=0
fail () { echo "FAIL: $*"; fails=$((fails + 1)); }
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}
JOBS_DIR=${JOBS_DIR:-logs/server_b1/jobs}
G0=${GPUS%%,*}

echo "== T1 driver / GPUs (using $GPUS)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version,compute_mode --format=csv || fail "nvidia-smi"

echo "== T2 the env's numpy and jax are imported, and JAX runs on GPU $G0"
CUDA_VISIBLE_DEVICES=$G0 JAX_PLATFORMS=cuda timeout 900 python -c "
import jax, numpy
print('numpy', numpy.__version__, 'jax', jax.__version__, jax.devices())
assert jax.default_backend() == 'gpu', jax.default_backend()" || fail "JAX GPU backend"

echo "== T3 EGL rendering (hard: evaluation renders)"
CUDA_VISIBLE_DEVICES=$G0 timeout 300 python -c "
import os, ogbench
env = ogbench.make_env_and_datasets('$P-play-v0', env_only=True)
o, _ = env.reset(options=dict(task_id=1)); o2, *_ = env.step(env.action_space.sample())
assert o.shape == (64, 64, 3) and o.std() > 0, (o.shape, o.std())
print('EGL ok', o.shape, flush=True); os._exit(0)" 2>&1 | grep -E 'EGL ok|Error' | head -3
CUDA_VISIBLE_DEVICES=$G0 timeout 300 python -c "
import os, ogbench
env = ogbench.make_env_and_datasets('$P-play-v0', env_only=True); env.reset(); os._exit(0)" > /dev/null 2>&1 \
  || fail "EGL rendering"

echo "== T4 the pixel K job type on every GPU: 300 steps + evaluation (peak RAM of the largest process measured)"
ok_gpus=""
for g in ${GPUS//,/ }; do
  if timeout 3600 python experiments/server/smoke_jobs.py --gpu $g --steps 300 --eval_episodes 2 --eval_workers 2 \
       --out $out/gpu$g $JOBS_DIR/jobs_pixk.tsv; then ok_gpus="$ok_gpus,$g"
  else echo "GPU $g FAILED: left out of the queue (see $out/gpu$g/job_*.log)"
  fi
done
ok_gpus=${ok_gpus#,}
echo "$ok_gpus" > $out/gpus_ok
echo "GPUs passing T4: ${ok_gpus:-none}"
[ -n "$ok_gpus" ] || fail "no GPU passed T4"
echo "== RAM / disk"; free -g | head -2; df -h . | tail -1
if [ $fails -eq 0 ]; then echo "ALL HARD CHECKS PASSED"; else echo "$fails HARD CHECK(S) FAILED"; exit 1; fi
