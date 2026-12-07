#!/usr/bin/env bash
# Checks before the queue: about 15 min plus 3 min per GPU. Exits 1 if a hard check fails:
#   T1 nvidia-smi lists the GPUs (compute mode and driver hold are printed);
#   T2 numpy, jax and jaxlib are imported from the env, jax is 0.6.2, and JAX runs on the first GPU;
#   T12 the queue gives up on a GPU JAX cannot use (exit 3);
#   T5 a short pixel and state pretraining run on every GPU in GPUS (it/s next to the RTX 5090 reference). A GPU that
#      fails is left out of the queue (logs/smoke/gpus_ok lists the rest); no GPU passing is a failure;
#   T4 every job type for 300 steps with its real dataset on the first good GPU, with each run's peak RAM in
#      logs/smoke/peak_rss.tsv (run_all.sh sizes the queue's RAM reservations from it).
# T3 (EGL rendering) is informational: pretraining never renders.
# Usage (repo root, env active, after make_jobs.sh):
#   GPUS=0,1 JOBS_DIR=experiments/server/jobs bash experiments/server/smoke.sh      (defaults: all GPUs, that dir)
set -uo pipefail
export PYTHONNOUSERSITE=1 WANDB_MODE=disabled XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTHONPATH
out=logs/smoke; rm -rf logs/smoke; mkdir -p $out
fails=0
fail () { echo "FAIL: $*"; fails=$((fails + 1)); }
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}
JOBS_DIR=${JOBS_DIR:-experiments/server/jobs}
G0=${GPUS%%,*}

echo "== T1 driver / GPUs (using $GPUS)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version,compute_mode --format=csv || fail "nvidia-smi"
echo "nvidia packages on hold: $(apt-mark showhold 2>/dev/null | grep -c nvidia) (0: an unattended driver upgrade can break CUDA mid-run)"

echo "== T2 the env's numpy and jax are imported, and JAX runs on GPU $G0"
CUDA_VISIBLE_DEVICES=$G0 JAX_PLATFORMS=cuda timeout 900 python -s -c "
import os, numpy, jax, jaxlib
prefix = os.environ.get('CONDA_PREFIX', '')
for m in (numpy, jax, jaxlib):
    print(m.__name__, m.__version__, m.__file__)
    assert prefix and m.__file__.startswith(prefix), f'{m.__name__} is not from the env {prefix!r}'
assert jax.__version__ == '0.6.2', jax.__version__
print(jax.devices())
assert jax.default_backend() == 'gpu', jax.default_backend()" || fail "env imports or JAX GPU backend"

echo "== T12 the queue gives up on a GPU JAX cannot use (expect exit 3)"
printf 'x\t0\ttrue\n' > $out/t12.tsv
timeout 900 python experiments/server/run_queue.py $out/t12.tsv --gpus 99 --logdir $out/t12 --poll 1 --give_up_h 0.005 \
  > $out/t12.log 2>&1
rc=$?; echo "exit $rc"; [ $rc -eq 3 ] || fail "queue GPU guard returned $rc, expected 3 (see $out/t12.log)"

echo "== T3 EGL rendering (informational; only evaluation renders)"
CUDA_VISIBLE_DEVICES=$G0 MUJOCO_GL=egl timeout 300 python -c "import ogbench; env=ogbench.make_env_and_datasets('visual-cube-double-play-v0', env_only=True); o,_=env.reset(); print('EGL ok', o.shape, flush=True); import os; os._exit(0)" 2>&1 | grep -E 'EGL ok|Error' | head -2

echo "== T5 every GPU: HIQL pixel 2k steps (RTX 5090: 69 it/s) and QSIA state 3k steps (RTX 5090: 390 it/s)"
ok_gpus=""
for g in ${GPUS//,/ }; do
  e="env CUDA_VISIBLE_DEVICES=$g JAX_PLATFORMS=cuda,cpu timeout 1800"
  if $e python main_pretrain.py --dataset_name=visual-cube-double-play-v0-val.npz --agent=agents/hiql.py --agent.pretrain=True \
       --agent.encoder=impala_small --agent.batch_size=256 --agent.p_aug=0.5 --offline_steps=2000 --log_interval=250 \
       --save_interval=1000000000 --save_dir=$out/exp --run_group=smoke --exp_name=pix_gpu$g > $out/pix_gpu$g.log 2>&1 \
     && $e python main_pretrain.py --dataset_name=cube-double-play-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True \
       --agent.subgoal_steps=10 --offline_steps=3000 --log_interval=500 --save_interval=1000000000 \
       --save_dir=$out/exp --run_group=smoke --exp_name=state_gpu$g > $out/state_gpu$g.log 2>&1 \
     && python - $out/exp/action-free-pretraining/smoke/pix_gpu$g/train.csv $out/exp/action-free-pretraining/smoke/state_gpu$g/train.csv $g <<'PY'
import csv, sys
for f, kind in zip(sys.argv[1:3], ['pixel', 'state']):
    t = [float(r['time/epoch_time']) for r in list(csv.DictReader(open(f)))[2:]]
    print(f'GPU {sys.argv[3]} {kind}: {len(t) / sum(t):.1f} it/s steady')
PY
  then ok_gpus="$ok_gpus,$g"
  else echo "GPU $g FAILED: left out of the queue (see $out/pix_gpu$g.log, $out/state_gpu$g.log)"
  fi
done
ok_gpus=${ok_gpus#,}
echo "$ok_gpus" > $out/gpus_ok
echo "GPUs passing T5: ${ok_gpus:-none}"
[ -n "$ok_gpus" ] || fail "no GPU passed T5"

echo "== T4 every job type for 300 steps with its real dataset (peak RAM measured)"
if [ -n "$ok_gpus" ]; then
  timeout 7200 python experiments/server/smoke_jobs.py --gpu ${ok_gpus%%,*} --steps 300 --out $out \
    $JOBS_DIR/jobs_pixel.tsv $JOBS_DIR/jobs_state.tsv || fail "a job type failed (see $out/job_*.log)"
fi
echo "== RAM / disk"; free -g | head -2; df -h . | tail -1
if [ $fails -eq 0 ]; then echo "ALL HARD CHECKS PASSED"; else echo "$fails HARD CHECK(S) FAILED"; exit 1; fi
