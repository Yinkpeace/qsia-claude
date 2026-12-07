#!/usr/bin/env bash
# Smoke tests before any queue (~10 min). Usage (repo root, env active): bash experiments/server/smoke.sh
set -uo pipefail
export PYTHONNOUSERSITE=1 WANDB_MODE=disabled XLA_PYTHON_CLIENT_PREALLOCATE=false
out=logs/smoke; mkdir -p $out
echo "== T1 driver / GPUs"; nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
echo "== T2 numpy from the env, JAX sees GPUs"; python -s -c "import numpy, jax; print(numpy.__file__); print(jax.devices())"
echo "== T12 the queue refuses a GPU JAX cannot use (expect exit 2)"
printf 'x\t0\ttrue\n' > $out/t12.tsv; CUDA_VISIBLE_DEVICES= python experiments/server/run_queue.py $out/t12.tsv --gpus 99 --logdir $out/t12 --poll 1 >/dev/null 2>&1; echo "exit $?"
echo "== T3 EGL rendering (only needed for evaluation; pretraining does not render)"
MUJOCO_GL=egl python -c "import ogbench; env=ogbench.make_env_and_datasets('visual-cube-double-play-v0', env_only=True); o,_=env.reset(); print('EGL ok', o.shape, flush=True); import os; os._exit(0)" 2>&1 | grep -E 'EGL ok|Error' | head -2
echo "== T5 throughput per GPU: HIQL pixel 2k steps (RTX 5090 reference: 69 it/s) and QSIA state 3k steps (RTX 5090: 390 it/s)"
for g in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
  CUDA_VISIBLE_DEVICES=$g python main_pretrain.py --dataset_name=visual-cube-double-play-v0-val.npz --agent=agents/hiql.py --agent.pretrain=True \
    --agent.encoder=impala_small --agent.batch_size=256 --agent.p_aug=0.5 --offline_steps=2000 --log_interval=250 --save_interval=100000000 \
    --save_dir=$out/exp --run_group=smoke --exp_name=pix_gpu$g > $out/pix_gpu$g.log 2>&1
  CUDA_VISIBLE_DEVICES=$g python main_pretrain.py --dataset_name=cube-double-play-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True \
    --agent.subgoal_steps=10 --offline_steps=3000 --log_interval=500 --save_interval=100000000 \
    --save_dir=$out/exp --run_group=smoke --exp_name=state_gpu$g > $out/state_gpu$g.log 2>&1
  python - $out/exp/action-free-pretraining/smoke/pix_gpu$g/train.csv $out/exp/action-free-pretraining/smoke/state_gpu$g/train.csv $g <<'PY'
import csv, sys
for f, kind in zip(sys.argv[1:3], ['pixel', 'state']):
    t = [float(r['time/epoch_time']) for r in list(csv.DictReader(open(f)))[2:]]
    print(f'GPU {sys.argv[3]} {kind}: {len(t) / sum(t):.1f} it/s steady')
PY
done
echo "== RAM / disk"; free -g | head -2; df -h . | tail -1
