# Server package (PLAN_2026-12-07 §9)

These jobs pretrain backbones on a second machine. They use only code that is already in this repo, need no
evaluation and no EGL rendering, and nothing local depends on them before Thu 12-17. All of them were checked on the
RTX 5090 at 300 steps through the same queue runner.

| List | Jobs | What | Est. GPU-h per job on a 5090-class GPU |
|---|---:|---|---|
| `jobs/jobs_pixel.tsv` | 8 | HIQL pixel backbones: visual cube-double and scene, seeds 0–3, 500k steps, `pretrain=True` (tier P1) | 2.0 (69 it/s measured) |
| `jobs/jobs_state.tsv` | 35 | QSIA confirmatory backbones, cube-double and scene, seeds 5–9 (S9). HIQL state backbones, antmaze-large / cube-double / scene, seeds 0–4 (S5). HIQL-GCLAOM, cube-double / scene, seeds 0–4 (S5) | 0.7–1.6 |

In total that is about 16 GPU-h of pixel work plus about 35–55 GPU-h of state work. On 4 GPUs it is about 4 h of pixel
work plus about 5–7 h of state work.

## Requirements
- Linux x86_64 with conda.
- NVIDIA GPUs of 16 GB or more, with a driver that supports CUDA 12 (version 570 or later for Blackwell).
- About 30 GB of free RAM per concurrent pixel job.
- About 60 GB of free disk.
- Internet access to the OGBench mirror.

## Commands (run from the repo root)
```bash
git clone https://github.com/Yinkpeace/qsia-claude.git && cd qsia-claude
bash experiments/server/setup_server.sh          # conda env `qsia` from requirements-lock.txt (no torch, CUDA-12 wheels only)
conda activate qsia
bash experiments/server/prepare_data.sh          # 900k/100k splits; state md5s must print OK (~30-60 min)
bash experiments/server/smoke.sh                 # ~10 min; check that every GPU's it/s is close to the 5090 reference
bash experiments/server/make_jobs.sh             # (re)writes experiments/server/jobs/*.tsv

# Pixel jobs first, one per GPU, then state jobs, two per GPU. Resumable: finished jobs leave logs/queue/<name>.DONE.
mkdir -p logs; setsid nohup bash -c "python experiments/server/run_queue.py experiments/server/jobs/jobs_pixel.tsv --per_gpu 1; \
  python experiments/server/run_queue.py experiments/server/jobs/jobs_state.tsv --per_gpu 2" \
  > logs/server_queue.log 2>&1 < /dev/null &
sleep 60; tail -n 5 logs/server_queue.log; nvidia-smi       # confirm jobs started
```
- Restricting the GPUs: add `--gpus 0,1`.
- Stopping: `pkill -f '[r]un_queue.py'`, then `pkill -f '[m]ain_pretrain.py'`. Relaunching skips finished jobs; an
  unfinished job starts again from step 0.

## Bring back
Run this on the RTX 5090 machine. Only final weights, flags and training curves come back:
```bash
rsync -av --include='*/' --include='params_500000.pkl' --include='params_900000.pkl' --include='flags.json' \
  --include='train.csv' --exclude='*' user@server:qsia-claude/exp/action-free-pretraining/ exp/action-free-pretraining/
rsync -av user@server:qsia-claude/logs/queue/ logs/queue_server/
```

## Rules
- Do not run `pip install` outside the `qsia` env. `PYTHONNOUSERSITE=1` is set by the scripts.
- Do not edit a running queue's job file. The runner reads the file once, but a relaunch picks up the edits.
- Keep the NVIDIA driver fixed during the run: `sudo apt-mark hold` on the nvidia packages.
