# Server package (PLAN_2026-12-07 §9)

These jobs pretrain backbones on a second machine. They use only code that is already in this repo and need no
evaluation and no EGL rendering. Nothing local depends on them before Thu 12-17. Every job type was checked on the
RTX 5090 at 300 steps through the same queue runner.

| List | Jobs | What | Est. GPU-h per job on a 5090-class GPU |
|---|---:|---|---|
| `jobs/jobs_pixel.tsv` | 8 | HIQL pixel backbones: visual cube-double and scene, seeds 0–3, 500k steps, `pretrain=True` (tier P1) | 2.0 (69 it/s measured) |
| `jobs/jobs_state.tsv` | 35 | QSIA confirmatory backbones, cube-double and scene, seeds 5–9 (S9). HIQL state backbones, antmaze-large / cube-double / scene, seeds 0–4 (S5). HIQL-GCLAOM, cube-double / scene, seeds 0–4 (S5) | 0.7–1.6 |

That is about 16 GPU-h of pixel work plus 35–55 GPU-h of state work. On 4 GPUs it takes about 4 h for the pixel jobs
and 5–7 h for the state jobs.

## Requirements
- Linux x86_64 with conda on the PATH.
- NVIDIA GPUs with 16 GB or more and a driver that supports CUDA 12 (version 570 or later for Blackwell).
- About 30 GB of free RAM per concurrent pixel job.
- About 60 GB of free disk.
- Internet access to the OGBench mirror.

## Run (one command, unattended)
```bash
git clone https://github.com/Yinkpeace/qsia-claude.git && cd qsia-claude
mkdir -p logs; setsid nohup bash experiments/server/run_all.sh > logs/server_run_all.log 2>&1 < /dev/null &
cat logs/server/STATUS      # any time: SETUP, DATA, CHECKS, QUEUE_PIXEL, QUEUE_STATE, DONE ..., or STOPPED: <reason>
```
`run_all.sh` does the following, and stops at the first failed check:
1. It creates the conda env `qsia` from `requirements-lock.txt`, without torch and without CUDA-13 wheels.
2. It downloads the data and cuts the 900k/100k splits. It then checks them against this machine's copies
   (`data_hashes.txt`): array contents for the regenerated state splits, file md5 for the downloads.
3. It runs the smoke checks: the GPUs are visible, JAX runs on the GPU, the queue refuses an unusable GPU, and a short
   pixel and state run works on every GPU. The it/s are logged next to the 5090 reference.
4. It runs the queue: pixel jobs one per GPU, then state jobs two per GPU.

Nobody needs to read the smoke output before the queue starts. The run is safe to start again after a stop: finished
jobs are skipped (`logs/queue/<job>.DONE`), while an unfinished job restarts from step 0.

Options:
- Restrict the GPUs with `GPUS=0,1`.
- Change how many jobs share a GPU with `PIXEL_PER_GPU=2` or `STATE_PER_GPU=3`.

To stop the run:
```bash
pkill -f '[r]un_all.sh'
pkill -f '[r]un_queue.py'
pkill -f '[m]ain_pretrain.py'
```

## Bring back
Run this on the RTX 5090 machine. Only the final weights, flags, training curves and logs come back:
```bash
rsync -av --include='*/' --include='params_500000.pkl' --include='params_900000.pkl' --include='flags.json' \
  --include='train.csv' --exclude='*' user@server:qsia-claude/exp/action-free-pretraining/ exp/action-free-pretraining/
rsync -av user@server:qsia-claude/logs/queue/ logs/queue_server/
rsync -av user@server:qsia-claude/logs/server/ user@server:qsia-claude/logs/smoke logs/server_remote/
```

## Manual steps (the same as run_all.sh, one at a time)
```bash
bash experiments/server/setup_server.sh
conda activate qsia
bash experiments/server/prepare_data.sh      # exits 1 on any hash mismatch
bash experiments/server/smoke.sh             # exits 1 on any failed hard check
bash experiments/server/make_jobs.sh
python experiments/server/run_queue.py experiments/server/jobs/jobs_pixel.tsv --per_gpu 1
python experiments/server/run_queue.py experiments/server/jobs/jobs_state.tsv --per_gpu 2
```

## Rules
- Do not run `pip install` outside the `qsia` env. The scripts set `PYTHONNOUSERSITE=1`.
- Do not edit a running queue's job file or `run_all.sh`. The runner reads the job file once at the start, so a
  relaunch picks up any edits.
- Keep the NVIDIA driver fixed during the run with `sudo apt-mark hold` on the nvidia packages.
- Backbones trained here differ from local ones only by hardware. Record the server's GPU model (in
  `logs/server/3_smoke.log`) for the reproducibility statement.
