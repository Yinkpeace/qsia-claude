# Server package (PLAN_2026-12-07 §9)

These jobs pretrain backbones on a second machine. They use only code that is already in this repo and need no
evaluation and no EGL rendering. Nothing local depends on them before Thu 12-17.

| List | Jobs | What | Est. GPU-h per job on a 5090-class GPU |
|---|---:|---|---|
| `jobs/jobs_pixel.tsv` | 8 | HIQL pixel backbones: visual cube-double and scene, seeds 0–3, 500k steps, `pretrain=True` (tier P1) | 2.0 (69 it/s measured) |
| `jobs/jobs_state.tsv` | 35 | QSIA confirmatory backbones, cube-double and scene, seeds 5–9 (S9). HIQL state backbones, antmaze-large / cube-double / scene, seeds 0–4 (S5). HIQL-GCLAOM, cube-double / scene, seeds 0–4 (S5) | 0.7–1.6 |

That is about 16 GPU-h of pixel work plus 35–55 GPU-h of state work, about 13–18 h on 4 GPUs. One queue runs
everything: pixel jobs first, one per GPU, and state jobs, two per GPU, fill GPUs as they free up.

## Requirements
- Linux x86_64 with glibc 2.28 or later (Ubuntu 20.04+, RHEL 8+), and conda on the PATH (Miniconda, Anaconda or
  Miniforge). The env gets Python from conda-forge, so no Anaconda Terms-of-Service prompt can block it.
- NVIDIA GPUs with 16 GB or more, a driver for CUDA 12 (570 or later for Blackwell), compute mode Default
  (otherwise the run uses one job per GPU) and no MIG.
- RAM: about 14 GB per running pixel job and 3 GB per state job. Smoke measures the real peak, and the queue reserves
  1.3 times it per job and never starts a job that does not fit.
- About 30 GB of free disk, and internet access to PyPI, conda-forge and the OGBench mirror.

## Run (one command, unattended)
```bash
git clone --branch server-2026-12-07 https://github.com/Yinkpeace/qsia-claude.git && cd qsia-claude
# optional, if you have sudo: keep the NVIDIA driver from being upgraded mid-run (an upgrade breaks CUDA for new jobs)
#   sudo apt-mark hold $(dpkg-query -W -f='${Package}\n' | grep -E '^(lib)?nvidia')
mkdir -p logs; setsid nohup bash experiments/server/run_all.sh > logs/server_run_all.log 2>&1 < /dev/null &
cat logs/server/STATUS          # once, about an hour later: it should read QUEUE (...)
```
When it ends, `logs/server/STATUS` reads `DONE: ...` or `STOPPED: <reason>`, and ends with the zip to bring back:
`... bring back results_pack/qsia_server_<host>_<time>.zip (<size>, md5 <md5>)`.

`run_all.sh` does the following, and stops at the first failed check:
1. **SETUP**: creates the conda env `qsia_server` from `requirements-lock.txt`, without torch and with the CUDA-12
   wheels only. An existing env of another name is never touched.
2. **DATA**: downloads the data and cuts the 900k/100k splits. Every split is checked for completeness, and a damaged
   one is cut again. The state splits must match this machine's arrays and the downloads its file md5s
   (`data_hashes.txt`).
3. **CHECKS** (`smoke.sh`):
   - the env's numpy and jax 0.6.2 are the ones imported, and JAX runs on the GPU;
   - the queue gives up on a GPU it cannot use;
   - a short pixel and state run works on every GPU. A GPU that fails is left out, with a note in
     `logs/server/history`;
   - every job type runs 300 steps on its real dataset, with peak RAM measured.
4. **QUEUE**: all 43 jobs. `logs/queue/QUEUE_STATUS` shows the running jobs, any waiting reason and the counts, and is
   rewritten every 20 s.
   - A failed job is retried twice.
   - A job whose log is silent for 45 min is killed and retried.
   - A GPU that keeps failing is suspended, then retired, while the other GPUs carry on.
   - If nothing can start for 3 h (no usable GPU, not enough free RAM), the run stops.
5. **PACK**: one zip with every run's final weights (plus the pixel backbones' 300k and 400k), `flags.json`,
   `train.csv` and all logs. Its `MANIFEST.json` lists each run's status, the final step reached, whether the weights are
   all finite (no NaN), and an md5 for every file.

Options, as environment variables in front of the command:
- `GPUS=0,1` restricts the GPUs. An exported `CUDA_VISIBLE_DEVICES` is honoured the same way.
- `STATE_PER_GPU=2` sets the state jobs per GPU, and `PIXEL_PER_GPU=1` the pixel jobs per GPU (at most
  `STATE_PER_GPU`).
- `RETRIES=2` sets how many times a failed job runs again.

Restart: run the same command again. The env, the data and finished jobs are reused (`logs/queue/<job>.DONE`); an
unfinished job restarts from step 0. If the training code differs from the first launch, the relaunch stops instead of
mixing two code versions. So do not `git pull` in this clone while a run is going or between relaunches.

Stop:
```bash
touch logs/queue/DRAIN          # gently: no new jobs; once the running ones finish, the run packs the zip and ends
pkill -f '[r]un_queue.py'       # now: the queue terminates its running jobs; run_all.sh then packs the zip (STOPPED)
pkill -f '[r]un_all.sh'; pkill -f '[r]un_queue.py'; pkill -f '[m]ain_pretrain.py'    # everything, no zip
```

## Bring back (on the RTX 5090 machine)
```bash
scp user@server:qsia-claude/results_pack/qsia_server_<host>_<time>.zip* results_pack/
cd results_pack && md5sum -c qsia_server_<host>_<time>.zip.md5 && cd ..
python experiments/server/unpack_results.py results_pack/qsia_server_<host>_<time>.zip
```
`unpack_results.py` does the following:
- It checks every file's md5 and refuses unsafe paths.
- It installs each finished run with finite weights into `checkpoints/<name>/`, where the launchers look
  (`--restore_path=checkpoints/<name>`).
- It never overwrites a local file.
- It puts the logs in `logs/server_remote/<zip name>/`.
- It prints the md5 of each new backbone for SETUP.md §3.

If the run was started from the earlier package (commit eba9eb1, which had no zip step), let it finish, then pack it
with this version's packer:
```bash
git fetch origin --tags && git checkout server-2026-12-07 -- experiments/server/pack_results.py
python3 experiments/server/pack_results.py          # prints the zip path and md5 on its last line
```

## Manual steps (what run_all.sh does, one at a time)
```bash
bash experiments/server/setup_server.sh && conda activate qsia_server
bash experiments/server/prepare_data.sh             # exits 1 on any damaged split or hash mismatch
bash experiments/server/make_jobs.sh                # experiments/server/jobs/jobs_{pixel,state}.tsv
bash experiments/server/smoke.sh                    # exits 1 on any failed hard check
python experiments/server/run_queue.py experiments/server/jobs/jobs_pixel.tsv:2 experiments/server/jobs/jobs_state.tsv:1 --per_gpu 2 --retries 2
python experiments/server/pack_results.py
```

## Rules
- Do not run `pip install` outside the env; the scripts set `PYTHONNOUSERSITE=1` and unset `PYTHONPATH`.
- Do not edit a running queue's job file or `run_all.sh`. The queue reads its job files once at start.
- Backbones trained here differ from local ones only by hardware. `logs/server/provenance.txt` records the commit, the
  GPUs, the driver, the CPU and the RAM for the reproducibility statement.

## v3, batch 1 (tag `server-2026-12-10-b1`, PLAN_2026-12-07 W-ws)

**What it runs:** HIQL-pix K fine-tunes on visual cube-double: {id10k, noisy10k} at mask m0 × backbones seeds 0–3 = 8 jobs.
- They follow the state HIQL-K protocol: trainable low actor, 50k steps, held-out split val_frac 0.1, closed-loop evaluation at 50k with 50 episodes per task.
- They use the pixel backbones' settings: impala_small, batch 256, p_aug 0.5, actor_subgoal_steps 10.
- Pixel E and PL are **not** in this batch. Their effect input needs the pixel-E design (after G-Px; see `experiments/w9/README.md`).

**Requirements beyond the 12-07 package:**
- **EGL rendering:** evaluation renders. Smoke T3 is a hard check here.
- **RAM:** about 24 GB per running job (trainer ~7 GB plus ~1.4 GB per eval worker, × 1.3).
- **Backbones:** run in the clone that ran the 12-07 package. The pixel backbones are taken from `exp/action-free-pretraining/hiqlpix_pt/` or `checkpoints/`, and their md5 must equal this machine's copies (`backbones_b1.txt`).
- **One fine-tune per GPU** (`FT_PER_GPU=1`). Two on a 32 GB RTX 5090 ran out of GPU memory: the held-out loss on pixel batches allocates 2.3 GB at once.

**Run:**
```bash
git fetch --tags && git checkout server-2026-12-10-b1
mkdir -p logs; setsid nohup bash experiments/server/run_b1.sh > logs/server_b1_run.log 2>&1 < /dev/null &
cat logs/server_b1/STATUS logs/queue_b1/QUEUE_STATUS
```
`run_b1.sh` goes through the same steps as `run_all.sh`, with its own lock and logs (`logs/{server,queue,smoke}_b1`):
- SETUP reuses the `qsia_server` env.
- DATA (`prepare_data_b1.sh`) downloads visual cube noisy, cuts the splits and draws the m0 masks. Downloads, splits and masks must match this machine's hashes (`data_hashes_b1.txt`). The play splits already equal the workstation's.
- JOBS (`make_jobs_b1.sh`), then CHECKS (`smoke_b1.sh`: JAX on GPU, EGL, and each job type for 300 steps with an evaluation that must write `eval.csv`), then QUEUE, then PACK.
- A split is deleted and cut again only when the check finds it damaged; a check that cannot run stops instead. `prepare_data.sh` now follows the same rule.

Bring back `results_pack/qsia_server_<host>_<time>.zip` and unpack it here with `python experiments/server/unpack_results.py <zip>`. Fine-tune runs install into `exp/offlinerl-finetune/p1_hiqlpix/<run>/`, where the readouts look; pretraining runs still go to `checkpoints/`.

**Tested on the RTX 5090 machine (12-10):**
- DATA: all hashes OK.
- JOBS: all 4 backbones found by md5.
- CHECKS: all hard checks passed.
- A 2-job queue → pack → unpack round trip: both runs installed, and a second unpack reports the files as the same.
- The 12-07 pretraining runs still pack and unpack: the 5 antmaze backbones show as done, with finite weights.

**Expected outcome:** state HIQL is at the floor on cube at 50k steps (S5), so pixel HIQL-K on cube may be too. Read the K numbers with that in mind.

## v3, batch 1b (tag `server-2026-12-11-b1b`, user 12-11)

**What it runs:** HIQL-pix K fine-tunes on **visual scene**: {id10k, noisy10k} at mask m0 × backbones seeds 0–3 = 8 jobs, group `p1_hiqlpix`, names `vscene_HK_<cell>_m0_sd<s>`.
- Protocol and pixel settings are batch 1's.
- `run_b1b.sh` is `run_b1.sh` with `BATCH=b1b`, which sets `PIX_ENV=visual-scene`. It has its own lock, logs (`logs/{server,queue,smoke}_b1b`) and STATUS.
- Batch 1's files still work unchanged (`BATCH` defaults to b1; the cube job file comes out identical).

**Why:** batch 1 (visual cube-double) came back at the floor (0.2 / 0.0), as state HIQL is on cube-double even with full labels (2.2). On scene, state HIQL-K is 6.7 / 0.9 and HIQL-E 30.7 / 0.6 (`results/PIX_B1_2026-12-11.md`).

**Requirements:**
- As batch 1.
- DATA downloads visual scene noisy (about 1.9 GB plus val), cuts its splits and draws its m0 mask. Visual scene play and its splits are already there from the 12-07 package; their hashes equal this machine's.
- The backbones are the workstation's own visual-scene HIQL-pix runs (md5 in `backbones_b1.txt`, equal to the 12-08 unpack).

**Run** (in the clone that ran batch 1):
```bash
git fetch --tags && git checkout server-2026-12-11-b1b
mkdir -p logs; setsid nohup bash experiments/server/run_b1b.sh > logs/server_b1b_run.log 2>&1 < /dev/null &
cat logs/server_b1b/STATUS logs/queue_b1b/QUEUE_STATUS
```
Bring back the zip named on STATUS's last line, as for batch 1.

**Tested on the RTX 5090 machine (12-11):**
- DATA: all hashes OK.
- JOBS: all 4 backbones found by md5.
- CHECKS: EGL on visual scene, and the scene K job for 300 steps with an evaluation.
