# Shipping the independent job blocks to another server

Everything here needs no feedback from other results (see `PLAN_2026-12-03.md` §5 and the dependency notes below).
One command runs it all; it is resumable, so it can be stopped and restarted.

## 1. What to move

| Item | How | Size |
|---|---|---|
| Code, scripts, plan, results so far | `git clone <this repo>` | about 1.5 MB |
| Backbones `checkpoints/<env>__clean__qsia__sd{0..4}/params_900000.pkl` (15 files; hashes in `SETUP.md` §3) | `rsync -av checkpoints/ user@server:qsia-claude/checkpoints/` | 1.2 GB |
| Datasets | downloaded on the server by `experiments/ship/prepare_sources.py` (OGBench mirror) | about 6 GB |

The repo ignores `*.pkl`, `*.npz`, `exp/`, `logs/`; `checkpoints/*/flags.json` is tracked so the mask script can read
`subgoal_steps` before the weights arrive.

## 2. Environment on the server

`SETUP.md` §1, in short: conda env `qsia` with Python 3.10, `pip install -r requirements-lock.txt` (JAX 0.6.2 with
CUDA 12, flax 0.10.7, optax 0.2.9, ogbench 1.2.2, mujoco 3.1.7). Then the smoke test:

```bash
source <conda>/etc/profile.d/conda.sh && conda activate qsia && cd qsia-claude
SMOKE=1 EVAL_WORKERS=4 bash experiments/gate0.sh cube-double-play-v0      # about 1 min; writes exp/offlinerl-finetune/gate0_smoke/
```

Hardware: the GPU needs under 1 GB per concurrent run; evaluation is CPU-bound (one core per evaluation worker).
`run_ship.sh` sizes `EVAL_WORKERS` from `nproc`; override `WORKERS` (concurrent runs, default 4) and `EVAL_WORKERS`
(workers per run, default about 80 % of cores / WORKERS, capped at 24) if needed. Throughput scales with cores: on a
64-core machine a 50k-step run with two 250-episode evaluations takes about 6.5 min, 2.9 min effective at 4 concurrent.

## 3. Run

```bash
nohup bash experiments/ship/run_ship.sh > logs/ship.log 2>&1 &
tail -f logs/ship.log
```

| Block | What | Runs | Wall-clock at 4 concurrent, 64 cores |
|---|---|---:|---:|
| A | provenance ladder at matched budget: `antmaze-large-{stitch,explore}`, `antmaze-{medium,giant}-navigate` labels for the antmaze-large backbone (joint regime; **confounded, see below**), `cube-double-noisy` and `scene-noisy` labels for the cube/scene backbones (low-level regime); 10k and 100k labels, 2 masks, 5 backbones | 120 | measured 12-13 h: 3 h 05-3 h 25 per antmaze source, evaluation of failing antmaze policies dominates |
| A' | the four antmaze sources again in the low-level regime: `experiments/ship/run_ladder_lowlevel.sh` (same groups, `lowlevel` in the run name; `WAIT_PID=<pid of run_ship.sh>` chains it behind the main run) | 80 | about 2.5 h |
| A'' | the four antmaze sources in the mixed regime (two-batch joint: high-level losses on the target's 900k action-free split, BC on the source labels) plus its in-domain reference: `experiments/ship/run_ladder_mixed.sh` (`BLOCKS="ref ladder"`, groups `gate0_mixed` and `ladder_<source>`, `mixed` in the run name) | 100 | about 10 h at the joint rate with two evaluations per run |
| A''' | synthetic action-noise sweep on cube/scene in-domain labels (sigma 0.1/0.2/0.4, 10k/100k, mask 0, 5 backbones, low-level regime): `experiments/ship/run_anoise.sh`, group `anoise`; separates action noise from state shift in the noisy-source result | 60 | about 3 h at 8 workers |
| A'''' | low-level sampling-mode re-evaluation, no training: `experiments/ship/run_deteval.sh` (300 evaluations: 100 cube/scene checkpoints x stochastic / zero-noise / mean-of-16), waits on the chain's top launcher pid; collector `experiments/ship/collect_deteval.py` | 300 evals | about 5-7 h (CPU-bound) |
| B | antmaze budget ladder in the joint regime, 5 budgets x 2 masks x 5 backbones + 1M ceiling | 55 | about 9 h at the measured joint rate |
| C | H6 check: joint finetune on the 100k split, cube and scene, backbones 2–4, evaluated every 10k steps | 6 | 1 h |

**Block A on antmaze is confounded in the joint regime** (found 2026-12-04, `results/LADDER_2026-12-04.md`): `main_finetune.py`
samples every loss from the labelled file, so a joint finetune on cross-source labels retrains the high level on the source
data (explore and medium-maze labels: 0.00 everywhere; same files in the low-level regime: 0.11-0.14 and 0.36). Run block A'
for the low-level antmaze provenance numbers and block A'' for the joint ones; keep the single-batch joint rows only as the
record of the confound. Blocks B and C are in-domain and
unaffected.

`BLOCKS="A"` runs one block; `SEEDS="0 1"` cuts the backbones. Each source of block A gets its own run group
(`ladder_<source>`), block B is `gate0_joint`, block C is `h6_joint`.

## 4. Bring back

`results/*.csv` (written at the end by the collectors) and `exp/offlinerl-finetune/{ladder_*,gate0_joint,h6_joint}/`.
Per run the small files are `eval.csv`, `train.csv`, `flags.json`, `frozen_check.json`; the 80 MB `params_50000.pkl`
files are optional (Phase 2 probes will want the ladder ones, so keep them if disk allows, or run with `SAVE=0`).

```bash
rsync -av --include='*/' --include='*.csv' --include='*.json' --exclude='*' user@server:qsia-claude/exp/ ./exp/
rsync -av user@server:qsia-claude/results/ ./results/
```

## 4b. Incidents on the 5090 box, 2026-12-04, and how to resume

- **run_ship.sh died after block A's giant group** with `gate0.sh: line 117: syntax error`. Cause: `experiments/gate0.sh` was
  edited (mixed regime) while a gate0.sh instance was running; bash reads scripts by byte offset, so the instance resumed in
  the middle of a different line. Rule: never edit a launcher while an instance of it runs (copy it first). Not run yet:
  block A cube/scene noisy (40 runs), B (55), C (6).
- **Unattended apt upgrade moved the NVIDIA user-space driver to 580.196 at 06:34 while the kernel module stayed at 580.178.**
  New processes cannot initialise CUDA (`jax_plugins.xla_cuda12.initialize()` error in the logs); JAX fell back to the CPU
  at 8 steps/s (GPU: 90). Runs that started before 06:34 were unaffected. CPU runs are numerically fine, just slow; the
  low-level ladder's medium-maze runs after 06:34 are such runs. Fix needs root and interrupts the other user's X session:
  `sudo reboot` (simplest), or `sudo systemctl isolate multi-user.target && sudo rmmod nvidia_uvm nvidia_drm nvidia_modeset
  nvidia && sudo modprobe nvidia nvidia_uvm && sudo systemctl isolate graphical.target`. Prevent a repeat with
  `sudo apt-mark hold $(dpkg -l | awk '/^ii.*nvidia/ {print $2}')` or an unattended-upgrades blacklist for `nvidia-`/`libnvidia-`.
- Every run now passes `--require_gpu=True` (`REQUIRE_GPU=0` to allow CPU), so a broken GPU fails fast instead of burning cores.
- **Resume everything in order** once `nvidia-smi` works: `nohup bash experiments/ship/resume_all.sh > logs/resume_all.log 2>&1 &`
  (ship package, then low-level ladder, then mixed ladder; finished runs are skipped). About 22 h at 4 concurrent.

### Queue change 2026-12-04 16:21 (5090 box)
Block A finished 15:30; the first noisy-source numbers (cube 0.03, scene 0.05-0.08 vs 0.12-0.31 in-domain) made the
action-noise sweep the most informative next block, so the chain was stopped after 7 block B runs (launchers killed,
in-flight runs left to finish) and relaunched as `nohup bash experiments/ship/run_anoise.sh > logs/anoise.log 2>&1 &`,
which waits for the machine to go idle, runs the sweep, then runs `resume_all.sh` (B remainder, C, low-level ladder,
mixed ladder; its output keeps going to `logs/resume_all.log`).  Both run with `WORKERS=8 EVAL_WORKERS=12`: with four
workers the GPU idled at 0-15 % whenever runs were in their CPU-only evaluations (load 34 of 128 threads, 26 of 125 GB
RAM, 4 of 32 GB GPU memory), so eight concurrent runs fit.

## 5. What stays here and why (dependencies)

- The coverage probe validates on the 351 existing runs; no new runs.
- Case C (synthetic aliasing), Case D (grasp-phase subsampling), the Phase 3 selection pilot and the antmaze attribution
  regimes need new mask modes or a new training path first; they ship as a second package once written.
- Coverage-matched ladder arms wait for block A (only pairs with a gap are matched). The full acquisition rule waits for the
  pilot. The cube-single → cube-double arm needs an observation projection.
