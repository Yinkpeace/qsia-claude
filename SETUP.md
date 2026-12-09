# qsia-claude: setup, data, and running Gate 0

This directory is a self-contained working copy of the QSIA code (`../qsia-c`) plus the Gate 0 tooling from
`PLAN_2026-12-01.md`. It carries the six clean pretrained backbones it needs (`checkpoints/`, 468 MB) and no other
experiment output. Datasets are not included: they are regenerated bit-for-bit from the public OGBench downloads
(hashes below). Copy this whole directory to another machine and follow §1–§3 there.

Status (2026-12-02): Gate 0 code implemented and smoke-tested on the RTX 5090 (see §5). No Gate 0 results yet.

## 0. What is new relative to qsia-c

| File | Purpose |
|---|---|
| `make_label_mask.py` | Builds action-label masks (`valids`) over a labeled split, preserving full trajectories. Modes: random, random_window, cluster_holdout, kcenter_z, all. |
| `utils/flax_utils.py` | `set_trainable_modules()` (optimizer mask: exactly zero updates outside the chosen modules), `param_drift()`; `restore_agent(..., params_only=True)` and an automatic parameters-only fallback when a checkpoint written by a masked-optimizer run is loaded into a default agent. |
| `agents/qsia.py` | `update_low_actor` reads `config.low_actor_stop_grad` (default True = decoder only). `update_mixed(hl_batch, ll_batch)`: two-batch joint update, high-level losses (`high_level_loss`, no actions needed) on one batch and the low-level BC loss on another; `total_loss` is unchanged numerically (it calls `high_level_loss`). |
| `main_finetune.py` | New flags `--trainable_modules`, `--hl_dataset` (action-free dataset for the high-level losses; every step then calls `update_mixed`, BC on `--train_dataset`), `--eval_at_start`, `--save_agent`, `--eval_workers`; writes `frozen_check.json` per run (target modules of trainable modules count as moving); logs `time/eval_time`. Default behaviour unchanged. |
| `utils/parallel_eval.py` | Process-parallel evaluation: each worker is pinned to one core, builds its own environment and a CPU copy of the agent, and runs the unchanged per-episode loop on a slice of the episodes. |
| `eval_checkpoint.py` | Re-evaluate a saved run with parallel evaluation (more episodes, no retraining). |
| `experiments/run_gate0_all.sh` | Runs the Gate 0 grid for the three environments and collects results. |
| `check_frozen.py` | Measures frozen-module drift, legacy shared Adam versus masked optimizer. |
| `experiments/gate0.sh` | Resumable Gate 0 launcher (masks + parallel finetunes). |
| `experiments/collect_results.py` | Collects a run group into `results/<group>.csv`. |
| `checkpoints/` | Clean QSIA backbones, 900k pretraining steps, seeds 0 and 1, for antmaze-large, cube-double, scene. |

Why the optimizer mask exists: one `optax.adam` covers the whole network and its state is saved and restored, so
`--freeze_at=0` alone still moved "frozen" modules through the restored Adam moments. Measured on
antmaze-large seed 0 after 200 decoder-only steps: max per-weight change 7.3e-3 in the high-level critic and
5.6e-3 in the subgoal flow under the legacy path, exactly 0 with `--trainable_modules`. Every masked run re-checks
this and records it in `frozen_check.json`.

Why parallel evaluation exists: a 10k-step decoder-only finetune trains in 20 s, but the sequential evaluation
of 50 episodes x 5 tasks took 29 min on the CPU. `--eval_workers=N` runs the same episodes in N pinned worker
processes; on identical parameters it reproduced the sequential result (overall success 0.336 vs 0.340, 250
episodes) in 99 s with 25 workers. Two details matter for anyone touching it: workers must set their CPU affinity
before importing JAX (otherwise XLA creates a thread pool per core and 25 workers contend), and parameters must be
put on the device once (NumPy parameters are re-transferred on every policy call, a 5x slowdown).

## 1. Environment

Tested configuration: Linux, Python 3.10.22, CUDA 12 driver (580.x), JAX 0.6.2 with the CUDA 12 plugin, Flax 0.10.7,
Optax 0.2.9, OGBench 1.2.2, MuJoCo 3.17.0, NumPy 2.2.6. The exact package list of the working env is in
`requirements-lock.txt`.

```bash
conda create -n qsia python=3.10 -y
conda activate qsia
# exact reproduction of the tested environment (CUDA 12 wheels; needs an NVIDIA driver that supports CUDA 12):
pip install -r requirements-lock.txt
# or a minimal install:
# pip install "jax[cuda12]==0.6.2" flax==0.10.7 optax==0.2.9 ogbench==1.2.2 ml_collections wandb matplotlib moviepy imageio tqdm
python -c "import jax; print(jax.devices())"     # expect a CudaDevice
```

Notes
- Weights & Biases is not needed: the launcher sets `WANDB_MODE=disabled`. Use `offline` to keep local wandb logs.
- Several finetunes can share one GPU: the launcher sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`. A finetune process
  uses about 1–2 GB of GPU memory.
- Headless machine and `--video_episodes > 0`: `export MUJOCO_GL=egl`. Gate 0 runs no video.
- CPU and memory: evaluation runs on CPU. Each evaluation worker is pinned to one core and uses about 1 GB of RAM,
  so keep `WORKERS * EVAL_WORKERS` below the number of cores and below RAM in GB (this machine: 3 x 24).

## 2. Datasets

All data lives in `~/.ogbench/data/` (override with `--dataset_dir` in the scripts). Three steps per environment:

```bash
# 1. download the OGBench dataset and cut the paper's 90/10 positional split (deterministic; see hashes)
python split_dataset.py -n antmaze-large-navigate-v0.npz -p 10
python split_dataset.py -n cube-double-play-v0.npz -p 10
python split_dataset.py -n scene-play-v0.npz -p 10
# 2. check the splits match the ones used here
md5sum ~/.ogbench/data/{antmaze-large-navigate-v0,cube-double-play-v0,scene-play-v0}-{900k,100k}.npz
```

| File | md5 | Role |
|---|---|---|
| antmaze-large-navigate-v0-900k.npz | 99d2590248537922026e66cd1ee3ac1e | action-free pool (pretraining) |
| antmaze-large-navigate-v0-100k.npz | bac2a883679aacd5c7b216e4e62a7728 | labeled source (100 trajectories) |
| cube-double-play-v0-900k.npz | be68676cd8e0a0bb3fd663a5930bdc25 | action-free pool |
| cube-double-play-v0-100k.npz | 2f62ee2e1d650149870ad32f32b46c16 | labeled source |
| scene-play-v0-900k.npz | b5500b21409bdc795882d2f444e4fd02 | action-free pool |
| scene-play-v0-100k.npz | bc3d1e117e5febfc08ccc0496a64b2cd | labeled source |

The clean backbones were pretrained on `*-exo_clean-af.npz` from `exo/make_datasets.py`; those files are identical
to the `-900k` splits, and `*-exo_clean-lab.npz` is identical to `-100k` (verified by array comparison), so the
`-900k/-100k` files are all that is needed. `split_dataset.py` downloads the full dataset first; the full file
(`<env>.npz`, all 1M actions) is also what the optional `CEILING=1` arm uses.

For the later provenance phase, download other sources the same way, e.g.
`python -c "import ogbench; ogbench.download_datasets(['antmaze-large-stitch-v0','antmaze-large-explore-v0','cube-double-noisy-v0','scene-noisy-v0','cube-single-play-v0'])"`.

## 3. Checkpoints

`checkpoints/<env>__clean__qsia__sd<seed>/` holds `params_900000.pkl`, the pretraining `flags.json` (agent config,
read by `make_label_mask.py` for `subgoal_steps`) and `train.csv`.

| Checkpoint | md5 of params_900000.pkl |
|---|---|
| antmaze-large-navigate-v0 sd0 / sd1 | 670d816d3dee7942ed65f5251b4cb8df / 221b53bf4421ed0572281b9d5f241b0f |
| cube-double-play-v0 sd0 / sd1 | b5369e2571c376b0c6dcafc4f6de68e1 / 7e4c47bf0d4fd4de62137756510f40cd |
| scene-play-v0 sd0 / sd1 | 7ec05e8a221a5bcabba2d5e8154f75f0 / 07bd3191d67898929587f4378cda6a2d |
| antmaze-large-navigate-v0 sd2 / sd3 / sd4 | 13e23561a750072a09ba085679bda4e8 / a38dc9a13c18cfeb2e2c6f6722f4fb33 / c43ae2f72d22d12d867eb8d0d27f21b7 |
| cube-double-play-v0 sd2 / sd3 / sd4 | 26300a500b82247aadc509a6734cac21 / 8c1c70447b5e402004494d0be80b62d3 / cd9ebd2a97f0ff6de394f8a95aa6ef54 |
| scene-play-v0 sd2 / sd3 / sd4 | 7086acfd22ed35fd0453da2a320b9606 / 215e8230cee566fac2abcd33e54e017d / 0b7d5315ebe607c1796939bd7038cf8f |

Seeds 2–4 were pretrained on this machine on 2026-12-02 with `experiments/pretrain_seeds.sh` (same command as below;
logs in `logs/pretrain/`). Their final pretraining losses match seeds 0–1 (dynamics 0.03–0.06, high-critic 0.82–0.89,
high-value 0.18–0.21). Seeds 0–1 were copied from qsia-c. New backbone seeds are pretrained with
```bash
python main_pretrain.py --dataset_name=antmaze-large-navigate-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True \
    --seed=2 --run_group=stage1_e0 --exp_name=antmaze-large-navigate-v0__clean__qsia__sd2      # cube/scene: add --agent.subgoal_steps=10
```
(about 4–5 hours each on the 5090; output under `exp/action-free-pretraining/stage1_e0/`; move or symlink it into
`checkpoints/` for the launcher).

### 3.1 Server backbones (installed 2026-12-10)

Pretrained with the server package (`experiments/server/`, tag `server-2026-12-07`, commit 539039b) on the user's
4090/5090 workstation (ecis-server2), zip `qsia_server_ecis-server2-SPC741D8-2L2T-BCM_20261209-032408.zip`, installed
with `experiments/server/unpack_results.py` (report and the zip's MANIFEST.json in `logs/server_remote/<zip name>/`;
the zip and an earlier partial pack were deleted on 12-10 after checking that every file is installed byte-identical). A second
complete set with the same seeds (node111111, 8x A100, `qsia_server_node111111_20261209-034451.zip`) is kept
unextracted in `results_pack/` as an archive; the user chose the workstation set on 12-10 by rule (the tagged
package), before any closed-loop run on these backbones. Final losses of QSIA 5-9 match dev seeds 0-4.

| Backbones | md5 of the final params (params_900000.pkl; pixels params_500000.pkl), by seed |
|---|---|
| QSIA (confirmatory S9): cube-double-play-v0 sd5-9 | df875675fb50f5b782bbf910ce9f0479 / ebda4d478b17007f6a42d8e49406fed7 / b1d30b9a9e94814f2e118f618c992f9f / 27c1eb17e1da39b60e2250acec98e802 / c1071fa59e6e61c919f3d4531aa9fc2a |
| QSIA (confirmatory S9): scene-play-v0 sd5-9 | 51a41043914a19acc82e949b450af359 / c82b9e138edb0a3c3dbdda9b60207af9 / ae4477fa3d1a1cf754e0b93f24ba7798 / 687c64d1509fdfdc16bda6c0d30f32ea / 0b9678bd252f4e1d78a8e4f49f734cb5 |
| HIQL state: antmaze-large-navigate-v0 sd0-4 | d051004e5dea3dd00e41e61748b9dd91 / c2d677460349a63f649b9b72d1ddfe64 / ec9da94e73964f158ce2b12f606ce885 / 676cf33da83c34368d884119dd1ee7fd / 4ddc0211a81d7cceae335702d9f8a7e2 |
| HIQL state: cube-double-play-v0 sd0-4 | 52c42f414217be781497356b8ef7136a / a5640f3cd7fafdefaa3dd7228a4be3ec / 5a21c8032602ee530bf5638f078c86bf / 98e7789416a38a38753fda25b9cb7544 / d4c23a40ef194da6768f8dca3b078e82 |
| HIQL state: scene-play-v0 sd0-4 | 4aed42a76c001d8436c119c13154a194 / 2bee18515f8de68ee4b772c917c428e2 / d386d92372a170ee8a880fc463519279 / aeff992d640624e41453a44e27ecdb34 / a5400c302579aac93915c339121f520f |
| HIQL-GCLAOM: cube-double-play-v0 sd0-4 | 554888e315ffca196e2dc08994d63616 / e7b6df2267d18c2c41cdd9ea684591d0 / 6d06837aeef743addaa54011c686ec20 / c42b3681d1b5636c779846f41d069efd / 74cfa5aa682191f325e7461ac5517ae4 |
| HIQL-GCLAOM: scene-play-v0 sd0-4 | 359ed93c3bb6be882c56af11b84968d4 / bd1e288965d6b43cce3b77801ccc7341 / d240d90f16b53b870d7238b256aeb09c / 3f2776b7876f5a012d493456e87badd6 / 53a6ddf0348521d96004a3f38218e75c |
| HIQL pixels: visual-cube-double-play-v0 sd0-3 | 581225e2230814b3be4314873010f8d1 / 434b92472d7b32113e526151dc93bffa / 1f289a1734185df50b07381974a5ba44 / a5a2f97f5e654632682ae17800bd5854 |
| HIQL pixels: visual-scene-play-v0 sd0-3 | b722df093b1ac3347093ac414e7c94e7 / fdaa35d6dc5ad67e5365f00736c51190 / 7f4c5f1092818f293e7ef1f26ce5c055 / 7141383925190d5d40c01e8ff648595f |

## 4. Running

### 4.1 Label masks
```bash
python make_label_mask.py -n antmaze-large-navigate-v0-100k.npz --budget_n 10000 --mode random --mask_seed 0
python make_label_mask.py -n antmaze-large-navigate-v0-100k.npz --budget_n 10000 --mode random_window --window 25 --mask_seed 0
python make_label_mask.py -n antmaze-large-navigate-v0-100k.npz --budget_n 10000 --mode kcenter_z --mask_seed 0 \
    --restore_path checkpoints/antmaze-large-navigate-v0__clean__qsia__sd0 --save_z
python make_label_mask.py -n antmaze-large-navigate-v0-100k.npz --budget_n 10000 --mode cluster_holdout --holdout_frac 0.5 \
    --restore_path checkpoints/antmaze-large-navigate-v0__clean__qsia__sd0
```
Output `<split>-n<budget>-<mode>-m<seed>.npz` next to the split, plus a `.json` sidecar with the mask metadata, and
with `--save_z` the intentions of all candidate transitions (`<split>-z-<backbone>.npz`, for coverage probes).
The last state of every trajectory is never labeled (its stored action is a placeholder), so a 100k split has
100,000 candidates. Random modes take under a second; the z-based modes load the backbone and take about 10 s.

### 4.2 One finetune
```bash
# decoder-only (primary regime): only low_actor_flow is updated, everything else provably untouched
python main_finetune.py --env_name=antmaze-large-navigate-v0 --train_dataset=antmaze-large-navigate-v0-100k-n10000-random-m0.npz \
    --agent=agents/qsia.py --trainable_modules=low_actor_flow \
    --restore_path=checkpoints/antmaze-large-navigate-v0__clean__qsia__sd0 --restore_epoch=900000 --seed=0 \
    --offline_steps=10000 --eval_interval=10000 --eval_at_start=False --eval_episodes=50 --video_episodes=0 \
    --eval_workers=25 --run_group=gate0 --exp_name=am_decoder_n10000_random_m0_sd0
# low-level only (decoder + intention encoder):   --trainable_modules=low_actor_flow,intention_rep,state_rep
#   (the intention encoder shares the state_rep module; leaving state_rep out keeps that part frozen)
# joint (published regime, all modules updated):  omit --trainable_modules
# mixed (two-batch joint, for labels from another source): add --hl_dataset=antmaze-large-navigate-v0-900k.npz
#   high-level losses on the 900k action-free split, BC on --train_dataset; add --trainable_modules=... for attribution
# cube/scene: add --agent.subgoal_steps=10
```
Outputs under `exp/offlinerl-finetune/<run_group>/<exp_name>/`: `eval.csv`, `train.csv`, `flags.json`,
`frozen_check.json`, `params_<step>.pkl`.

### 4.3 Gate 0 grid
```bash
tmux new -s gate0
conda activate qsia
bash experiments/run_gate0_all.sh                                # all three environments, 3 concurrent runs x 24 eval workers, then collect
bash experiments/gate0.sh antmaze-large-navigate-v0              # one environment: 5 budgets x 3 masks x 2 seeds + 2 placement arms
bash experiments/gate0.sh cube-double-play-v0
bash experiments/gate0.sh scene-play-v0
CEILING=1 BUDGETS="" PLACEMENT=0 bash experiments/gate0.sh antmaze-large-navigate-v0   # optional full-label ceiling arm
REGIME=joint bash experiments/gate0.sh antmaze-large-navigate-v0                        # secondary regime
python experiments/collect_results.py gate0                                             # -> results/gate0.csv
```
The launcher is resumable (skips runs with an `eval.csv`), writes per-run logs to `logs/<group>/`, and queues
jobs in `logs/<group>/jobs_*.txt` (inspect before a long run). `WORKERS` sets concurrency; on a 32 GB GPU with
many cores, 4–8 is reasonable. Smoke test of the whole path (300 steps, 2 episodes):
`SMOKE=1 PLACEMENT=0 bash experiments/gate0.sh antmaze-large-navigate-v0`.

### 4.4 Re-evaluating a saved run
```bash
python eval_checkpoint.py --run_dir exp/offlinerl-finetune/gate0/<exp_name> --epoch 10000 --eval_episodes 100 --eval_workers 25
```
Writes `eval_parallel_<episodes>.json` into the run directory. `EVAL_DEBUG=1` prints per-worker diagnostics
(affinity, threads, startup time).

### 4.5 Drift check
```bash
python check_frozen.py --restore_path checkpoints/antmaze-large-navigate-v0__clean__qsia__sd0 \
    --train_dataset antmaze-large-navigate-v0-100k.npz --steps 200
```

### 4.x Launcher knobs added 2026-12-02

- `gate0.sh`: `EVAL_INTERVAL` (default `STEPS`; evaluations at every multiple, final checkpoint only is saved),
  `PLACE_PER_BACKBONE=1` (default; z-based placement masks are computed with each backbone seed and named
  `...-m0-b<seed>.npz`, via `make_label_mask.py --tag b<seed>`), `REGIME=decoder|lowlevel|joint|mixed` (`mixed`: `HL`
  [default `<env>-900k.npz`] for the high-level batch, optional `TRAINABLE` and `TAG` for attribution runs such as
  `TRAINABLE=low_actor_flow,intention_rep,state_rep,high_critic,high_value TAG=mixed_critic`).
- `experiments/gate0_steps.sh`: the step/regime sweep (joint vs decoder vs lowlevel, 100k steps, eval every 25k).
- `experiments/run_gate0_lowlevel.sh`: the Gate 0 grid in the lowlevel regime (50k steps, seeds 0–4, two masks).
- `experiments/ship/run_ladder_lowlevel.sh`, `experiments/ship/run_ladder_mixed.sh`: the antmaze provenance ladder in the
  low-level and mixed regimes (the single-batch joint ladder of `run_ship.sh` is confounded, `results/LADDER_2026-12-04.md`).
- `experiments/ship/make_anoise_pools.py`, `experiments/ship/run_anoise.sh`: synthetic action-noise rungs
  (`<env>-100k-anoise<sigma>-n<budget>-random-m0.npz`, in-domain mask with clip(a + N(0, sigma^2)) actions) and the
  sweep launcher (group `anoise`, run names `<short>_lowlevel_anoise<sigma>_n<budget>_random_m0_sd<seed>`; `THEN=`
  chains another launcher afterwards, `WAIT_FOR_IDLE=1` waits for running finetunes first, `WORKERS` default 8).
- `experiments/collect_steps.py <group>`: success at every evaluation step for every run of a group.
- Never edit `gate0.sh` or any launcher while an instance is running (bash reads by byte offset; see SHIP.md §4b).
  `--require_gpu` (default True in gate0.sh) makes a run exit when JAX has no GPU backend instead of training on the CPU.

## 5. Measured on this machine (RTX 5090, 128 cores)

| Item | Measured |
|---|---|
| Mask, random modes | < 1 s |
| Mask, kcenter_z / cluster_holdout (10k of 100k, backbone load included) | 8 s / 9 s |
| check_frozen, 200 steps | 13 s; legacy frozen drift 7.3e-3, masked 0 |
| check_frozen, low-level regime (cube, 100 steps) | legacy path also moves state_rep by 5.4e-2 through the shared encoder; masked 0 outside the chosen modules |
| Smoke finetune (300 steps + 10 eval episodes) | 66 s wall-clock |
| Full Gate 0 run, sequential evaluation (10k steps + 250 episodes) | 29 min; training 20 s, the rest evaluation at 6 s per episode; 0.8 GB GPU, GPU idle during evaluation |
| Same 250 episodes, parallel evaluation, 25 workers | 99 s (about 8 s of CPU per episode including failures that run the full 1000 steps) |
| Full Gate 0 run with `--eval_workers=24` | about 3 min wall-clock |
| Training speed of the published finetunes (from train.csv) | 0.016–0.026 s per step; evaluation dominated the 18–37 min totals |
| Full Gate 0 grid, 108 runs, 3 concurrent, GPU shared with 3 pretraining jobs | 3 h 20 min (1.9 min per run effective); results in `results/gate0.csv` and `results/GATE0_2026-12-02.md` |
| Pretraining 900k steps while the grid ran / alone | 2 h 15 min at about 110 it/s / about 1 h 30 min at 174 it/s |
| Step/regime sweep, 48 runs (100k steps, 4 evaluations each; joint 100k-step runs about 45 min) | 5 h 48 min, 3 concurrent |
| Lowlevel Gate 0 grid, 195 runs (50k steps, 2 evaluations), 4 concurrent, GPU otherwise idle | 9 h 23 min (2.9 min per run effective; 6.4 min median per run) |

## 6. Moving to another machine

Copy this directory (code + `checkpoints/`, under 0.5 GB). On the target: §1, then §2 (download + split, check the
hashes), then `SMOKE=1 ... gate0.sh` once, then the grid. Bring back `exp/offlinerl-finetune/<group>/` and
`results/<group>.csv`. Each run also stores an 80 MB `params_10000.pkl`; run the grid with `SAVE=0` if the finetuned
decoders are not needed later (the coverage probes of Phase 2 will want them, so keep them for the final grid). The mask `.npz`/`.json` files are regenerated deterministically from the
mask seed, but the z-based masks depend on the backbone, so keep the sidecar JSONs with the results.
