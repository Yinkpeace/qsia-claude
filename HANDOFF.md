# Handoff: QSIA follow-up (controllable intentions), stage 1

> **2026-12-01: this direction is closed.** See `HANDOFF_irreversibility.md` for the new direction and the evidence summary.

Last updated: 2026-11-29. This file is the briefing for whoever (human or agent) picks this work up.
It is self-contained; the original chat transcript is not needed.

## 0. Update 2026-11-29: E0 outcome and the stage-2 redirection (read this first)

- **E0 result (seed 0+1, 48/60 jobs when written; strength sweep pending):** QSIA's intention does
  **not** leak exogenous noise (`z_to_exo_innov` <= 0.04 under iid/markov; under actdriven
  `z_to_exo_innov_exo` <= 0.02). Success drops only in places (cube under all noise; antmaze under
  actdriven; scene under iid); under `markov` antmaze/scene are unaffected. Seed spread on `clean` is
  up to 0.19. The state rep `psi` does carry noise (`psi_to_exo_t` 0.3-0.8 on cube/scene). **G1 fails
  as stated** (no intention leakage). GCLAOM is ~0 success everywhere incl. clean (broken baseline).
- **Why there is no leakage (structural):** z = intention(s_t, s_{t+k}) is trained only to predict
  psi(s_{t+1}) (`agents/qsia.py: dynamics_loss`; next_observations = t+1). Under AR(1) noise the
  subgoal noise e_{t+k} explains at most a fraction
  `f(k) = rho^(2(k-1)) (1-rho^2) / (1-rho^(2k))` of the one-step innovation (0.009 at k=25,
  0.060 at k=10, 0.30 at k=3, 1 at k=1; scale-invariant, so markov_s3 cannot create leakage).
  Measured leakage is ordered like f(k). Flat latent-action models (z sees s_{t+1}) have f = 1.
- **Where the damage is instead:** the high level (SARSA value/critic, subgoal flow) reads raw obs and
  goals incl. the noise block; the flow must generate noise coordinates; the critic's argmax over 32
  subgoal samples can select on them (`agents/qsia.py: sample_actions`).
- **Stage 2 = both directions (user decision 2026-11-29), launcher `experiments/stage2.sh`:**
  - `diag`: test-time interventions on E0 checkpoints (`exo/diagnose_high.py`): overwrite the noise
    block of goal / sampled subgoals with e_t; plus critic sensitivity and argmax-flip rate.
  - **A** = QSIA-C (`agents/qsia_c.py`): whole high level in c = phi(s); phi fitted by a multistep
    inverse model on the labeled split (`main_ctrl.py`, AC-State style), frozen in action-free
    pretraining, refined by the inverse loss only in finetuning. Thesis: labels identify what the
    agent controls, and the planner reasons only about that.
  - **B** = structural leakage result: QSIA with `subgoal_steps` K in {1, 3} (K=1 = flat LAM case) vs
    the E0 default K; probes `z_to_exo_innov1` vs `bound_innov1` (added to `exo/probes.py`).
- See section 11 for status, design details and open risks.

## 1. Status in one paragraph (as of 2026-11-28)

QSIA ("Action-Free Learning for Data-Efficient Offline Goal-Conditioned RL") is submitted to TMLR.
A literature review found the follow-up must move from "action-free = data-efficient" (now crowded,
see LAPIS below) to **"a small action-labeled split is what makes it possible to separate the
agent's controllable change from exogenous change"**. Before building the new method (QSIA-C), we
run **stage 1 / experiment E0**: does the *current* QSIA intention absorb exogenous noise, and does
success drop? The E0 pipeline is written, tested, and the **full 60-job run is in progress on the
A100 server** (`MAX_JOBS=12`). Next: wait for `results_stage1_e0.tar.gz`, analyze against gate G1.

## 2. Research context

- **QSIA (this repo):** hierarchical offline GCRL on OGBench. High-level flow policy proposes subgoals,
  filtered by a SHARSA-style SARSA critic (rejection sampling). Latent intention
  `z = intention_rep(s, subgoal)` learned only through a latent forward-dynamics loss on action-free
  data (`agents/qsia.py: dynamics_loss`). Low-level flow-BC decodes z to actions using the 2-10%
  labeled split. Pipeline: `main_pretrain.py` (action-free split) -> `main_finetune.py` (labeled split).
- **Closest concurrent work: LAPIS**, arXiv 2611.24482 (18 Nov 2026). Flat latent policy + TD-InfoNCE
  critic, visual OGBench, 1-5% labels. Does not cite QSIA/LAOM/SHARSA. Its own tables show LAM+HIQL
  beating it on AntMaze at 5% labels (supports QSIA's hierarchy). Should be cited as concurrent work
  in the TMLR revision.
- **Full literature review:** `reports/Controllable intentions literature review.md` (~5k words;
  verification tags per claim). Notes per area: `research_notes/Controllable intentions literature review/`.
  Riskiest overlaps to read in full before claiming novelty: Lee et al. 2605.20223 ("Why Latent
  Actions Fail"), AD-JEPA 2608.06706, ALAM 2605.10819, CD-LAM 2607.09185, CausalWAM 2610.42096, CoCo.
- **Theory angle:** Misra et al. 2403.13765 (video-only learning can be exponentially harder under
  temporally correlated exogenous noise) -> labels are the identifying assumption. Theorem sketch
  (adapting Zhang et al. 2607.22430, Lachapelle 2510.01337, Schur 2603.17577) is in the report.
- **Terminology rules for the paper:** labeled split = "action-observed" (call it "interventional"
  only under a stated backdoor assumption); "counterfactual" only for the swap with the exogenous
  residual explicitly abducted; unobserved subgoals = "out-of-data", not counterfactual.

## 3. Roadmap (condensed)

| Phase | Content | Gate |
|---|---|---|
| P0 | Overlap reading; noisy-OGBench prototype; **E0 leakage diagnostic** (current) | **G1:** QSIA success drops under markov/actdriven noise AND its intention leaks noise. If QSIA is robust, rethink the motivation before building anything. |
| P1 | Freeze OGBench-Exo-State suite (7 tasks); float label fractions (0.5%); baselines incl. VPT-style pseudo-labeling, LAPIS, Dual Goal Representations | suite frozen |
| P2 | QSIA-C: additive `F_ctrl(psi(s),z) + F_exo(psi(s))` with centering; label head + multistep inverse trained jointly (needs a new mixed-batch `main_joint.py`); matched-pair swap loss; anti-leakage penalty; critic/subgoals on controllable block; E1 identifiability probes | **G2:** QSIA-C reduces leakage and improves success in >=4/7 tasks |
| P3 | Theory: Prop 1 (necessity), Thm 2 (block identifiability), Cor 3 | **G3:** proof step 3 holds with oracle pairing |
| P4 | OGBench-Exo-Visual; reproduce LAPIS protocol; E2 (noise), E3 (clean parity), E4 (label-efficiency curve) | main tables |
| P5 | E5 realizability-gate validation (false accept/reject), E6 guidance vs filtering (DSP objection), E7 randomized-action labels (backdoor test), ablations A1-A10 | |
| P6 | E8 scoped embodiment test (only if E1/E2 strong); writing | |

Target venue discussed: NeurIPS 2027 (deadline unverified).

## 4. Stage 1 / E0 design

- **Tasks:** antmaze-large-navigate-v0, cube-double-play-v0, scene-play-v0 (state-based).
- **Noise presets** (`exo/noise.py`), 16 extra dims appended to the observation:
  - `clean`: no noise, identical to the paper's 90/10 split (control).
  - `iid`: i.i.d. N(0,1).
  - `markov`: AR(1), rho=0.95, stationary std 1 (the provably hard regime).
  - `actdriven`: AR(1) driven by the agent's own action (c=0.8). **Caveat:** controllable but
    task-irrelevant, NOT exogenous. Probes failure; not a target of the theory.
  - antmaze only: `markov_s0.3`, `markov_s3` (strength), `markov_mix` (fixed random orthogonal
    mixing of [obs, noise], so noise can't be removed by dropping coordinates).
  - Eval goals get an independent noise sample, so only the true state determines success.
- **Agents:** qsia, gclaom. **Seeds:** 0, 1. **Jobs:** 60 (each: pretrain 900k steps on action-free
  split -> finetune 10k steps on 10% labeled split -> eval (15 episodes x 5 tasks, at steps 1/5000/10000)
  -> probes). Order: clean and markov first.
- **Probes** (`exo/probes.py`, linear ridge, test R^2, 50k labeled transitions, k = subgoal_steps):
  - `z_to_action`: action info kept by the intention.
  - `z_to_exo_innov`: part of e_{t+k} not predictable from e_t encoded in z (main leakage metric for
    iid/markov).
  - `z_to_exo_innov_exo`: innovation after also removing what the actions a_t..a_{t+k-1} explain.
    **Use this one for `actdriven`** (z legitimately encodes the agent's own actions; the plain
    innovation metric counts that as leakage). Added after the smoke test; see section 7 for whether
    it is on the server.
  - `inputs_to_exo_innov(_exo)`: ceiling from raw inputs; `leakage_ratio` = z / ceiling (iid/markov).
  - `psi_to_exo_t`, `psi_to_state`: noise / true state in the state representation.

## 5. Code map

New:
- `exo/noise.py`: presets, `ExoProcess` (dataset generation + per-step dynamics), `ExoNoiseWrapper` (eval).
- `exo/make_datasets.py`: downloads OGBench, adds noise, writes `{env}-exo_{preset}-{af,lab,val}.npz`
  + `-meta.json` into `~/.ogbench/data`. Extra keys: `exo` (ground-truth noise), `true_obs` (mix only).
  Split rule identical to `split_dataset.py`.
- `exo/probes.py`: `run_probes(agent, dataset, subgoal_steps, obs_dim)`.
- `exo/collect_results.py`: builds `results/<group>/summary.csv` + per-run CSV/JSON/logs (no checkpoints).
- `experiments/stage1_e0.sh`: launcher (dataset build -> parallel job queue -> collect -> tarball).
  Env vars: `SMOKE=1`, `MAX_JOBS`, `SEEDS`, `GROUP`, `PYTHON`, `WANDB_MODE`, `THREADS_PER_JOB`.
  Resumable: jobs with `probes.json` are skipped; finished pretrain checkpoints are reused.
- `exo/tests/test_exo.py`, `exo/tests/test_probe_act.py`: local checks (no agent training).
  Usage: `python exo/tests/test_exo.py <repo_dir> <ogbench_data_dir>` (needs the antmaze-large
  exo datasets built with presets clean markov actdriven markov_mix).

Modified (backward compatible; without the new flags behavior is unchanged):
- `main_finetune.py`: `--exp_name`, `--exo_preset` (wraps eval env, loads noisy val set),
  `--probe`, `--probe_samples` (writes `probes.json`).
- `main_pretrain.py`: `--exp_name`.
- `utils/log_utils.py`: honors `WANDB_MODE`; `_make_wandb_settings()` works with new wandb
  versions (they removed `start_method`).

Outputs: pretrain `exp/action-free-pretraining/<group>/<task>__<preset>__<agent>__sd<seed>/`,
finetune `exp/offlinerl-finetune/<group>/<same name>/` (eval.csv, train.csv, probes.json, params),
logs `logs/<group>/<name>.log`, results `results_<group>.tar.gz`.

## 6. Server and how to run

- Server: A100, 128 cores, `admin1@10.133.25.77`, repo at `/home/admin1/Documents/qsia-c`,
  conda env `qsia` (Python 3.10). No root. (A second machine `guest@a100-guest`, `~/yink/...`,
  was also mentioned; it had no venv/uv. The runs happen on the admin1 machine.)
- Copy a file to the server (from Windows PowerShell):
  `scp "<local path>" admin1@10.133.25.77:/home/admin1/Documents/qsia-c/<subdir>/`
- Run (inside tmux, env active, repo root): `SMOKE=1 bash experiments/stage1_e0.sh` (minutes),
  then `MAX_JOBS=12 bash experiments/stage1_e0.sh`. Results: `results_stage1_e0.tar.gz`.
- Parallelism guidance: GPU memory is the limit (each JAX process ~1-3 GB, unmeasured); the GPU
  saturates around 12-20 jobs of this size. Check `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv`
  and `free -g` before raising `MAX_JOBS`.

## 7. Current state (as of this handoff)

- Smoke test (`stage1_smoke`): **passed** on the server: 6/6 runs `done` through pretrain,
  finetune, eval with the noise wrapper (obs 29 -> 45 dims), probes, collection.
- **Full run `stage1_e0` is running** with `MAX_JOBS=12`.
- Deployed on the server: all code incl. the wandb fix and `WANDB_MODE=disabled` default.
- **Not yet deployed (as of last message):**
  - `exo/probes.py` with `z_to_exo_innov_exo`. Safe to copy mid-run (each finetune is a new process
    that imports it at start; all jobs were still pretraining). If not copied, recompute probes later
    from the saved finetune checkpoints (`params_10000.pkl`): write a small script that rebuilds the
    agent like `main_finetune.py`, calls `restore_agent`, then `run_probes`.
  - `experiments/stage1_e0.sh` with per-job thread caps (`THREADS_PER_JOB`). Not needed at 12 jobs.
    **Never replace the .sh while it is running** (bash reads scripts incrementally).
- Waiting on from the user: GPU memory/utilization and RAM readings, time of the first `[done]`
  (to estimate total runtime), then the results tarball.

## 8. Known issues and their fixes (history)

- New wandb rejects `wandb.Settings(start_method=...)` -> fixed in `utils/log_utils.py`.
- Server's `~/.local` pandas is broken (missing pytz) and wandb imports it -> crashes; avoided by
  `WANDB_MODE=disabled` (verified the save path is unchanged in disabled mode). Optional:
  `pip install --user pytz` or `export PYTHONNOUSERSITE=1`.
- `clean` preset crashed the eval wrapper on step (kind 'none') -> fixed in `ExoProcess.step`.
- OGBench download on Windows fails with WinError 32 at the final rename (file lock); Linux is
  unaffected. Locally: rename the `.tmp` file and rerun.
- Local machine (Windows, Python 3.15) cannot install `dm-tree`/`labmaze` -> `distrax` unavailable,
  so agent training cannot run locally; everything else in `exo/` was tested locally.
- Smoke run logs contain one old traceback each (logs are appended across attempts); the final
  attempt in each log is clean.

## 9. How to analyze E0 when results arrive

1. Extract the tarball; read `results/stage1_e0/summary.csv` (columns: task, preset, agent, seed,
   status, success, succ/task*, probe/*). Check all 60 are `done`; inspect `runs/<name>/run.log`
   for any that are not.
2. Per task x agent: success under each preset vs `clean` (mean over seeds; only 2 seeds, so treat
   small differences as noise).
3. Leakage: `z_to_exo_innov` (iid, markov, markov_s*, markov_mix) and `z_to_exo_innov_exo`
   (actdriven), against `inputs_to_exo_innov(_exo)` ceilings; `psi_to_exo_t` for the state rep.
   Strength sweep on antmaze: does success fall / leakage rise with noise scale?
4. **G1 passes** if success drops clearly under markov or actdriven relative to clean AND the
   intention leakage is substantial. That becomes Figure 1 and P1/P2 proceed. If QSIA is robust
   (little drop, little leakage), stop and rethink the motivation with the user before building QSIA-C.
5. Also report wall-clock per job so the P1/P2 grids can be sized.

## 10. Next steps

1. Analyze E0 (section 9) and report G1 to the user.
2. If G1 passes: P1 (expand suite to 7 tasks, float label fractions in `exo/make_datasets.py` /
   `split_dataset.py`, add pseudo-labeling baseline), then P2 (QSIA-C in a new `agents/qsia_c.py`
   + `main_joint.py` for mixed action-free/labeled batches).
3. In parallel: read the overlap papers in full (section 2) before any novelty claim; add LAPIS as
   concurrent work to the TMLR revision.

## 11. Stage 2 (2026-11-29): implementation, status, risks

New files (all CPU-smoke-tested end to end on 2026-11-29, tiny step counts):
- `agents/qsia_c.py` (registered as `qsia_c` in `agents/__init__.py`). Config: `ctrl_dim` (32),
  `ctrl_hidden_dims`, `ctrl_rep_path` (pkl from main_ctrl), `ctrl_inv_max_steps` J (default
  2*subgoal_steps), `ctrl_finetune` (True), `ctrl_inv_coef`, `high_state_input` ('ctrl' | 'raw'
  ablation). Has `intention(s, g_obs)` so probes evaluate z = intention_rep(s, phi(g)).
  Pretraining stays action-free: the inverse loss is only added when `pretrain=False` (the af split
  still stores actions; they are not used).
- `main_ctrl.py`: stage 0, fits phi + inverse head on `-lab.npz`, logs val inverse loss on `-val.npz`,
  writes `ctrl_rep.pkl`, `ctrl_train.csv`, `ctrl_probes.json`.
- `exo/diagnose_high.py`, `exo/collect_diag.py`: the `diag` part (handles markov_mix by unmixing with M).
- `experiments/stage2.sh`: `PARTS="diag A B"`, `SMOKE=1`, `MAX_JOBS`, `SEEDS`, `CTRL_STEPS`.
  Groups `stage2_diag`, `stage2_a`, `stage2_b`; names `<task>__<preset>__{qsia_c|qsia-k<K>}__sd<seed>`.
  Order: all diag (24 runs, ~10-20 min each), then per seed A (14) and B (18). 64 training jobs total
  ~ 5.5 rounds of ~5.25 h at 12 parallel ~ 28-30 h.

Modified: `exo/probes.py` (intention via `agent.intention` if present; `z_to_exo_innov1`,
`inputs_to_exo_innov1`, `rho_hat`, `bound_innov1`; `ctrl_to_{state,action,exo_t}`; `ridge_r2` now skips
near-constant target dims). The repo is not under git on the server; the pre-stage-2 probes.py is
only kept in a temporary scratch dir, so copy it from the Windows machine if it is ever needed.

Known issues / risks:
- **E0 `psi_to_state` is unreliable on cube/scene**: one near-constant joint dim gave R^2 ~ -27 and
  dragged the mean down (fixed in `ridge_r2` after E0 ran). Ignore E0 psi_to_state for cube/scene.
- **phi overfits by memorizing noise without early stopping:** with ~100 labeled trajectories the
  inverse model's val loss bottoms at 8-12k steps, then rises while the noise becomes decodable from
  phi (cube markov, 20k steps: nonlinear exo R^2 0.29-0.56). `main_ctrl.py` now keeps the best-val
  params (`best_step` in ctrl_probes.json). This is itself a finding worth reporting for A: with few
  labels, exogenous noise is a memorization key for inverse models.
- **phi under-represents objects (main risk for A).** Early-stopped, markov, linear R^2:
  ctrl_dim 32: state 0.53 / 0.51 / 0.73 (cube / scene / antmaze), noise 0.08 / 0.03 / 0.01;
  ctrl_dim 64: state 0.63 / 0.62 / 0.83, noise 0.27 / 0.15 / 0.07. Default is 32. Cube pose is the
  weak part (arm ~0.9). If QSIA-C loses success on `clean` cube, this is the first suspect; the
  `ctrl_dim=64` and `high_state_input=raw` ablations are the next things to run.
- GCLAOM ~0 success even on clean: not a usable baseline until fixed.
- The server GPU is an RTX 5090 (32 GB), not an A100; 12 parallel jobs use ~12 GB at 100% util.

### 11.1 First stage-2 launch failed (2026-11-29 02:27-04:38), relaunched 20:17
- Cause: GPU OOM from 12 concurrent `diagnose_high` processes (each holds several GB in its offline
  analysis); afterwards new processes could not create a CUDA context ("no supported devices found"),
  so the queue failed in seconds. 9/88 finished. Separately the server rebooted at 20:06 (kernel
  6.8.0-147 -> 151; no apt upgrade logged on 11-29, cause unknown).
- Fix in `experiments/stage2.sh`: diag runs at `DIAG_JOBS` (4) with `XLA_PYTHON_CLIENT_ALLOCATOR=platform`
  and finishes before training starts; every launch waits for `MIN_FREE_MB` (4000) free GPU memory.
  Old launcher log: `logs/stage2_launcher_attempt1.log`. Relaunched in tmux `s2` with MAX_JOBS=12.
- Preliminary (6 diag, 3 B runs; do not over-read):
  - diag: overwriting goal/subgoal noise gives no consistent success recovery (+-0.12, within noise).
    Under markov the critic's sensitivity to noise coords is 0.15-0.34 of that to state coords
    (iid 0.04-0.06) and its argmax flips 62-68% (iid ~33%, so many near-ties): noise changes which
    subgoal is picked but not visibly success. A's premise is NOT yet supported.
  - B: at K=1 (bound 1) measured one-step leakage is still small (cube markov 0.07 vs ~0.04 at K=10;
    antmaze iid ~0, where psi drops the noise, psi_to_exo_t 0.004). The bound is loose: the real
    incentive also scales with how much noise psi keeps and with the innovation share (1-rho^2 ~ 0.1
    for markov). K=1 success collapses (0.01-0.08), as expected.

### 11.2 2026-11-30: A seed-1 stopped, QSIA-C debug ablations
- Seed-0 results: QSIA-C fails even on clean (success antmaze 0.08 / cube 0.00 / scene 0.03 vs QSIA E0 0.44 / 0.17 / 0.31),
  although phi itself is clean (phi->e_t R^2 <= 0.06 on markov/iid; 0.7 on actdriven, as expected). Antmaze clean peaked at 0.15 at
  finetune step 5k, then fell. So A's failure is architectural, not noise. Diagnostic (24/24): no test-time recovery.
  B (seed 0): leakage follows the bound on cube/scene (cube iid K=1: 0.46, K=3: 0.01; cube markov K=3: 0.27), none on antmaze.
- At 14:20 the stage2.sh launcher (PID 21667) and the 6 running A seed-1 jobs were killed by request. Partial A seed-1 dirs
  (exp/ctrl/stage2_a/*sd1, exp/action-free-pretraining/stage2_a/*sd1) are unused leftovers.
- experiments/stage2_rest.sh (tmux s2rest, log logs/stage2_rest_launcher.log): group stage2_a_debug on clean, sd0, full length,
  antmaze + cube, one change each: qsia_c-raw (high_state_input=raw), qsia_c-d64 (ctrl_dim=64), qsia_c-frz (ctrl_finetune=False);
  then the 17 remaining B seed-1 jobs. The 6 B seed-0 jobs started by stage2.sh keep running (orphaned, counted via EXT_PIDS).
  At the end it collects stage2_a, stage2_a_debug, stage2_b, stage2_diag into results_*.tar.gz (the existing tarballs are from
  the failed Nov 29 launch).

### 11.3 2026-11-30 23:30: debug ablations done, viability assessment
- QSIA-C clean, final success (curve at 5k/10k): antmaze raw 0.19/0.23, d64 0.13/0.16, frz 0.12/0.12 (base QSIA-C 0.15/0.08,
  QSIA 0.44); cube all three 0.00 (QSIA 0.17). No single fix rescues A; raw state helps antmaze partly, nothing helps cube.
  Remaining suspect: the intention/low level conditioned on c(subgoal), which keeps only ~0.5 of cube's state.
- B seed 1 replicates the leakage pattern on cube (markov K=3: 0.27 -> 0.31; K=1: 0.04/0.07); scene markov K=3 does not
  (0.16 vs 0.03). Success at K=1/3 is near 0 even on clean, so B gives no success evidence.
- Recommendation given to user: stop direction A; do not pursue the controllable-intentions paper as planned; fold E0 + bound +
  B probes into the QSIA revision as a robustness analysis. The 11 B seed-1 jobs already running were left to finish.
- 2026-11-30 23:30: all stage-2 jobs and tmux sessions killed by request (B seed-1: 6/17 done, the rest partial). GPU idle. Next: rethink the QSIA extension.
