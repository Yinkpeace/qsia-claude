# Handoff: QSIA label-provenance study

Last updated: 2026-12-05 02:00 KST. This is the briefing for whoever picks the work up, human or agent. It stands on its
own; no chat transcript is needed. Earlier, closed directions are archived in `HANDOFF_controllable_intentions.md` and
`HANDOFF_irreversibility.md`. The live plan is `PLAN_2026-12-03.md`.

---

## 1. Goal

QSIA is the hierarchical, action-free offline goal-conditioned RL method in this repo. It was accepted at TMLR and
rejected at ICML for novelty. A large action-free pool trains a high-level planner and a latent intention
z = intention_rep(s_t, s_t+k). A small labelled split then trains a flow decoder from z to actions.

The follow-up asks which action labels matter, not only how many. It is an ICML-targeted study of label **provenance**
(where labels come from), **budget** (how many) and **placement** (which transitions), in four questions:

| Question | Content | Status |
|---|---|---|
| Q1 headroom | does label choice at a fixed budget move success? | answered: yes on manipulation, no on antmaze |
| Q2 transfer | which label sources transfer and which fail? | in progress: strong negative result for noisy sources |
| Q3 diagnosis | can failure be predicted before deployment from label density around deployed intentions? | not started |
| Q4 acquisition | can a density-aware selection rule beat random at equal budget? | not started; licensed by Gate 0 |

Gates are pre-registered in `PLAN_2026-12-03.md` §4.5. Gate 0 passed on cube and scene. Gate 1, a natural source pair
with a transfer gap, now passes provisionally on manipulation (see §5). Gates 2 and 3 have not been tested.

## 2. Where things stand

**Running on this machine** (RTX 5090, conda env `qsia`, repo `/home/admin1/Documents/qsia-claude`). One detached
launcher chain started 2026-12-04 and runs at 8 concurrent jobs with 12 CPU evaluation workers each. Every stage
skips runs that already have `eval.csv`, so any stage can be relaunched safely.

| Order | Stage | Group(s) | Done at 02:00 | Expected end |
|---|---|---|---|---|
| 1 | synthetic action-noise sweep | `anoise` | 60 / 60 | finished 12-04 23:54 |
| 2 | ship block B: antmaze joint budget ladder, in-domain | `gate0_joint` | 21 / 55 | ~06:00 |
| 3 | ship block C: joint finetune on cube and scene, backbones 2-4 | `h6_joint` | 0 / 6 | ~06:45 |
| 4 | low-level antmaze ladder, remainder (medium 11, giant 20) | `ladder_antmaze{medium,giant}navigatev0` | 9 / 40 | ~08:00 |
| 5 | mixed antmaze ladder: in-domain reference and four sources | `gate0_mixed`, `ladder_antmaze*` | 3 / 100 | ~15:00 |
| 6 | sampling-mode re-evaluation, no training | `eval_<mode>.json` in 100 run dirs | 0 / 300 | ~21:00 |

Process tree: `run_anoise.sh` (pid 386744) owns `resume_all.sh`, which runs `run_ship.sh`, then
`run_ladder_lowlevel.sh`, then `run_ladder_mixed.sh`. `run_deteval.sh` (pid 733073) waits for pid 386744 to exit.

Logs: `logs/anoise.log`, `logs/resume_all.log`, `logs/deteval.log`; per-run logs in `logs/<group>/`.

Status check:

```bash
cd /home/admin1/Documents/qsia-claude
tail -n 5 logs/resume_all.log logs/deteval.log
for g in gate0_joint h6_joint gate0_mixed ladder_antmazemediumnavigatev0 ladder_antmazegiantnavigatev0; do
  echo "$g $(ls exp/offlinerl-finetune/$g/*/eval.csv 2>/dev/null | wc -l)"; done
nvidia-smi --query-gpu=driver_version,utilization.gpu,memory.used --format=csv,noheader
```

Waiting on the user: an explicit "go" to create the private GitHub remote. The command is
`gh repo create qsia-claude --private --source=. --remote=origin --push`. The user also needs to run
`sudo apt-mark hold $(dpkg -l | awk '/^ii.*nvidia/ {print $2}')` so unattended upgrades cannot replace the driver
under a running queue.

## 3. Where to find things

**Read first**

| File | What is in it |
|---|---|
| `PLAN_2026-12-03.md` | the plan: questions, hypotheses H1-H6, case matrix, gates, phases |
| `results/GATE0_2026-12-02.md` | Gate 0: 351 runs, regimes, budget and placement headroom |
| `results/LADDER_2026-12-04.md` | everything since: joint confound, mixed regime, fresh-data ablation, low-level ladder, noisy-source ladder, action-noise sweep, offline sampling check |
| `SHIP.md` | job blocks, measured wall-clocks, incident log and resume procedure (§4b) |
| `SETUP.md` | how every tool and flag works; launcher reference |

**Result tables** (`results/`): `gate0*.csv` hold Gate 0. `ladder_<source>.csv` hold the provenance ladder, where the
regime is in the run name. `anoise.csv` holds the noise sweep. `*_steps.csv` hold per-evaluation-step curves.
`deteval.csv` will appear after stage 6. Rebuild any table with `python experiments/collect_results.py <group>` and
`python experiments/collect_steps.py <group>`.

**Code**

| Path | Role |
|---|---|
| `agents/qsia.py` | agent: `high_level_loss`, `update` (joint), `update_low_actor` (low-level regime), `update_mixed` (two-batch joint), `sample_actions` with evaluation-only `low_noise_scale` / `low_mean_samples` |
| `main_finetune.py` | finetune entry point: `--trainable_modules`, `--hl_dataset`, `--require_gpu`, `--eval_workers`; writes `frozen_check.json` |
| `eval_checkpoint.py` | re-evaluate a saved checkpoint without training; `--tag`, sampling switches |
| `make_label_mask.py` | label masks over a labelled pool: random, random_window, cluster_holdout, kcenter_z |
| `experiments/gate0.sh` | generic grid launcher. Environment variables: `REGIME` (decoder, lowlevel, joint, mixed), `LAB`, `BUDGETS`, `MASKS`, `SEEDS`, `GROUP`, `TAG`, `HL`, `TRAINABLE` |
| `experiments/ship/` | `run_ship.sh` (blocks A-C), `run_ladder_lowlevel.sh`, `run_ladder_mixed.sh`, `run_anoise.sh` with `make_anoise_pools.py`, `run_deteval.sh` with `collect_deteval.py`, `resume_all.sh`, `prepare_sources.py`, `sources.txt` |
| `utils/parallel_eval.py` | process-parallel CPU evaluation |

**Data and checkpoints**

| Path | What is in it |
|---|---|
| `checkpoints/<env>__clean__qsia__sd{0..4}` | 15 pretrained backbones (antmaze-large-navigate, cube-double-play, scene-play), epoch 900000 |
| `~/.ogbench/data/` | datasets. Per env: `<env>-900k.npz` is the action-free pretraining split and `<env>-100k.npz` the labelled pool. Masks are `<pool>-n<budget>-<mode>-m<seed>.npz` with a JSON sidecar. Cross-source pools are `<source>-100k.npz`. Noise rungs are `<env>-100k-anoise<sigma>-n<budget>-random-m0.npz` |
| `exp/offlinerl-finetune/<group>/<run>/` | per run: `eval.csv`, `train.csv`, `flags.json`, `frozen_check.json`, `params_<step>.pkl` |

Run names read `<env short>_<regime or tag>_n<budget>_<mask mode>_m<mask seed>_sd<backbone seed>`.

## 4. What changed in this phase (2026-12-02 to 12-05)

Commits run from `dc07b03` to `b6ee5a0` on branch `main`. There is no remote yet.

1. **Mixed regime.** `update_mixed(hl_batch, ll_batch)` applies the high-level losses to the target's action-free data
   and BC to the labelled file. It is exposed as `--hl_dataset` and `REGIME=mixed`. `total_loss` was refactored into
   `high_level_loss` plus BC; the refactor is verified bit-identical.
2. **GPU guard.** `--require_gpu`, on by default in `gate0.sh`, exits at once if JAX falls back to the CPU.
3. **Ladder launchers.** The antmaze ladder now runs in the low-level and mixed regimes, and `resume_all.sh` replays
   the whole queue.
4. **Synthetic action-noise rungs and sweep.** These are in-domain masks with clip(a + N(0, sigma^2)) actions.
5. **Sampling switches.** `low_noise_scale` and `low_mean_samples` are evaluation-only. Their defaults take
   Python-level branches, so the traced graph is unchanged; actions were verified bit-identical on two checkpoints.
6. **Re-evaluation tool.** `eval_checkpoint.py` gained `--tag` and the sampling switches; `run_deteval.sh` uses it.
7. **Documents.** The ladder note, SHIP.md and SETUP.md were updated, and both copies of the plan carry the fresh-data
   correction.

## 5. What works, what fails, and why

**Findings that hold** (five backbones unless noted)

- **Labels act on the representation.** A decoder on a frozen backbone floors at 0.05 on cube and scene, even with 1M
  labels. Unfreezing `intention_rep` and `state_rep`, the low-level regime, reaches 0.17-0.31. Use the low-level
  regime for manipulation.
- **Budget matters on manipulation and not on antmaze.** From 1 % to 10 % of labels: scene +5.9 points, cube +4.1,
  antmaze -2.2. Antmaze sits at about 0.36-0.39 in the low-level regime at every budget from 5k to 100k labels.
- **Placement matters, and coverage-greedy placement is the worst.** k-center in z is 4.5-22 points below random at
  1 %, because the z-space is heavy-tailed and k-center labels outliers. Density, not coverage, is the right objective.
- **On antmaze the in-domain joint gain is a fresh-data effect.** Joint finetuning reaches 0.51-0.54, but the gain
  comes from the high level seeing the held-out 100k transitions, not from co-training with BC. The high level scores
  0.38 on the 900k pretraining split, 0.43 on the full file and 0.47 on the held-out split. That is one backbone, but
  monotone. The labelled split therefore carries two separate budgets, labels and fresh action-free data.
- **Provenance dominates budget.** These are low-level-regime scores, five backbones, two masks:

| Labels from | 10k | 100k | In-domain 10k / 100k |
|---|---:|---:|---:|
| antmaze large-stitch | 0.35 | 0.35 | 0.38 / 0.36 |
| antmaze medium-navigate (9 of 20 runs) | 0.40 | 0.35 | 0.38 / 0.36 |
| antmaze large-explore | 0.19 | 0.11 | 0.38 / 0.36 |
| cube-double-noisy | 0.035 | 0.026 | 0.124 / 0.166 |
| scene-noisy | 0.045 | 0.080 | 0.249 / 0.308 |

  On cube and scene every noisy-label run falls below every in-domain run. Ten times more noisy or explore labels buy
  nothing or hurt. This is the Gate 1 transfer gap. It is provisional because the matched-density condition in the
  gate needs the coverage probe, which is not built yet.
- **The decoder is very sensitive to action-label noise.** These are in-domain states with synthetic noise added to
  the actions:

| Labels | cube 10k | cube 100k | scene 10k | scene 100k |
|---|---:|---:|---:|---:|
| clean | 0.123 | 0.154 | 0.259 | 0.303 |
| sigma 0.1 | 0.071 | 0.103 | 0.141 | 0.218 |
| sigma 0.2 | 0.020 | 0.022 | 0.065 | 0.040 |
| sigma 0.4 | 0.002 | 0.001 | 0.006 | 0.006 |
| real noisy source | 0.040 | 0.026 | 0.053 | 0.079 |

  The response is monotone, and the real noisy source lands at about sigma 0.2. Budget helps at sigma 0.1 but not at
  sigma 0.2 or above, which is a budget-by-quality interaction.
- **Why noise is not averaged away.** This was checked offline on cube at 100k labels, backbone 0. The flow decoder is
  nearly deterministic: the starting noise moves the action by only 0.02-0.04. It learns the label noise as a
  deterministic function of z and carries it to held-out clean states, where error grows with sigma and the predicted
  arm actions come out about a fifth too large at sigma 0.4. Each z is almost unique to its transition, so there are
  no repeated contexts to average over. Fixes therefore belong in training, not in the sampler.

**What failed, and why**

- **Single-batch joint finetuning on cross-source labels is a confound, not a result.** `main_finetune.py` replaces the
  whole training set with `--train_dataset`, so the high level retrains on the source data. Explore and medium labels
  then score 0.00 and giant 0.02. The joint rows in `ladder_antmaze*.csv` are kept only as a record. Use the
  low-level or mixed regime for any cross-source comparison.
- **The sampling hypothesis is refuted offline.** The idea was that deterministic or averaged sampling would rescue
  noisy decoders; the offline check above says it will not. Stage 6 will give the online number, and a null is
  expected.
- **Gripper error in the noisy source.** It is not explained by matched action noise. The noisy-source decoder's
  gripper error is three times that of sigma 0.4, while its arm error sits between sigma 0.2 and 0.4. Something
  gripper-specific in the noisy data, behaviour or state shift, adds harm. The noise-versus-state attribution is
  therefore settled for the arm only.
- **Antmaze is at a ceiling in the low-level regime.** "Matches in-domain" there, as with stitch and medium, is a weak
  test of positive transfer. Manipulation has no clean related-source rung yet.

**Operational failures, so they are not repeated**

- **Editing a running launcher kills it.** Bash reads scripts by byte offset, so editing `gate0.sh` mid-run crashed
  `run_ship.sh` on 12-04 and cost about 12 h. Never edit any `.sh` while an instance runs. Write a new file instead.
- **Unattended NVIDIA upgrades break CUDA for new processes.** JAX then silently falls back to the CPU at 8 it/s. The
  guard is `--require_gpu`; the fix is a reboot; prevention is the `apt-mark hold` command in §2.
- **A `pgrep -f` pattern matches the shell that quotes it.** An idle check waited 4 h on an idle machine because of
  this, and a pid lookup returned the wrong process. Bracket a character (`main_finetune[.]py`), anchor to the full
  command line (`'^bash experiments/ship/run_x[.]sh$'`), and confirm with `ps` that jobs started within a minute.
- **Launch long jobs detached**, with `setsid nohup bash <launcher> > logs/<name>.log 2>&1 < /dev/null &`.

## 6. Next steps

**When the queue ends**

1. Collect `gate0_joint`, `h6_joint`, `gate0_mixed` and the four `ladder_antmaze*` groups, then run
   `python experiments/ship/collect_deteval.py`.
2. Read block B (expected flat, like every antmaze budget curve) and block C (whether joint finetuning still loses to
   the low-level regime on cube and scene across five backbones).
3. Read the mixed ladder against its in-domain reference of about 0.38, not 0.5.
4. Add the results to `results/LADDER_2026-12-04.md`, or start a new dated note, and update the Gate 1 status.

**Highest-value new experiments, in order**

1. **Training-side noise fix.** Retrain the sigma 0.2 rung with labels smoothed across z-neighbours or over time,
   about 20 runs on cube and scene. If success recovers, that is a method contribution and not only a diagnosis.
2. **Gripper attribution.** Run synthetic noise on the arm dimensions only and on the gripper only, at sigma 0.2,
   about 20 runs. This separates where the noisy source's extra damage comes from.
3. **Coverage probe and Gate 2.** Build `probe_coverage.py` (`dens_z`, `cov_z`, `cov_deploy`; PLAN §3) and test it on
   the existing Gate 0 masks and ladder runs. No new training is needed. `dens_z` must rank k-center below random.
4. **Positive-transfer rung on manipulation.** Project cube-single labels to cube-double (PLAN Phase 2, item 1).
5. **Acquisition pilot**, Phase 3, 20-30 runs. At 1 % on cube and scene, compare random against stratified,
   typicality-first and tail-trimmed k-center.

Still unimplemented from the plan: the subgoal-reaching rate in evaluation, the alias-synthetic and grasp-subsample
masks for cases C and D, the state-conditioned decoder (H5), the flat-in-z baseline, the babbling collector, and the
antmaze attribution regimes (`REGIME=mixed TRAINABLE=...`). The high-level fresh-data curve (mixed with 10k-100k
held-out transitions, about 40 runs) is proposed but not queued.
