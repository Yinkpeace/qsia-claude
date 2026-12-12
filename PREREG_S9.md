# S9 pre-registration: confirmatory test of effects decoding (QSIA)

**Status: FROZEN, 2026-12-11 03:45 KST,** by the commit that sets this line (`git log -S'**Status: FROZEN' -- PREREG_S9.md`). The user moved the freeze forward from Tue 12-15 17:00 on 12-11 02:55: freeze as soon as the S9 smoke passed (it passed at 03:44). No S9 run on a confirmatory unit (backbones 5–9, masks m2/m3) started before this commit. `experiments/s9/s9_chain.sh` runs S9 from this commit's code. From here on, any change to what this document fixes is reported as a deviation.

Sources: PLAN_2026-12-07.md §2 (C2, C3, C5), §3 (statistics), §7 (G2). The plan's update block of Fri 12-11 01:10 holds where it differs.

## 0. Decisions (taken by the user Fri 12-11 02:48 KST: "yes" to every recommendation below)

| # | Question | Decision | Why |
|---|---|---|---|
| D1 | Primary test | **One-sided paired t of D > 0.** The exact sign-flip test is reported, not used to decide. | With n = 5 per endpoint, the sign-flip's smallest possible p is 1/32 = 0.031. The first Holm level is 0.05/3 = 0.0167, so the sign-flip could never pass. The plan's "minimum p = 2/1024 at n = 10" assumed pooled cube + scene for E2, which the 12-11 per-env decision removed. |
| D2 | Reading of "D ≥ 5 pts, Holm-adjusted p < 0.05" | **Point estimate of mean D ≥ 5, plus the test of D > 0.** | This is how G1-final read it, and §3's MDE assumes a test against 0. Testing against 5 instead would fail cube on dev data (p = 0.22 at D = 5.3). |
| D3 | G2 mapping, now that E1 = antmaze explore10k and E2 = cube noisy10k | **Option B** (table below); it replaces the plan's G2 row | The current rule ("2 → as planned, 1 → F3, 0 → F2") was written when E1 was the B10k bias cell. On dev data, E1 is far above threshold (+22.4) and E2 is a coin flip (+5.3), so "1 of 2" is the likely outcome. Under the current rule, that outcome would tie pixel scope (F3) to whether cube crosses 5 points. |
| D4 | K-best | **K-AWR (`--agent.low_awr_alpha=3.0`) in every env, including antmaze (+20 runs, about 40 min). K stays the primary control everywhere.** | K-AWR was only run on cube and scene on dev. The 10 dev antmaze K-AWR runs are reported in `results/s9/kbest_antmaze.txt`; they inform, but do not change, this choice. On dev cube, D against K-AWR is 4.8 vs 5.3 against K, so the choice of control matters. The endpoint uses K, as in the plan. |
| D5 | Masks per backbone | **Both m2 and m3 on every backbone** (240 runs with D4, about 5.5 h) | §3 makes the backbone the unit and averages masks within it. One mask per backbone would halve the run count but leave that rule unused. |
| D6 | E's gripper rule | **`idm` only** (the method) | The sign and k rules were dev diagnostics (D-GO-4). Antmaze has no gripper. |
| D7 | Missing runs | **The rule in §6** | Fixes in advance what happens when a run fails. |

**D3.** "Framing" follows the 12-11 decision: lean F1 unless antmaze E1 holds. The "plan's rule" column is kept for the record; Option B holds.

| S9 outcome | Plan's rule (replaced) | Option B (decided) |
|---|---|---|
| E1 and E2 pass | scope as planned | scope as planned; framing current (E-led) |
| E1 only | F3 (state only, offline-only pixels) | scope as planned; framing current; cube reported with its D and CI as a partial result |
| E2 only | F3 | scope as planned; framing F1 (PL-led) |
| neither | F2 | F2 |

Under Option B, pixel scope is decided where pixel evidence is read (G-Px), not by S9. E3 (Kitchen) is read at G-K.

## 1. Fixed before this document (dates are 2026, KST)

| Item | What | When | Record |
|---|---|---|---|
| Backbones | QSIA, seeds 5–9: cube-double-play, scene-play (900k), antmaze-large-navigate | 12-10 00:14; antmaze 12-10 21:47 | `checkpoints/<env>__clean__qsia__sd{5..9}` |
| Label masks | m2, m3: random 10k transitions (`make_label_mask.py --mode random --budget_n 10000 --mask_seed {2,3}`), the dev rule, on the six S9 pools | 12-11 01:41 | `experiments/s9/idm_conf.sh` (fa63f27) |
| F_e | h = 1 (cube and scene also h = 2, 5, 10), W2a recipe, action-free, one per backbone | 12-11 01:21 | `experiments/s9/fe_conf.sh` (3e34c42) |
| IDM | D-GO-2 grid (32×32, 64×64, 128×128, 256×256, 64×64×64; 40k steps; seeds 5–9) on each m2/m3 label file, selected by held-out source loss only (W1 hold-out: 10% of trajectories, val_seed 0). Chosen: 64×64 for antmaze explore m2/m3 and navigate m2; 32×32 elsewhere | 12-11 01:59 | `results/s9/idm_grid_conf.txt`; links in `checkpoints/effects/idm_sel_conf` |
| Job file | `experiments/s9/make_jobs_s9.py` | b964ceb; K-AWR on antmaze by D4 (ec218e6); smoke run names suffixed `_smoke` (4521945; the S9 set is byte-identical) | flag-for-flag parity with the dev runs checked (§3) |
| Analysis | `experiments/w13/s9_stats.py` | 5f42234; K-best default K-AWR in every env by D4 (ec218e6) | dry run on dev data reproduces the G1 memo |

None of these steps reads a closed-loop outcome on a confirmatory unit.

## 2. Units and cells

- **Unit:** the backbone. n = 5 per env (backbones 5–9).
- **Masks:** each arm × cell value of a backbone is the mean over its two masks, m2 and m3.
- **Envs are separate endpoints.** No pooling across envs.

| env | in (target labels) | src (source labels) | arms |
|---|---|---|---|
| antmaze-large-navigate | id10k: navigate, 10k | explore10k: explore, 10k | K, K-AWR, E, PL |
| cube-double-play | id10k: play, 10k | noisy10k: noisy, 10k | K, K-AWR, E, PL |
| scene-play | id10k: play, 10k | noisy10k: noisy, 10k | K, K-AWR, E, PL |

## 3. Runs

`python experiments/s9/make_jobs_s9.py --code <snapshot>` writes 240 jobs (180 fine-tunes, 60 E runs): backbones 5–9 × masks m2, m3. Each arm keeps its dev protocol; only the backbone, the mask and the IDM root change.

- **K:** `main_finetune`, trainable low_actor_flow, intention_rep and state_rep.
  - 50k steps; W1 hold-out (val_frac 0.1, val_seed 0).
  - Evaluated at the final checkpoint and at the early-stopping (ES) checkpoint.
  - `--agent.subgoal_steps=10` on cube and scene; antmaze keeps the agent default (25).
- **K-AWR:** K plus `--agent.low_awr_alpha=3.0`.
- **PL:** K plus `--pl_idm` (the same IDM file E uses) and `--pl_mode=union`. Only the final checkpoint is evaluated.
- **E:** `main_effects`, h = 1, gripper rule `idm`. Uses F_e of the backbone and the selected IDM of the backbone and label file. No training.
- **Evaluation:** 5 tasks × 50 episodes per run. The evaluation seed is the backbone index.

Parity check (b964ceb): the same generator on dev units (backbone 0, m0) matches the dev runs' flags.json for every arm. The two differences are deliberate:
- K evaluates only the final and ES steps, as k_rest did; S0 evaluated 7 fixed steps.
- E runs only the `idm` rule.

The 120 IDM files the jobs reference match their backbone seed, h = 1 and label file.

**Before S9:**
- A smoke run uses the same generator on dev backbone 0, m0, at 300 steps and 2 episodes (group `s9_smoke`).
- The dev K-AWR antmaze runs (D4) use group `s3_kvar`.
- Both are queued in `experiments/s9/s9_prep_chain.sh`.
- **Results (12-11 03:44):**
  - Smoke: 24/24 jobs complete with every output file (`results/s9/smoke.txt`).
  - Dev K-AWR on antmaze is about equal to K: −1.4 ± 4.9 on id10k, −1.1 ± 6.6 on explore10k. D against K-AWR is +22.2 ± 6.2 (5/5), against +22.4 with K (`results/s9/kbest_antmaze.txt`). D4 stands.

## 4. Primary endpoints and decision rule

For backbone b: **D_b = (K_in − K_src) − (E_in − E_src)**, in success points at the protocol checkpoint (50k).

| | env | in | src | tag |
|---|---|---|---|---|
| **E1** | antmaze-large | id10k | explore10k | T (since 12-11, R3 option 1) |
| **E2** | cube-double | id10k | noisy10k | BN (per-env, cube, chosen 12-11 after dev D; see §8) |
| **E3** | Kitchen (FrankaKitchen-v1; labels from Minari partial-v2) | id5% (a random 5% of the demos) | nokettle (demos whose task sequence, recomputed from object-qpos thresholds, excludes the kettle) | W7; confirmatory seeds 2–6 (0–1 are the dev pilot that fixes k ∈ {10, 25} on held-out offline loss); score 0–100 (25 × subtasks); read at G-K, which also requires K_in ≥ 25 |

- **Test:** one-sided paired t of mean D > 0, df = n − 1 (D1).
- **Multiplicity:** Holm step-down over {E1, E2, E3} at α = 0.05. Until E3 is read, its p is set to 1, which can only make E1 and E2 harder to pass.
- **An endpoint passes when all three hold** (D2):
  1. mean D ≥ 5 points;
  2. Holm-adjusted p < 0.05;
  3. mean(E_in − K_in) ≥ −3 points.
- **Reported with each endpoint, deciding nothing:**
  - the exact sign-flip p;
  - the one-sided t p of D > 5;
  - g = mean D / mean K gap (the share of K's gap that E closes), with a Fieller 95% CI;
  - a hierarchical bootstrap 95% interval (backbones, then masks within each backbone; 10,000 draws, seed 0);
  - the per-backbone D values and how many are positive.

## 5. Secondary analyses (reported, not deciding)

For every env, scene included:
- **Scene noisy10k** is reported as the C4 boundary case.
- **D against K-best**, K-AWR in every env (D4).
- **D_PL:** PL in E's place.
- **D against K at its ES checkpoint** (C5).
- **TOST of E vs PL at ±5 points**, on src and on in: equivalent when the 90% CI lies inside ±5, that is p_TOST < 0.05 (R5).
- **K gap at the final and at the ES checkpoint** (C2, C5).

The plan's other secondary items are outside S9: σ cells, HIQL sign, pixels.

## 6. Missing runs and reruns (D7)

- The queue retries a failed run once (`run_queue.py --retries 1`). A run that fails twice is rerun once by hand with the identical command.
- No run is rerun, replaced or dropped because of its result.
- **Missing values:**
  - If a backbone is missing one mask of an arm × cell, its value is the remaining mask.
  - If it is missing both masks of a value an endpoint needs, it is left out of that endpoint.
  - The report lists every missing run.
- If a primary endpoint ends with n < 4, that is reported as a deviation.

## 7. Differences from the plan's text

| Plan text | Here | Reason |
|---|---|---|
| E1 = D on B10k | E1 = antmaze explore10k | G-bias failed; R3 option 1 (user, 12-11) |
| E2 pooled over cube + scene (n = 10) | E2 = cube only (n = 5) | user, 12-11, after dev D (§8) |
| Sign-flip test with paired t | Paired t decides; sign-flip reported | D1 |
| "n = 10 backbones" for cube + scene | n = 5 per endpoint | follows from E2 |
| Pre-registration Fri 12-18 | Tue 12-15 17:00 | user, 12-10 |

## 8. Dev results that informed these choices (disclosure)

Dev backbones 0–4. Masks m0/m1 on cube and scene; m0 only on antmaze. Source: `python experiments/w13/s9_stats.py --dev`.

| | D (95% CI) | pos | g | E_in − K_in | E − PL at src |
|---|---|---|---|---|---|
| antmaze explore10k (now E1) | +22.4 (12.7, 32.1) | 5/5 | 1.13 | −1.2 | +1.5 (TOST: equivalent) |
| cube noisy10k (now E2) | +5.3 (4.3, 6.4) | 5/5 | 0.57 | +5.5 | −5.4 |
| scene noisy10k | −3.2 (−9.5, 3.1) | 1/5 | — | +2.7 | −5.5 |
| cube vs K-AWR | +4.8 (0.9, 8.7) | 5/5 | | | |
| cube vs K at ES | −0.7 (−5.4, 4.1) | 3/5 | | | |

E2 was made per-env (cube) after these numbers were seen. Pooled cube + scene was +1.1 (−3.0, 5.1). The paper states this.

Also seen before the freeze. These are dev runs and informational; none of them changed this document.
- **Antmaze E-h** (`results/AM_EXTRA_2026-12-11.md`): D_h = +22.4 / +21.3 / +2.9 / −5.7 at h = 1 / 2 / 5 / 10.
- **HIQL host on antmaze:** D = +54.0, D_PL = +45.8.
- **S3 fixed-5k** (`results/S3_FIXED5K_2026-12-11.md`): cube D at 5k steps is +3.0.
- **Workstation batch 1:** HIQL-pix K on visual cube-double is at the floor (`results/PIX_B1_2026-12-11.md`).

## 9. Power, and what the dev data suggests

- **MDE.** One-sided t at the first Holm level (0.0167), n = 5, power 0.8: MDE = 1.85 × sd(D).
  - sd 0.8 (dev cube): MDE 1.5;
  - sd 3.6 (dev within-env): MDE 6.6;
  - sd 7.8 (dev antmaze): MDE 14.4.
- **E1:** dev D is 22.4, so it is likely to pass.
- **E2:** the binding condition is the point estimate ≥ 5.
  - If the true D is 5.3, P(mean ≥ 5) is 0.80 at sd 0.8 and 0.57 at sd 3.6.
  - Choosing cube after seeing dev data biases that estimate upwards, so about 50% is a fair expectation.

## 10. Freeze record

- commit of this file: the commit that sets "Status: FROZEN" (2026-12-11 03:45 KST)
- code at the freeze:
  - `experiments/s9/make_jobs_s9.py`: 4521945;
  - `experiments/w13/s9_stats.py`: ec218e6;
  - `experiments/s9/s9_chain.sh`: f8abc80;
  - training and evaluation code (`main_finetune.py`, `main_effects.py`, `agents/`, `utils/`) as in this commit.
  S9 runs from `git archive` of this commit (`logs/s9/code`, with `COMMIT`).
- decisions D1–D7 as taken: all as recommended (user, 12-11 02:48), recorded in §0
- S9 launch: by `experiments/s9/s9_chain.sh`, within a minute of this commit; the time and the job count are in `logs/s9_chain.log`.

## 11. E3 addendum: the Kitchen protocol and the E recipe (12-12)

**E3 addendum: FROZEN, 2026-12-12 14:43 KST,** by the commit that adds this section (`git log -S'**E3 addendum: FROZEN' -- PREREG_S9.md`).
- §4 left two things to the W7 dev pilot: the Kitchen protocol and k. This section fixes them, and the E recipe, before any confirmatory Kitchen run in closed loop (backbones 2–6) starts.
- §0–§10 are unchanged. E1 and E2 were read at G2 on 12-12 with E3's p = 1 (`results/s9/stats.txt`).
- `experiments/w7/e3_chain.sh` runs E3 from this commit's code.

**Protocol.** `experiments/w7/DESIGN.md`, decisions 1–8, approved by the user on 12-12:
- 31 demos (5%) per labelled cell;
- QSIA pretraining for 500k steps;
- 280-step episodes;
- F_e trained action-free on the `noval` split (561 demos) and selected on `val` (60 demos);
- masks m0/m1 on dev backbones 0–1 and m2/m3 on confirmatory backbones 2–6;
- 250 evaluation episodes per run;
- all runs on the 5090 box.

K fine-tunes for 50k steps and is read at the final checkpoint.

**k = 10,** by decision 3's rule (`results/w7/pick_k.txt`). K's held-out loss on id5 was 0.1554 at k = 10 against 0.1579 at k = 25.

**Units.**
- QSIA k = 10 backbones, seeds 2–6. They were pretrained 12-12 (08:35–11:34) from the same code and data as the dev backbones.
- Masks m2 and m3 (31 demos each, drawn by the cell's seed).
- Before this commit, the only things done on these backbones were:
  - pretraining;
  - V0's F_e;
  - the V0 IDM grid and selection (`results/w7/idm_grid_conf.txt`; selection on held-out source loss only).
  None of these is a closed-loop run.

**E recipe: V0 (frozen),** chosen by the rule in `experiments/w7/DEV_E.md`:
- The rule was committed in ab79966 at 13:58, before any candidate ran in closed loop.
- The readout is `results/w7/dev_e.txt`; its `chosen recipe` line reads `V0 frozen (qpos+qvel, hind z)`.
- No candidate reached V0 + 5 points on dev E_in. The best, V1, scored 16.9 against V0's 14.7.
- So E3's E is the pilot's E:
  - the effect reader is robot qpos + qvel (18 dims);
  - F_e is trained on hindsight z;
  - the files are `checkpoints/effects/fe/<backbone>/fe_h1.pkl` and `checkpoints/effects/idm_sel_kitchen/<stem>/`.
- The IDM selection for masks m2/m3 on seeds 2–6 was made at 13:47 (`results/w7/idm_grid_conf.txt`).
- Everything else in E is as in S9: h = 1, the gripper rule `idm`, the W2a F_e recipe, and the D-GO-2 IDM grid selected on held-out source loss.
- PL uses the chosen recipe's IDM file.

**Runs.**
- 80 runs, group `e3`: backbones 2–6 × masks m2, m3 × cells {id5, nokettle5} × arms {K, K-AWR, PL, E}.
- Each run is scored 0–100 (25 per completed subtask) over 250 episodes.

**Primary endpoint.** E3, exactly as §4:
- D_b = (K_in − K_src) − (E_in − E_src), with in = id5 and src = nokettle5.
- Scores are averaged over masks m2 and m3 within each backbone.
- The test is a one-sided paired t; Holm runs over E1–E3 at α = 0.05.
- E3 passes when all three hold:
  1. mean D ≥ 5;
  2. Holm-adjusted p < 0.05;
  3. mean(E_in − K_in) ≥ −3.
- The plan's G-K adds K_in ≥ 25 (the mean over backbones of K on id5) as a capability condition. G-K's fallback does not change here: the HIQL host at k = 10, else Kitchen goes to the appendix.

**Analysis code.**
- `experiments/w7/readout_e3.py` (this commit) writes `results/e3/e3.csv` with columns arm, cell, seed and score, the score being the mean over m2 and m3.
- `experiments/w13/s9_stats.py`, frozen at ec218e6 and unchanged, reads it with `--kitchen` and recomputes E1 and E2 from the S9 runs.

**Secondary analyses.** None of these decides anything:
- D against K-AWR;
- D_PL (PL in E's place);
- TOST of E vs PL at ±5 points;
- per-subtask success rates.

Not pre-registered in §5, and exploratory: D on the kettle subtask alone. The provenance cell removes exactly the kettle, and on dev the total score hides K's kettle gap (see the disclosure below).

**Missing runs and reruns.** §6 applies unchanged.

**Disclosure: dev results seen before this addendum.**

Source: `results/W7_PILOT_2026-12-12.md`, `results/w7/dev_e.txt` and `results/w7/probe_*.txt`. Backbones 0–1, masks m0/m1.

Dev pilot with the V0 recipe:

| | id5 | nokettle5 |
|---|---|---|
| K | 36.0 | 32.8 |
| K-AWR | 42.4 | 33.4 |
| PL | 21.4 | 18.9 |
| E | 14.7 | 19.5 |

- D = +8.1.
- E_in − K_in = −21.3, so criterion 3 fails on dev.
- K's kettle rate goes from 53.4% on id5 to 0% on nokettle5, while its other subtasks rise.

The diagnosis (`experiments/w7/DEV_E.md`): under the planner's z, F_e loses its velocity prediction, and E copies the current joint velocity instead of steering.

Candidates on dev (E on id5 and nokettle5, 8 runs each):

| | E_in | E_src | D (per backbone) | E_in − K_in |
|---|---|---|---|---|
| V0 frozen (qpos + qvel, hindsight z) | 14.7 | 19.5 | +8.1 (+12.4, +3.8) | −21.3 |
| V1 pos reader | 16.9 | 20.4 | +6.8 (+8.5, +5.1) | −19.1 |
| V2 F_e on planner z | 16.7 | 22.6 | +9.2 (+22.4, −4.1) | −19.3 |
| V3 pos + planner z | 13.6 | 22.9 | +12.6 (+21.9, +3.2) | −22.4 |

Diagnostics. These select nothing.
- PL with the pos IDM: 15.0 on id5, 20.4 on nokettle5.
- K with all 603 demos labelled: 27.3.
- No observation noise, id5: E 15.8, K 38.2.
- Offline arm change-R² under the task-goal z, id5: V0 0.41, V1 0.37, V2 0.52, V3 0.47; K 0.54.

The rule kept V0, so no E recipe was picked on these numbers: E is the recipe that was fixed before the pilot.

The dev results did decide two things:
- that variants were tried at all;
- that this addendum states an expectation: on dev, every candidate misses criterion 3 by 19–22 points, so E3 is expected to fail criterion 3 whatever D turns out to be.

The confirmatory backbones and masks are disjoint from all dev runs.
