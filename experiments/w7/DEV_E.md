# W7 DEV_E: why E is weak on Kitchen, and the E3 recipe (12-12)

User 12-12: "go with your recommended settings for E3, and run it. Let's explore why kitchen fail and alternatives to
improve the result." Recommended setting (12-12 update): a dev diagnosis on backbones 0–1 only, then an E3 addendum
with the recipe the dev rule picks, then the confirmatory E3 runs. Nothing here touches seeds 2–6 in closed loop.
This file is committed before any variant below runs in closed loop.

## What the dev pilot and the offline probes show (`results/W7_PILOT_2026-12-12.md`, `results/w7/probe_dev.txt`)

- Closed loop, id5: K 36.0, E 14.7, PL 21.4. E's effect tracking sMSE 0.85–0.97 (cube 0.23, antmaze 0.07).
- Not observation noise in the data: in the demos, dq/dt correlates 0.91–0.99 with the action, and velocity increments
  have no negative lag-1 autocorrelation. The env's robot noise is ±0.001 (0.01 × amp 0.1).
- Not shrinkage: offline, E's and K's actions have the same size (mean |a| 0.272 vs 0.267, true 0.276) and slope (0.90).
- Offline E ≈ K on action R² (0.87 vs 0.90 with planner z), but copying the current joint velocity alone gives arm
  R² 0.73 (a_t ≈ qvel_{t+1}). On the CHANGE a_t − qvel_t:

  | change-R² (arm), id5 / nokettle5 | E | K | IDM on the true next effect |
  |---|---|---|---|
  | hindsight z (training) | 0.77 / 0.68 | 0.80 / 0.76 | 0.77 / 0.68 |
  | planner z toward the task goal (closed loop) | 0.42 / 0.33 | 0.54 / 0.51 | – |

- Reading: F_e was trained on hindsight z and loses most of its velocity prediction under the planner's z (F_e arm-vel R²
  0.95 → 0.12), more than K does (K fine-tunes intention_rep and state_rep). With qvel in the effect, the IDM can also pass
  the current velocity into the action, so E keeps moving the way it moves (a copycat failure) instead of steering.

## Candidates (all h = 1, gripper rule idm, W2a F_e recipe, D-GO-2 IDM grid, k = 10)

| | effect reader | F_e trained on | files |
|---|---|---|---|
| V0 (frozen) | robot qpos + qvel (18) | hindsight z | `fe/<bb>/`, `idm_sel_kitchen/<stem>/` |
| V1 | robot qpos only (9; `--space pos`) | hindsight z | `fe/<bb>__pos/`, `idm_sel_kitchen_pos/<stem>__pos/` |
| V2 | qpos + qvel | planner z (`--z_source plan`: subgoal from the planner toward s_{t+Δ}, Δ ~ Geom(1 − γ)) | `fe/<bb>__zplan/` |
| V3 | qpos only | planner z | `fe/<bb>__pos__zplan/` |

## Selection rule (fixed now, before the closed-loop variant runs)

- Each candidate runs E on id5 and nokettle5 × masks m0, m1 × backbones 0, 1 (8 runs; V0's exist in `w7_dev`).
- **The E3 recipe is the candidate with the highest dev mean E_in (E on id5).** It replaces V0 only if its E_in is at
  least V0's + 5 points. Candidates within 1 point of the best: the one with fewer changes from V0 (V0 0, V1 1, V2 1,
  V3 2), then the higher E_in. Coded in `readout_w7.py dev_e`.
- Why E_in: E3's binding criterion on dev is E_in − K_in ≥ −3 (dev −21.3). D is reported for every candidate but does
  not select (dev D rests on 2 backbones and is noisy).
- PL in E3 uses the chosen recipe's IDM (PL uses E's IDM file; z_source does not affect PL).
- Everything else stays as `experiments/w7/DESIGN.md` decisions 1–8; k = 10 (the frozen rule's pick).

## Diagnostics (select nothing)

- PL with the pos IDM, id5 and nokettle5 (8 runs): does the reader change PL too?
- K with all 603 demos labelled (`all` cell, backbones 0, 1; 2 runs): the label-rich reference. If K-all is near PL,
  PL's gap to K is about training on all task sets, not label quality (IDM change-R² 0.74–0.79).
- No observation noise (`KITCHEN_NOISE=0`), E (V0) and K on id5 (8 runs): how much noise costs each.
- Offline probes for V1–V3 (`results/w7/probe_V{1,2,3}.txt`).

## Then

`readout_w7.py dev_e` → `results/w7/dev_e.txt` → the E3 addendum (PREREG_S9.md §11: Kitchen protocol = DESIGN decisions
1–8, k = 10, the chosen E recipe) is committed → the confirmatory E3 runs (seeds 2–6 × m2, m3; K, K-AWR, PL, E) →
E3 statistics and G-K.

## Result (12-12 14:41; `results/w7/dev_e.txt`, `results/w7/probe_V{0..3}.txt`)

| | E_in | E_src | D (per bb) | E_in − K_in | offline arm change-R², task z, id5 / nokettle5 |
|---|---|---|---|---|---|
| V0 frozen | 14.7 | 19.5 | +8.1 (+12.4, +3.8) | −21.3 | 0.41 / 0.31 |
| V1 pos reader | 16.9 | 20.4 | +6.8 (+8.5, +5.1) | −19.1 | 0.37 / 0.27 |
| V2 F_e on planner z | 16.7 | 22.6 | +9.2 (+22.4, −4.1) | −19.3 | 0.52 / 0.43 |
| V3 pos + planner z | 13.6 | 22.9 | +12.6 (+21.9, +3.2) | −22.4 | 0.47 / 0.37 |
| K (reference) | 36.0 | 32.8 | | | 0.54 / 0.51 |

- **The rule keeps V0:** no variant reaches V0 + 5. E3 runs with V0 (PREREG_S9.md §11).
- **V2 does not carry over to closed loop.** It closes most of the offline change-R² gap to K (0.41 → 0.52 against
  0.54), but E_in moves only 2 points. So the offline copycat gap is real but is not what limits E in closed loop.
- **Diagnostics:**
  - Noise-off: E 15.8 and K 38.2, so observation noise is ruled out.
  - PL with the pos IDM: 15.0 / 20.4. The pos reader hurts PL on id5 (V0 IDM: 21.4).
  - K-all (603 labelled demos; 2 runs, m0 × bb 0, 1): 27.3, below K on 31 id5 demos (36.0). More labelled data
    from every task set lowers the score on the eval task. Of PL's 14.6-point gap to K, about 8.7 comes with training
    on all demos and 5.9 with label quality (PL 21.4 against K-all 27.3).

## Where E loses (12-12, from the runs above)

- E's score is almost all the microwave plus some kettle (id5 mean rates: kettle 0.20, light switch 0.01, microwave
  0.34, slide cabinet 0.03). K gets the microwave at 0.71 and the slide cabinet at 0.17 on id5, and the slide cabinet
  at 0.33 on nokettle5.
- Tracking is not what limits E. V1 tracks the arm position at an sMSE of 0.17–0.34, about cube's level, and still
  scores 16.9. The effects E plans, not how well it executes them, look like the limit.
- Run-to-run spread is large: V2 on id5 scores 0.0 (bb0 m0) and 38.8 (bb1 m0) with the same recipe.

## DEV_X (dev backbones 0–1; selects nothing; runs after E3, `experiments/w7/dev_x_chain.sh`)

Two diagnostics separate the remaining explanations:
- **Kfz:** K with only `low_actor_flow` trainable. Its decoder reads the frozen backbone's z, as E does, and it
  learns from the same 31 labelled demos. 8 runs (id5 / nokettle5 × m0, m1 × bb 0, 1).
  - If Kfz ≈ K (36): the frozen z suffices, and E's loss is in F_e / IDM.
  - If Kfz falls toward E (15–20): the frozen backbone's representation caps any decoder on it on Kitchen. K's lead
    then comes from adapting intention_rep and state_rep with labels, which an action-free E cannot do.
- **E-all:** V0 F_e with an IDM fitted on all 603 labelled demos (cell `all`, m0; 2 runs). Compare with K-all 27.3 and
  PL 21.4. If E-all stays near 15, label count is not E's problem.

Readout: `readout_w7.py dev_x` → `results/w7/dev_x.txt`.

## DEV_X result (16:45; `results/w7/dev_x.txt`, `results/E3_2026-12-12.md`)

- Kfz: 26.9 / 26.9, and it keeps the kettle without kettle labels (0.33 / 0.35).
- E-all: 35.9, against K's 36.0 and K-all's 27.3.
- So E's limit on Kitchen is the IDM fitted on 31 demos of raw robot state, not the frozen planner or F_e.
- The phase split (`experiments/w7/idm_by_phase.py`): the nokettle5 IDM loses the kettle phase (change-R² 0.75 → 0.24).

## DEV_V (exploratory, after E3; `experiments/w7/dev_v_chain.sh`; written before it runs)

An offline comparison on backbone 2, mask m2, scratch fits with the same `fit_mlp` recipe, kettle-phase change-R² id5 → nokettle5:

| IDM input | kettle phase | all rows |
|---|---|---|
| robot qpos + qvel | 0.72 → 0.06 | 0.77 → 0.65 |
| velocities only | 0.66 → 0.49 | 0.71 → 0.63 |
| backbone ψ | 0.54 → 0.11 | 0.59 → 0.49 |

A velocity-only IDM cannot key on the arm's configuration, so it should transfer across workspace regions. Kitchen's
actions are joint velocities.

**V4 = the vel reader:** F_e and the IDM both in `--space vel` (obs[9:18]), hindsight z, everything else as V0. Dev
backbones 0–1 × m0, m1: E vel (8 runs) and PL with the vel IDM (8 runs). It selects nothing, and E3 stays as read.

Reading:
- **V4's E_in rises toward K and V4 keeps the kettle on nokettle5.** The reader is the fix. A Kitchen claim would then
  need new confirmatory backbones (7+), which means new pretraining and is the user's decision.
- **E_in stays near 15.** The configuration dependence is not the whole story. E-all's gain then comes from label
  count, not coverage.

## DEV_V result (17:10; `results/w7/dev_v.txt`, `results/w7/probe_V4.txt`): the vel reader fails in closed loop

| (dev) | id5 | nokettle5 | kettle id5 / nokettle5 |
|---|---|---|---|
| E V0 | 14.7 | 19.5 | 0.20 / 0.07 |
| **E V4 (vel reader)** | **1.7** | 4.5 | 0.03 / 0.10 |
| PL (V0 IDM) | 21.4 | 18.8 | 0.32 / 0.09 |
| PL (vel IDM) | 10.9 | 10.8 | 0.09 / 0.07 |

- Offline, the vel IDM kept the kettle phase across cells. In closed loop, its labels are worse where it matters: PL with
  them halves. Without positions, F_e cannot predict velocities under the planner's z (arm_vel R² 0.06), and E has
  nothing to anchor to.
- This is the second time an offline gain has not transferred (V2 was the first). On Kitchen, offline R² is a poor
  guide to closed-loop score.
- **Where this leaves E on Kitchen:**
  - The limit is the IDM's labelled coverage. With all 603 demos labelled, E = K (35.9 vs 36.0), and E > K-all by 8.6.
  - No reader change tried (pos, vel, ψ offline) gives a 31-demo IDM that coverage.
