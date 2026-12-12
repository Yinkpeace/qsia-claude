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
