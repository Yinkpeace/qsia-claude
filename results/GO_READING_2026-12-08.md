# G-O reading (early): W2a offline probes. 12-08, 14:48 KST

Scheduled read is Thu 12-10 18:00 / Fri 09:00 (PLAN_2026-12-07.md §8). This reading uses all 5 dev backbones. **Decided 12-08 (user): the recommendations on D-GO-1 to D-GO-4 are accepted (see §5); W2b started.**

Sources:
- `results/w2a/offline_{cube,scene,antmaze}.{txt,csv}`
- `results/k_s0_krest_readout.txt` (S0 + k_rest: 70 runs, n = 5 in every cell)
- Code `d012e11`; the O-queue log has 0 failures.

Metric: arm R² on the target val split (20k rows), mean over 5 backbones.

## 1. G-O as written in the plan

"Effect-IDM R² ≥ 0.90. Composite with **planner-sampled z** closes ≥ 50% of the offline gap and is within 0.08 of IDM-on-true. cov_e fine."

Each family's primary source cell is shown below.

| Criterion | cube noisy10k | scene noisy10k | antmaze explore10k |
|---|---|---|---|
| Effect IDM ≥ 0.90 | **0.926** ✓ | 0.887 ✗ (−0.013) | 0.854 ✗ |
| Closure ≥ 0.5, planner z | **0.61** ✓ | **0.64** ✓ | 0.49 ✗ |
| IDM-on-true − E ≤ 0.08, planner z | 0.177 ✗ | 0.139 ✗ | 0.236 ✗ |
| *Same criterion, hindsight z* | *0.071 ✓* | *0.053 ✓* | *0.207 ✗* |
| cov_e | 0.999 ✓ | 0.996 ✓ | 0.951 ✓ |

- **Read literally, G-O fails in every family.** The bound that fails everywhere is "within 0.08 of IDM-on-true with planner z".
- **Why that bound cannot be met with planner z.**
  - The planner's subgoal is not the data's future. Subgoal vs s_{t+k} effect R² is 0.854 on cube and 0.810 on scene.
  - So no decoder conditioned on planner z can match an IDM fed the true next effect.
  - In-domain K loses about the same amount when z changes from hindsight to planner: cube 0.929 → 0.851, scene 0.921 → 0.856.
- **The proposed reading:**
  - apply the 0.08 bound with hindsight z, where it measures F_e's own error;
  - keep the closure criterion with planner z, where K and E see the same z.
- **Under that reading:**
  - cube passes;
  - scene fails only the 0.90 IDM floor, by 0.013;
  - antmaze fails.

## 2. What the probes show

### E vs K
E (the noisy-source IDM applied to F_e) beats K in every source cell and roughly matches K in-domain. Arm R², planner z:

| Cell | K (50k) | K_es | E | IDM-on-true | Closure |
|---|---|---|---|---|---|
| cube id10k | 0.851 | 0.808 | 0.823 | 0.996 | |
| cube noisy10k | 0.584 | 0.370 | **0.749** | 0.926 | 0.61 |
| cube noisy100k | 0.182 | 0.521 | **0.773** | 0.947 | 0.95 (vs id100k) |
| scene id10k | 0.856 | 0.820 | 0.857 | 0.987 | |
| scene noisy10k | 0.555 | 0.449 | **0.748** | 0.887 | 0.64 |
| scene noisy100k | 0.163 | 0.567 | **0.779** | 0.915 | 0.93 (vs id100k) |
| antmaze id10k | 0.760 | 0.717 | 0.732 | 0.842 | |
| antmaze explore10k | 0.478 | 0.370 | **0.618** | 0.854 | 0.49 |
| antmaze explore100k | 0.055 | 0.569 | **0.632** | 0.879 | 0.85 (vs id100k) |

### More source labels hurt K and help E
- Noisy 10k → 100k: K at 50k drops 0.58 → 0.18 (cube) and 0.56 → 0.16 (scene). E rises 0.75 → 0.77 (cube) and 0.75 → 0.78 (scene).
- That is the k-step bridge being learned more firmly, which is the paper's mechanism.
- At 100k, K's early-stopped checkpoint (K_es) is much better offline than K at 50k: 0.52 vs 0.18 on cube.
- In closed loop, though, the ES checkpoint is no better than 50k. cube noisy100k: selected 2.7 vs 3.8 at 50k.

### Closure does not depend on K's checkpoint
- Ratio of means, with K_es as K's reference: cube noisy10k 0.87, scene noisy10k 0.81, antmaze explore10k 0.71.
- Under K_es, antmaze passes 0.5.

### O4: the gap grows with horizon h, as P2 predicts
In − noisy10k gap of IDM_h on the true e_{t+h}:

| h | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| cube | 0.070 | 0.098 | 0.184 | 0.283 |
| scene | 0.100 | 0.114 | 0.209 | 0.273 |

E-h with hindsight z tracks these values.

### O2: F_e at h = 1
- **Position-like dims:**
  - cube: 0.80 with hindsight z, 0.51 with planner z;
  - scene: 0.73 hindsight, 0.62 planner.
- **Velocity deltas** (accelerations) are hard with planner z: cube −0.19, scene 0.12.
- At h = 2 and above, every group is ≥ 0.26 with planner z, and ≥ 0.72 with hindsight z.

## 3. Problems the gate does not cover

1. **The gripper is broken in noisy sources for every decoder, not only E.** Gripper R², planner z:

   | Cell | K | E | IDM-on-true |
   |---|---|---|---|
   | cube noisy10k | −4.9 | −3.1 | −2.9 |
   | scene noisy10k | −4.8 | −3.3 | −3.2 |

   - In-domain, all decoders reach 0.72–0.94.
   - This looks like a property of the noisy datasets' gripper labels. Not yet diagnosed: it could be the scale or the offset of the labels.
   - W2b closed-loop E needs a gripper rule. Options: as decoded, sign/threshold, or taken from K.
2. **sig10k: the offline gap and the closed-loop gap disagree.**
   - The offline K arm gap is only 0.04–0.05 R².
   - The closed-loop K gap at 50k is 10.8 ± 4.9 (cube) and 19.1 ± 3.8 (scene).
   - K's sig10k gripper R² falls more: cube 0.73 → 0.60, scene 0.72 → 0.55.
   - Offline closure on sig10k says little about the closed-loop result. Cube closure there is −0.13 ± 0.47 because the denominator is tiny.
3. **antmaze: the composite loses 0.21 even with hindsight z, although F_e itself is good.**
   - F_e R² is 0.98 on position dims and 0.93 on velocity dims.
   - Untested explanation: the action-driven part of Δqvel is a small share of its variance, so F_e's remaining error falls mostly on it.
   - k = 25 also makes hindsight z only weakly informative about the next torque.
   - antmaze's in-domain IDM is 0.84–0.89 at both 10k and 100k. The 0.90 floor does not fit this family's IDM.
   - antmaze is a secondary family in the plan.

## 4. K gap at the protocol checkpoint (S0 + k_rest, n = 5, pts, ± 95% t)

| Source cell | cube | scene | antmaze |
|---|---|---|---|
| noisy10k / explore10k | 8.7 ± 3.1 | 20.6 ± 4.6 | 19.8 ± 8.2 |
| noisy100k / explore100k | 9.7 ± 4.5 | 16.6 ± 5.5 | 25.8 ± 2.6 |
| sig10k | 10.8 ± 4.9 | 19.1 ± 3.8 | |
| id100k (control) | −2.1 ± 5.0 | −7.0 ± 3.9 | 3.2 ± 1.8 |

- The G1-prelim condition (K gap ≥ 5 on noisy10k at 50k) holds in all three families.
- G0 across all 70 runs:
  - selected − 50k = −4.8 ± 1.5 pts;
  - regret of the ES rule = 5.85 pts (95% upper bound 8.96).
  - These are consistent with D-G0-1.

## 5. Decisions (user, 12-08: recommendations accepted)

- Accepted: D-GO-1 (a); D-GO-2 retune by held-out source loss; D-GO-3 antmaze E exploratory; D-GO-4 gripper variants threshold and from-K alongside the plain IDM (the plan's main method stays plain IDM).


- **D-GO-1, how to read G-O.**
  - (a) Proposed: 0.08 bound with hindsight z, closure with planner z. Cube passes, scene is marginal on the IDM floor.
  - (b) Literal reading: G-O fails, and the plan's fallback applies (fix the effect readout or switch to E-ψ; 1 slack day).
- **D-GO-2, scene IDM at 0.887 < 0.90.**
  - Accept with a note, or retune the IDM size/steps selected on held-out source loss (§3-legal, about 10 min).
  - Target R² would only be read afterwards.
- **D-GO-3, antmaze.**
  - Keep E there as an exploratory row: report K and E, with no G-O claim. Or spend slack on a readout diagnostic: which effect group carries the composite loss.
- **D-GO-4, gripper rule for closed-loop E in W2b.**

## 6. D-GO-2 outcome (12-08 17:48): IDMs retuned on held-out source loss, probes reread

Grid and selection: `results/w2a/idm_grid.txt`; rereads: `results/w2a/offline_{cube,scene,antmaze}_idmsel.txt`. The
selection rule was fixed before any target R² was read.
- **At 10k labels** the smallest size, 32×32, wins in every cell, at the edge of the grid. On cube noisy10k it also hits
  the 40k-step cap.
- **At 100k** wider nets win: 64×64×64, 128×128, 256×256.

| Family (source cell) | IDM ≥ 0.90 | Closure, planner z | IDM-on-true − E, hindsight z | Reading under D-GO-1 |
|---|---|---|---|---|
| cube noisy10k | 0.926 → **0.937** | 0.61 → **0.66** | 0.071 → **0.071** | **pass** |
| scene noisy10k | 0.887 → 0.895 ± 0.014 | 0.64 → **0.67** | 0.053 → **0.053** | IDM floor missed by 0.005; the CI covers 0.90 |
| antmaze explore10k (exploratory) | 0.854 → 0.859 | 0.49 → 0.36 | 0.207 → 0.249 | fail; the better IDMs are *more* sensitive to F_e's error |

O4 (the in − noisy10k gap grows with h) holds after the retune:

| h | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| cube | 0.060 | 0.077 | 0.183 | 0.259 |
| scene | 0.093 | 0.100 | 0.181 | 0.279 |

**Decided 12-09 (user): scene's IDM is accepted at 0.895 with this note; the grid is not extended.** Reasons:
- The 95% CI covers 0.90.
- The optimum sits at the grid's lower edge (32×32), but an extension after target R² has been read would be a second
  retune, and it could gain about 0.01 offline.
- In closed loop the noisy10k IDM is far below what a 0.01 change could fix: E is 3.3 points against 16.8 from sig10k
  (`results/E_PILOT_2026-12-08.md` §3). An arm/gripper swap on scene noisy10k (user 12-09) attributes that loss.
