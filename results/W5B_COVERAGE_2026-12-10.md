# W5b coverage metrics: cov_e and cov_z (2026-12-10)

- **Design:** `experiments/w5b/COVERAGE_DESIGN.md`, committed 19f3dcb before any coverage number was computed.
- **Code:** `experiments/w5b/{coverage_lib,cov_e_ogbench,cov_e_crossbench,cov_z}.py`.
- **Readouts:** `results/w5b/cov_e_ogbench.{txt,csv}`, `cov_e_crossbench.{txt,csv}`, `cov_z.{txt,csv}`,
  `cov_z_ft.{txt,csv}`.
- **Cost:** no training. The cross-benchmark outcomes are the 12-07 logs. About 1 minute, plus about 10 minutes for the fine-tuned-z pass (230 restores).

**Definition.** For a source label set S, a target sample T and an in-domain reference label set I:

    cov = fraction of T within r of S,   r = 95th percentile of the nearest-neighbour distance from T to I
          (features standardised on the target domain)

- cov(I) = 0.95 by construction.
- For cov_e, S and I have the same size.
- Secondary statistic: the median-distance ratio, median d(T, S) / median d(T, I).

## Summary

| Test (pre-specified) | Result |
|---|---|
| E1 = C4: cov_e ranks every known failure (MG → PH, Kitchen full-state kettle) below every pass | **Holds on cell means** (largest failure 0.180 < smallest pass 0.243; ρ(cov_e, gap) = −0.90 over 22 cells). Thin margin: it **fails on seed 0 alone** (0.203 vs 0.165, both Kitchen) |
| E2: hole25 > hole50 > hole75 | Holds on cube (0.950 > 0.929 > 0.839) and scene (0.898 > 0.866 > 0.811) |
| E3: ρ(cov_e, IDM target-R² gap) over the OGBench coverage cells, expected negative | −0.50 (12 cells) |
| E4 = G-O "cov_e is fine on the planned cells" (above the E1 midpoint 0.211) | **Fine**: cube noisy10k 0.732, scene noisy10k 0.734, antmaze explore10k 0.806 |
| Z1: within-block rank correlation with Gate 0 success, pretrained z | Expected sign for every statistic. d50 is best (mean ρ −0.55, 24/26 blocks); cov_z +0.40 (23/26); dmax is worst (−0.25, 20/26) |
| Z2: random vs k-center at 10k, pretrained z (lowlevel blocks) | **cov_z as designed fails (4/14)**, as do d99/dmax. d50 gets it right (14/14) |
| Z1/Z2 secondary, each run's fine-tuned z (lowlevel blocks) | **cov_z works**: ρ +0.59 (13/15); k-center 14/14; cluster hold-out 12/13. d50 does not (6/15 in Z1) |

- **cov_e works as a failure detector, not as an absolute scale across benchmarks.** It puts the coverage failures at
  the bottom: RoboMimic MG at 0.000, the full-state kettle at 0.18. But Kitchen robot-only passes with cov_e of only
  0.24–0.36. On the robot's own state, the IDM extrapolates beyond nearest-neighbour coverage.
- **cov_e does not explain scene noisy10k.** Its cov_e (0.734) equals cube noisy10k's (0.732), yet E fails on scene
  (3.3 vs 28.2 points) and not on cube. The scene noisy10k IDM's target R² gap (0.089) is the largest of the 10k
  cells, but it is not out of line. So scene's E failure is not a state-coverage failure of the IDM input.
- **Which intention-space statistic works depends on the space.**
  - In the pretrained z, the target distribution on cube and scene is heavy-tailed. The p95 radius lies in the
    tail, so cov_z rewards k-center's tail coverage, like the bound Gate 0 rejected. The density-weighted median
    distance d50 (the `dens_z` / `cov_deploy` of the Gate 0 note) ranks budgets and k-center correctly.
  - In each run's fine-tuned z (the space the low actor actually reads in the lowlevel regime), the tail is gone.
    The pre-specified cov_z then ranks everything correctly. It shows k-center's labels ending up far from the
    deployment intentions: cov_z 0.72 on cube and 0.67 on scene, vs 0.95 for random.
  - So the a-priori predictor (computable before training) is d50 in the pretrained z, and the post-hoc explanation
    is cov_z in the fine-tuned z.
  - d50 was among the pre-listed statistics, but the design named cov_z (pretrained) primary. Using d50 as the
    pretrained-space headline is a choice made after seeing the numbers, and the paper must say so.

## cov_e on the cross-benchmark cells (E1)

Cell means over seeds 0-2, sorted by cov_e (`results/w5b/cov_e_crossbench.txt`). Features are each 12-07 IDM's own
input. gap is the k = 1 arm-R² gap.

| Cell | cov_e | ratio | gap | class |
|---|---:|---:|---:|---|
| Can MG early / late | 0.000 / 0.000 | 4.7 / 4.7 | 1.24 / 1.95 | failure |
| Lift MG early / late | 0.000 / 0.000 | 5.5 / 5.7 | 3.40 / 4.50 | failure |
| Can PH ← Lift MG late (proprio) | 0.000 | 6.2 | 2.27 | failure |
| Can PH ← Square PH / MH (proprio) | 0.089 / 0.177 | 3.0 / 2.8 | 0.13 / 0.12 | intermediate |
| Kitchen kettle, full state | 0.180 | 2.4 | 0.62 | failure |
| Kitchen microwave, full state | 0.191 | 1.8 | 0.14 | intermediate |
| Kitchen microwave, robot-only | 0.243 | 1.8 | 0.07 | pass |
| Kitchen kettle, robot-only | 0.355 | 1.8 | 0.03 | pass |
| Can PH ← Lift MH / PH (proprio) | 0.382 / 0.398 | 2.4 / 2.3 | 0.25 / 0.43 | intermediate |
| MH worse: Can / Lift / Square | 0.787 / 0.793 / 0.828 | 1.6 / 1.4 / 1.4 | 0.03 / 0.04 / 0.06 | pass |
| MH okay: Lift / Square / Can | 0.818 / 0.827 / 0.863 | 1.4 / 1.4 / 1.4 | 0.02 / 0.06 / 0.02 | pass |
| MH better: Lift / Can / Square | 0.920 / 0.941 / 0.942 | 1.1 / 1.0 / 1.0 | 0.01 / 0.00 / −0.01 | pass |

- **Within RoboMimic the ordering is clean.**
  - Operator quality orders cov_e (better > okay > worse) in Can and Lift. In Square, okay and worse tie (0.827 vs
    0.828).
  - MG has zero coverage, which fits SAC's ~3× joint speeds (12-07 note).
- **Within Kitchen, full state ranks below robot-only for both objects** (kettle 0.18 vs 0.36; microwave 0.19 vs 0.24).
  But all four Kitchen cells sit low, and the microwave pair is close. This is where the per-seed check fails:
  microwave robot-only scores 0.165 on seed 0.
- **Ratio vs gap:** ρ = +0.94, slightly cleaner than cov_e's −0.90.

## cov_e on the OGBench cells (E2-E4)

Means over IDM seeds 0-4 (`results/w5b/cov_e_ogbench.txt`).
- IDM arm R² is scored on 20k transitions of `<env>-val`.
- E success is the protocol checkpoint, rule idm.

| env | cell | cov_e | ratio | IDM arm R² on T | R² gap vs in | E success (drop) |
|---|---|---:|---:|---:|---:|---:|
| cube | noisy10k | 0.732 | 1.46 | 0.933 | 0.064 | 15.0 (+3.6) |
| cube | noisy100k | 0.636 | 1.57 | 0.950 | 0.048 | 18.4 (−0.7) |
| cube | hole25 / 50 / 75 | 0.950 / 0.929 / 0.839 | 1.03 / 1.12 / 1.29 | 0.997 / 0.993 / 0.903 | 0.000 / 0.005 / 0.095 | 18.5 / 16.6 / 5.8 |
| scene | noisy10k | 0.734 | 1.67 | 0.899 | 0.089 | 3.3 (+24.9) |
| scene | noisy100k | 0.517 | 1.90 | 0.930 | 0.065 | 14.3 (+14.0) |
| scene | hole25 / 50 / 75 | 0.898 / 0.866 / 0.811 | 1.04 / 1.10 / 1.29 | 0.982 / 0.976 / 0.923 | 0.006 / 0.012 / 0.065 | 25.8 / 21.3 / 12.9 |
| antmaze | explore10k | 0.806 | 1.38 | 0.859 | −0.010 | 39.5 (−2.5) |
| antmaze | explore100k | 0.756 | 1.46 | 0.911 | 0.015 | 39.3 (+0.1) |

- **Label-noise controls.** sig10k and A10 arm/grip have the same states as id10k (checked array-equal), so cov_e is
  0.950. Their E drops (cube 2.0-5.2, scene 5.5-11.4 points) are label effects that coverage cannot see. As intended,
  cov_e is blind to label noise.
- **Holes.** cube hole25 loses no coverage (0.950), which fits its null drop in the A10/hole note (E +0.2, K −1.6
  points). On scene, coverage falls at every dose.
- **cov_e is size-matched.** The 100k cells are compared against a denser 100k in-domain set, which is why noisy100k
  scores below noisy10k. Compare cov_e only at the same budget.
- **Calibration.** On the planned 10k cells, cov_e is 0.73–0.81:
  - below RoboMimic's MH passes (0.79–0.94), except antmaze, which is within that range;
  - far above every cross-benchmark failure (≤ 0.18).

## cov_z on the Gate 0 runs (Z1, Z2)

- **Runs:** 332 non-ceiling runs, i.e. the 358 runs of gate0, gate0_lowlevel and gate0_joint minus the 26
  full-label ceilings. The plan's "333 existing runs" is taken to mean these.
- **Primary space:** the pretrained backbone's z.
- **Target sample:** 20k transitions from `<env>-val`.
- **Radius:** p95 of the distance to the random 10k m0 mask.

Mean ρ over blocks, with the count of blocks of the expected sign:

| Regime (blocks) | cov_z | d50 | d90 | d99 | dmax | cl_min | cl_below |
|---|---|---|---|---|---|---|---|
| all (26) | +0.40 (23) | −0.55 (24) | −0.50 (24) | −0.35 (23) | −0.25 (20) | +0.28 (9/12) | −0.28 (20/23) |
| decoder (6) | +0.35 (5) | −0.42 (6) | −0.43 (6) | −0.35 (6) | −0.19 (5) | +0.03 (1/2) | −0.33 (6/6) |
| lowlevel (15) | +0.36 (13) | −0.59 (13) | −0.50 (13) | −0.27 (12) | −0.16 (10) | +0.06 (3/5) | −0.27 (12/15) |
| joint, antmaze (5) | +0.59 (5) | −0.60 (5) | −0.58 (5) | −0.60 (5) | −0.59 (5) | +0.60 (5/5) | −0.18 (2/2) |

Z2: at 10k, does the sign of Δstatistic match the sign of Δsuccess, block by block?

| Contrast | cov_z | d50 | d90 | d99 | dmax |
|---|---|---|---|---|---|
| random m0 vs k-center | 4/17 | **16/17** | 10/17 | 1/17 | 1/17 |
| random m0 vs cluster hold-out | 14/19 | 14/19 | 13/19 | 12/19 | 8/17 |

- **Why the radius statistics fail on k-center.** On cube and scene the target z has a long tail: d50 ≈ 3–4.5, but
  the p95 radius is 15–20. Within that radius, cov_z (0.955–0.962 for k-center vs 0.950 for random) counts tail
  coverage, which is what k-center buys. Meanwhile k-center's median distance is 2–3× random's (cube 9.4 vs 4.2,
  scene 8.7 vs 2.8, lowlevel). Success follows the median.
- **Per-cluster coverage is uninformative on manipulation.** On cube and scene, cl_min is 0 for every mask, because
  some of the 32 target clusters are pure tail.
- **Floor effect in the decoder regime.** Cube/scene success there is 0–3 points, so those blocks carry little signal.
- **The joint regime (antmaze, random budgets only).** Every statistic has the expected sign in 5/5 blocks
  (|ρ| ≈ 0.6). Success peaks at 20k (57 points) and falls at 50k and 100k, which no coverage statistic can follow.

## cov_z in each run's fine-tuned z (secondary)

- **Encoding.** Lowlevel and joint runs are encoded with their own final params; their r is per run, in that run's
  space. Decoder runs keep the pretrained z.
- **Restores.** All 230 fine-tuned restores loaded parameters only; the masked optimizer state is skipped as
  designed.

Means over backbones (`results/w5b/cov_z_ft.txt`):

| env / regime | random 5k | random 10k | random 100k | cluster hold-out 10k | k-center 10k |
|---|---|---|---|---|---|
| cube / lowlevel: success | 11.1 | 12.3 | 15.4 | 7.7 | 3.3 |
| cube / lowlevel: cov_z | 0.907 | 0.950 | 0.977 | 0.870 | **0.724** |
| scene / lowlevel: success | 20.7 | 25.9 | 30.3 | 20.0 | 2.9 |
| scene / lowlevel: cov_z | 0.911 | 0.950 | 0.972 | 0.909 | **0.674** |
| antmaze / lowlevel: success | 35.8 | 38.0 | 35.9 | 32.5 | 33.5 |
| antmaze / lowlevel: cov_z | 0.924 | 0.950 | 0.971 | 0.897 | 0.821 |

Lowlevel blocks (15):

| Statistic | Z1 mean ρ (expected sign) | Z2 k-center | Z2 cluster hold-out |
|---|---|---|---|
| cov_z, fine-tuned z | +0.59 (13/15) | **14/14** | **12/13** |
| d50, fine-tuned z | +0.09 (6/15) | 13/14 | 9/14 |
| cov_z, pretrained z | +0.36 (13/15) | 4/14 | 10/14 |
| d50, pretrained z | −0.59 (13/15) | **14/14** | 10/14 |

- **Fine-tuning compacts the z tail.** Cube d99 falls from 31–38 (pretrained) to 9–12.
- **In that compact space, k-center's labels leave the core uncovered.** Its per-cluster coverage drops to 0.06
  (cube) and 0.05 (scene), and 15–19 of 32 target clusters are below 0.5. This is the mechanism Gate 0 inferred
  ("an outlier-heavy label set reshapes the representation around the tail"), now measured.
- **Absolute distances are not comparable across runs** with differently fine-tuned encoders: d50 rises with budget
  on cube (5.3 → 6.1). The per-run calibrated fraction is the right statistic there.
- **This space is shaped by the labels themselves,** so it explains results after training; it cannot place labels
  in advance.

## What this changes

- **C4.** Report cov_e with the ratio beside it, and quote the per-seed fragility. Say that it ranks the known
  failures lowest within each benchmark, not that it gives an absolute threshold. The robot-only Kitchen passes at
  0.24–0.36 show that the IDM extrapolates beyond nearest-neighbour coverage of its own robot state.
- **G-O.** "cov_e is fine on the planned cells" holds by the pre-specified rule.
- **The scene noisy10k E failure remains unexplained by coverage.** This adds to the 12-09 swap result (the arm IDM
  fails there).
- **Coverage statement for intentions in the paper:**
  - a priori: d50 in the pretrained z (lowlevel k-center 14/14; tail statistics get k-center wrong). This
    replicates Gate 0's verdict quantitatively;
  - post hoc: cov_z in the fine-tuned z (k-center 14/14, cluster hold-out 12/13), which shows how the
    outlier-heavy label set leaves the deployment core uncovered.
  - The pretrained-space headline moved from cov_z to d50 after the numbers. Disclose this.
