# W5b coverage metrics: design (fixed 2026-12-10 23:45, before any coverage number was computed)

PLAN_2026-12-07 W5b: "cov_z (validated on the 333 existing runs, 0 GPU) and cov_e (fraction of target (e_t, Δe)
within the source kNN radius)". C4 predicts "cov_e ranks the known failures (MG→PH −1.46, Kitchen full-state 0.62)
below the passes". G-O asks that "cov_e is fine on the planned cells".

Nothing below was tuned after seeing a coverage number. If a choice has to change, the change and its reason go into
the results note next to the original rule.

## One definition for both metrics

For a label set S (the labelled transitions of one source), a target sample T and an in-domain reference label set I:

    d(x, S)  = Euclidean distance from x to its nearest neighbour in S, in standardised features
    r        = 95th percentile over x in T of d(x, I)
    cov(S)   = fraction of x in T with d(x, S) <= r

- **Calibration.** cov(I) = 0.95 by construction. A source scores against what an in-domain label set of the same
  size achieves, so numbers are comparable across benchmarks.
- **Sizes.** S and I have the same number of points. Where they differ, both are subsampled to the smaller size,
  with `np.random.default_rng(seed)`.
- **Standardisation.** Per-dimension mean and sd over the target domain (T ∪ I), with no labels used. Dimensions
  whose target-domain sd is below 1e-6 are dropped. Distances are therefore in units of the target's own variation.
- **T is disjoint from I and S.** On OGBench, T is drawn from the separate `-val` dataset.
- **Secondary statistic.** The median-distance ratio, median_T d(x, S) / median_T d(x, I). It has no radius.
  1 means in-domain density; above 1 means sparser.

## cov_e: coverage of the IDM's input

Features are exactly the IDM input: concat(e_t, e_{t+1} − e_t) with h = 1.

**OGBench**
- e = `utils.effects.effect_dims` (robot space): cube/scene obs 0-18; antmaze obs 2-end.
- T: 20,000 transitions drawn uniformly (seed 0) from the pair rows of `<env>-val.npz`.
- S: every labelled pair row of the cell's label file (valids > 0, t+1 in the same trajectory).
- I: id10k (`<env>-100k-n10000-random-m0`), or id100k for the 100k cells.
- Cells:
  - cube-double, scene: noisy10k, noisy100k, hole25/50/75.
  - antmaze-large: explore10k, explore100k.
  - sig10k and A10 arm/grip use id10k's states. Their cov_e equals id10k's by construction; they are listed as the
    label-noise controls that coverage cannot explain.

**Cross-benchmark** (the 12-07 probes, same splits and seeds 0-2)
- RoboMimic. Splits are as in `robomimic_provenance.py`:
  - S = `build_matched(pool, k=1, default_rng(1000 + seed))`, I = the same for PH in-domain, T = `build(PH test demos, 1)`.
  - Provenance cells, full low-dim state: Can, Lift and Square × MH better/okay/worse, plus Can and Lift MG
    early/late.
  - Cross-task cells, proprio only: Lift PH/MH, Square PH/MH and Lift MG late → Can PH.
- Kitchen (`kitchen_othertask_v2.py` splits).
  - Kettle and microwave × {full 59-d state, robot-only 18-d}.
  - S = 'without' pairs, I = 'reference' pairs, T = X-moving steps of the held-out X demos.
  - Data: minari D4RL/kitchen/partial-v2 observations (the 12-07 npz with the renders is gone; only obs59 / ep /
    is_last / tasks_done are needed, and they are rebuilt the same way).
- Outcome: the k = 1 IDM arm-R² gap from the 12-07 logs, which are not rerun.
  - RoboMimic: R²(PH in-domain) − R²(source), from `rm_*.csv`.
  - Kitchen: R²(reference) − R²(without), from `kitchen_othertask_v2.log`.

**OGBench outcome**
- The deployed IDM (`checkpoints/effects/idm_sel/<label>/idm_h1_s<b>.pkl`, b = 0-4) is scored by arm R² on T against
  T's own actions.
- Gap = R²(id IDM) − R²(source IDM), paired by seed.
- E's success drop E_in − E_src (A10/hole and E readouts) is listed alongside, for information.

**Tests (cov_e)**
- **E1 (C4).** Cells are averaged over seeds.
  - Known failures are the cells with a k=1 arm-R² gap ≥ 0.5: Can and Lift MG early/late, and Kitchen full-state
    kettle (0.62).
  - Passes are the cells with a gap ≤ 0.10: MH better/okay/worse on all three tasks, and Kitchen robot-only kettle
    and microwave.
  - E1 holds if the largest failure cov_e is below the smallest pass cov_e.
  - Also reported: Spearman ρ(cov_e, gap) over all cross-benchmark cells, including the intermediate ones (expected
    negative).
- **E2.** cov_e(hole25) > cov_e(hole50) > cov_e(hole75), on cube and on scene. This is a sanity check of the
  machinery: the doses are nested by construction.
- **E3.** Spearman ρ(cov_e, IDM target-R² gap) over the OGBench coverage cells (expected negative). The label-noise
  controls are excluded.
- **E4 (G-O).** The planned cells are cube noisy10k, scene noisy10k and antmaze explore10k. One is "fine" if its
  cov_e is above the E1 threshold, the midpoint between the largest failure and the smallest pass. If E1 does not
  separate, E4 is reported as undefined.

## cov_z: coverage in the pretrained intention space, on the existing Gate 0 runs

**Runs**
- Every non-ceiling run of groups gate0 (decoder regime, backbones 0-1, step 10k), gate0_lowlevel (backbones 0-4,
  step 50k) and gate0_joint (antmaze, backbones 0-4, step 50k).
- That is 358 − 26 full-label ceilings = 332. The plan's "333 existing runs" is taken to mean these.
- Outcome: overall_success at the group's protocol step, from `results/gate0*.csv`.

**Features**
- z = `intention_rep(s_t, s_{min(t+k, end)})` of the run's own pretrained backbone (k = its subgoal_steps).
- Candidate z come from the cached `<env>-100k-z-<backbone>.npz`.
- T: 20,000 pair rows (seed 0) of `<env>-val.npz`, encoded the same way.
- Standardised by T's per-dimension mean and sd.

**Coverage**
- S = the candidates the run's label mask selects; the mask name comes from the run's train_dataset.
- r is fixed per env × backbone: the 95th percentile over T of d(x, random n10000 m0). So cov_z(random 10k m0) = 0.95,
  and larger budgets can score higher. cov_z is therefore not size-matched, unlike cov_e.

**Statistics per run**
- cov_z, plus the quantiles d50, d90, d99 and dmax of d(x, S).
- Per-cluster coverage: k-means with k = 32 on standardised T, seed 0, using `make_label_mask.kmeans`. Reported:
  the minimum cluster coverage, and the number of clusters with coverage below 0.5.

**Tests (cov_z)**
- **Z1.** Within each block (env × regime × backbone), Spearman ρ across masks between each statistic and success.
  Reported as the mean ρ over blocks and the count of blocks with the expected sign.
  - Expected: positive for cov_z and min-cluster coverage; negative for the distances.
  - Gate 0 found that dmax (the coverage bound, which k-center minimises) has the wrong sign for k-center, so dmax
    is expected to do worst.
- **Z2.** At 10k, the contrasts random m0 vs kcenter and random m0 vs clusterholdout, per block: does the sign of
  Δcov_z match the sign of Δsuccess? Reported as a count.
- **Primary space: the pretrained backbone's z.** The Gate 0 k-center and cluster masks were placed in this space.
- **Secondary space: the fine-tuned z, for the lowlevel and joint runs.** There `intention_rep` is trainable, so the
  z the decoder finally sees differs; GATE0 noted the statistic should then be computed in the fine-tuned space.
  - Every Gate 0 run kept its final weights.
  - Each run is encoded with its own `params_<step>.pkl`.
  - r is per run: the 95th percentile of d(x, random n10000 m0 candidates) in that run's z-space.
  - The decoder regime freezes `intention_rep`, so its fine-tuned z equals its pretrained z.
  - The same Z1/Z2 are reported for this space as secondary.

## Compute
- Everything runs on the local box, with CPUs inside 0-39,64-103.
- The nearest-neighbour searches and the z / IDM inference may use the idle 5090: no queue is running.
- There is no training; the cross-benchmark outcomes are read from the 12-07 logs.
