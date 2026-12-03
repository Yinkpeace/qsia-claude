# QSIA follow-up: proposed extensions (2026-12-01)

Written after reading `HANDOFF.md`, `HANDOFF_irreversibility.md`, `reports/Controllable intentions literature review.md`,
the research notes, `agents/qsia.py`, `agents/qsia_c.py`, `exo/*`, and `results/*/summary.csv`, plus a web check of the
field as of 2026-12-01. OpenReview is behind a bot wall, so the actual ICML reviews were not read; the novelty
diagnosis below is inferred from the method and the literature.

## 0. Where the project stands

- **QSIA** = SHARSA-style high level (flow subgoal policy + in-sample SARSA critic over subgoals, action-free) +
  latent intention `z = I(s_t, s_{t+k})` trained only by a one-step latent forward loss (action-free) + flow-BC decoder
  `z -> a_t` fit on a 5-10% labeled split taken from the *same* dataset. Pretrain 900k steps action-free, finetune 10k.
- **Why ICML called it incremental (inferred):** every component exists (SHARSA hierarchy, LAOM/LAPO latent action,
  flow BC), and the setting "fewer action labels on OGBench" is now owned by LAPIS (arXiv 2611.24482) and the
  semi-supervised line (SS-ORL, VPT-RL, LAWM 2512.10016). A new architecture will not fix this. A new *question* will.
- **What the failed stage taught (keep this):**
  1. QSIA's intention does not leak reversible exogenous noise; the horizon bound `f(K)` explains why. This is a
     positive structural property (hindsight horizon K vs one-step prediction = a temporal-scale bottleneck). It is a
     robustness section for the TMLR revision, not a paper.
  2. Replacing the high level's state by a label-learned controllable latent (QSIA-C) fails even on clean data: a
     32-64 dim inverse-model representation drops object state (cube R^2 ~0.5). Lesson: never put a bottleneck trained
     on 100 labeled trajectories *upstream* of the planner. Labels should constrain, not define, representations.
  3. Two seeds are not enough (clean spread 0.1-0.19). Any success claim needs 4-5 seeds.
- **Irreversibility/Hodge direction (`HANDOFF_irreversibility.md`):** see section 4; recommended only as a side pilot.

## 1. Recommended main direction: label provenance ("coverage, not quality")

### 1.1 The question
Every semi-supervised offline RL paper, including QSIA, LAPIS, LAWM and SS-ORL, takes the labeled split from the
*same* dataset as the action-free data, i.e. the same behavior policy. That is the least realistic case: in practice
video of competent behavior (action-free) and action-labeled data (teleop, motor babbling, logs of some other
controller) come from different sources. Nobody has asked **where action labels must come from** for action-free
offline GCRL, and QSIA's structure gives a sharp answer that flat methods cannot give:

> In QSIA, goal-directedness (critic, subgoal policy, intention) is learned entirely from action-free data. Labels
> only fit the inverse map `z -> a`, which under (near-)deterministic controllable dynamics is a property of the
> embodiment, not of the behavior policy. Therefore the labeled source only needs to **cover** the intentions used at
> test time; its **quality** (return, goal-directedness, even its task) is irrelevant.

Flat latent policies (LAPIS) and pseudo-labeling pipelines (SS-ORL, VPT) do not have this property: their latent
policy or IDM is fit on the labeled distribution itself, so a low-quality or off-distribution labeled source hurts.

### 1.2 Claims to establish
- **C1 (source invariance).** QSIA success is approximately invariant to the behavior policy that produced the labeled
  split, as long as intention coverage holds; baselines degrade. Provenance ladder, from easy to hard:
  (a) same dataset (current paper), (b) a different dataset type of the same env (OGBench `explore`/`stitch` labels
  for `navigate` action-free data; `noisy` labels for `play` action-free data), (c) a different layout of the same
  embodiment (antmaze-medium labels for antmaze-large/giant action-free), (d) online motor babbling: N random-action
  steps collected in the env, no reward, no goal, no demonstrator (BCO-style, arXiv 1805.01954, but hierarchical and
  with a learned intention space).
- **C2 (coverage theory).** Decoder error at test time is bounded by `L * r`, where `r` is the covering radius of the
  labeled intentions over the test-time intention distribution and `L` the Lipschitz constant of the inverse map in
  `z`. Because QSIA's intention support is short-horizon and **goal-independent**, its covering number does not grow
  with the goal space; a flat latent policy must cover `(s, g)`-dependent latents. This is a formal reason for
  "hierarchy = label efficiency" and explains LAPIS's own table (LAM+HIQL 49 vs LAPIS 10 on antmaze-large at 5%).
  Proof template: policy-agnosticism of inverse dynamics under deterministic controllable dynamics (Ex-BMDP line,
  AC-State 2207.08229) + standard covering/Lipschitz regression bound. State clearly that stochastic dynamics break
  policy-agnosticism (that is section 2).
- **C3 (coverage is computable before training RL).** Define `cov(D_lab) = quantile_q of min_j ||I(s,s_{t+k}) - z_j||`
  over action-free pairs, computed from the pretrained intention encoder and a candidate labeled set, **before** any
  finetuning. Show it predicts downstream success across sources and budgets (one scatter plot across all runs).
  This turns the theory into a tool: pick the cheapest label source that covers; detect when babbling will fail
  (manipulation: random actions never grasp, so grasp intentions are uncovered; the statistic should say so).
- **C4 (budgeted labeling).** Given a budget, choose which action-free segments to label by k-center / coreset in
  intention space (greedy farthest-point on `z`), vs random, vs state-space diversity, vs decoder-ensemble uncertainty.
  Expect gains at 0.1-1% budgets and on heterogeneous pools (navigate+explore mixtures), small gains at 10%. Related
  only to SS-ORL's observation that low-return labels suffice (arXiv 2210.06518); no one selects labels using a
  pretrained intention space.

### 1.3 Why it is novel (and what to cite as precedent)
- CLAM (2505.04999) fits its decoder on random/play labels, flat imitation, no RL, no theory. GLAM (2606.21672) maps
  heterogeneous sources to a shared latent action space for imitation. LAWM (2512.10016) states that "a unified
  inverse dynamics model across diverse behavioral datasets remains challenging" and lists it as future work. SS-ORL
  shows low-return labels from the same dataset suffice. None does hierarchical offline GCRL, none gives a coverage
  bound or a predictive statistic, none does budgeted selection, none tests online babbling on OGBench.
- LAPIS, the concurrent paper, assumes same-source labels and deterministic dynamics; its latent policy is fit on the
  labeled distribution. Provenance is exactly the axis on which a hierarchical method should win.

### 1.4 Experiments (state-based OGBench first; all infrastructure exists)
- Tasks: antmaze-large/giant-navigate, humanoidmaze-medium, antsoccer-arena, cube-double, scene, puzzle-3x3.
- Label sources per task (OGBench dataset types): `navigate` <- {`navigate` tail, `stitch`, `explore`, other-layout
  navigate}; `play` <- {`play` tail, `noisy`}. Budgets 0.5 / 1 / 2 / 5 / 10%. Babbling: 10k/50k/200k random steps.
- Baselines: QSIA same-source (upper reference), HIQL with labeled-source low level, LAM+HIQL, LAPIS (flat latent
  policy, port or reimplement; state-based), SS-ORL/VPT pseudo-labeling with IDM trained on the alternative source,
  full-label SHARSA (oracle).
- Ablations: freeze intention/dynamics during finetune (`--freeze_at`) vs let them adapt to the labeled source;
  intention dim; horizon K (coverage should get easier as K shrinks, success worse: a trade-off curve).
- Seeds: 5. Report coverage statistic for every run (C3 scatter).
- Visual OGBench subset (antmaze-large, cube-single) at 1%/5% for a LAPIS head-to-head only if the state results hold.

### 1.5 Week-1 pilot (cheap, decides whether to continue)
Code changes are minimal: `main_finetune.py --train_dataset` already accepts any npz, so alternative label sources need
only a split file. Add: (i) a `coverage.py` that loads a pretrained agent and a candidate labeled npz and prints the
coverage statistic; (ii) `collect_babble.py` that rolls random actions in an OGBench env and writes an npz with the
same keys as the datasets; (iii) a selection script (k-center in z) that writes a labeled subset npz.

```
# 1. labels from a different dataset type (antmaze-large, 10% then 1%)
python split_dataset.py -n antmaze-large-explore-v0.npz -p 10        # or stitch
python main_pretrain.py --dataset_name=antmaze-large-navigate-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True --exp_name=prov_pre_sd0
python main_finetune.py --env_name=antmaze-large-navigate-v0 --train_dataset=antmaze-large-explore-v0-100k.npz \
    --agent=agents/qsia.py --restore_path=exp/action-free-pretraining/Debug/prov_pre_sd0 --restore_epoch=900000 --exp_name=prov_explore_sd0
# same with --freeze_at=0 (decoder only) as the ablation; same with cube-double-play <- cube-double-noisy
```
Stop criterion: if QSIA with `explore`/`noisy` labels loses more than ~0.1 success vs same-source labels on antmaze
and cube at 10% (5 seeds), the invariance claim is false as stated; then the paper becomes C3/C4 only (coverage
diagnostics + selection), which is weaker but still publishable. If it holds, proceed to the full grid and theory.

Known risks: `total_loss` in finetune also updates intention and dynamics on labeled batches, which can drift `z`
toward the labeled source; test both frozen and adaptive. OGBench `explore` trajectories are long random walks whose
`(s_t, s_{t+k})` pairs are partly outside the navigate intention distribution; this is exactly what the coverage
statistic should quantify, so measure it before judging.

## 2. Second direction (natural sequel or alternative): intentions you can commit to under stochastic dynamics

- **Problem.** `z = I(s_t, s_{t+k})` is a hindsight variable. In stochastic environments it encodes luck as well as
  intent, and the decoder learns p(a | outcome): the latent-action analogue of "You Can't Count on Luck"
  (Paster et al. 2022) for return-conditioned policies. QSIA's high level is safe (in-sample SARSA on real subgoal
  transitions), but the intention and decoder are not. The TMLR paper never evaluated stochastic OGBench variants
  (`antmaze-*-teleport-*`, `*-noisy` manipulation datasets); LAPIS does and states that teleport violates its
  determinism assumption. Lee et al. (2605.20223) and LAPIS both assume determinism; this is the open case.
- **Method.** Dichotomy-of-Control (2210.13435) for intentions, using the labeled split as the anchor: add an
  auxiliary loss that makes `z` predictable from the agent's decision `(s_t, a_{t:t+m})` on labeled batches
  (equivalently penalize I(z; future | s_t, a_t)), keep the action-free forward loss. Unlike QSIA-C this is a soft
  constraint on an existing variable, not a bottleneck upstream of the planner.
- **Diagnostic that reuses `exo/probes.py`:** "luck share" = 1 - R^2 of `z` from `(s_t, a_t)` on labeled data.
- **Theory.** Identifiability of the controllable intention under stochastic endogenous dynamics with few labels;
  shows exactly where policy-agnosticism of section 1 breaks and how labels restore it.
- **Pilot.** Run plain QSIA on antmaze-large-teleport-navigate and cube-double-noisy at 10% labels vs full-label
  SHARSA; measure the gap and the luck share. Continue only if the gap is clearly larger than on deterministic tasks.
- Risk: the effect may be small because the SARSA high level already absorbs most stochasticity. Positioning is
  strong (first stochastic-dynamics treatment of latent intentions in hierarchical GCRL), but the win may be modest.

## 3. Smaller pieces worth adding to either paper
- **Scaling the action-free side.** Pretrain on all dataset types of one env (navigate+stitch+explore, ~3M steps) and
  decode with 1% labels: a 2-D curve (action-free size x label count). Fits the provenance story; cheap.
- **Hierarchical vs flat label complexity** (C2) as a standalone figure: label-efficiency curves at increasing goal
  diversity; the flat method's required labels should grow, QSIA's should not.
- **TMLR revision:** cite LAPIS as concurrent work; add E0 + the `f(K)` bound as a robustness analysis.

## 4. Assessment of the irreversibility/Hodge direction
Elegant, but I would not make it the main bet:
- The observation it explains (QSIA robust to Gaussian noise) already has a simpler explanation (`f(K)`, appended
  task-irrelevant noise). A second explanation of a null result does not make a paper.
- The value-as-potential half is quasimetric RL territory (QRL, TMD); the Hodge+TD half is HodgeFlow (2602.06939,
  ICML 2026); the arrow-of-time classifier is Rahaman et al. 2020. What remains is the harmonic-part/hierarchy
  conjecture, which is hard to state for stochastic policies and hard to turn into a method that beats QSIA on OGBench.
- The velocity-flip issue and near-reversible play data make the estimator fragile on half the benchmark.
Keep the cheap grid pilot (step 1 of its plan, CPU minutes) as a curiosity; promote it only if the harmonic component
visibly tracks maze topology *and* a goal-conditioned potential beats QSIA's SARSA value on antmaze.

## 5. Recommendation
Run the section 1.5 pilot this week (about 10 finetune jobs reusing the existing clean pretrain checkpoints from
`exp/action-free-pretraining/stage1_e0/*clean*`, plus two new pretrains for the other layouts). It costs almost no new
code, and its outcome decides the paper: invariance holds -> "label provenance" paper with theory C2 and tool C3/C4;
invariance fails -> pivot to section 2 with the same infrastructure.
