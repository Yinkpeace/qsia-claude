# Where QSIA should go next: ranked extension proposals (2026-12-01)

Written after reading `HANDOFF.md`, `HANDOFF_irreversibility.md`, the literature review and notes, `agents/qsia.py`,
`agents/qsia_c.py`, `exo/`, and the raw `results/*/summary.csv`. Web checks done on 2026-12-01 for each proposal's
closest prior work (abstract level unless stated). OpenReview is behind a bot check, so the TMLR/ICML reviews were not
read; the novelty critique is inferred from the field.

**Relation to `PROPOSALS_2026-12-01.md` (repo root, written the same evening by a parallel pass over the same material).**
The two documents reach the same two directions independently: labels as a design variable (there: "label provenance,
coverage not quality") and stochastic dynamics / hindsight intentions. Read them together. Two differences matter:

- The root file's claim C2 says a flat latent policy "must cover (s, g)-dependent latents" while QSIA's intention is
  goal-independent, and uses this to explain LAPIS losing to LAM+HIQL on antmaze. I do not think that holds: LAPIS's
  decoder is also `z -> a` on a one-step, goal-independent latent, and its latent policy is trained on action-free data.
  The label-complexity argument in section 2.1 below is therefore stated for *any* latent-action method, and the
  hierarchy's advantage must be shown empirically (E4), not asserted.
- This file adds the "how many" axis with two falsifiable predictions (A: flat label need across maze sizes; B: label
  need grows with the number of manipulable objects), the budgeted-selection pilot as the first experiment, and the
  cross-body planner-transfer direction (section 4).

## 0. Bottom line

1. **Recommended main paper: "The labeled split is a design variable."** Study and optimize *how many*, *which*, and
   *from where* the action labels come, in latent-intention offline GCRL. One quantity, the coverage of the test-time
   intention distribution by the labeled set, is predicted to explain all three axes. It has a theory hook (label
   complexity is bound to the embodiment's local intention set, not to the task, the number of goals, or the dataset
   size), a method (intention-coverage label selection), and a falsifiable prediction (label requirement stays flat
   from antmaze-medium to antmaze-giant, but grows with the number of manipulable objects in cube-single/double/triple).
   No prior work found on choosing which transitions to action-label in offline RL. Phase 0 needs only finetune runs
   on the existing clean checkpoints (about one GPU-day).
2. **Second, as a section of the same paper or a standalone paper if the diagnostic is strong: stochastic dynamics.**
   QSIA's in-sample SARSA high level should be unbiased where HIQL's action-free value and LAPIS's determinism theorem
   are not. The hindsight intention `z = I(s_t, s_{t+k})`, however, is contaminated by chance events inside the window.
   Run antmaze-teleport first; either outcome is reportable.
3. **Third, higher risk: planner transfer across bodies inside OGBench mazes.** `maze_unit = 4.0` and the layouts are
   shared across pointmaze, antmaze and humanoidmaze, so a high level trained on one body's action-free xy data can
   drive another body whose only own data is a small labeled split.
4. **Not recommended as the main paper:** the controllable-intentions line (needs a new premise: slow or directed
   distractors) and the irreversibility/Hodge idea (elegant, but its explanation of E0 is already covered by the simpler
   horizon bound, and its algorithmic payoff competes with quasimetric/CRL values on their home ground).

The rest of this document gives, per direction: claim, why it is new, what to build, the first experiment with a stop
criterion, and the risk.

## 1. What the record shows (and three lessons)

| Fact | Source |
|---|---|
| QSIA's intention does not leak Gaussian exogenous noise at the default horizon; the horizon bound f(K) explains why and was replicated on cube | `HANDOFF.md` sec. 0, 11.3; `results/stage1_e0`, `stage2_b` |
| Noise hurts success only clearly on cube (0.17 -> 0.05-0.09, 2 seeds); antmaze and scene mostly unaffected | `results/stage1_e0/summary.csv` |
| Test-time denoising of goals/subgoals recovers nothing | `results/stage2_diag` |
| QSIA-C fails on clean data (antmaze 0.08, cube 0.00, scene 0.03); phi keeps only about half of the object state | `HANDOFF.md` sec. 11.2-11.3 |
| Seed spread on clean reaches 0.19 with 2 seeds | `HANDOFF.md` sec. 0 |
| Pretrain 900k steps about 4.7 h; finetune 10k steps about 20-30 min; 12 jobs fit on the RTX 5090 | `exp/*/train.csv`, `HANDOFF.md` |

Lessons that shape the proposals below:

- **Test the premise before building the method.** E0 was the right move and it killed a direction cheaply. Every
  proposal below starts with a diagnostic that can fail.
- **QSIA-C tested a reduced design.** The review's design was an additive `F_ctrl + F_exo` forward model with a
  label head; what was built was a pure multistep-inverse encoder (AC-State style). Inverse objectives discard any state
  not needed to predict actions within J steps, which is exactly the object state in play data. So "architecture
  fails" is a statement about that encoder, not about the idea. The direction is still closed for a better reason: its
  premise (noise hurts) was weak.
- **Two seeds cannot support a success claim on these tasks.** Budget five seeds for anything headline.

## 2. Direction 1 (recommended): the labeled split as a design variable

### 2.1 Claim

In latent-intention offline GCRL, the action labels are spent on one thing only: fitting the decoder `a ~ D(z)` on
the realizable intention set. Everything else (value, critic, subgoal policy, intention encoder, latent dynamics) is
learned from action-free data. Therefore:

- **How many.** The label requirement for a target decoder error is governed by the covering number of the test-time
  intention distribution at the decoder's Lipschitz scale. It is independent of the action-free dataset size N and of
  the number of goals. Prediction A: the number of labels needed is roughly constant across antmaze-medium, -large and
  -giant (same ant, same local intentions) while the action-free data needed grows. Prediction B: it grows with the
  number of manipulable objects (cube-single -> double -> triple), because the k-step intention set includes which object
  moves.
- **Which.** Given the action-free pretrained intention network, select label segments to cover intention space
  (farthest-first / k-center on `z`, optionally refined by decoder-ensemble disagreement). Prediction C: at 0.3-1%
  labels, coverage-based selection beats the paper's current tail split and random trajectories by a margin larger
  than the seed spread.
- **From where.** The label source need not be the goal-directed policy. Define the label-set concentrability
  `C_lab = sup_z p_test(z) / p_lab(z)` (estimated with a density-ratio classifier on `z`). Prediction D: success of
  decoding from `explore` or `stitch` labels (same body, different behavior policy) is predicted by `C_lab`, and random
  motor babbling fails for ant and humanoid (gait intentions never realized) but may suffice for pointmaze and the arm.

One quantity, intention coverage, is predicted to explain all three axes. That is the paper's spine.

### 2.2 Why it is new (as of 2026-12-01)

- Semi-supervised offline RL (SS-ORL, arXiv 2210.06518) labels by return quantile; LAPIS (arXiv 2611.24482), LAWM
  (arXiv 2512.10016, 5% labels), LAOM (arXiv 2502.00379), CLAM (arXiv 2505.04999), ELA (arXiv 2611.05571) all take a
  fixed, unselected labeled fraction. No paper found selects which transitions to label, or relates label need to
  intention-space coverage. (Searches: "active selection action labels semi-supervised offline RL", "budgeted action
  annotation inverse dynamics", 2026-12-01.)
- CLAM reports that its decoder's labeled set "can come from a random policy or task-agnostic play data" (flat
  imitation, simple tasks). That covers the "from where" axis only at the anecdotal level; the concentrability
  framing, the hierarchical setting and the OGBench scale are open. Cite CLAM and GLAM (arXiv 2606.21672, heterogeneous
  sources into one latent action space) as the closest work.
- The label-complexity statement connects to the identifiability literature already in the notes: Schur (arXiv
  2603.17577) shows a non-empty labeled set fixes the permutation in the discrete case; the continuous analogue is a
  covering condition on `z`. This is a clean, provable extension.
- It is method-agnostic. The same study applies to LAPIS-style flat latent policies, so the paper speaks to the whole
  LAM-based semi-supervised line rather than to one architecture. QSIA is the vehicle because it is the strongest
  hierarchical instance.

### 2.3 What to build

1. `select_labels.py`: given a pretrained checkpoint (`params_900000.pkl`) and the 100k split, compute `z_i =
   I(s_i, s_{i+k})` for all i; select label *segments* (windows of length k, since annotation is per segment) by
   strategy in {tail (current), random_traj, random_seg, kcenter_psi, kcenter_z, kcenter_z + ensemble disagreement
   (two rounds)}; write `<task>-lab_<strategy>_<budget>.npz`.
2. Decoder-only finetuning for tiny budgets: `main_finetune.py --freeze_at=0` already restricts updates to
   `update_low_actor`. Use it for budgets <= 1%; report both decoder-only and full finetune at 10%.
3. `C_lab` estimator: logistic density-ratio classifier between `z` from the labeled set and `z` from test-time
   intentions (sampled subgoals from the flow, selected by the critic, as in `sample_actions`). Cheap.
4. Label sources: download `antmaze-large-explore-v0` and `antmaze-large-stitch-v0`; collect 10-50 random-action
   episodes per env with the simulator for the babbling source.
5. Decoder Lipschitz / covering theorem: bound `E|D(z*) - a*|` by `L · r_cover(lab, test) + noise`; state the
   label-complexity corollary; verify on a synthetic graph MDP where everything is computable.

### 2.4 First experiment (Phase 0, about one GPU-day) and stop criterion

Tasks: antmaze-large-navigate, cube-double-play, scene-play (clean checkpoints for 2 seeds exist; pretrain 3 more
seeds, about 4 h at 12 parallel). Grid: 6 strategies x budgets {0.1, 0.3, 1, 3, 10}% x 5 seeds, decoder-only
finetune, 15 episodes x 5 tasks. About 450 finetune runs x 25 min / 12 parallel = 16 h.

- **Continue if** at 0.3-1% labels, `kcenter_z` beats `random_traj` by > 0.1 success on at least 2/3 tasks and the
  gain correlates with `C_lab` across all strategy x budget cells (Spearman > 0.6).
- **Stop or reframe if** all strategies tie at every budget. Then the result "labels are a non-binding constraint
  down to 0.1%" is itself a finding for the TMLR revision, and the paper's spine shifts to the "from where" axis and
  Prediction A/B.

### 2.5 Full paper (6-8 weeks)

Experiments: (E1) budget curves on 7 tasks (add antmaze-medium/giant, cube-single/triple, humanoidmaze-medium) for
Predictions A and B; (E2) selection strategies; (E3) label sources with `C_lab`; (E4) the same study on a flat
latent-policy baseline (LAPIS-style or LAM+BC) to show the findings are not QSIA-specific; (E5) synthetic verification
of the theorem. Baselines for labeled-split choice: tail, random, SS-ORL return-quantile, state-coverage. Ablations:
segment length, selection on `psi` vs `z`, decoder-only vs full finetune.

### 2.6 Risks

- Decoder may be so easy that selection does not matter (see stop criterion). Mitigation: the "how many" and "from
  where" axes still produce the predictions and the theorem; the paper becomes a study with a smaller method part.
- Reviewers may call active learning "known". Answer: the setting (budgeted action annotation for action-free RL), the
  unit (intentions, not states), and the predictive quantity (`C_lab`) are the contributions; active learning is the
  tool.
- Tiny labeled sets make the finetune of non-decoder parts overfit; use decoder-only finetuning and say so.

## 3. Direction 2: stochastic dynamics, "intentions decided before chance"

### 3.1 Claim

HIQL's action-free value is unbiased only under deterministic dynamics; LAPIS's latent-to-physical return theorem
assumes determinism and its authors say teleport violates it (LAPIS App. F.4, G.2; LAM+HIQL 34, LAPIS 21, CRL 51 on
visual antmaze-teleport). QSIA's high level is an in-sample SARSA critic over realized subgoals, which is unbiased
under stochasticity. But QSIA's intention `z = I(s_t, s_{t+k})` is hindsight: when a chance event (teleporter exit)
happens inside the k-step window, `z` encodes an outcome that `a_t` did not determine, and the decoder is trained on
luck-contaminated conditioning. This is the Dichotomy-of-Control problem (arXiv 2210.13435) transplanted from
return-conditioning to latent intentions. No paper found addresses it for latent actions (search 2026-12-01).

### 3.2 Diagnostic first

Download `antmaze-teleport-navigate-v0` (and `-stitch`, `-explore`); run QSIA at 10% and 1% labels, HIQL action-free,
SHARSA full-label upper bound, 5 seeds. Two readable outcomes:

- QSIA holds up (close to SHARSA) while HIQL degrades: the result is "hierarchical SARSA makes action-free learning
  robust to stochasticity"; explain with the in-sample argument; this becomes a robustness section of Direction 1's
  paper or of the TMLR revision.
- QSIA degrades on tasks whose routes cross teleporters: the fix is a DoC-style constraint. Label-free version: make
  the k-step intention predictable from the one-step future, `I(s_t, s_{t+k}) ~ I_1(s_t, s_{t+1})` (the intention is
  "committed in one step"; everything later is the high level's job). Labeled version: `z` predictable from
  `(s_t, a_t)` on the labeled split. Both are a few lines in `agents/qsia.py`. Then compare success and a leakage
  probe `z -> teleporter exit id`.

### 3.3 Risk

Same trap as E0: the problem may not exist for QSIA. That is why the diagnostic comes first and is cheap (3 pretrains
plus finetunes). OGBench has only the teleport family as a stochastic environment, so a second testbed (action-noise
wrapper on cube/scene, or a stochastic door in scene) would be needed for a standalone paper.

## 4. Direction 3: planner transfer across bodies in OGBench mazes

### 4.1 Claim

In QSIA the decision-making layer (value, critic, subgoal flow) is action-free and, in mazes, can be expressed in xy
(`oraclerep` datasets). OGBench uses `maze_unit = 4.0` and identical layouts for pointmaze, antmaze and humanoidmaze
(verified in the installed `ogbench/locomaze`). So the high level trained on pointmaze or antmaze action-free data can
drive a humanoid whose only own data is a small labeled split used for the intention encoder and the decoder. The
story: "where to go" transfers across bodies; "how to move" is body-specific and label-cheap. For humanoidmaze-giant
this would remove the need for the humanoid's 4M action-free transitions entirely.

### 4.2 What to build and first test

Time rescaling of the high level (humanoid uses `subgoal_steps = 100`, ant 25): make the critic's discount per
subgoal a function of xy distance rather than steps, or re-time the source trajectories. Experiment:
humanoidmaze-medium with (a) QSIA on humanoid data (baseline), (b) high level from antmaze-medium xy, intention and
decoder from 10% humanoid labels, (c) same with 1%. Continue if (b) is within 0.1 of (a).

### 4.3 Risk and novelty

Reviewers will say xy is an oracle representation that trivializes transfer; the honest framing is a controlled study
of which layer transfers. Cross-embodiment latent actions are crowded in robotics (UniVLA, LAPA, Mirage, GLAM), but
none does planner-level transfer with an action-free hierarchy on a benchmark with ground truth. Rank: third, promote
only if Direction 1 is secured.

## 5. Not recommended as the main paper

### 5.1 Controllable intentions (QSIA-C line)

Revive only with a new premise: a *slow or directed* exogenous process (a phantom agent pursuing its own goals, a
drifting object, AR(1) with rho -> 1). The horizon bound predicts that this, not fast Gaussian noise, is what leaks
into `z`. The test is cheap (one new preset in `exo/noise.py`, the `stage1_e0.sh` pattern). If QSIA collapses there,
build the review's *original* design (additive `F_ctrl + F_exo` with forward self-prediction plus a label head), not
the inverse-only encoder. Expect a hard fight on novelty against Lee et al. (arXiv 2605.20223) and AD-JEPA.

### 5.2 Irreversibility / Hodge decomposition

Assessment: the "Gaussian noise is time-reversible, hence invisible" explanation of E0 is true but not needed; the
horizon bound already explains the measurements and was replicated. The constructive part (goal-conditioned arrow-of-time
potential as a value) competes with quasimetric RL, CRL and HIQL values on well-studied ground, and sits next to
Rahaman et al. (ICLR 2020) and HodgeFlow (arXiv 2602.06939). The hierarchy-iff-holes conjecture is the most original
piece but is far from an experiment that beats a baseline. Keep the grid pilot (minutes, CPU) as a curiosity; do not
make it the paper.

## 6. Suggested packaging for ICML 2027 (deadline unverified; historically late January)

Title direction: *What do action labels buy in action-free offline RL? Coverage of the intention space governs how
many, which, and whose labels you need.* Spine = Direction 1 (theory + selection method + predictions A-D). Section 5 =
Direction 2's teleport result as a robustness study if positive. Direction 3 only as an appendix demo if it works on
the first try. Salvage E0 + the horizon bound + the stage-2 B probes into the TMLR revision, as already planned.

## 7. Two-week plan

| Day | Step |
|---|---|
| 1-2 | `select_labels.py`, `C_lab` estimator, decoder-only finetune path check (`--freeze_at=0`); pretrain 3 extra seeds for the 3 clean tasks |
| 3-4 | Phase 0 grid (sec. 2.4); in parallel download teleport datasets, start Direction 2 diagnostic pretrains |
| 5 | Analyze Phase 0 against the stop criterion; write the covering theorem sketch |
| 6-8 | Label-source runs (explore, stitch, babbling); `C_lab` vs success plot |
| 9-10 | Teleport diagnostic finetunes and analysis |
| 11-14 | Decide spine; expand to 7 tasks; draft figures 1-3 |

Practical notes carried over: run in tmux with `WANDB_MODE=disabled` and `XLA_PYTHON_CLIENT_PREALLOCATE=false`; the
repo is not under git, so copy files before editing; never edit a launcher `.sh` while it runs.
