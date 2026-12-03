# Proposed research extensions to QSIA

Created: December 1, 2026. Last revised: December 2, 2026 (Asia/Seoul).

Revision: the leverage-plus-graph acquisition prototype is retired as a proposed contribution. The next step is a controlled bottleneck, placement, and provenance screen. Validation, label accounting, goal access, and evaluation are specified below. No OGBench training has been launched for this proposal.

## Recommendation

The strongest immediate experiment is to determine **whether QSIA is limited by its decoder, its high level, or incompatibility between action-free and action-labeled sources**. Reuse the clean pretraining checkpoints and compare label budgets, label sources, and explicitly separated finetuning regimes.

If decoder grounding has measurable headroom, study how a limited action-label budget determines which plans the learner can execute. Joint label acquisition and planning remains a candidate research direction, conditional on that evidence. If random labels already suffice, stop the acquisition direction rather than manufacture a benchmark to make it win.

A second, more theoretical direction is to learn **controllable transition distributions under stochastic dynamics**, distinguishing outcomes the agent can choose from outcomes it merely observed.

These are research hypotheses with identifiable novelty opportunities, not verified claims of priority or guarantees of publication at ICML/ICLR.

This proposal draws on the QSIA implementation, both handoffs, the previous literature report, available experiment CSVs, and a web literature check through December 1, 2026. OpenReview blocked access to the manuscript and reviews, so the assessment of QSIA comes from the repository; the reviewers' exact novelty objections were not assessed. No new training experiments were run for this proposal.

## 1. What the existing experiments establish

The clean-task results give a strong reason to stop the current QSIA-C architecture:

| Clean task, seed 0 | QSIA | QSIA-C |
|---|---:|---:|
| AntMaze-large | 53.3% | 8.0% |
| Cube-double | 22.7% | 0.0% |
| Scene | 33.3% | 2.7% |

Sources: `results/stage1_e0/summary.csv`, `exp/offlinerl-finetune/stage2_a/*clean*sd0/eval.csv`, and `HANDOFF.md`. The raw-state, larger-representation, and frozen-representation ablations did not restore performance.

Three distinctions matter:

- **Low measured leakage is not proof of independence.** Linear probes found little recoverable noise innovation at the default horizon. This undermines the proposed motivation but does not establish that intentions contain no nuisance information.
- **A clean representation need not preserve everything needed for control.** Predicting actions can emphasize the arm while discarding object configurations that matter for future goals. The manipulation failures are consistent with this possibility, but do not isolate it conclusively.
- **Sensitivity is not a demonstrated cause of failure.** Changing noise coordinates often changed the selected subgoal without consistently improving success.

The saved summaries are not uniformly current: for example, the stage-2-A summary marks runs as failed or pending even where final evaluation CSVs exist. Use the per-run evaluation files when reconstructing those results.

### Positive result to preserve: temporal-scale separation

The AR(1) calculation should be developed for the TMLR revision. Let an independent scalar distractor satisfy `e[t+1] = rho * e[t] + u[t+1]`, with independent Gaussian innovations of variance sigma squared. For K >= 1 and |rho| < 1, conditioning on e[t], the fraction of one-step innovation variance explainable by e[t+K] is

\[
f(K)=\frac{\rho^{2(K-1)}}{\sum_{j=0}^{K-1}\rho^{2j}}
=\frac{\rho^{2(K-1)}(1-\rho^2)}{1-\rho^{2K}}.
\]

The sum form makes the K=1 case explicit: f(1)=1. For independent noise, f(K)=0 when K>1. This follows by writing the endpoint residual as a weighted sum of K innovations and computing the Gaussian conditional variance. Under independence of the endogenous inputs from these innovations, passing the endpoint information through an intention encoder cannot increase its predictive information about the one-step innovation.

**Positive interpretation:** a distant endpoint supplies progressively less information that could help reconstruct the immediate exogenous innovation. This gives a concrete temporal-scale mechanism relevant to QSIA's one-step prediction objective.

**Limits:** this bounds endpoint-based prediction of the one-step innovation, not all exogenous information encoded in z. An encoder can still store endpoint noise. It is not a general theorem for action-dependent distractors, correlated endogenous inputs, or arbitrary stochastic environments. Measured leakage depends on representation sensitivity and optimization, and the K ablations also change the hierarchy. Present the derivation, existing probes, and caveats together; do not claim that it alone explains success rates.

### Assessment of the irreversibility proposal

Pause the direction in `HANDOFF_irreversibility.md` as a main research bet. Basic counterexamples limit its premise:

- A controllable system explored symmetrically can have zero probability current.
- An uncontrollable conveyor can have nonzero current.
- For a stationary finite Markov chain, net current is divergence-free. Its ordinary graph-gradient projection cannot generally supply the proposed goal-value potential.

Goal conditioning can introduce directional structure, but identifying that structure with optimal value requires additional assumptions. Arrow-of-time learning for reachability also already exists: [Rahaman et al., Learning the Arrow of Time](https://arxiv.org/abs/1907.01285).

These observations do not make irreversibility useless. They make it a risky foundation for the next main claim.

## 2. Current novelty boundary

| Proposed contribution | Existing overlap |
|---|---|
| Prevent latent policies from selecting unexecutable intentions | LAPIS studies realizability, optimization–execution mismatch, and supported policy improvement. |
| Generate better subgoals with flow/diffusion models | DSP proposes guided generative subgoal planning. |
| Avoid lucky trajectories in stochastic environments | BGP explicitly addresses the path-mirage problem. |
| Explain why distant hindsight goals lose action information | An Informational Curse of Horizon studies this and proposes a remedy. |

Primary sources:

- [LAPIS: Latent Action Policies from Suboptimal Data](https://arxiv.org/html/2611.24482)
- [Diffusion Subgoal Planning](https://arxiv.org/abs/2609.34575)
- [Escaping Path Mirages in Offline Goal-Conditioned Reinforcement Learning](https://arxiv.org/abs/2610.40130)
- [An Informational Curse of Horizon in Goal-Conditioned Policy Learning](https://arxiv.org/html/2610.09247)

The current LAPIS text goes beyond the description in the earlier local notes: it includes decoder-conditioning comparisons, execution-failure diagnostics, and discussion of multistep endpoint latents. **QSIA plus an executability penalty would face substantial overlap.**

### Additional precedents omitted from the first draft

| Work | Relevance and implication |
|---|---|
| [SS-ORL](https://arxiv.org/html/2210.06518) | Inverse-dynamics pseudo-labeling and evidence that highly suboptimal labeled trajectories can suffice. Low-return supervision is not a new discovery. |
| [CLAM](https://arxiv.org/html/2505.04999) | Grounds observation-only demonstrations with task-agnostic play data and joint decoder training. Mixed-source grounding is an established motivation. |
| [LAWM](https://arxiv.org/abs/2512.10016) | Shared latent action models trained with action-conditioned and action-free trajectories, followed by offline latent-policy learning. Abstract checked; detailed protocol comparison remains necessary. |
| [GLAM](https://arxiv.org/abs/2606.21672) | Aligns heterogeneous sources through predictive effects for downstream imitation. Abstract checked; do not claim that aligning action meaning across sources is new. |
| [BCO](https://arxiv.org/abs/1805.01954) | Learns inverse dynamics from the learner's experience to interpret observation-only demonstrations. Babbling-based grounding has substantial precedent. |
| [Active Learning for Robot Control](https://argmin.lis.tu-berlin.de/papers/07-robbel-NIPSws.pdf) | Earlier task-directed inverse-dynamics acquisition using uncertainty. Generic uncertainty weighted by task relevance is not a sufficient novelty claim. |
| [Dichotomy of Control](https://arxiv.org/abs/2210.13435) | Constrains future-conditioned latent variables to separate controllable decisions from environmental randomness. A direct baseline and theoretical starting point for the stochastic direction. |

Active inverse-dynamics control often learns torques from desired motion, whereas observation-based IDMs infer controls from transitions. Distinguish these settings, but do not ignore their shared acquisition principles. This is a targeted overlap check, not an exhaustive priority search.

## 3. Conditional direction: action supervision that unlocks goal-reaching capability

### Research question

> Given abundant observation trajectories and a budget of B action labels, which labels most improve the set of goals the agent can reliably reach?

The current `split_dataset.py` assigns a contiguous portion of the dataset to action supervision. It does not optimize where labels are spent.

An illustrative failure is a maze where random labeling misses a critical doorway, or manipulation where it misses grasp acquisition. This is not an established description of OGBench. Repeated doorway crossings and grasps may already make random 1–5% trajectory labels adequate. State frequency, local control coverage, and decoder adequacy must be measured; none follows merely from dataset homogeneity.

The important quantity is the **improvement in planning capability from a label**, rather than action-prediction uncertainty alone.

### Research objective, not yet a proposed algorithm

A conceptual acquisition objective is:

\[
q^*=\arg\max_q
\frac{\mathbb E[J(\pi_{\mathcal L\cup\{(q,a_q)\}})-J(\pi_{\mathcal L})\mid\mathcal D]}{\operatorname{cost}(q)}.
\]

Here q is a recorded transition or window, L is the labeled set, and J averages success over a specified training-goal distribution. This ideal objective is not an algorithm, and the proposed paper does not yet have a validated acquisition contribution.

### Retired prototype and requirements for a replacement

The earlier linear covariance score `h^T (lambda*I + sum h_i h_i^T)^(-1) h` is feature-dependent, not action-value-dependent. A small CPU check with identical features and reversed action labels produced identical leverage (0.4167) despite opposite surrogate predictions. It cannot itself detect conditional incompatibility. Weighting it by paths changes the coverage objective, so it is not mathematically identical to k-center, but it does not solve that limitation.

The separate stitched graph also did not describe QSIA's actual subgoal-selection policy. It is retired as the primary method; it may be retained only as a clearly labeled exploratory baseline if the acquisition gate passes.

A replacement must specify what labels reveal, how that changes the deployed decoder, and why the change helps decisions made by the actual QSIA backbone. Query the frozen QSIA planner on a fixed offline state–goal bank to measure relevance. These queries use no simulator rollouts. Do not call this distribution deployment occupancy: the decoder changes which states will actually be visited. If the high level is updated jointly, relevance must be re-evaluated for that regime.

Condition acquisition on revealed action evidence when investigating action compatibility, but do not assume that ensemble disagreement is sufficient. A source decoder can be confidently wrong for a different source; all ensemble members may agree. Conflicting labels can also be represented by the same multimodal distribution in every ensemble member. A replacement must distinguish reducible uncertainty, valid action redundancy, and representation aliasing under explicit assumptions.

Choosing labels in segments does not automatically account for complementarity between several skills. Any claim about joint acquisition must specify a non-additive objective and beat an additive selector under matched conditions. Until such a method is designed and tested, use ordinary coverage and uncertainty selectors to measure placement headroom, not to claim novelty.

### Potential contribution

Couple label acquisition to long-horizon planning, including the fact that several labels may be useful only together. A route with two ungrounded skills illustrates this complementarity: labeling either alone may produce little immediate improvement. This motivates selecting windows or batches jointly instead of ranking isolated transitions.

Active imitation learning already studies economical expert querying. For example, [CRSAIL](https://arxiv.org/abs/2512.00453) queries based on state coverage. The distinction must be **offline recorded-action acquisition and improvement of compositional goal-reaching capability**.

A credible theoretical target is to characterize label requirements using unresolved control distinctions along useful routes, under an explicit shared-decoder model. A rare-doorway example can demonstrate why uniform labeling is inefficient, but that example alone is not a sufficient theorem contribution. The substantive result would connect acquisition, decoder generalization, and goal-reaching error.

### First falsification experiment

Run separate budget and placement arms as specified in Section 6. A deliberately bad mask is a mechanism control, not evidence that acquisition can improve on random selection. A candidate must beat random at the same label budget before acquisition is promoted. No oracle selector is assumed to be cheap or available; a full-information selector would be a privileged diagnostic with a separately accounted tuning set, never an offline method using the nominal budget.

### Setting assumption

In the masked-log protocol, action count is a controlled information budget, not an asserted monetary query cost. Retrieving an already retained motor command may be essentially free. Claims of practical cost reduction require a measured acquisition process; do not invent a per-label price to justify the benchmark.

The more grounded initial application is provenance: an existing action-free source is supplemented by a smaller, independently collected action-labeled source. Report source transitions, trajectories, interaction time, resets, and any measured human time separately. Re-enactment produces a new state–action trajectory, not the original segment's missing actions. Treat it as a new source requiring alignment, not as a drop-in label oracle. Do not add it to the initial study without implementing that protocol.

### Complementary setting: alternative action-labeled sources

Do not restrict the first experiment to same-source masking. Compare navigate observations with action labels from navigate versus explore (then stitch), and play observations with play versus noisy labels. Keep embodiment, observation format, label count, and observation access controlled. Different layouts are a later test because they can also shift coordinates, contact conditions, and representation generalization.

Separate two protocols: (a) selecting recoverable actions from a fixed observation pool and (b) choosing among existing labeled sources. If a source is already fully labeled, subsampling measures data efficiency; it is not automatically a real annotation-cost saving. Motor babbling is a third, interactive collection protocol and must report environment steps and reset costs separately.

Coverage alone is not enough: deterministic forward dynamics do not guarantee a unique inverse action, and learned z may alias different controls or states. Test a state-conditioned decoder as well as a z-only decoder. Do not assume hierarchy has an invariance property unavailable to flat latent methods.

For operational source matching, fit normalization and a 32-cluster partition once on the fixed observation bank for each backbone. At equal absolute label counts, stratified-subsample sources to common feasible cluster counts without replacement; report excluded mass and sources for which the target budget cannot be matched. Repeat subsampling across seeds. This matches a coarse histogram, not complete coverage. Also report within-cluster nearest-neighbor distance distributions, state coverage, trajectory counts, and critical-skill frequencies. A remaining success gap is evidence unexplained by the measured balance variables, not proof of conditional incompatibility. Test sensitivity to finer partitions before interpreting it.

A source-only ambiguity statistic cannot generally establish target compatibility without further identifying assumptions. A perfectly unambiguous source can map z to the wrong target action. Likewise, effect-preserving action relabeling does not guarantee an execution failure. Synthetic controls must preserve valid state–action–successor relationships and explicitly demonstrate the intended target-state mismatch.

**Assessment:** first establish which source and budget regimes have decoder headroom; only then promote acquisition into the main method.

## 4. Higher-risk choice: controllable transition distributions under stochastic dynamics

### Research question

> When observation trajectories mix action choices with environmental randomness, what aspects of controllability can a few action labels identify?

A simple example exposes the issue:

- In environment A, left and right actions deterministically choose their respective branches.
- In environment B, either action leads left or right with equal probability.
- Under a suitable behavior policy, their action-free transition distributions are identical.

A learner can observe many successful left-branch trajectories in both environments. Only in A can it choose that branch reliably. Unlike appended distractor noise, the ambiguity concerns task-relevant outcomes.

In `agents/qsia.py`, the dynamics objective predicts the next representation from an intention inferred using a future subgoal. Under stochastic dynamics, the inferred intention can encode which outcome happened. Accurate reconstruction then need not imply that the outcome is selectable.

### Diagnose the failure before choosing a remedy

The first draft jumped too quickly from an intention-level diagnosis to robust planning. Separate two possible failures: (a) the intention/decoder represents a realized outcome that execution cannot reproduce; (b) the high-level value treats an observed endpoint as if the low level could select it reliably. These can coexist.

SARSA can evaluate stochastic physical transitions when the transition samples correspond to the policy/action kernel being evaluated and estimation is adequate. QSIA's high-level action is a future subgoal inferred from a recorded trajectory, rather than an observed command executed by the current low-level policy. Consequently, its in-sample training does not by itself prove that the high level is calibrated to the deployed controller. It also selects among generated subgoals at inference.

Start with the paired branch environments and a 2-by-2 intervention: original versus modified intention/decoder, crossed with original versus execution-aware high-level evaluation. A simulator-based evaluator is diagnostic only, not an offline training component. Preserve parameter counts and include ordinary action-supervision baselines.

A label-anchored predictability or Dichotomy-of-Control-style constraint is a sensible local candidate, but not an established fix. Predicting a multistep intention from only a_t can remove legitimate information about subsequent decisions. Predicting it from a recorded future action sequence can retain environmental randomness because later actions react to earlier random outcomes. A prediction MSE is not equivalent to a conditional mutual-information constraint, and 1-R-squared is not a fraction of luck. Derive the conditioning assumptions in a controlled setting and validate against known random innovations before adding this loss to OGBench.

Use teleport or a controlled process-noise wrapper for stochastic-transition tests. OGBench's noisy manipulation generation changes the behavior policy: the noisy action is both executed and recorded. It is a provenance test, not evidence of stochastic dynamics given the recorded action. Verify process stochasticity with repeated identical complete-state/action trials, resampling the relevant environment randomness. See the [official generator](https://github.com/seohongpark/ogbench/blob/master/data_gen_scripts/generate_manipspace.py).

### Longer-term formulation if planning ambiguity is demonstrated

Represent an intention through its distribution of executable outcomes:

\[
P_\theta(s'\mid s,z)=\int P_\theta(s'\mid s,a)\,\pi_\theta(a\mid s,z)\,da.
\]

The research challenge is learning or bounding this distribution with sparse action labels. The observable constraint from action-free data alone is:

\[
P_{\mathcal D}(s'\mid s)=\int P(s'\mid s,a)\,\mu(a\mid s)\,da,
\]

where the behavior policy mu may also be unknown.

Maintain a set of models compatible with observations and available labels, then plan conservatively over that set:

\[
\max_\pi\;\min_{M\in\mathcal M(\mathcal D_U,\mathcal D_L)}J_M(\pi).
\]

This is a research formulation, not a ready-made algorithm. A neural ensemble is a possible approximation, but ensemble disagreement alone does not establish a valid confidence set.

### Potential contribution

Characterize and exploit the ambiguity introduced specifically by missing actions. Robust RL is established; avoiding stochastic path mirages is also established by [BGP](https://arxiv.org/abs/2610.40130). The contribution must be a semi-supervised controllability result and an algorithm that uses action labels to resolve the relevant ambiguity.

Relevant identification theory also uses demonstrator diversity: [Schur, Identifying Latent Actions and Dynamics from Offline Data via Demonstrator Diversity](https://arxiv.org/abs/2603.17577). Clearly distinguish sparse-label assumptions from identification through multiple behavior policies.

### First falsification experiment

1. Construct the paired environments above, with a reliable alternative route.
2. Verify that their observation-only datasets are statistically indistinguishable.
3. Reveal increasing numbers of action labels near the branch.
4. Test whether the learner appropriately distinguishes controllable branching from unavoidable randomness.
5. Only then move to stochastic OGBench tasks and manipulation with controlled execution noise.

The intended result is correctly changing the plan when action supervision changes what is known about controllability, rather than merely reporting higher success.

Required assumptions include sufficiently informative state observations, action coverage, and enough repeated or structurally related transitions. A handful of labels cannot identify arbitrary continuous stochastic dynamics.

**Assessment:** potentially a stronger conceptual paper, but substantially harder to turn into a reliable neural method. The robust-model formulation is deferred until the diagnostics show that planner ambiguity matters; a local intention constraint is a comparator, not an assumed solution. Neither is justified merely by a low success score on a noisy behavior dataset.

## 5. Narrower alternative: intention horizons adapted to available supervision

The experiments suggest a tension:

- Short horizons can expose nuisance innovations.
- Longer horizons can suppress some nuisance information.
- Distant goals can become less informative about the immediate action.

The third point is already studied in [An Informational Curse of Horizon](https://arxiv.org/html/2610.09247), so learning an adaptive horizon alone is not a strong novelty claim.

A sharper question is:

> How should the temporal scale of an intention depend on both local dynamics and the action-label budget?

Train a shared multiscale intention model and select horizons using held-out action predictability, uncertainty, and progress toward the goal. The distinctive claim would be that temporal abstraction should change as supervision becomes available.

The existing K=1/3 experiments also change the hierarchy itself. They do not isolate an intention-information effect. A convincing study must separate:

- Intention encoding horizon.
- High-level planning horizon.
- Execution/replanning frequency.

**Assessment:** useful as a component or diagnostic study; weaker as the main extension without a clear scaling law or strong separation result. A dedicated overlap review of adaptive latent skills and action chunking would still be needed.

## 6. Recommended next steps and decision gates

### Phase A: bottleneck and finetuning controls

For AntMaze-large and Cube-double, compare 1% and 5% same-source labels and a full-label diagnostic reference, with identical observation access. Reuse the clean action-free pretrained checkpoints. Full-label decoding is an empirical reference, not a guaranteed oracle or upper bound.

Run both regimes from the same initial parameters:

- **Decoder-only:** freeze high-level actor/value/critic, state representation, intention, and latent dynamics. This isolates action grounding but is not the regime underlying the existing joint-finetuning results.
- **Joint:** reproduce the existing total-loss update. Selecting labeled batches changes which observations train the high-level models as well as which actions train the decoder. Report this effect instead of attributing it to decoder selection.

If joint selection helps but decoder-only selection does not, add a mixed-batch control: high-level/action-free losses always sample the same fixed observation pool, while only the low-level action loss uses the selected labels. This separates observation replay effects from action-label acquisition.

Implementation caution: `--freeze_at=0` selects the stop-gradient low-actor loss, but the shared Adam optimizer restores moments from pretraining. Zero gradients alone need not imply zero parameter updates when moments are nonzero. Verify parameter invariance explicitly, or mask updates/use a fresh decoder-only optimizer. This is a code-level risk identified by inspection, not a measured drift result.

Evaluate final goal success and local subgoal execution from matched states, using common evaluation starts and enough episodes to reduce evaluation noise. Test stronger/state-conditioned decoding before attributing failure to the planner. A full-label decoder that fails to improve success does not by itself prove the high level is the bottleneck: representation aliasing, optimization, or both may remain.

### Phase B: provenance before sophisticated acquisition

Add antmaze explore labels and cube noisy labels at the same two budgets and both finetuning regimes. Then expand to stitch, different layouts, and separately accounted babbling only if the initial contrasts are informative. For fixed-backbone comparisons, hold action-free observation exposure constant across label-source arms. Include all candidate source observations as action-free data only in a separately matched protocol.

Measure raw/state-conditioned action prediction, intention coverage, local execution, and final success. Use held-out sources to assess whether coverage or uncertainty forecasts transfer. A performance loss does not refute an invariance claim conditional on coverage unless that condition is actually met.

### Decision branches

| Observation | Next step |
|---|---|
| More labels materially improve decoder-only success or execution, and simple selection improves at fixed budget | Develop and compare the path-aware acquisition prototype. |
| Same-source random labels saturate, but alternative sources expose a grounding gap | Focus on source compatibility and transfer diagnostics; acquisition becomes secondary. |
| Selection gains occur only with joint updates | Test the fixed observation-replay control; do not claim action-label efficiency yet. |
| Full-label and stronger decoders give good local execution but poor final success | Audit high-level goal selection, critic calibration, and trajectory composition. Stop the acquisition study; this diagnosis is not automatically a novel paper. |
| Local execution remains poor even with full labels | Audit intention sufficiency, decoder optimization, and action ambiguity before redesigning the planner. |
| No meaningful headroom or provenance gap | Stop both proposed supervision directions for this benchmark; retain the temporal-scale analysis for the TMLR revision. Do not pivot automatically to stochasticity without its own diagnostic evidence. |

As an operational screening threshold, predefine a practically useful gain (for example, five absolute success points) and examine paired uncertainty across decoder seeds, masks, and backbone seeds. The threshold is a research-resource decision, not a universal significance criterion. Two-seed historical spreads do not establish the detectable effect of a paired experiment; intervals that remain wide are inconclusive, not evidence of no headroom.

Keep observation access, action-label counts, validation supervision, and compute matched. Use a predefined training-goal distribution for acquisition and held-out evaluation goals. Count labels used for model selection or calibration. Simulator rollouts used to diagnose executability must remain evaluation-only unless the method explicitly changes to an interactive setting.

Use multiple label masks as well as training seeds: variation in which actions are revealed is part of the problem, not merely a nuisance in evaluation. Report uncertainty across these sources of variation rather than interpreting the earlier two-seed results as definitive.

### Feasibility arithmetic

Existing clean pretraining checkpoints at 900,000 steps are present for both seeds on antmaze-large, cube-double, and scene. A 10,000-step finetune is 1/90 of the pretraining update count, although steps need not have equal cost. Extra backbone seeds would require additional pretraining.

Read from the saved stage1_e0 clean QSIA `train.csv` files, `time/total_time` at step 10,000 is approximately:

| Task | Seed 0 | Seed 1 |
|---|---:|---:|
| AntMaze-large | 30.2 minutes | 37.1 minutes |
| Cube-double | 18.3 minutes | 20.3 minutes |
| Scene | 25.8 minutes | 24.3 minutes |

These are elapsed process times under the historical launch conditions, including earlier evaluations but excluding the final evaluation and subsequent probes. They are not isolated GPU-time measurements or benchmarks of decoder-only training. Compilation, evaluation, source preparation, and concurrent contention affect new runs.

- Phase A screen: 2 tasks x (2 low budgets + 1 full-label reference) x 2 update regimes x 3 paired decoder/mask repetitions = **36 finetunes**, or 360,000 updates. Distribute the screen across the two existing backbone seeds and report that limitation; the repetitions are not three independent pretrained models.
- Phase B: 2 tasks x 1 additional source x 2 budgets x 2 regimes x 3 repetitions = **24 additional finetunes**. Reuse the same-source arms. Total initial screen: **60 runs**, before any targeted follow-ups.
- Only after a positive gate: 2 tasks x 2 budgets x 4 selectors x 2 regimes x 3 repetitions = **96 runs** for a focused acquisition comparison; reuse compatible random arms. Add the remaining baselines only after mechanism evidence.

Using the historical 18–37 minute range, 36 runs sum to roughly 11–22 process-hours before final evaluation; 60 sum to 18–37 process-hours. Parallel completion can be much shorter, but do not divide blindly by the number of workers. Benchmark a small batch on the actual machine first. No jobs were launched for this revision.

### Intended paper thesis

> When action-free trajectories and action supervision come from different sources, which missing or incompatible control information limits executable goal-reaching, and can it be diagnosed and repaired efficiently?

This is a candidate question, not an established contribution. If route-aware selection is supported by the pilots, the narrower thesis about strategically placed labels becomes appropriate. Publication strength depends on a demonstrated mechanism and a distinction from the cited prior work, not on an automatic promise that either outcome yields a paper.
