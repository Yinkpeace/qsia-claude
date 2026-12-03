# Counterfactual Reasoning and Counterfactual Data Augmentation in RL / IL (offline, goal-conditioned, hierarchical, action-free), 2020-2026

Scope note: today is 2026-11-27. Items marked **[RECENT]** were posted on or after 2026-05-27, the last 6 months. Items marked **[snippet-only]** were confirmed to exist at the given arXiv ID through search results, but I did not read the abstract or full text. Items marked **[from memory, unverified]** were not checked in this session.

Mapping to QSIA follow-ups: (a) counterfactual swap consistency of intentions, (b) counterfactual subgoals with realizability checks, (c) counterfactual embodiment (human video to robot).

## Q1. CoDA / MoCoDA / CAIAC / causal influence detection: factored swaps and their assumptions

### Takeaway
The CoDA family of methods all depend on a known, fixed factorization of the state into entities or objects, and on a local causal structure (a mask) that is either learned or estimated. CAIAC weakens this so that only "action influence" must be detected, not the full local graph. All of them report that counterfactual-only data hurts, so real data must be mixed in. All of them accept some fraction of infeasible samples. This maps closely onto QSIA follow-up (a), but QSIA works in a learned latent space with no given factorization. That is the main assumption gap.

### Cited Findings
- **CoDA (Pitis, Creager, Garg, NeurIPS 2020).** CoDA swaps causally independent subcomponents of observed transitions to create new transitions, using locally factored dynamics. It works only when the local graphs have non-overlapping parent sets, and it gives no control over the parent distribution. — [arXiv 2007.02863](https://arxiv.org/abs/2007.02863); limitation as stated in [MoCoDA arXiv 2210.11287](https://arxiv.org/abs/2210.11287)
- CoDA "uses the attention weights of a transformer model to estimate the local causal structure". The CAIAC authors call this heuristic and argue that attention "[is] not able to recover the correct causal graph" in high-dimensional settings, which produces infeasible counterfactuals. — [CAIAC arXiv 2405.18917](https://arxiv.org/abs/2405.18917)
- **MoCoDA (Pitis, Creager, Mandlekar, Garg, NeurIPS 2022).** MoCoDA trains a locally factored dynamics model and applies it to an augmented ("parent") distribution of states and actions to generate counterfactual transitions. Its theory claims that (1) known local structure gives an exponential reduction in the sample complexity of fitting the dynamics model, and (2) a locally factored model provably generalizes OOD to unseen state-action pairs. It is used to train an offline RL agent on an OOD manipulation task where standard offline RL fails. The key assumption is that the local structure is known or given. — [arXiv 2210.11287](https://arxiv.org/abs/2210.11287)
- **Causal Influence Detection, CAI (Seitzer, Schölkopf, Martius, NeurIPS 2021).** CAI is a situation-dependent causal influence measure based on conditional mutual information, I(S'_j; A | S=s). It is used as an exploration bonus, for active action selection, and for prioritized replay, with large gains in data efficiency on manipulation. It assumes full observability and a state that is already factored into causal variables. The authors note that deep networks sometimes struggle to learn the action-entity relationship. — [arXiv 2106.03443](https://arxiv.org/abs/2106.03443)
- **CAIAC (Armengol Urpí, Bagatella, Vlastelica, Martius, ICML 2024).** CAIAC swaps the action-unaffected (uncontrollable) entities between independent trajectories in a fixed offline dataset, with no model rollouts. Its assumptions:
  - "a known and fixed state-space factorization" into N entities;
  - sparse entity-entity interactions, so object-object edges are ignored;
  - the uncontrollable set is the entities with CAI score at or below a threshold θ, where CAI is estimated with a learned Gaussian transition model and K=64 uniformly sampled actions. — [arXiv 2405.18917](https://arxiv.org/abs/2405.18917)
- CAIAC results and lessons:
  - Gains appear under OOD initial configurations and in low-data regimes.
  - On Franka-Kitchen goal-conditioned skill learning (LMP), CAIAC scores 0.81 on kettle and 0.75 on microwave, against 0.18 and 0.07 for CoDA.
  - It is also tested in goal-conditioned offline RL: TD3+HER on Fetch-Push with 2 cubes, and TD3+BC on Fetch-Pick&Lift with 4 cubes.
  - Training on counterfactual data only hurts: "This hard ablation shows the need for real data during training to avoid induced selection bias."
  - The authors skip an extra influence check and "accept creating a small fraction of potentially infeasible transitions."
  - Tasks that need object-object interactions are not covered. — [arXiv 2405.18917](https://arxiv.org/abs/2405.18917)
- CAIAC explicitly invokes Pearl's third rung and defines a counterfactual as P(Y | do(X=x), U=u). It then simplifies: "Assuming no unobserved exogenous variables, we may obtain counterfactuals." — [arXiv 2405.18917](https://arxiv.org/abs/2405.18917)
- **NCII / HInt (Chuck, Feng, Qi, Shi, Agarwal, Zhang, Niekum, ICLR 2025).** NCII defines an interaction as a "null counterfactual": the cause object interacts with the target if removing the cause would change the target's transition. It is computed by a "nulling" operation on a learned dynamics model. HInt uses the inferred interactions to filter hindsight relabeling in GCRL, so that trajectories that never touch the block are not rewarded. HInt reports up to 4x better sample efficiency on Robosuite, Robot Air Hockey and Franka Kitchen. — [arXiv 2505.03172](https://arxiv.org/abs/2505.03172)
- **CIP (Sun, Wang, Huang, Lu, Feng, Sun, Zhang, ICLR 2025).** CIP performs counterfactual data augmentation driven by state-reward causal structure, with no extra environment interaction, and adds a causal action empowerment term. — [ICLR 2025 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/baa41b7368408670c6a14e06a04420d9-Paper-Conference.pdf) (I did not find an arXiv link in this session, so the arXiv ID is unverified.)
- **Background survey.** Counterfactual data augmentation "uses a causal model to imitate the environment and generate data that is unobserved in the real world." — [Causal RL survey arXiv 2307.01452](https://arxiv.org/abs/2307.01452)
- **Possibly relevant, [snippet-only]:**
  - Counterfactual Influence in Markov Decision Processes — [arXiv 2402.08514](https://arxiv.org/abs/2402.08514)
  - **[RECENT]** Robust Counterfactuals for MDPs under Statistical and Causal Uncertainties — [arXiv 2610.20210](https://arxiv.org/abs/2610.20210)
  - **[RECENT]** AD-WM: Action-Discriminative World Models for Counterfactual MPC — [arXiv 2609.30264](https://arxiv.org/abs/2609.30264)

### Inferences
- QSIA's swap (a), which applies z from trajectory A to a state from trajectory B, is closest to CAIAC's "swap the uncontrollable part" operation, turned around. CAIAC holds the controllable part fixed and swaps the exogenous part. QSIA would swap the controllable intention and require the exogenous prediction to be invariant. Either way, a test of controllability is needed: a CAI-like conditional mutual information I(Δs; z | s), computed from the latent forward model, could play the role of CAI.
- The lessons from CoDA, MoCoDA and CAIAC carry over to QSIA:
  - Mix real and counterfactual data; using only counterfactual data adds selection bias.
  - Infeasible swaps are tolerable at a small rate.
  - Attention-based mask estimation is unreliable; prefer an explicit measure of influence.
- QSIA has no known entity factorization. The closest substitute in prior work is entity-centric representations, such as the Deep Latent Particles used in Haramati et al. (Q2). Otherwise QSIA must argue that the controllable/exogenous split is identified by the latent forward-dynamics objective. Q4 below shows that this is not guaranteed.

### Gaps
- I did not verify whether MoCoDA or CAIAC have been evaluated on OGBench. I found no evidence that they have.
- I found no paper that does CoDA-style swaps in a learned, non-factored latent action or intention space using action-free data.
- I did not check the CIP arXiv ID or the details of the UCF (Unified Causal Transformer) OpenReview paper, whose venue and year are unknown.

## Q2. Counterfactual / hindsight relabeling and generative subgoal proposals in offline GCRL and hierarchical RL

### Takeaway
There are two lines of work. Relabeling and augmentation methods (HER-style, interaction-filtered HInt, model-based MGDA, GOPlan) create goal or transition data the agent never saw. Generative subgoal methods (Diffusion Subgoal Planning, factored subgoal diffusion, uncertainty-guided diffusion subgoals) propose subgoals that may never appear in the data. Recent work disagrees about whether to filter generated subgoals with a value function:
- DSP (Sept 2026) explicitly removes value guidance, arguing that it amplifies errors over long horizons.
- Haramati et al. (ICLR 2026) keep value-based selective generation.

### Cited Findings
- **[RECENT] Diffusion Subgoal Planning, DSP (Zhang, Cheng, Chen, Wang; arXiv v1 28 Sep 2026, v2 20 Oct 2026; NeurIPS 2026 poster).** DSP uses a diffusion/flow subgoal generator with conditional and unconditional flows, and classifier-free guidance biases sampling toward the goal. It argues that value-based subgoal selection causes "horizon-dependent noise amplification and brittle long-horizon planning". It removes "explicit value-based guidance from high-level planning", and it claims to generate "reachable and goal-directed subgoals". The abstract describes no separate reachability check, so reachability is attributed to the generative model itself. It reports the strongest results in mazes. The abstract does not name OGBench. — [arXiv 2609.34575](https://arxiv.org/abs/2609.34575); [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/150829)
  - Verification note: the ID 2609.34575 given in the brief does resolve to this paper.
- **Hierarchical Entity-centric RL with Factored Subgoal Diffusion, HECRL (Haramati, Qi, Daniel, Zhang, Tamar, Konidaris; ICLR 2026; arXiv Feb 2026).**
  - Method: the low level is a value-based goal-conditioned agent. The high level is a conditional diffusion model that generates factored subgoals, each changing only a few entities. The two are trained independently and composed post hoc through "selective subgoal generation based on the value function".
  - Claims: HIQL does not encourage sparse subgoals, and diffusion is "crucial for producing high-quality subgoals that correspond to valid states".
  - Results: over 150% higher success on the hardest image-based task. Subgoals modify about 1 object, versus about 3 for baselines. It uses about 3M transitions, versus up to 1B for non-factored approaches (project page).
  - The brief's "(Brown)" refers to this paper: Konidaris is at Brown. The first author is Haramati. — [arXiv 2602.02722](https://arxiv.org/abs/2602.02722); [project page](https://sites.google.com/view/hecrl)
- **HIQL (Park et al., NeurIPS 2023).** HIQL is a hierarchical method with a high-level policy that outputs latent subgoal representations, learned from a single goal-conditioned value function. — [arXiv 2307.11949](https://arxiv.org/abs/2307.11949) **[from memory, unverified in this session]**
- **Hierarchical RL with Uncertainty-Guided Diffusional Subgoals.** It uses diffusion subgoals with uncertainty guidance, which is relevant to realizability. — [arXiv 2505.21750](https://arxiv.org/abs/2505.21750) **[snippet-only]**
- **GOPlan (ICLR 2025).** GOPlan is model-based offline GCRL with a pretraining stage and a model-based "reanalysis" stage. It claims better handling of small data budgets and generalization to OOD goals. — [arXiv 2310.20025](https://arxiv.org/abs/2310.20025)
- **MGDA (Model-based Goal Data Augmentation for offline goal-conditioned weighted supervised learning).** MGDA uses a learned model as a filter: a candidate state is accepted only if the model's one-step prediction from it reaches the goal. A reviewer noted that the correctness of this reachability filter is not verified. — [arXiv 2412.11410](https://arxiv.org/abs/2412.11410) (reviewer remark via [Pith review page](https://pith.science/paper/2412.11410), a secondary aggregator)
- **Stitching sub-trajectories with a conditional diffusion model for offline GCRL.** — [arXiv 2402.07226](https://arxiv.org/abs/2402.07226) **[snippet-only]**
- **ASTRO: Adaptive Stitching via Dynamics-Guided Trajectory Rollouts.** — [arXiv 2511.23442](https://arxiv.org/abs/2511.23442) **[snippet-only]**
- **[RECENT] Hierarchical World Models with Implicit Dynamics.** — [arXiv 2610.42146](https://arxiv.org/abs/2610.42146) **[snippet-only]**
- **GoFAR (Ma et al.).** GoFAR argues that hindsight relabeling suffers from hindsight bias in stochastic environments, because achieved goals may be reached through noise. It proposes a relabeling-free f-advantage regression. — [arXiv 2206.03023](https://arxiv.org/abs/2206.03023)
- **HInt (Q1).** HInt is a relabeling method guided by counterfactual interactions, and it shows that naive HER fails on object-centric tasks. — [arXiv 2505.03172](https://arxiv.org/abs/2505.03172)

### Inferences
- QSIA's high-level flow policy with a SARSA-critic filter sits between DSP, which drops value guidance, and HECRL, which keeps value-based selection. DSP's argument against value filtering is a natural reviewer objection to QSIA. QSIA has two answers:
  - The SARSA critic is in-distribution, so its errors should be smaller than those of an optimal-value critic.
  - Filtering with a critic is different from guiding the generator with a critic.
  QSIA could run the DSP-style ablation: CFG only, versus filter only, versus both.
- For counterfactual subgoals (b), the closest precedents are HECRL, which produces novel factored subgoals checked for validity, and MGDA, which has a model-based reachability filter. Both suggest that a generator plus a filter is the norm. MGDA's unverified filter is a warning: the realizability check itself needs validation, for example on held-out reachable/unreachable pairs.

### Gaps
- I did not read the full text of DSP, so its benchmarks (OGBench or not), baselines (HIQL?) and any conservatism mechanism are unverified.
- I found no paper that scores counterfactual subgoals with an action-free critic specifically.

## Q3. Counterfactual world models / video prediction, and counterfactual embodiment (human video to robot)

### Takeaway
"Counterfactual world model" usually means an intervention-conditioned predictor that perturbs an input and reads out the effect: Bear et al.'s CWM does this in vision, and CWMDT does it in video diffusion. It rarely means a Pearl level-3 abduction. Counterfactual embodiment (c) in practice means swapping the embodiment at the pixel level, for example inpainting the human and rendering a robot (Phantom, H2R, Masquerade, EmbodiSwap). None of these frames the problem as "what would a robot do to achieve the same effect".

### Cited Findings
- **Counterfactual World Modeling, CWM (Bear et al., 2023).** CWM is a unified, unsupervised, promptable visual foundation model. It compares predictions on real inputs with predictions on slightly modified "counterfactual" inputs to read out keypoints, flow, occlusion, segments and depth. — [arXiv 2306.01828](https://arxiv.org/abs/2306.01828)
- **Understanding Physical Dynamics with CWM (Venkatesh et al., ECCV 2024).** Uses CWM-extracted structure and reports state of the art on Physion. — [arXiv 2312.06721](https://arxiv.org/abs/2312.06721)
- **CWMDT (Shen, Maksutova, Li, Unberath; v1 Nov 2025, v2 Nov 2026).**
  - Method: builds structured-text digital twins of scenes, uses an LLM to propagate an intervention over time, then conditions a video diffusion model on the result.
  - Definition: counterfactual models "take interventions as explicit inputs", for example "what would happen if this object was removed?"
  - It does not cite Pearl's hierarchy and does not name robotics. — [arXiv 2511.17481](https://arxiv.org/abs/2511.17481)
- **World Modeling with Probabilistic Structure Integration.** It states that it does not draw a bright line between p(y|X=x) and p(y|do(x)), and instead allows "a spectrum of intervention types". — [arXiv 2509.09737](https://arxiv.org/abs/2509.09737) **[snippet-only]**
- **[RECENT] Learning Counterfactual World Models for Embodied Reasoning under Partial Observability (NeurIPS 2026).** — [arXiv 2609.05834](https://arxiv.org/abs/2609.05834) **[snippet-only]**
- **[RECENT] Low-Rank Dynamics-Effective Latent Carriers for Counterfactual Rollout in Learned World Models.** — [arXiv 2608.15156](https://arxiv.org/abs/2608.15156) **[snippet-only]**
- **Phantom.** Phantom trains robot policies from human video only. It estimates hand pose, converts it to a robot action, inpaints out the hand, and overlays a virtual robot. — [arXiv 2503.00779](https://arxiv.org/abs/2503.00779)
- **H2R.** H2R uses SAM for hand segmentation and LaMa inpainting, then renders a robot, applied to Ego4D and SSv2 for robot pretraining. — [arXiv 2505.11920](https://arxiv.org/abs/2505.11920)
- **Masquerade.** Masquerade estimates 3D hand pose, inpaints the arms, and renders a bimanual robot that tracks the end-effector trajectories. Its ablations show performance scaling logarithmically with the amount of edited human video. — [arXiv 2508.09976](https://arxiv.org/abs/2508.09976)
- **EmbodiSwap.** EmbodiSwap swaps the human embodiment for a robot in in-the-wild egocentric video, then does zero-shot imitation with a V-JEPA-based policy. — [arXiv 2510.03706](https://arxiv.org/abs/2510.03706)

### Inferences
- The embodiment-swap papers fix the motion: the robot copies the hand trajectory. They do not answer the counterfactual QSIA wants, "what robot action achieves the same effect". QSIA's version is closer to transferring the effect, z = controllable effect, with embodiment-specific decoding. This seems to be an open niche. However, it inherits the Q4 problem: intentions learned from human video may mix exogenous and embodiment-specific factors.
- Reviewers will likely treat CWM and CWMDT-style "counterfactual" as interventional (rung 2). QSIA should present (c) the same way unless it performs abduction of exogenous noise from the observed human trajectory.

### Gaps
- I found no paper that learns embodiment-agnostic effect latents from human video and decodes them to robot actions with a small labeled robot set, framed as counterfactual embodiment. This gap is not confirmed exhaustively, since I ran only one search on it.
- I did not read the abstracts of 2609.05834 and 2608.15156.

## Q4. Realizability / reachability checks for generated subgoals or latents, and controllable vs exogenous latents

### Takeaway
Several kinds of realizability control exist, but few are validated:
- temporal-distance or quasimetric representations, used for graph edges and subgoal spacing (GAS, SAGAS, TMD);
- one-step reachability filters from a model (MGDA);
- value-based selective generation (HECRL);
- uncertainty guidance (2505.21750);
- generator-only reachability (DSP).

For action-free latent intentions, recent theory and experiments show that reconstruction-trained latent actions absorb exogenous noise unless some action supervision or an endogenous representation is used. This directly supports a swap-consistency objective for QSIA (a).

### Cited Findings
- **Graph-Assisted Stitching, GAS.** GAS clusters states in a Temporal Distance Representation space, adds an edge when the TDR distance is below a threshold, and selects subgoals by shortest path. The low-level policy uses subgoals at a fixed temporal distance. — [arXiv 2506.07744](https://arxiv.org/abs/2506.07744)
- **SAGAS.** SAGAS builds a latent reachability graph from temporal-distance representations for temporal-logic tasks. — [arXiv 2512.00775](https://arxiv.org/abs/2512.00775)
- **Offline GCRL with Quasimetric Representations, Temporal Metric Distillation.** The quasimetric architecture supports stitching. — [arXiv 2509.20478](https://arxiv.org/abs/2509.20478) **[snippet-only]**
- **[RECENT] PathBridger.** PathBridger builds a state-space bridge to an intermediate endpoint and decodes it into an executable action chunk with an inverse dynamics model. — [arXiv 2608.29061](https://arxiv.org/abs/2608.29061) **[snippet-only]**
- **MGDA (Q2).** One-step model reachability filter, whose correctness is not verified. — [arXiv 2412.11410](https://arxiv.org/abs/2412.11410)
- **Latent Action Learning Requires Supervision in the Presence of Distractors (Nikulin et al.).**
  - LAPO-style latent actions fail with distractors.
  - LAOM improves the latent-action linear probe by 8x.
  - Ground-truth action supervision on as little as 2.5% of the data during latent-action training improves downstream performance by 4.2x on average. — [arXiv 2502.00379](https://arxiv.org/abs/2502.00379)
- **What Do Latent Action Models Actually Learn? (Zhang et al., NeurIPS 2025).** A linear LAM reduces to PCA on a mixture of controllable changes and exogenous noise. An action-prediction head makes the LAM prioritize controllable changes. — [arXiv 2506.15691](https://arxiv.org/abs/2506.15691)
- **[RECENT, v4 16 Nov 2026] Why Latent Actions Fail, and How to Prevent It (Lee, Cho, Zhao, Lee; v1 13 May 2026).**
  - Under an Exogenous Block MDP, minimizing reconstruction gives latent actions that encode exogenous information from future observations.
  - Learning in an endogenous-focused representation space reduces this.
  - Action supervision and similar auxiliary objectives "provably encourage latent actions to be consistent across exogenous states."
  - The abstract does not mention swap or counterfactual objectives. — [arXiv 2605.20223](https://arxiv.org/abs/2605.20223)

### Inferences
- QSIA's swap consistency (a) is essentially a self-supervised way to enforce the "consistency across exogenous states" property that Lee et al. obtain from action supervision. That gives a clean theoretical anchor and a natural baseline: compare swap consistency against action supervision on QSIA's small labeled set, which matches Nikulin's 2.5% regime.
- For (b), a practical realizability stack combines the checks surveyed above:
  1. temporal-distance or quasimetric bound from the current state;
  2. density or ensemble uncertainty of the subgoal under the action-free dynamics;
  3. in-distribution SARSA value.

  The cited papers each use one of these, not all three.

### Gaps
- I found no paper that evaluates false-accept or false-reject rates of reachability filters against ground-truth reachability. This looks like an open evaluation gap.
- I have not verified whether any OGBench paper uses explicit uncertainty penalties on generated subgoals.

## Q5. How the term "counterfactual" is used (Pearl rung 3 vs interventional) and likely reviewer criticism

### Takeaway
Most RL "counterfactual augmentation" papers are rung-2 or "rung-2.5". CAIAC cites rung 3 but then assumes no unobserved exogenous variables. CWM, CWMDT and NCII use "counterfactual" for interventions on inputs or models. True rung-3 work in RL infers the exogenous noise (abduction), for example with Gumbel-max SCMs. I found no published reviewer-facing critique that singles out RL augmentation papers for misusing the term, but the conceptual objection is well known.

### Cited Findings
- CAIAC defines a counterfactual as P(Y | do(X=x), U=u), then assumes no unobserved exogenous variables. — [arXiv 2405.18917](https://arxiv.org/abs/2405.18917)
- CWMDT defines counterfactual world models as models taking "interventions as explicit inputs", with no reference to Pearl's hierarchy. — [arXiv 2511.17481](https://arxiv.org/abs/2511.17481)
- NCII defines a "null counterfactual": remove the cause object in a learned model and check whether the target's transition changes. This is an intervention on a model. — [arXiv 2505.03172](https://arxiv.org/abs/2505.03172)
- **Learning Generalized Gumbel-max Causal Mechanisms.** A line of work on Gumbel-max and related structural causal mechanisms used for rung-3 counterfactuals in MDPs. — [arXiv 2111.06888](https://arxiv.org/abs/2111.06888) **[snippet-only]**
  - Original Gumbel-max SCM for MDPs, Oberst & Sontag 2019: [arXiv 1905.05824](https://arxiv.org/abs/1905.05824) **[from memory, unverified]**
- **Multiteam semantics for interventionist counterfactuals.** Reports Maudlin's critique that the rung-2/rung-3 distinction "does not seem to be justified", because interventions already involve counterfactual reasoning. It also notes the counter-point that simple rung-2 counterfactuals are computable from observational data plus the graph. — [arXiv 2305.02613](https://arxiv.org/abs/2305.02613)
- **[RECENT] Towards Realistic Models of Change: A Causal Perspective on Decision-Making and Dynamical Systems.** Places RL on the interventional row and states that no experiment suffices to answer counterfactual questions. — [arXiv 2610.28803](https://arxiv.org/abs/2610.28803) **[snippet-only]**
- **Judea Pearl, in an interview reported by a secondary blog source.** He says RL trains machines on interventions and cannot infer anything about moves not tried. — [acalytica blog](https://acalytica.com/judea-pearl-llms/) (secondary, low reliability)

### Inferences
QSIA's three uses map onto Pearl's levels as follows:

| QSIA use | What it is | Pearl level |
|---|---|---|
| (a) swap consistency | Keep the exogenous part of trajectory B, which is abducted from B's observed state and next state, and intervene with z from trajectory A | Arguably rung 3, if the exogenous component is explicitly inferred from B's transition; otherwise rung 2 |
| (b) counterfactual subgoals | Subgoals never reached in the data | Rung 2 (interventional or out-of-support generation) |
| (c) counterfactual embodiment | Robot action for a human-achieved effect | Rung 3 only if it conditions on the specific human episode's exogenous context |

- Recommended wording for (b): call these "unobserved" or "out-of-data" subgoals, or "interventional", rather than counterfactual.
- Being explicit about these mappings preempts the standard reviewer objection.

### Gaps
- I found no OpenReview review text that explicitly criticizes CoDA, CAIAC or related papers for misusing "counterfactual". This is not searched exhaustively.
- I did not verify the reliability of the Pearl interview quote, since it comes from a secondary blog.
