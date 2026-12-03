# Latent Action Models from Action-Free Data: Methods, Failure Modes, Fixes (2022-2026)

Compiled 2026-11-27. Verification legend:
- **[V]**: the arXiv abstract or HTML page was fetched and read this session.
- **[S]**: the paper's existence and one-line content come from search-result snippets only. The full text was not read.
- **[M]**: from model memory. The arXiv ID was not re-checked this session, so verify it before citing.
- **(NEW)**: first posted within the last 6 months (since about 2026-05-27).

## Q1. Key methods and their objectives

### Takeaway
Nearly all LAMs use an IDM->latent->FDM bottleneck. The variants are VQ plus pixel reconstruction (LAPO, Genie, LAPA/LAQ), continuous latent-space prediction (LAOM, QSIA-like), and contrastive or representation-alignment objectives (ConLA, Olaf-World). Methods from 2025-2026 increasingly add a small amount of action-label supervision, or structural priors such as masks, geometry, language or algebraic consistency.

### Cited Findings
**Foundational and distractor-focused work**
- **LAPO** (Schmidt & Jiang, ICLR 2024). An IDM infers a latent from (o_t, o_{t+1}), the latent is VQ-quantized, and an FDM reconstructs o_{t+1} in pixel space. Latent-policy BC is followed by decoding with a few labels. LAOM describes this baseline as IDM+FDM with a VQ-VAE and pixel reconstruction. [M: arXiv 2312.10812]; description [V] via [LAOM](https://arxiv.org/abs/2502.00379).
- **LAOM** (Nikulin et al., "Latent Action Learning Requires Supervision in the Presence of Distractors", ICML 2025). [V] [arXiv 2502.00379](https://arxiv.org/abs/2502.00379)
  - Design changes from LAPO: no quantization, no pixel reconstruction, a multi-step IDM (k sampled from 1 to 10), latent-space next-observation prediction with a temporal-consistency loss, and MLP IDM and FDM.
  - Latent dimension raised from 128 to 8192, with shift, rotation and perspective augmentations.
  - LAOM+supervision adds a linear head that predicts ground-truth actions from about 2.5% labeled data during LAM training.
- **Object-Centric Latent Action Learning** (Klepach et al.). Introduces LAPO-slots and LAPO-masks. Object-centric representations "significantly mitigate the impact of distractors." [S] [arXiv 2502.09680](https://arxiv.org/abs/2502.09680)
- **MaskLAM** ("Segment to Focus", Fechner et al., Feb 2026). [V] [arXiv 2602.02259](https://arxiv.org/abs/2602.02259)
  - Restricts the reconstruction loss to agent pixels using SAM masks. Uses no action labels in pre-training.
  - Reports up to 3.51x lower normalized linear-probe MSE and up to 4.97x higher return than LAPO, narrowing the gap to LAOM-Labels.

**Video world models and VLA-scale LAMs**
- **Genie** (Bruce et al., 2024): spatiotemporal VQ LAM for a generative interactive world model. [M: arXiv 2402.15391]
- **LAPA** (Ye et al.): Latent Action Pretraining. "LAQ" is its VQ latent action quantization stage. [M: arXiv 2410.11758]
- **UniVLA** (Bu et al., 2025): task-centric latent actions that suppress task-irrelevant dynamics, using DINO features and language conditioning. [M: arXiv 2505.06111]. The survey lists it under "task-centric latent actions to suppress distractors" [V] [2604.04974](https://arxiv.org/abs/2604.04974).
- **Moto** [M: arXiv 2412.04445], **IGOR** [M: arXiv 2411.00785], **villa-X** [M: arXiv 2507.23682], **AdaWorld** [M: arXiv 2503.18938] and **CLAM** (continuous LAM that co-trains the action decoder with a few labels) [M: arXiv 2505.04999]. None were re-checked this session.

**2026 methods, mostly NEW**
- **ConLA**: contrastive latent action learning from human videos. Uses action-category and temporal priors to separate latent actions from visual noise. [S] [arXiv 2602.00557](https://arxiv.org/abs/2602.00557)
- **Olaf-World** (Jiang et al., ICML 2026). Seq∆-REPA anchors integrated latent actions to temporal feature differences of a frozen SSL video encoder. The motivation is that per-clip objectives leave latents without a shared coordinate frame across contexts. [V] [arXiv 2602.10104](https://arxiv.org/abs/2602.10104)
- **ALAM** (NEURIPS 2026). Uses frame triplets with reconstruction plus composition (additivity) and reversal consistency. MetaWorld MT50 rises from 47.9% to 85.0% and LIBERO from 94.2% to 98.1%. [V] [arXiv 2605.10819](https://arxiv.org/abs/2605.10819) (NEW)
- **CLAW** (Jun 2026). Diffusion world model with continuous latents and adversarial regularization "to prevent the latent from encoding future observations". [V] [arXiv 2606.04130](https://arxiv.org/abs/2606.04130) (NEW)
- **FlexLAM**: addresses the bottleneck trade-off and evaluates round-trip transfer. [S] [arXiv 2606.19408](https://arxiv.org/abs/2606.19408) (NEW)
- **OTF-LAM** ("Latent Actions from Factorized Transition Effects under Agent Ambiguity", Nam ... Balestriero). Targets a state-conditioned compositional summary of transition effects using a codebook of local primitives. [V] [arXiv 2606.30544](https://arxiv.org/abs/2606.30544) (NEW)
- **WALA**: semantic-geometric LAM co-trained with labeled robot demos plus action-free video. Reports RoboTwin 92.33% and RoboCasa-GR1 75.2%. [V] [arXiv 2607.11397](https://arxiv.org/abs/2607.11397) (NEW)
- **GALA**: adds 3D end-effector geometric motion to image latents. [S] [arXiv 2609.21948](https://arxiv.org/abs/2609.21948) (NEW)
- **OneLA**: continuous latents through a shared orthogonal dictionary, with adapters that map native controls in. [V] [arXiv 2610.20160](https://arxiv.org/abs/2610.20160) (NEW)
- **Skeleton-Grounded LAM** [S] [arXiv 2610.31474](https://arxiv.org/abs/2610.31474) (NEW).
- **DreamX**: a video diffusion model used as the latent action learner. [S] [arXiv 2611.05377](https://arxiv.org/abs/2611.05377) (NEW)
- **SALA**: aligns human and robot latents, with language as relational supervision. [S] [arXiv 2611.17110](https://arxiv.org/abs/2611.17110) (NEW)
- **SurgTransfer** [S] [arXiv 2611.05443](https://arxiv.org/abs/2611.05443) and **Co-Evolving Latent Action World Models** [S] [arXiv 2510.26433](https://arxiv.org/abs/2510.26433).

**Survey**
- Zheng et al., "From Video to Control" (Apr 2026, v3 June 2026). [V] [arXiv 2604.04974](https://arxiv.org/abs/2604.04974)
  - Its taxonomy has three families: direct video-action, latent-action, and explicit visual interfaces.
  - Table 1 lists CLASP, FICC, LAPO, Genie, LAPA and UniVLA.

### Inferences
- QSIA's latent forward-dynamics loss with continuous z (no VQ, no pixels) is closest to LAOM-style objectives. LAOM's evidence that such latents absorb distractor content applies directly to QSIA.

### Gaps
- Authors, objectives and label usage for ConLA, GALA, SALA, DreamX, FlexLAM and the Skeleton-Grounded LAM were not read in full.
- IDs marked [M] were not re-verified.

## Q2. Documented failure modes, evidence, and fixes

### Takeaway
There is strong evidence for four failure modes:
- **Distractors and exogenous motion** (background video, camera shake, color changes) get absorbed into latents.
- **Future-frame leakage or shortcut**: the latent encodes o_{t+1} content.
- **Cross-context misalignment and entanglement**.
- **Non-realizability and merging of controls** under policy optimization.

The fixes so far are small label supervision, masks, object-centric slots, endogenous-focused representations, adversarial anti-leakage terms, frozen-feature anchoring, and grounding to observed transitions.

### Cited Findings
**Distractors**
- LAOM reports that LAPO "struggles" with distractors and is beaten by simple BC and IDM baselines. [V] [LAOM](https://arxiv.org/abs/2502.00379)
  - Decoder reconstructions show that the latents encode background video, so latent action learning does not give a minimal control state.
  - Quantization hurts even without distractors.
  - LAOM gives about 8x better probe quality. Adding about 2.5% labels gives about 4.2x more downstream performance (the paper's intro says 4.3x, an internal inconsistency) and reaches 0.44 normalized, about half of full-label BC.
  - Shrinking the latent from 8192 to 64 costs 16% with supervision versus 63% without.
  - The authors tuned hyperparameters with ground-truth actions, which is a stated limitation.
- MaskLAM reports that the reconstruction objective fails under action-correlated distractors (dynamic backgrounds, camera shake) because the latents "encode exogenous motion". Baseline latents collapse into entangled fragments. [V] [arXiv 2602.02259](https://arxiv.org/abs/2602.02259)

**Theory of exogenous leakage**
- "Why Latent Actions Fail, and How to Prevent It" (Lee, Cho, Zhao, Lee; May 2026, v4 Nov 2026). [V] [arXiv 2605.20223](https://arxiv.org/abs/2605.20223) (NEW)
  - Extends a linear LAM to explicitly model **exogenous state**.
  - Shows that minimizing standard reconstruction makes latents encode exogenous information from future observations.
  - Learning in an endogenous-focused representation reduces this interference.
  - Action supervision "encourages latent actions to stay consistent across different exogenous states".

**Future-frame leakage**
- CLAW adds adversarial regularization specifically to stop the latent from encoding future observations. [V] [arXiv 2606.04130](https://arxiv.org/abs/2606.04130)

**Cross-context misalignment and entanglement**
- Olaf-World says latents "mix scene-specific cues and lack a shared coordinate system". [V] [arXiv 2602.10104](https://arxiv.org/abs/2602.10104)
- OneLA notes that appearance and embodiment variation entangle domain cues with transition structure. [V] [arXiv 2610.20160](https://arxiv.org/abs/2610.20160)
- The survey says latent codes "may entangle controllable and exogenous change, and the grounding step may be brittle under distribution shift". It also raises identifiability, controllability and confounding under one-to-many futures. [V] [arXiv 2604.04974](https://arxiv.org/abs/2604.04974)

**Agent ambiguity**
- OTF-LAM argues the true action is ambiguous under distractors, camera dynamics and background change. It therefore targets transition effects rather than actions. [V] [arXiv 2606.30544](https://arxiv.org/abs/2606.30544)

**Non-realizability and control merging**
- See LAPIS in Q5. [V] [arXiv 2611.24482](https://arxiv.org/abs/2611.24482)

**Embodiment gap**
- In LAOM's cross-embodiment pretraining, supervision helps, but the result is no better than BC from scratch on the same labels. [V] [LAOM](https://arxiv.org/abs/2502.00379)

**Fixes catalogue**
- Label supervision during LAM training: LAOM, and the Lee et al. theory.
- Masks: MaskLAM.
- Object slots: OC-LAM [S].
- Task-centric or language-conditioned latents: UniVLA [M].
- Contrastive and priors: ConLA [S].
- Frozen-encoder feature anchoring: Olaf-World.
- Geometry: GALA [S], WALA.
- Adversarial anti-leakage: CLAW.
- Algebraic structure: ALAM.
- Batch-support grounding plus flow policy: LAPIS.

### Inferences
- The optical-flow-based fixes requested in the brief were not found in this pass. Treat them as unverified.
- Correlated distractors (exogenous motion that co-varies with the agent) remain the hard, unsolved case. MaskLAM's spatial-separation assumption and AD-JEPA's stated limit (Q3) both break there.

### Gaps
- No quantitative camera-motion-only ablation was found apart from the DCS components.
- An "other agents" failure mode is not specifically documented for LAMs. Iso-Dream's driving setting is the closest, and it uses action labels.

## Q3. Explicit controllable/exogenous split, or swap/cycle consistency, for latent actions

### Takeaway
No paper found does exactly QSIA's proposal: psi(s') = F_ctrl(psi(s), z) + F_exo(psi(s)), learned from action-free data, plus counterfactual swap consistency, plus labeled data as an interventional anchor. Several pieces exist separately and are close enough that novelty claims must be careful:
- **Theory**: a linear exogenous-state LAM (Lee et al.).
- **Decomposition with actions**: action-conditioned controllable/noncontrollable world models (Iso-Dream).
- **Mean-subtraction**: an action-independent channel removed by subtraction (AD-JEPA).
- **Swap and cycle**: used mostly as evaluation (OneLA, FlexLAM, CLAW), not as a training loss. ALAM's reversal and composition losses are the nearest training-time consistency.

### Cited Findings
**Closest on the controllable/exogenous split**
1. **Lee et al., "Why Latent Actions Fail, and How to Prevent It"** (2605.20223, NEW). Explicitly models exogenous state inside a LAM, in linear analysis plus nonlinear experiments. It shows reconstruction leaks exogenous information and proposes endogenous-focused representations and label supervision for cross-exogenous consistency. **Very close conceptually**: it is the theoretical basis for the proposal. From the abstract, it does not appear to propose an additive F_ctrl+F_exo FDM or swap losses. [V] [arXiv 2605.20223](https://arxiv.org/abs/2605.20223)
2. **AD-JEPA, "Dueling World Models: Advantage-Style Action Channels for Common-Mode Distractor Rejection"** (Li et al., Aug 2026, NEW). [V] [arXiv 2608.06706](https://arxiv.org/abs/2608.06706)
   - Splits predictions into a state baseline (the mean over actions) plus an action-advantage channel. This is structurally the same as F_exo(psi(s)) + F_ctrl(psi(s), z) with the mean-zero constraint.
   - It is a readout-time subtraction, and the authors claim exact cancellation in finite samples.
   - Benchmarks: gridworld, synthetic data, distracting continuous control, and Atari.
   - Stated limit: distractors whose motion tracks the action are not cancelled.
   - It applies to action-conditioned world models, so actions or action sets are needed. **Very close structurally**.
3. **Iso-Dream** (Pan et al., NeurIPS 2022) and **Iso-Dream++**. [V] [arXiv 2205.13817](https://arxiv.org/abs/2205.13817); [V] [arXiv 2303.14889](https://arxiv.org/abs/2303.14889)
   - Splits world-model latents into controllable and noncontrollable branches, using inverse dynamics to identify the controllable part.
   - Iso-Dream++ adds sparse ctrl->noncontrollable dependencies and min-max variance constraints against collapse.
   - Uses real actions (MBRL), not latent actions, so it is **close in architecture but not action-free**.
4. **OTF-LAM** (2606.30544). Factorizes transitions into compositional local primitives, but does not attribute them to agent versus exogenous causes. **Moderately close**. [V] [arXiv 2606.30544](https://arxiv.org/abs/2606.30544)
5. **MaskLAM** and **OC-LAM** do a spatial split (agent pixels or objects) rather than a dynamics split. **Moderately close**. [V] [2602.02259](https://arxiv.org/abs/2602.02259); [S] [2502.09680](https://arxiv.org/abs/2502.09680)
6. **Exogenous-noise representation learning with actions** [M]: AC-State (Lamb et al., arXiv 2207.08229), ACRO (Islam et al., arXiv 2211.00164) and Denoised MDPs (Wang et al., arXiv 2206.15477). These separate controllable/endogenous state from exogenous noise using multi-step inverse models or factorized MDPs, and they need actions. These IDs were not verified this session.

**Closest on swap, cycle and transfer consistency**
- **OneLA**: action cycle-transfer error (extract, transfer, re-extract), with 24.8% lower rotation error. Apparently an evaluation metric only. The abstract says there are no cross-domain alignment losses. [V] [arXiv 2610.20160](https://arxiv.org/abs/2610.20160)
- **FlexLAM**: round-trip transfer test. [S] [arXiv 2606.19408](https://arxiv.org/abs/2606.19408)
- **CLAW**: an action-swap test appears in search snippets. The abstract does not confirm whether it is a loss or an evaluation. [S/V] [arXiv 2606.04130](https://arxiv.org/abs/2606.04130)
- **ALAM**: composition (additivity) and reversal consistency as **training losses**, with additivity and reversibility errors down 25-85x. [V] [arXiv 2605.10819](https://arxiv.org/abs/2605.10819)
- **"Algebraic Consistency Alone Does Not Certify Temporal Structure in Latent Action Models"**: a critique showing consistency losses are not sufficient. [S] [arXiv 2609.23478](https://arxiv.org/abs/2609.23478) (NEW)
- **Olaf-World**: cross-context alignment through frozen-feature anchoring rather than swap. [V] [arXiv 2602.10104](https://arxiv.org/abs/2602.10104)
- **Lee et al.**: label supervision makes latents consistent across exogenous states. This is the closest prior to "labels as an interventional anchor". [V] [arXiv 2605.20223](https://arxiv.org/abs/2605.20223)

### Inferences
- A defensible novelty claim would combine three elements: (i) a learned additive ctrl/exo FDM in latent space from action-free data, with no mean-over-actions readout (that readout needs an action set, which AD-JEPA uses); (ii) a counterfactual swap loss at training time (z from context A applied in context B must give the same controllable effect); (iii) labeled transitions as an interventional anchor, all (iv) inside hierarchical offline GCRL.
- QSIA must cite and contrast Lee et al. 2605.20223, AD-JEPA 2608.06706, Iso-Dream 2205.13817, ALAM 2605.10819, and OneLA/FlexLAM for swap metrics.
- The 2609.23478 critique warns that swap or cycle losses alone may not certify meaningful structure. Pair them with label-anchored probes.

### Gaps
- Full texts of FlexLAM, CLAW and 2609.23478 were not read. Whether any of them uses swap as a *training* loss is unconfirmed.

## Q4. Distractor benchmarks used for LAMs

### Takeaway
The standard benchmark is the Distracting Control Suite, as used in LAOM and MaskLAM. Distracting Meta-World (MaskLAM) and natural-pixel Atari (AD-JEPA) also appear. Robotics LAMs mostly evaluate on LIBERO, MetaWorld, RoboTwin and RoboCasa without controlled distractors.

### Cited Findings
- **LAOM**: DCS with cheetah-run, walker-run, hopper-hop and humanoid-walk. [V] [arXiv 2502.00379](https://arxiv.org/abs/2502.00379)
  - Distractors are dynamic background videos, camera shaking and agent color changes.
  - The hardest setting uses 60 background videos at scale 0.1. Each task has 5k trajectories.
- **MaskLAM**: DCS plus Distracting Meta-World. [V] [arXiv 2602.02259](https://arxiv.org/abs/2602.02259)
- **AD-JEPA**: gridworld, synthetic known-factor generators, distracting continuous control, and natural-pixel Atari. [V] [arXiv 2608.06706](https://arxiv.org/abs/2608.06706)
- **ALAM**: MetaWorld MT50, LIBERO and real robot [V] [2605.10819](https://arxiv.org/abs/2605.10819). **WALA**: RoboTwin and RoboCasa-GR1 [V] [2607.11397](https://arxiv.org/abs/2607.11397).
- **LAPIS**: OGBench visual cube, scene and antmaze (64x64 RGB), plus visual D4RL Franka Kitchen. No distractors are reported. [V] [arXiv 2611.24482](https://arxiv.org/html/2611.24482)

### Inferences
- No OGBench-with-distractors LAM benchmark was found. Adding DCS-style background video or camera shake to OGBench visual tasks would be a new contribution.

### Gaps
- The exact distractor protocol for Distracting Meta-World was not read.

## Q5. LAPIS (arXiv 2611.24482): theory, assumptions, results vs HIQL

### Takeaway
LAPIS ("Latent Action Policies from Suboptimal Data", Ki, Chen, Seo, Lee, Kim, Lee, Zhao; submitted 18 Nov 2026, NEW) proves that latent-space improvement transfers to physical execution under several assumptions: batch-constrained latents, deterministic dynamics and outcome-determined rewards. It wins on visual manipulation and at 1% labels. On AntMaze, the plain version loses clearly to LAM+HIQL. Only the IDQL-style variant LAPIS† closes the gap.

### Cited Findings
All from [V] [arXiv 2611.24482](https://arxiv.org/abs/2611.24482) and its [HTML](https://arxiv.org/html/2611.24482). Only the first ~100k of ~240k characters of the HTML were read, so the appendices were not.

**Failure diagnosis**
- Maximizing value over latents, or fitting a unimodal policy, yields latents that physical execution cannot realize.
- The latent can also merge physical controls that get different rewards.

**Definitions and assumptions**
- **Definition 1 (realization error)**: δ(s,z) = inf over s' in R(s) of ‖I(s,s') − z‖₂. A latent is ε-realizable if δ ≤ ε.
- **Assumption 1**: deterministic dynamics, s' = T(s,a).
- Supported outcome identifiability: each supported (s,z) maps to a unique successor.
- The analysis uses a batch-exact decoder Ψ*.
- **Assumption 2**: outcome-determined reward, r(s,a,s') = r(s,s').

**Theorems and observations**
- **Theorem 1**: for batch-constrained latent policies, latent return equals decoded physical return. Stochastic dynamics are handled only approximately (App. D.3).
- **Theorem 2**: under Assumptions 1-2, latent-optimal decodes to physical-optimal within the decoder-covered class.
- Observed empirically but not proven: realizable sets are state-conditioned and non-convex, and the latent acts as an outcome-based abstraction (95% of sampled targets have at least two realizing actions).

**Method**
- TD-InfoNCE goal-conditioned critic f(s,z,g). It is identified only up to an offset c(s,z), so the guarantee "does not apply directly".
- Gate: G = 1[f > V̂(s,g)], where V̂ is an expectile.
- Conditional flow-matching policy with two branches (all transitions, and gated transitions), combined by classifier-free guidance.
- Filters only observed (s,z) transitions, with future states as goals.

**Results vs HIQL** (5% labels unless noted)

| Task | HIQL | LAPIS | LAPIS† |
|---|---|---|---|
| antmaze-medium, 100% labels | 94±2 | 48±3 | – |
| antmaze-medium | 89±2 | 49±3 | 89±4 |
| antmaze-large | 49±4 | 10±2 | 58±6 |
| antmaze-teleport | 34±3 | 21±3 | 39±6 |
| cube-single | 56±6 | 62±5 | – |
| scene | 22±7 | 29±4 | – |
| antmaze-medium, 1% labels | 0-1 (baselines) | 29±6 | – |
| cube-single, 1% labels | 0-2 (SS-ORL, VPT-RL, GCIVL, HIQL) | 50±6 | – |

- The paper says "LAM+HIQL exceeds LAPIS" on antmaze, and that LAPIS† closes the gap on all four antmaze tasks.
- LAPIS is best on all five manipulation tasks.
- Kitchen: LAPIS 44±6 (partial) and 41±5 (mixed), versus CRL 26±12/25±12 and GCIQL 19±9/21±9.

**Stated limitations**
- Determinism is required.
- The critic offset breaks the formal guarantee.
- The conservative gate hurts long-horizon navigation: "long-horizon navigation favors less conservative extraction".
- The state-conditioned decoder helps only with plentiful labels.
- Realization error is estimated by finite search.

### Inferences
- LAPIS is flat, and it is weak exactly where hierarchy matters (AntMaze long-horizon). That gives QSIA's hierarchical subgoal design a clear differentiation axis.
- LAPIS does not address distractors or exogenous dynamics. Its "merged controls" notion is outcome-based abstraction, not a ctrl/exo split.
- Its realizability assumption ("each supported (s,z) maps to a unique successor") is violated precisely when exogenous dynamics make s' stochastic given (s,a). A ctrl/exo split could restore a version of the theorem (F_ctrl deterministic given z, with exogenous terms marginalized). This is a natural theoretical hook.

### Gaps
- The LAPIS appendix (G.2 limitations, D.3 stochastic bound) and the full numbers for antmaze-giant/navigate variants were not read.
- Whether LAPIS compares against a hierarchical latent method is unknown.
