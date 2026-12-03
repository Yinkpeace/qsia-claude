# Ex-BMDPs, exogenous noise, and agent-controllable representation learning from action-free data (2019-2026)

Scope note: I read these in detail: the abstract and HTML full text of 2503.21018 (first ~100k of 171k characters, so the proofs appendix is partly unread), and the abstracts of 2403.13765, 2410.03016, 2605.20223, 2606.30544, 2602.02259 and 2510.06714. Everything else comes from search-result snippets (abstract-level) and is marked where it matters. "RECENT" means posted or revised after 2026-05-27, i.e. in the last 6 months.

## Q1. Key papers: what they show, assumptions, benchmarks, gaps, relevance to F_ctrl/F_exo

### Takeaway
The theory line runs Efroni et al. 2022 (Ex-BMDP, PPE), then AC-State and ACRO (2022-23, multistep inverse with actions), then Levine/Stone/Zhang (ACDF 2024, STEEL 2025, CRAFT 2025), with Misra et al. 2024 as the key action-free hardness result. Every positive guarantee needs deterministic or near-deterministic endogenous dynamics and either action labels or a dataset-diversity substitute. None learns a continuous "intention" or a split forward model.

### Cited Findings
**Foundational Ex-BMDP theory (action-labeled)**
- **Efroni, Misra, Krishnamurthy, Agarwal, Langford, "Provably Filtering Exogenous Distractors using Multistep Inverse Dynamics", ICLR 2022 oral** (arXiv title: "Provable RL with Exogenous Distractors via Multistep Inverse Dynamics").
  - Introduces the Exogenous Block MDP (EX-BMDP).
  - Introduces Predictive Path Elimination (PPE), which learns a generalization of inverse dynamics.
  - PPE is provably sample- and computationally efficient when endogenous dynamics are near-deterministic.
  - Online, uses actions, tested on exploration problems.
  - [arXiv 2110.08847](https://arxiv.org/abs/2110.08847); [ICLR page](https://iclr.cc/virtual/2022/oral/6734)
- **Lamb, Islam, Efroni, Didolkar et al., AC-State, "Guaranteed Discovery of Control-Endogenous Latent States with Multi-Step Inverse Models", TMLR 2023.**
  - Combines a multi-step inverse model (predicting actions from distant observations) with a discrete VQ information bottleneck.
  - Aims to recover the minimal agent-controllable latent state.
  - The authors say it depends on the discrete bottleneck and applies only to deterministic endogenous dynamics.
  - Experiments: a robot arm with visual distractors, a maze with other agents, and a house simulator.
  - [arXiv 2207.08229](https://arxiv.org/abs/2207.08229); [TMLR listing](https://mlanthology.org/tmlr/2023/lamb2023tmlr-guaranteed/)
  - The dynamics factorize into an action-dependent part and an exogenous part whose dynamics ignore actions, which is the formal analogue of our F_ctrl/F_exo split ([arXiv 2207.08229](https://arxiv.org/pdf/2207.08229)).
- **Islam, Tomar, Lamb, Efroni et al., ACRO, "Agent-Controller Representations: Principled Offline RL with Rich Exogenous Information"** (ICML 2023 title: "Principled Offline RL in the Presence of Rich Exogenous Information").
  - Offline pixel RL. A multi-step inverse model predicts the first action from the current and a future observation, so the representation keeps only the endogenous state.
  - Reports beating representation baselines at no, medium and hard exogenous levels, with the gap widening for temporally correlated noise.
  - Introduces new offline benchmarks with visually detailed exogenous information.
  - Requires actions throughout.
  - [arXiv 2211.00164](https://arxiv.org/abs/2211.00164); [ICML 2023 PMLR](https://proceedings.mlr.press/v202/islam23a.html); [NeurIPS 2022 workshop page](https://neurips.cc/virtual/2022/60657)
- **Levine, Stone, Zhang, "Multistep Inverse Is Not All You Need", RLC 2024 / RLJ vol. 2.** Note: Mhammedi is cited in it, not a co-author.
  - Shows AC-State can need many more multistep-inverse steps than claimed.
  - Shows AC-State fails for any number of steps when dynamics are periodic.
  - Proposes ACDF, which combines multistep inverse with a latent forward model.
  - [arXiv 2403.11940](https://arxiv.org/abs/2403.11940); [RLJ](https://rlj.cs.umass.edu/2024/papers/Paper117.html)
- **Levine, Stone, Zhang, STEEL, "Learning a Fast Mixing Exogenous Block MDP using a Single Trajectory", ICLR 2025.**
  - First provably sample-efficient method for learning Ex-BMDP controllable dynamics from a single trajectory with no resets.
  - Endogenous state is deterministic and small. Exogenous noise is fast-mixing.
  - Sample complexity depends on the controllable state count and encoder class, and at worst linearly on the mixing time.
  - Uses actions. Toy experiments only.
  - [arXiv 2410.03016](https://arxiv.org/abs/2410.03016)
- **Mhammedi et al. (2024), "The power of resets in online reinforcement learning"**: cited by CRAFT as related Ex-BMDP work. I did not fetch it, so its link is UNVERIFIED by me (the citation comes from the CRAFT reference list, [arXiv 2503.21018](https://arxiv.org/html/2503.21018)).

**Action-free hardness and the positive result**
- **Misra, Saran, Xie, Lamb, Langford, "Towards Principled Representation Learning from Videos for RL", ICLR 2024 spotlight.**
  - With i.i.d. noise, temporal contrastive learning and forward modeling provably recover latent state with polynomial samples.
  - With exogenous (temporally correlated) noise, a lower bound shows video-only learning can need exponentially more samples than action-labeled learning.
  - Compares autoencoding, temporal contrastive and forward modeling on two visual domains.
  - [arXiv 2403.13765](https://arxiv.org/abs/2403.13765)
- **Levine, Stone, Zhang, CRAFT, "Offline Action-Free Learning of Ex-BMDPs by Comparing Diverse Datasets"** (submitted 2025-03-26; a search snippet says RLC 2025, which I did not verify).
  - Learns endogenous encoders from action-free data of two agents with different policies. Theoretical guarantees plus one toy experiment.
  - Full details are under Q5.
  - [arXiv 2503.21018](https://arxiv.org/abs/2503.21018)

**World-model decompositions into controllable and uncontrollable parts (action-labeled, deep RL)**
- **Denoised MDPs** (Wang, Du, Torralba, Isola, Zhang, Tian, ICML 2022): keep only information that is controllable and reward-relevant. Tested on DMC and RoboDesk with distractors. [arXiv 2206.15477](https://arxiv.org/abs/2206.15477)
- **Iso-Dream** (Pan, Zhu, Wang, Yang, NeurIPS 2022): inverse dynamics separates controllable and noncontrollable changes into separate transition branches. [arXiv 2205.13817](https://arxiv.org/abs/2205.13817)
- **Iso-Dream++**: tested on CARLA and DMC with noisy backgrounds. [arXiv 2303.14889](https://arxiv.org/abs/2303.14889)
- **IFactor** (NeurIPS 2023): uses four latent categories, crossing action-controllable with reward-relevant. Argues that the Denoised-MDP claim (controllable plus reward-relevant suffices) does not hold in general. [arXiv 2306.06561](https://arxiv.org/abs/2306.06561)

**Latent action models (LAMs) under distractors (action-free video)**
- **Nikulin et al., "Latent Action Learning Requires Supervision in the Presence of Distractors", ICML 2025.**
  - LAPO-style quantization and reconstruction LAMs fail with action-correlated distractors on the Distracting Control Suite.
  - LAOM, a LAPO modification, improves linear-probe latent-action quality 8x.
  - Ground-truth action supervision on 2.5% of data improves downstream performance 4.2x on average.
  - Argues that "learn the LAM first, decode later" is suboptimal under distractors.
  - [arXiv 2502.00379](https://arxiv.org/abs/2502.00379); [PMLR](https://proceedings.mlr.press/v267/nikulin25a.html)
- **Nikulin et al., "Vision-Language Models Unlock Task-Centric Latent Actions"**: prompting VLMs to ignore distractors improves latent actions. Snippet only. [OpenReview PDF](https://openreview.net/pdf?id=FgRLKZRfk3)
- **"What Do Latent Action Models Actually Learn?"** (2025)
  - Models frame differences as controllable change plus exogenous noise.
  - In linear simulations, linear LAMs stay robust only while noise intensity is below half the signal intensity.
  - Snippet only. [arXiv 2506.15691](https://arxiv.org/abs/2506.15691); [OpenReview](https://openreview.net/pdf?id=DQMjemrVhe)
- **MaskLAM, "Segment to Focus" (Fechner et al.)**, v1 2026-02-02; v2 2026-05-27, right at the RECENT boundary.
  - Restricts LAM reconstruction to agent pixels using zero-shot SAM masks. No labels during pretraining; a few labels afterward for decoding.
  - Tested on the Distracting Control Suite and Distracting Meta-World: up to 3.51x lower linear-probe MSE and up to 4.97x higher return than LAPO.
  - [arXiv 2602.02259](https://arxiv.org/abs/2602.02259); [project](https://segment-to-focus.github.io/)
- **Lee, Cho, Zhao, Lee, "Why Latent Actions Fail, and How to Prevent It"** (v1 2026-05-13; v4 2026-11-16, RECENT revision).
  - Extends linear LAM theory with an explicit exogenous state.
  - Shows that minimizing standard reconstruction makes latent actions encode exogenous information from future observations.
  - Learning in an endogenous-focused representation space helps.
  - Action supervision provably pushes latent actions to be consistent across exogenous states.
  - [arXiv 2605.20223](https://arxiv.org/abs/2605.20223)
- **Nam, Jonnalagadda, Aggarwal, Xu, Balestriero, "Latent Actions from Factorized Transition Effects under Agent Ambiguity"** (2026-06-29, RECENT).
  - Learns a compositional codebook of local transition primitives (OTF), aggregated into state-conditioned latent actions (pixel or DINOv2 variants).
  - It factorizes into primitives, not into controllable versus exogenous parts.
  - [arXiv 2606.30544](https://arxiv.org/abs/2606.30544)
- **CD-LAM, "Causally Debiased Latent Action Model for Embodied Action-Conditioned World Models"** (2026-07, RECENT).
  - Treats visual confounders in video LAMs. Uses embodiment-centric reconstruction, action-centric contrastive learning and latent calibration.
  - Reports up to 42% lower action-following error.
  - Snippet only. [arXiv 2607.09185](https://arxiv.org/abs/2607.09185)
- **CausalWAM** (2026-10, RECENT): claims identifiability, up to permutation under a sparsity constraint, of action-generating latents versus prediction-relevant latents. Snippet only, not verified. [arXiv 2610.42096](https://arxiv.org/pdf/2610.42096)
- **CoCo (Shi et al., 2026)**: cited by CD-LAM as adding counterfactual consistency constraints to action-conditioned world models. NOT VERIFIED; I have no link. This is the closest lead to our "counterfactual swap consistency" and needs checking.

**Goal-conditioned RL with exogenous noise**
- **Park, Mann, Levine, "Dual Goal Representations", ICLR 2026** (v1 2025-10-08, v2 2026-02-15).
  - Represents a state by its temporal distances to all other states.
  - Claims invariance to the observation representation, sufficiency for an optimal goal-reaching policy, and filtering of exogenous noise.
  - Evaluated on 20 OGBench state and pixel tasks.
  - The abstract does not name the Ex-BMDP formalism. A search snippet says it uses an "Ex-BCMP" framing; I did not verify this.
  - [arXiv 2510.06714](https://arxiv.org/abs/2510.06714)
- **Direction-conditioned policies via compositional subgoal scoring** (2606.16515, RECENT): a search snippet says it builds on dual goal representations and inherits their noise invariance. UNVERIFIED. [arXiv 2606.16515](https://arxiv.org/html/2606.16515)
- **Physics-informed GCRL under hybrid contact dynamics** (2605.30503): a snippet says it uses a low-level representation aligned with locally controllable dynamics, with the high-level actor generating subgoals in it. UNVERIFIED. [arXiv 2605.30503](https://arxiv.org/pdf/2605.30503)

### Inferences
- **Informs our idea:**
  - Nikulin 2025 and Lee 2026 directly support "use the small labeled split as an anchor". Few labels (2.5%) give large gains under distractors, and Lee et al. give a theoretical reason: supervision forces consistency across exogenous states. This is close to our swap consistency, which asks that z mean the same thing in different exogenous contexts.
  - ACDF (multistep inverse plus latent forward model) shows that forward dynamics are needed alongside inverse models. That matches QSIA's forward-dynamics-only training, but suggests adding an inverse or multistep-inverse term on the labeled split.
- **Threatens our idea:**
  - Misra 2024 says action-free forward modeling cannot provably separate exogenous noise in general, so F_ctrl/F_exo trained only on action-free data is not identifiable without extra structure.
  - Lee 2026 shows reconstruction or forward losses leak exogenous future information into the latent action, which is exactly QSIA's current z = pi(psi(s), subgoal) trained by forward loss.
  - Our extra structure would be the labeled interventional split plus the additive split and swap consistency. That needs to be argued as the "extra assumption", analogous to CRAFT's policy diversity.

### Gaps
- I did not read the full text of ACRO, AC-State, PPE or Mhammedi et al., so their exact theorem statements are not reproduced here.
- Benchmarks for "What do LAMs learn", CD-LAM, CausalWAM and 2606.30544 are unverified.

## Q2. Identifiability and sample-complexity guarantees without actions or with few actions

### Takeaway
Without actions, the only known positive guarantee is CRAFT. It needs two or more datasets from policies that differ multiplicatively at every latent state, deterministic endogenous dynamics with a fixed start, noise-independent policies, coverage, and realizability. The general case is provably hard (Misra 2024). Theory for "few actions" exists only for linear LAMs (Lee 2026). There is no finite-sample semi-supervised Ex-BMDP bound that I found.

### Cited Findings
- **Lower bound:** in Ex-BMDPs, learning from video can require exponentially more samples than learning from action-labeled trajectories. With i.i.d. noise only, forward modeling and temporal contrastive learning are polynomial. [arXiv 2403.13765](https://arxiv.org/abs/2403.13765)
- **CRAFT Theorem 3.1:** with at least f samples per latent transition, encoders reach accuracy 1-ε0 per latent state up to a bijection, with probability 1-δ. Here f = O*(H²(ln(|Φ|/δ) + N_s²) / (ν η² α⁴) · max(1/ν², 1/(ε0² ν′²))). The bound has no explicit dependence on the size of the exogenous space. [arXiv 2503.21018 HTML](https://arxiv.org/html/2503.21018)
- **CRAFT assumptions**, all from [arXiv 2503.21018 HTML](https://arxiv.org/html/2503.21018):
  - Deterministic latent dynamics and the same start state s*_1. The authors note Efroni 2022 allows rare deviations.
  - Actions depend only on the endogenous state, not on noise.
  - Every reachable transition has at least a ν fraction of the data.
  - Policy diversity α: for each state and pair of successors, the relative transition likelihoods differ by a factor of at least e^α.
  - Balance η between the two datasets.
  - Realizable encoder class closed under permutations, plus a separating classifier class.
  - Optimization oracles and a known bound N_s on the number of states.
- **With actions:**
  - PPE is efficient under near-deterministic endogenous dynamics. [arXiv 2110.08847](https://arxiv.org/abs/2110.08847)
  - AC-State needs deterministic endogenous dynamics and a discrete bottleneck. [arXiv 2207.08229](https://arxiv.org/abs/2207.08229)
  - AC-State fails under periodic dynamics; ACDF fixes this. [arXiv 2403.11940](https://arxiv.org/abs/2403.11940)
  - STEEL works from one trajectory, with fast mixing and sample complexity at worst linear in mixing time. [arXiv 2410.03016](https://arxiv.org/abs/2410.03016)
- **Linear LAM theory:** standard reconstruction encodes exogenous information, and auxiliary action supervision encourages consistency across exogenous states. [arXiv 2605.20223](https://arxiv.org/abs/2605.20223)
- **Linear LAMs and noise level:** robust only while noise intensity is below half the signal (snippet). [arXiv 2506.15691](https://arxiv.org/abs/2506.15691)
- **Sparsity-based identifiability** of action latents (CausalWAM, snippet, unverified). [arXiv 2610.42096](https://arxiv.org/pdf/2610.42096)

### Inferences
- OGBench datasets are not policy-diverse in CRAFT's sense: each dataset is mostly one noisy expert or play policy. So CRAFT's identifiability route does not transfer directly.
- Our labeled 2-10% split is the more natural extra assumption, but its theory (semi-supervised Ex-BMDP) appears open. This is a gap we could claim.
- All guarantees assume discrete, deterministic endogenous states. OGBench locomotion and manipulation are continuous, so any guarantee we cite would be motivational only.

### Gaps
- I found no paper giving sample complexity for Ex-BMDP encoders with a small fraction of action labels plus abundant action-free data. Zheng et al. 2023 ("Semi-supervised offline RL with action-free trajectories", cited in CRAFT) is the closest, but it has no exogenous model. I did not fetch it, so I have no verified link.

## Q3. Explicit controllable/exogenous split for latent actions from action-free video; combined with GCRL or hierarchy?

### Takeaway
Explicit splits exist, but only with actions (Iso-Dream, Denoised MDP, IFactor) or in linear-theory form (Lee 2026; "What do LAMs learn"). Action-free LAMs handle distractors through masks, VLMs or few labels, not through a learned additive F_ctrl + F_exo. I found no paper that combines a controllable/exogenous latent-action split with goal-conditioned value learning or hierarchical subgoals. Dual Goal Representations handles noise on the goal-representation side, not with intentions.

### Cited Findings
- Iso-Dream uses separate controllable and noncontrollable transition branches, learned with inverse dynamics, so it needs actions. [arXiv 2205.13817](https://arxiv.org/abs/2205.13817)
- Denoised MDP factorizes into controllable/uncontrollable × reward-relevant/irrelevant, with actions. [arXiv 2206.15477](https://arxiv.org/abs/2206.15477)
- IFactor uses four latent categories with identifiability. [arXiv 2306.06561](https://arxiv.org/abs/2306.06561)
- Lee 2026 models exogenous state explicitly in LAM theory. [arXiv 2605.20223](https://arxiv.org/abs/2605.20223)
- MaskLAM: spatial masking, no learned exogenous model. [arXiv 2602.02259](https://arxiv.org/abs/2602.02259)
- LAOM: few labels, no explicit exo branch as far as the abstract shows. [arXiv 2502.00379](https://arxiv.org/abs/2502.00379)
- CD-LAM: causal debiasing of confounders in a LAM (snippet). [arXiv 2607.09185](https://arxiv.org/abs/2607.09185)
- CoCo, counterfactual consistency in world models: unverified lead, cited by CD-LAM ([arXiv 2607.09185](https://arxiv.org/abs/2607.09185)).
- Dual goal representations on OGBench claim exogenous-noise invariance for GCRL. [arXiv 2510.06714](https://arxiv.org/abs/2510.06714)
- HIQL (latent states as actions) is cited in CRAFT as related. [arXiv 2503.21018 HTML](https://arxiv.org/html/2503.21018)

### Inferences
- The specific combination is apparently novel as of 2026-11: action-free additive F_ctrl/F_exo, counterfactual swap of z across trajectories, a labeled interventional anchor, and a hierarchical GCRL subgoal policy.
- The nearest competitors to position against are:
  - Iso-Dream: same split, but needs actions.
  - LAOM: few labels, no split.
  - Lee 2026: theory saying our split should help.
  - Dual Goal Representations: an OGBench noise-robust baseline.

### Gaps
- I did not verify CoCo, CausalWAM, 2606.16515 or 2605.30503 beyond snippets. I did not check Semantic Scholar citation lists, because I hit the tool budget.

## Q4. Distractor and exogenous-noise benchmarks; OGBench compatibility

### Takeaway
The standard benchmarks are:
- Distracting Control Suite, used by LAOM and MaskLAM.
- Distracting Meta-World (MaskLAM).
- DMC with noisy video backgrounds (Iso-Dream++, Denoised MDP).
- RoboDesk with distractors.
- CARLA.
- ACRO's custom offline exogenous benchmarks.
- Toy Ex-BMDPs: XOR-Markov distractors (CRAFT, STEEL); mazes with other agents (AC-State).

None is an OGBench variant. Dual Goal Representations is the only OGBench paper claiming exogenous-noise robustness. Whether it added noise to OGBench is unverified.

### Cited Findings
- Distracting Control Suite: LAOM [arXiv 2502.00379](https://arxiv.org/abs/2502.00379); MaskLAM [arXiv 2602.02259](https://arxiv.org/abs/2602.02259)
- Distracting Meta-World: [arXiv 2602.02259](https://arxiv.org/abs/2602.02259)
- DMC and RoboDesk: [arXiv 2206.15477](https://arxiv.org/abs/2206.15477)
- CARLA and DMC with noisy backgrounds: [arXiv 2303.14889](https://arxiv.org/abs/2303.14889)
- ACRO's new visual offline benchmarks with exogenous information at no, medium and hard levels: [arXiv 2211.00164](https://arxiv.org/abs/2211.00164)
- AC-State: robot arm with distractors, maze with other agents, house simulator. [arXiv 2207.08229](https://arxiv.org/abs/2207.08229)
- CRAFT toy:
  - Binary latent, with M=128 features built from XORs with Markov-chain distractors, permuted per step. H=30.
  - CRAFT reaches 86.4%, 97.7% and >99.9% encoder accuracy at 500, 1k and 5k trajectories.
  - The paired-observation baseline gets 87.4%, 86.1% and 82.1%, getting worse with more data.
  - [arXiv 2503.21018 HTML](https://arxiv.org/html/2503.21018)
- Dual goal representations: 20 OGBench state and pixel tasks. [arXiv 2510.06714](https://arxiv.org/abs/2510.06714)

### Inferences
- **Our own OGBench exogenous variant is the practical route.** Options:
  - Visual: add Distracting-Control-style background videos or moving distractor agents to OGBench pixel envs (visual-antmaze, visual-cube).
  - State-based: append Markov-chain noise or a controllable-looking "noisy TV" dimension to the state vector.
- **Make the noise action-correlated.** Nikulin and MaskLAM stress that action-correlated distractors are the hard case, so the variant should include correlation, not only i.i.d. noise.
- **Use the XOR toy as a sanity check.** CRAFT's XOR-Markov construction is easy to port to state-based OGBench as an exogenous-noise unit test.

### Gaps
- I could not confirm whether Dual Goal Representations released noisy OGBench variants.
- I found no published "noisy-TV maze" for OGBench.

## Q5. Overlap of 2503.21018 (CRAFT) with the F_ctrl/F_exo intention idea

### Takeaway
The two share a goal and a setting: endogenous state from action-free offline data, with the extra structure coming from dataset-level differences rather than per-step actions. The mechanisms, outputs and assumptions differ substantially:
- CRAFT learns a discrete endogenous encoder by classifying which agent produced a transition.
- It learns no exogenous model, no latent action or intention, and no policy.
- It is tested on a toy problem only.

CRAFT is complementary rather than a direct threat, and it is a key citation for our motivation.

### Cited Findings (all from [arXiv 2503.21018 HTML](https://arxiv.org/html/2503.21018) unless noted)

**Setting**
- Finite-horizon Ex-BMDP. Endogenous s* evolves deterministically under actions; exogenous e is an action-independent Markov chain.
- The goal is an encoder φ_h to s* up to permutation. The exogenous encoder is not learned.
- Data are action-free trajectories from two agents, A and B. The extension to more agents is undeveloped.

**Mechanism**
1. Train a logistic model f_h(x_h, x_{h+1}) predicting the log-odds that a transition came from agent A rather than B. Its optimum is the log ratio of the two agents' latent transition counts.
2. Discretize the outputs into bins of about α/4.
3. Cluster to identify successor latent states.
4. Recurse over states without retraining, which avoids compounding error (a naive version, "DRAFT", does compound it).
5. Merge clusters that a classifier cannot distinguish.
6. Train final encoders by ERM.

Separation is implicit: exogenous noise has the same distribution in both datasets, so it carries no signal about which agent produced a transition. CRAFT uses no actions and no multistep inverse.

**Stated limitations**
- The work is theoretical.
- Noise-independent policies.
- Deterministic dynamics and a fixed start.
- A strong per-state policy-diversity requirement.
- An impractical discretized oracle.
- Possibly loose bounds.

**Exact similarities with our idea**
- Both target the agent-controllable or endogenous part of the state from action-free offline data.
- Both treat the "noise is uncontrollable" property as the identifying signal.
- Both rely on a data-level contrast instead of per-step actions:
  - CRAFT contrasts agent A against agent B.
  - We contrast observational (action-free) data with interventional (labeled) data, and use swaps across trajectories.
- Both work in the offline setting.
- CRAFT cites HIQL ("latent states as actions"), which places it next to the hierarchical-GCRL line we build on.

**Exact differences**

| Aspect | CRAFT | Our proposal |
|---|---|---|
| Action labels | none | small 2-10% labeled split as interventional anchor |
| Data source | ≥2 policy-diverse datasets (multiplicative gap α at every state) | standard single-source OGBench datasets plus a labeled subset |
| What is learned | discrete encoder φ_h → s* (up to permutation) | continuous psi(s), continuous intention z, explicit F_ctrl and F_exo forward models |
| Exogenous modeling | none (ignored) | explicit F_exo(psi(s)) |
| Loss | dataset-identity classification plus clustering | latent forward dynamics, counterfactual swap consistency, labeled anchor |
| Dynamics assumption | deterministic, fixed start, tabular latent | stochastic and continuous allowed in practice; no guarantee |
| Policy/control | none (representation only) | hierarchical flow subgoal policy, SARSA critic, flow-BC decoder |
| Theory | finite-sample identifiability (Thm 3.1) | none yet |
| Experiments | one toy XOR-Markov env | OGBench |

### Inferences
- **No direct threat.** CRAFT does not learn intentions or policies, does not use labels, and is not evaluated on OGBench.
- **Main reviewer risk.** A reviewer may ask why we don't need CRAFT-style diversity assumptions. The answer: our labeled interventional split substitutes for policy diversity. Misra 2024 implies some such extra assumption is necessary.
- **Possible add-on.** If OGBench datasets from different collection policies were pooled (e.g. navigate versus stitch versus explore), a CRAFT-style dataset-identity discriminator on (psi(s), psi(s')) could serve as an extra controllability signal. That is speculative.
- **Threat from F_exo itself.** An additive F_exo(psi(s)) is not identifiable from action-free data alone (Misra 2024). Without the labeled anchor and swap consistency, F_ctrl could absorb exogenous change, and Lee 2026 shows forward or reconstruction losses tend to do exactly that.

### Gaps
- I did not read the final ~70k characters of the CRAFT HTML (proof appendix), so I cannot confirm any proof-level subtleties.
- The RLC 2025 venue for CRAFT appeared only in a search snippet and is unverified.
- I did not check whether a v2 or follow-up of CRAFT (e.g. a practical deep version) appeared in 2025-2026. A citation check on Semantic Scholar is still needed.
