# Causal Representation Learning and Identifiability Theory for Recovering Controllable Latent Actions/Intentions from Mostly Action-Free Data

Scope note: Results marked **[verified]** were checked against the arXiv abstract or HTML full text during this session (2026-11-27). Results marked **[abstract-only]** were checked only at the abstract level, so their exact assumptions and theorem forms are not confirmed. Items marked **[unverified, from memory]** were not fetched this session, and their arXiv IDs and claims need checking before anyone cites them. Paraphrases are mine; no theorem statement is quoted verbatim.

QSIA mapping key used throughout: s = state, z = latent intention, a = true action, psi = learned state embedding. Action-free data = "observational". Action-labeled subset (2-10%) = "interventional". Target structure: psi(s') = F_ctrl(psi(s), z) + F_exo(psi(s)).

---

## Q1. Theory on identifying latent actions from action-free data, and semi-supervised resolution by a few labels (most directly usable templates)

### Takeaway
Since late 2025, three papers prove identifiability of latent actions or controlled dynamics, and all three fit QSIA's setting closely. Lachapelle (2025, LAPO) identifies discrete latent actions up to relabeling under deterministic dynamics. Schur (2026) identifies them up to a global permutation using demonstrator diversity, and an anchor set of labels fixes the permutation. Zhang et al. (2026) identify linear-Gaussian controlled world models up to an orthogonal transform, with an "action-excitation" margin that controls counterfactual error. In both discrete results, labels are needed only to resolve a finite symmetry (a k!-element relabeling), which directly supports a "labels scale with the number of distinct action effects" claim. A negative result (Misra et al. 2024) and an empirical result (Nikulin et al. 2025) show that with exogenous distractors, action-free learning alone can fail, and a few labels help.

### Cited Findings

**Template A: Lachapelle, "On the Identifiability of Latent Action Policies" (NeurIPS 2025) [verified, HTML]** — [arXiv:2510.01337](https://arxiv.org/abs/2510.01337)
- Setting: observation x, next observation x', discrete true action a in {1..k} drawn from an expert policy pi(a|x), and **deterministic** transition x' = g(x, a). The three-stage LAPO pipeline is: (1) an inverse dynamics model (IDM) q(â|x,x') and a forward dynamics model (FDM) ĝ(x,â) trained by reconstruction; (2) a latent policy trained on IDM labels; (3) a small head mapping latent to real actions, trained on a small labeled set. — [arXiv:2510.01337](https://arxiv.org/html/2510.01337v1)
- Desiderata for a good latent action:
  - determinism: each (x,a) maps to one latent;
  - disentanglement: the latent depends on a only, not on x;
  - informativeness: the map from a to the latent is injective.

  The paper argues these make decoding statistically easy, because only a state-independent map sigma: Â→A must be learned from labels, rather than a state-dependent one. — [arXiv:2510.01337](https://arxiv.org/html/2510.01337v1)
- Failure modes:
  - with an unconstrained latent space, the IDM can encode x' itself and the FDM becomes the identity, which is meaningless;
  - with a deterministic expert policy, the FDM can ignore the latent, so the latent can be constant. — [arXiv:2510.01337](https://arxiv.org/html/2510.01337v1)
- Objective: reconstruction plus beta·H(q), with beta > 0, where the FDM and IDM are continuous and the latent space may be larger than the action space. — [arXiv:2510.01337](https://arxiv.org/html/2510.01337v1)
- Assumptions:
  1. g(·,a) is continuous;
  2. injectivity: different actions give different x' from the same x;
  3. connected conditional support of x given each a;
  4. overlapping supports for any two actions. — [arXiv:2510.01337](https://arxiv.org/html/2510.01337v1)
- Theorem 1, paraphrased: under 1–2 the optimal IDM is deterministic; under 1–3 the latent depends only on a; under 1–4 the a→latent map is injective. Identification is therefore up to relabeling of latent actions. — [arXiv:2510.01337](https://arxiv.org/html/2510.01337v1)
- The paper gives no sample-complexity bound and no experiments. It conjectures that VQ-VAE-style deterministic discrete encoders could behave pathologically. — [arXiv:2510.01337](https://arxiv.org/html/2510.01337v1)

**Template B: Schur, "Identifying Latent Actions and Dynamics from Offline Data via Demonstrator Diversity" (2026) [verified, HTML]** — [arXiv:2603.17577](https://arxiv.org/abs/2603.17577)
- Setting: k known discrete latent actions and m demonstrators with observed identity e. Data are (o_t, o_{t+1}, e) with no actions. The observable is a mixture p(o'|o,e) = Σ_a p(o'|o,a) pi_e(a|o). — [arXiv:2603.17577](https://arxiv.org/html/2603.17577)
- Assumptions:
  - Markov sufficiency;
  - exclusion: the demonstrator identity is independent of o' given (o,a);
  - m ≥ k;
  - rank-k transition matrix, or a rank-k Gram matrix of kernel embeddings in the continuous case;
  - policy matrix "sufficiently scattered", the condition from nonnegative matrix factorization (NMF) identifiability (Fu et al. 2018). — [arXiv:2603.17577](https://arxiv.org/html/2603.17577)
- Results:
  - Prop 4.1: with a single demonstrator, the problem is generally non-identifiable (two-state counterexample).
  - Thms 4.1 and 4.2: a min-volume (determinant) factorization recovers the transitions and policies at each state, up to a state-dependent permutation.
  - Thm 4.3 and Cor 4.1: if the observation space is connected and the embeddings are continuous and separated, a single global permutation applies.
  - If a non-empty set S of states with known labels exists, the permutation becomes the identity. — [arXiv:2603.17577](https://arxiv.org/html/2603.17577)
- On labels: the paper says only a "small amount" of labeled data fixes the permutation. It gives **no finite-sample or label-count bound**. — [arXiv:2603.17577](https://arxiv.org/html/2603.17577)

**Template C: Zhang, Guan, Zhang, Li, Zhang, Li, "On the Identifiability of Controlled World Models" (2026) [verified, HTML]** — [arXiv:2607.22430](https://arxiv.org/abs/2607.22430)
- Setting: x = g(z) with g invertible, linear-Gaussian latent dynamics z' = Az + Ba + xi, and data collected by a behavior policy pi(a|z). The learner trains an encoder h and a predictor F on E||h(x') − F(h(x),a)||², with a whitening constraint h(x) ~ N(0,I). — [arXiv:2607.22430](https://arxiv.org/html/2607.22430)
- Margins: the representation margin gamma_rep is defined from Cov(Az+Ba). The transition margin rho_tr = lambda_min(E_z[Cov(a|z)]) is the "weakest conditional action excitation". — [arXiv:2607.22430](https://arxiv.org/html/2607.22430)
- Thm 1: if gamma_rep > 0 and rho_tr > 0, every global minimizer gives h∘g(z) = Qz and F(y,a) = QAQᵀy + QBa for some orthogonal Q. Identification is up to O(d). — [arXiv:2607.22430](https://arxiv.org/html/2607.22430)
- Thm 2: an approximate (stability) version bounds encoder and predictor error linearly in excess loss divided by gamma_rep. — [arXiv:2607.22430](https://arxiv.org/html/2607.22430)
- Thm 3 ("counterfactual amplification"): some predictors have on-policy excess risk delta but counterfactual excess error delta/rho_tr. This is an attainable lower bound: weak action excitation in the data inflates off-policy error. — [arXiv:2607.22430](https://arxiv.org/html/2607.22430)
- The results are population-level only. Finite-sample rates are listed as future work. — [arXiv:2607.22430](https://arxiv.org/html/2607.22430)

**Negative and empirical evidence on exogenous noise**
- Misra, Saran, Xie, Lamb, Langford (ICLR 2024 spotlight) [abstract-only]:
  - with only iid observation noise, temporal contrastive learning and forward modeling from action-free video provably recover the latent state with polynomial sample complexity;
  - with temporally correlated exogenous noise, there is a lower bound under which video-only learning can be exponentially worse than learning from action-labeled data. — [arXiv:2403.13765](https://arxiv.org/abs/2403.13765)
- Nikulin et al., "Latent Action Learning Requires Supervision in the Presence of Distractors" (ICML 2025) [abstract-only]:
  - LAPO degrades with action-correlated distractors;
  - using about 2.5% labeled transitions during latent action learning improves downstream performance about 4.2x on average;
  - the proposed LAOM improves linear-probe latent-action quality about 8x. — [arXiv:2502.00379](https://arxiv.org/abs/2502.00379)

**Other related 2026 work (not read in depth)**
- "Hierarchical Action Learning for Weakly-Supervised Action Segmentation" reportedly proves block-wise identifiability of latent action variables under invertibility and non-singular Jacobian assumptions [search-snippet only, unverified]. — [arXiv:2602.24275](https://arxiv.org/abs/2602.24275)
- "ATM: Why Latent World Models Can Fail to Plan" defines an "action-identifiability" notion via Bayes inverse risk [search-snippet only, unverified]. — [arXiv:2606.09028](https://arxiv.org/abs/2606.09028)

### Inferences
- **The best fit for a "labels scale with effect complexity" theorem is Template A or B plus a decoding lemma.** Both results reduce the ambiguity left by action-free data to a finite group: permutations of k latent labels, with Â possibly larger than A in A. Once that holds, the labeled set only has to identify the map sigma: Â→A.
  - If sigma is state-independent (A's "disentanglement" desideratum), it is a finite lookup table. In the noiseless case, it needs at least one labeled transition per latent action that is actually used. With uniform sampling, a coupon-collector bound gives O(k log k) labels.
  - Either way, the count is independent of dataset size N.
  - This is my derivation, not a stated theorem in either paper.
- **For continuous z (QSIA's case), Template C is the closest analogue.** The equivalence class is a group (O(d) in the linear case). The labeled data must fix a continuous symmetry, which suggests a label count scaling with the dimension or complexity of the effect map z → F_ctrl rather than N. Template C's rho_tr term warns that if the behavior data has low action excitation, counterfactual (goal-reaching, off-policy) prediction error is amplified by 1/rho_tr.
- **QSIA's z is learned without actions, unlike Template C, which observes a.** Adapting C would mean treating z as an unobserved a with whitening-type constraints. One would then show that the decoder from z to a is a fixed (orthogonal or affine) map, which a few labels can fit, with sample complexity O(d_z · d_a) for a linear decoder by standard regression bounds.
- **Template A's failure mode 2 maps onto QSIA.** If the behavior policy is deterministic, the latent can collapse. Diversity in the behavior data (Template B's demonstrator diversity, or Template C's rho_tr) is a necessary assumption.
- **Misra et al.'s lower bound justifies the "few interventional labels" framing.** When F_exo is temporally correlated and action-correlated, no action-free method can separate F_ctrl from F_exo efficiently. Labels are therefore needed for separation, not just for decoding.

### Gaps
- None of the papers gives an explicit finite label-count bound. Schur and Lachapelle both say "small" without quantifying.
- The theorem statements of Misra et al. (2403.13765) and Nikulin et al. (2502.00379) were not read; only the abstracts were.
- No paper found treats continuous latent intentions (as opposed to discrete actions) with an additive controllable/exogenous decomposition, so this appears to be open.

---

## Q2. Temporal CRL with actions or interventions: which treat actions or agent interventions explicitly?

### Takeaway
BISCUIT and Lachapelle's sparse-actions paper treat actions explicitly, as observed regime or auxiliary variables. CITRIS and iCITRIS need known intervention targets. Ahuja et al. give the cleanest "interventions yield permutation and scaling identifiability" result, but it is not temporal. None of these covers the QSIA regime, where actions are unobserved in most data. They describe what the labeled 2–10% could identify, with the action playing the role of the regime or auxiliary variable.

### Cited Findings

**BISCUIT** (Lippe, Magliacane, Löwe, Asano, Cohen, Gavves; UAI 2023) [verified, ar5iv full text]
- Setting: the agent's interactions with each causal variable are described by unknown binary variables I_i^t = f_i(R^t, C^{t-1}), where the regime or action variable R^t is **observed**. Observations X^t = g(C^t), with g injective. — [arXiv:2306.09643](https://arxiv.org/abs/2306.09643)
- Assumptions:
  - causal sufficiency, and causal variables conditionally independent given C^{t-1} and I^t;
  - "distinct interaction patterns": no interaction variable is a deterministic function of another;
  - one of two variability conditions; the time-variability condition covers additive Gaussian noise. — [ar5iv 2306.09643](https://ar5iv.labs.arxiv.org/html/2306.09643)
- Result (Thm 3.3): matching p(X^t | X^{t-1}, R^t) identifies the causal variables up to permutation and component-wise invertible transformations. As few as ⌊log2 K⌋ + 2 distinct regimes suffice when interactions do not depend on C^{t-1}. — [ar5iv 2306.09643](https://ar5iv.labs.arxiv.org/html/2306.09643)
- BISCUIT states that CITRIS requires known intervention targets. — [ar5iv 2306.09643](https://ar5iv.labs.arxiv.org/html/2306.09643)

**Lachapelle et al., "Nonparametric Partial Disentanglement via Mechanism Sparsity: Sparse Actions, Interventions and Sparse Temporal Dependencies" (2024; JMLR v27)** [abstract-only] — [arXiv:2401.04890](https://arxiv.org/abs/2401.04890)
- Applies when latents depend sparsely on **observed** auxiliary variables (such as actions) and/or past latents. Graph sparsity regularization identifies latents up to a "consistency" relation (partial disentanglement), and a graphical criterion gives full disentanglement. — [arXiv:2401.04890](https://arxiv.org/abs/2401.04890)
- It assumes no instantaneous effects. Examples include multi-node interventions with unknown targets. — [arXiv:2401.04890](https://arxiv.org/abs/2401.04890)
- The search snippet mentions identifiability "up to a-consistency or z-consistency". — [arXiv:2401.04890](https://arxiv.org/pdf/2401.04890.pdf)
- The original CLeaR 2022 paper is [arXiv:2107.10098](https://arxiv.org/abs/2107.10098). The partial-disentanglement precursor is [arXiv:2207.07732](https://arxiv.org/abs/2207.07732).

**Ahuja, Mahajan, Wang, Bengio, "Interventional Causal Representation Learning" (2022; ICML 2023)** [abstract-only] — [arXiv:2209.11924](https://arxiv.org/abs/2209.11924)
- Uses geometric signatures of latent support under interventions:
  - perfect (do) interventions give identification up to permutation and scaling;
  - imperfect interventions give block-affine identification;
  - no distributional or graph assumptions on the latents are needed. — [arXiv:2209.11924](https://arxiv.org/abs/2209.11924)

**CITRIS and iCITRIS (Lippe et al., ICML 2022 and 2023)** [unverified, from memory]
- CITRIS: temporal intervened sequences with known intervention targets, identifying multidimensional causal factors. Likely [arXiv:2202.03169](https://arxiv.org/abs/2202.03169).
- iCITRIS: extends CITRIS to instantaneous effects. Likely [arXiv:2206.06169](https://arxiv.org/abs/2206.06169).
- The only verified fact is BISCUIT's statement that CITRIS requires known targets.

**IFactor: Liu, Huang, Zhu, Tian, Gong, Yu, Zhang, "Learning World Models with Identifiable Factorization" (2023)** [abstract-only] — [arXiv:2306.06561](https://arxiv.org/abs/2306.06561)
- Splits the latent state into four blocks by whether they interact with actions and with rewards, and claims block-wise identifiability of these blocks. — [arXiv:2306.06561](https://arxiv.org/abs/2306.06561)
- Actions are observed.

### Inferences
- **BISCUIT is the closest "intervention = action" template.** Its regime variable R^t plays the role of the labeled action. The ⌊log2 K⌋ + 2 regime count is a "complexity of effects, not dataset size" result: identification needs only logarithmically many distinct action regimes relative to the number of causal variables K. QSIA could read the labeled subset as supplying R^t for a small number of regimes.
- **IFactor's controllable vs. uncontrollable block split is the structural analogue of F_ctrl vs. F_exo,** but it needs actions throughout.
- **Lachapelle's sparse-action result suggests a sparsity assumption for the QSIA theorem:** each intention z affects only a sparse subset of psi coordinates. The graphical criterion would then indicate which coordinates are disentangled.

### Gaps
- The exact theorem statements of 2401.04890, IFactor, and Ahuja et al. were not read.
- The arXiv IDs and details for CITRIS and iCITRIS are from memory and were not fetched.

---

## Q3. Separating endogenous from exogenous latent processes in time series and RL

### Takeaway
Two lines of work are relevant. The RL "exogenous noise" line (Ex-BMDP, AC-State) defines the controllable state as the part affected by actions and proves that multi-step inverse models recover it, but it needs actions. The Zhang-group temporal CRL line (LEAP, TDRL, IDOL, CaRiNG) identifies latent processes, including nonstationary and instantaneous ones, from action-free sequences using sufficient variability or sparsity, but it does not single out "controllable" components.

### Cited Findings
- **AC-State** (Lamb, Islam, Efroni, Didolkar, Misra, Foster, Molu, Chari, Krishnamurthy, Langford, 2022) [abstract-only]: a multi-step inverse model (predicting actions from distant observations) plus an information bottleneck finds the minimal control-endogenous latent state, both necessary and sufficient for control. The abstract says it has theoretical guarantees; the assumptions were not confirmed from the abstract. — [arXiv:2207.08229](https://arxiv.org/abs/2207.08229)
- **Ex-BMDP** (Efroni et al., "Provably filtering exogenous distractors using multistep inverse dynamics") [unverified, from memory; ID likely 2110.08847]: defines an MDP whose observations factor into an action-controllable endogenous state and exogenous noise whose dynamics are independent of actions. — [arXiv:2110.08847](https://arxiv.org/abs/2110.08847)
- **IDOL** (Li et al., ICLR 2025) [abstract-only]: identifies temporal latent causal processes with instantaneous dependencies, using sparsity of time-delayed and instantaneous links plus sufficient variability, with no interventions or grouping needed. — [arXiv:2405.15325](https://arxiv.org/abs/2405.15325)
- **CaRiNG** (Chen, Shen, Chen, Song, Sun, Yao, Liu, Zhang; ICML 2024, not ICLR) [abstract-only]: identifies temporal causal processes when the generation function is **non-invertible** (occlusion, 3D-to-2D projection), using temporal context to recover lost information. — [arXiv:2401.14535](https://arxiv.org/abs/2401.14535)
- **LEAP** (Yao et al., ICLR 2022, "Learning temporally causal latent processes from general temporal data") and **TDRL** (Yao et al., NeurIPS 2022, "Temporally disentangled representation learning") [unverified, from memory]:
  - these identify time-delayed latent causal processes from action-free sequences, under nonstationary noise (with a domain index) or parametric or nonparametric transitions;
  - IDs likely [arXiv:2110.05428](https://arxiv.org/abs/2110.05428) and [arXiv:2210.13647](https://arxiv.org/abs/2210.13647).

### Inferences
- The QSIA decomposition psi(s') = F_ctrl(psi(s), z) + F_exo(psi(s)) is an Ex-BMDP-style factorization written additively in latent space. An identifiability proof could combine:
  1. a temporal-CRL result (LEAP, TDRL, or IDOL style) for identifying psi up to component-wise or block transforms from action-free data, treating z as a latent nonstationarity or "domain" variable that varies over time;
  2. an Ex-BMDP-style argument that F_exo is the part invariant to z, so it is identified as E[psi(s') | psi(s)] under some centering condition on z, for example E[F_ctrl(·, z) | psi(s)] = 0 under the behavior policy.

  This is a proposal, not an existing theorem.
- CaRiNG's non-invertibility setting matters for pixel-based OGBench tasks, where invertibility of g may fail.

### Gaps
- LEAP, TDRL, Ex-BMDP, and the exact AC-State guarantees were not fetched this session.
- No paper found proves identifiability of an additive controllable-plus-exogenous decomposition from action-free data.

---

## Q4. Combining observational and interventional data in causal inference and RL; counterfactual identifiability

### Takeaway
In confounded offline RL, policy values are generally only partially identifiable without interventional data. Gasse et al. show that a latent causal model fit jointly to interventional and observational data can deconfound the observational data. For level-3 (counterfactual) identification, bijective generation mechanisms (which include additive noise models (ANM), location-scale noise models (LSNM), and post-nonlinear models (PNL)) make counterfactuals identifiable from the causal diagram in several structures. This supports framing F_ctrl(·, z) with additive or bijective noise as counterfactually identifiable.

### Cited Findings
- **Gasse, Grasset, Gaudron, Oudeyer, "Causal Reinforcement Learning using Observational and Interventional Data" (2021)** [abstract-only]: learns a latent-variable causal transition model that explains both the agent's interventional data and an observed agent's offline (observational, possibly confounded) data, then uses it to deconfound and infer the POMDP transition model. It claims better asymptotic generalization guarantees from adding the offline data. — [arXiv:2106.14421](https://arxiv.org/abs/2106.14421)
- **Nasr-Esfahany, Alizadeh, Shah, "Counterfactual Identifiability of Bijective Causal Models" (ICML 2023)** [abstract-only]: Bijective Generation Mechanisms subsume ANM, LSNM, and PNL. The paper proves counterfactual identifiability for BGMs in three common causal structures, given only the causal diagram. — [arXiv:2302.02228](https://arxiv.org/abs/2302.02228)
- **Kallus and Zhou, "Confounding-Robust Policy Evaluation in Infinite-Horizon RL"** [abstract-only]: partial identification (bounds) of off-policy value when hidden confounders affect both the behavior policy and transitions. — [arXiv:2002.04518](https://arxiv.org/abs/2002.04518)
- **"Confounding Robust Deep RL" (NeurIPS 2025)** [search snippet]: the target policy value is generally not identifiable from confounded offline data; bounds are used instead (12 confounded Atari games). — [arXiv:2510.21110](https://arxiv.org/abs/2510.21110)

### Inferences
- In QSIA, action-free transitions are "observational" in a specific sense: the action is unobserved, so it acts like a latent confounder of (s, s'). The labeled subset supplies the intervention variable. This matches Gasse et al.'s structure: fit one latent model to both data types, and the interventional part pins down the action mechanism.
- Counterfactual identification for intentions ("what s' would follow under intention z' instead of z") needs noise that is bijective in the exogenous term. In the additive form psi(s') = F_ctrl + F_exo + eps, this is the ANM case covered by BGMs. If transitions are deterministic (as in Lachapelle's LAPO setting), counterfactuals follow directly once the structural functions are identified.

### Gaps
- Transportability results (Bareinboim and Pearl) and Zhang–Bareinboim causal imitation learning were not searched this session for lack of budget.
- The exact BGM theorem structures (which three graphs) were not verified.

