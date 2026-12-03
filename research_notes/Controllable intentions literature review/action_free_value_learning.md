# Action-free value learning and semi-supervised offline RL (2022-2026), compared with QSIA

Verification legend: **[verified]** = checked this session against arXiv/HTML/PDF or a search result that shows the arXiv page. **[ID from memory, unverified]** = arXiv ID recalled, not re-checked this session. Treat those as unverified until someone checks them. Papers from the last 6 months (after 2026-05-27) are flagged **[RECENT]**.

## Q1. Value learning from video or without actions (ICVF, V-PTR, VIP, LIV, QRL/TMD/HILP, TD-InfoNCE/CRL, DVF). Which are hierarchical?

### Takeaway
Many methods learn goal-conditioned values or temporal-distance representations from state-only data. ICVF, V-PTR, VIP, LIV, HILP, DVF and HIQL's value can all be trained without actions. HIQL is the only one here that builds an explicit hierarchy on an action-free value. None of them pairs an action-free SARSA-style Q(s, g, subgoal) critic with critic rejection sampling over subgoals, which is QSIA's combination. Most of the video methods (V-PTR, VIP, LIV) use the value as a pretrained representation or reward, not as a high-level critic for a planner.

### Cited Findings
- **ICVF** (Ghosh, Bhateja, Levine, ICML 2023, "Reinforcement learning from passive data via latent intentions"). It learns intention-conditioned value functions from passive, action-free data and uses them as representations for downstream RL. It is not hierarchical. Its "latent intention" is the closest conceptual relative of QSIA's latent intention. LAPIS cites it as "latent-intention learning". — [LAPIS PDF reference list](https://arxiv.org/abs/2611.24482) [verified: citation present]; arXiv 2304.04782 [ID from memory, unverified]
- **V-PTR** (Bhateja, Guo, Ghosh, Singh, Tomar, Vuong, Chebotar, Levine, Kumar, 2023). It pretrains value functions with TD learning on unlabeled human video, then fine-tunes on annotated robot data with offline RL. It reports large gains on several real WidowX manipulation tasks. It is not hierarchical, and it uses real video. — [arXiv 2309.13041](https://arxiv.org/abs/2309.13041) [verified]
- **ViVa** ("Video-Trained Value Functions for Guiding Online RL from Diverse Data", 2025). It surfaced in the same search as a successor that uses video-trained values to guide *online* RL. Details not read. — [arXiv 2503.18210](https://arxiv.org/abs/2503.18210) [title verified via search; content unverified]
- **VIP** (Ma et al., 2022) and **LIV** (Ma et al., 2023). They learn value-implicit visual representations from human video and use them as embeddings or rewards. Neither is hierarchical. — VIP arXiv 2210.00030, LIV arXiv 2306.00958 [IDs from memory, unverified]
- **QRL** (Wang, Torralba, Isola, Zhang, ICML 2023, "Optimal goal-reaching RL via quasimetric learning"). LAPIS uses it as a baseline. On visual OGBench with 5% labels plus a LAM, LAPIS reports QRL at 34±4 (antmaze-medium) and 9±3 (antmaze-large). — [LAPIS Table 1](https://arxiv.org/html/2611.24482v1) [verified]; QRL arXiv 2304.01203 [ID from memory, unverified]
- **TMD** (Myers, Zheng, Eysenbach, Levine, NeurIPS 2025, "Offline GCRL with Quasimetric Representations", earlier titled "...Temporal Distance Representations"). It learns a temporal distance that satisfies the triangle inequality and action invariance, and extracts a policy from it. The authors claim it beats prior methods on OGBench, especially on long-horizon stitching under noisy dynamics and visual observations. It is not hierarchical. — [arXiv 2509.20478](https://arxiv.org/abs/2509.20478) [verified abstract; numbers not read]
- **Contrastive successor features as temporal distances** (2024), a related work. — [arXiv 2406.17098](https://arxiv.org/abs/2406.17098) [title from search]
- **HILP** (Park et al., 2024, Hilbert representations). It learns a temporal-distance-preserving latent from state-only data. [ID from memory, unverified: arXiv 2402.15567]
- **TD-InfoNCE / Contrastive Difference Predictive Coding** (Zheng, Salakhutdinov, Eysenbach, ICLR 2024). It is a TD version of InfoNCE for goal-conditioned RL. The authors report it is about 20x more sample-efficient than the successor representation in tabular settings, with +9% success on offline benchmarks. LAPIS uses this critic over (state, latent action) pairs, making it action-free. — [arXiv 2310.20141](https://arxiv.org/abs/2310.20141) [verified]
- **Contrastive RL** (Eysenbach et al., NeurIPS 2022). It is a LAPIS baseline. — CRL arXiv 2206.07568 [ID from memory, unverified]
- **Diffused Value Function (DVF)** (Mazoure et al., Apple, 2023). A diffusion model is pretrained on state sequences without reward or action labels, provided some representation of the logging policy is known. The authors claim it matches or sometimes beats offline RL baselines on PyBullet tasks. It is not hierarchical. — [arXiv 2306.07290](https://arxiv.org/abs/2306.07290) [verified]
- **LAQ** (Chang, Gupta, Gupta, ICLR 2022, "Learning value functions from undirected state-only experience"). It runs Q-learning over latent actions from state-only data, but executes with a hand-specified controller. LAPIS calls it its "most closely related" prior work. — [LAPIS Sec. 2](https://arxiv.org/html/2611.24482v1) [verified]; arXiv ID not checked
- **HIQL** (Park, Ghosh, Eysenbach, Levine, NeurIPS 2023). It trains a goal-conditioned V with an action-free IQL variant and extracts high-level (subgoal) and low-level policies from it, so the value can be trained on action-free data. The objective is unbiased only under deterministic dynamics. **Hierarchical.** — [arXiv 2307.11949](https://arxiv.org/abs/2307.11949) [verified]
- **Flattening Hierarchies with Policy Bootstrapping** (2025). It uses an action-free, multi-step AWR variant for the high-level policy, treating subgoal states as "actions". It is hierarchy-related and action-free at the high level. — [arXiv 2505.14975](https://arxiv.org/abs/2505.14975) [title/summary via search; details not read]

### Inferences
- Hierarchical, action-free value methods that are directly comparable to QSIA: HIQL (V only, AWR subgoal policy) and SHARSA (from QSIA's own baseline list; SARSA-style with flow policies, but it trains on action-labeled data in its original form). Flattening Hierarchies is a possible additional comparison. QSIA's specific additions are the action-free high-level **Q(s, g, subgoal)** with rejection sampling, and the latent intention from forward dynamics.
- ICVF is the natural "intention" baseline or ablation for the controllable-intentions follow-up. Its intentions are value-defined, while QSIA's come from forward dynamics.
- TMD and TD-InfoNCE are strong flat action-free critic candidates. LAPIS already shows that TD-InfoNCE works over latent actions on visual OGBench.

### Gaps
- VIP, LIV, HILP, ICVF, QRL and CRL arXiv IDs were not re-verified this session.
- No TMD or HILP numbers on action-free OGBench splits were found.

## Q2. Semi-supervised offline RL with few action labels: SS-ORL, VPT-style IDM pseudo-labeling, latent-action methods, LAPIS

### Takeaway
LAPIS ([RECENT], 18 Nov 2026) is the strongest and most directly comparable concurrent work. It runs visual OGBench at 5% and 1% labels against SS-ORL, VPT-RL, GCIVL and HIQL, and wins on almost every task. However, it is **not hierarchical**, its theory assumes deterministic dynamics, it has no real robot or real video, and it does **not cite QSIA, LAOM or SHARSA**.

### Cited Findings
- **SS-ORL** (Zheng, Henaff, Amos, Grover, ICML 2023). It trains an inverse dynamics model (IDM) on the labeled data, pseudo-labels the action-free trajectories, then runs offline RL on the union. — [arXiv 2210.06518](https://arxiv.org/abs/2210.06518) [verified]
- **VPT** (Baker et al., NeurIPS 2022) is the original IDM pseudo-labeling approach, applied to Minecraft video. — arXiv 2206.11795 [ID from memory, unverified]
- **LAPO** (Schmidt & Jiang, ICLR 2024, "Learning to act without actions"). It learns latent actions from video, decodes them with a small labeled set, and fine-tunes with online PPO. — [arXiv 2312.10812](https://arxiv.org/abs/2312.10812) [verified]
- **LAOM** (Nikulin et al., ICML 2025). LAPO degrades badly with action-correlated distractors (Distracting Control Suite). Reusing about 2.5% of ground-truth action labels during latent-action learning helps substantially. The workshop version reports an 8x linear-probe improvement for LAOM. — [arXiv 2502.00379](https://arxiv.org/abs/2502.00379) [verified]
- **Semi-Supervised VLA** (2026). It addresses label scarcity for VLAs with teacher-policy pseudo-actions rather than a LAM. **[RECENT, if submitted after May 2026; date not checked]** — [arXiv 2606.21493](https://arxiv.org/abs/2606.21493) [title via search only]

#### LAPIS in detail — [arXiv 2611.24482](https://arxiv.org/abs/2611.24482), [HTML](https://arxiv.org/html/2611.24482v1) [all verified from the HTML and PDF text]
- **Title, authors and date:** "Latent Action Policies from Suboptimal Data". Ki, Chen, Seo, Lee, Kim, Byung-Jun Lee, Li Zhao (Korea University and Microsoft Research Asia). v1, 18 Nov 2026. **[RECENT]**
- **Method:**
  - An IDM-based latent action model (LAM) is trained on action-free data, with latent z_t = I(s_t, s_{t+H}) and H = 3 (a finite codebook).
  - A goal-conditioned TD-InfoNCE contrastive critic scores (state, latent) transitions, with future states as goals.
  - A conditional flow policy is trained on critic-gated ("high-value branch") transitions plus all transitions, with classifier-free guidance (w = 3) at inference.
  - A decoder trained on labels maps latents to physical actions. Only the first decoded action is executed before replanning.
  - The method is **not hierarchical**: it is a flat latent-action policy plus a decoder.
- **Theory:** Latent policy improvement transfers exactly to physical return under deterministic dynamics, for batch-constrained policies (Theorem 1). Stochastic dynamics are only bounded in Appendix D.3. They show that latent realizability is state-dependent: 73% of cross-state latent transfers exceed their error threshold.
- **Benchmarks:**
  - Visual OGBench (64x64 RGB): antmaze medium, large, giant and teleport; cube single, double, triple and quadruple; scene. 4 seeds, 5 tasks x 20 episodes.
  - Visual D4RL Franka Kitchen (partial and mixed).
  - Label fractions: 100%, 5% and 1%.
- **Baselines:**
  - Table 1: GCBC, F-GCBC, GCIVL, GCIQL, QRL, HIQL, CRL. At 5%, these run on top of a LAM.
  - Table 3 (limited labels): SS-ORL, VPT-RL, GCIVL, HIQL.
  - Kitchen: GCIQL, CRL.
  - **No SHARSA, no LAOM, no ICVF, no hierarchical flow baseline.**
- **Baseline implementations:**
  - SS-ORL: L2-regression IDM on labeled transitions, then pseudo-labels, then an expectile value loss with an AWR actor.
  - VPT-RL: the same IDM pseudo-labels, plus LAPIS's own value-guided CFG flow-policy extraction applied to physical actions.

**Table 3, success rate % at 5% labels** (SS-ORL / VPT-RL / GCIVL / HIQL / **LAPIS**):

| Task | SS-ORL | VPT-RL | GCIVL | HIQL | LAPIS |
|---|---|---|---|---|---|
| antmaze-medium | 23±3 | 11±2 | 2±1 | 42±38 | **49±3** |
| antmaze-large | 6±1 | 4±2 | 0±1 | 7±13 | **10±2** |
| antmaze-giant | 1±1 | 0 | 0 | 0 | 0 |
| antmaze-teleport | 13±1 | 8±1 | 3±3 | 12±12 | **21±3** |
| cube-single | 55±3 | 48±6 | 0 | 24±8 | **62±5** |
| cube-double | 11±6 | 17±13 | 0 | 5±2 | **31±6** |
| cube-triple | 9±5 | 15±9 | 0 | 13±4 | **20±0** |
| cube-quadruple | 0 | 2±3 | 0 | 6±1 | **14±3** |
| scene | 0 | 0 | 0 | 5±1 | **29±4** |

**1% labels:** LAPIS scores 29±6, 7±3, 0, 11±2, 50±6, 20±8, 17±1, 10±3 and 9±3 on the same tasks in the same order. All baselines are at or near 0, with a maximum of 4.

**Table 1, 5% labels with a LAM** (an important caveat):
- LAM+HIQL scores 89±2 on antmaze-medium, 49±4 on antmaze-large and 34±3 on antmaze-teleport. LAPIS scores 49, 10 and 21 on the same tasks.
- LAPIS† (IDQL-style selection) scores 89±4, 58±6 and 39±6.
- So on navigation, a **hierarchical** method on top of a LAM beats LAPIS's own gate. LAPIS wins on manipulation: on cube-double, LAPIS scores 31 vs 18 for LAM+HIQL, and on scene 29 vs 22.

**Table 1, 100% labels:**
- HIQL scores 94 on antmaze-medium and 66 on antmaze-large. CRL scores 95, 85, 47 (giant) and 51 (teleport).
- LAPIS scores 48, 14, 0 and 23 on the same four tasks.
- LAPIS matches or beats the baselines only on cube-triple (22), cube-quadruple (16) and scene (45).

**Kitchen, 5% labels:** LAPIS scores 44 (partial) and 41 (mixed). CRL scores 26 and 25.

**Citations:**
- LAPIS cites ICVF (Ghosh et al. 2023), HIQL, SS-ORL, VPT, LAPO, LAQ, LAPA (Ye et al., ICLR 2025), IGOR, villa-X, AdaWorld, Genie, "What do LAMs learn" (Zhang et al. NeurIPS 2025), CFGRL, IDQL, Flow Q-learning and TD-InfoNCE.
- **It does NOT cite LAOM (Nikulin et al.), SHARSA/Horizon Reduction, QSIA, V-PTR, VIP, LIV or HILP.** This was checked by grepping the full extracted PDF reference list.

**Stated limitations (Appendix G.2):**
- Simulation only.
- No action-dependent rewards.
- No real robot and no language conditioning.
- Exact results rely on deterministic dynamics, outcome identifiability, a batch-exact decoder and Markov state.
- Teleport violates the determinism assumption (Appendix F.4).
- CFGRL-style guidance applied directly in latent space does not consistently help.

### Inferences
- For QSIA, the strongest baselines to add are **LAPIS** (5% and 1%) and **LAM+HIQL** (Table 1 of LAPIS: very strong on antmaze at 5%). SS-ORL and VPT-RL are cheap pseudo-label baselines that LAPIS shows are weak at 1%.
- LAPIS's weakness on antmaze-large and antmaze-giant, and its beating by LAM+HIQL, supports QSIA's hierarchical argument directly. A QSIA vs LAPIS comparison on the same visual OGBench tasks at 5% and 1% labels would be the clearest positioning experiment.
- LAPIS ignores distractors and exogenous noise (LAOM's setting). QSIA's paper already includes a goal-conditioned LAOM baseline, which is a point of differentiation.
- LAPIS's critic is a flat TD-InfoNCE Q(s, z, g) over latent actions. QSIA's is a SARSA-style Q(s, g, subgoal) over states. These are different design axes, latent-action space vs subgoal space, and the difference is worth stating explicitly.

### Gaps
- LAPIS reports visual OGBench only. It is unknown here whether QSIA's OGBench experiments are state-based or visual, so the numbers may not be directly comparable.
- LAPIS v1 was posted after QSIA's TMLR submission, which may explain why it does not cite QSIA. Not verified.

## Q3. Offline GCRL with partial action labels on OGBench: who uses action-free splits, and what numbers?

### Takeaway
Two works use OGBench with label-limited or action-free splits: QSIA (official repo) and LAPIS (5% and 1% on visual OGBench, with numbers above). HIQL's design supports action-free value training, but its paper's experiments predate OGBench. No other 2025-2026 OGBench papers with action-free splits were found.

### Cited Findings
- OGBench has 8 environment types and 85 datasets. Its reference implementations are GCBC, GCIVL, GCIQL, QRL, CRL and HIQL. — [arXiv 2410.20092](https://arxiv.org/abs/2410.20092) [verified], [GitHub](https://github.com/seohongpark/ogbench)
- The QSIA official code uses OGBench datasets with full-label and action-limited runs, e.g. a reduced antsoccer-arena-navigate split. It builds on horizon-reduction (SHARSA) code. — [GitHub isaacbmt/action-free-offline-gcrl](https://github.com/isaacbmt/action-free-offline-gcrl)
- LAPIS numbers on visual OGBench at 5% and 1% labels are given in Q2. — [arXiv 2611.24482](https://arxiv.org/html/2611.24482v1)
- SHARSA ("Horizon Reduction Makes RL Scalable", Park et al. 2025) is QSIA's codebase ancestor. — arXiv 2506.04168 [ID from memory, unverified]

### Inferences
- The OGBench partial-label setting is still thinly populated. QSIA and LAPIS appear to be the main entrants, and they evaluate different tasks: LAPIS uses visual antmaze, cube and scene. A shared protocol (label fraction x task) is an open contribution.

### Gaps
- An extended search found no TMD, HILP, ICVF or QRL results on OGBench action-free splits. Absence is not proven.

## Q4. Critic-guided test-time sampling or subgoal selection, and VLAs: is the value learning action-free?

### Takeaway
None of the three named VLA works learns its value without actions in a way comparable to QSIA:
- Guided Action Flow uses an action-chunk Q, so it needs actions.
- V-VLAPS uses a Monte Carlo value head trained on VLA rollouts.
- WAV scores *predicted video futures* with a value module, but trains it on action-labeled expert demonstrations.

WAV is the closest to "value-guided planning over video subgoals", but it is not hierarchical and not action-free.

### Cited Findings
- **Guided Action Flow** (Yang, Jiang, Sheng, Tang; 2 Jul 2026) **[RECENT]**.
  - Method: it keeps SmolVLA frozen and uses a learned action-chunk critic to guide the reverse-time flow sampler.
  - Critic data: the critic is learned from robot task rollouts. Because it is an action-value whose gradient steers sampling, it requires actions; the page implies this rather than stating it.
  - Results on 6 real tasks: 60.0% → 82.5%. Under lighting and distractor shifts: 34.2% → 49.2%. Critic size: about 2.7M parameters.
  - The authors name critic generalization and uncertainty-aware guidance as bottlenecks.
  - — [arXiv 2607.02092](https://arxiv.org/abs/2607.02092) [verified abstract page]
- **V-VLAPS** (Ren, Salamatian, Pattison, Neary; v1 2 Jan 2026, now v3; ICML 2026).
  - Method: a lightweight value head predicts MC returns from offline VLA rollouts and guides MCTS over VLA actions.
  - The v3 numbers are mixed: it matches the value-free baseline at the default search budget. With a larger budget it improves on all suites (+6 pp LIBERO-Object, +4 pp LIBERO-10).
  - v1 claimed more than +5 pp with 5-15% fewer simulations, so the claims narrowed between versions.
  - — [arXiv 2601.00969](https://arxiv.org/abs/2601.00969) [verified via search of the abstract page; not opened]
- **WAV, World-Value-Action Model** (Li, Zhang et al., Westlake; 16 Apr 2026; NeurIPS 2026 poster).
  - Method: a video world model predicts future rollouts, a value module scores them, MPPI-style iterative refinement keeps the elite noise samples, and actions are decoded from the refined video and value features.
  - Value training: the value is trained in stage 2 on expert demonstrations to regress discounted return (rule-based dense reward from ReinboT; a sparse reward gives a similar 98.4 vs 98.1). The return is defined over state-action pairs, so it is not action-free. The excerpt did not say whether video-only data can train it.
  - No hierarchy.
  - LIBERO average 98.1: Spatial 99.6, Object 100, Goal 98.6, Long 94.4. Without latent planning it drops to 96.4. Baselines: VLA-Adapter 97.3, OpenVLA-OFT 97.1, π0.5 96.8.
  - Real dual-arm Piper: 35.6% (GE-ACT) → 75.6%.
  - — [arXiv 2604.14732](https://arxiv.org/html/2604.14732) [verified HTML]
- Related, not read:
  - Q-VGM (off-policy fine-tuning of flow VLAs) **[RECENT]** — [arXiv 2606.08015](https://arxiv.org/abs/2606.08015)
  - Adjoint Guidance Flow (NeurIPS 2026; distills critic guidance) — [NeurIPS listing](https://neurips.cc/virtual/2026/164356); arXiv ID not found
- **LAPIS** also does critic-guided test-time sampling: it uses CFG with w > 1, and LAPIS† uses IDQL-style critic selection of samples. LAPIS† beats plain LAPIS on antmaze at 5% (89 vs 49 on medium). The critic is action-free over latent actions. — [arXiv 2611.24482](https://arxiv.org/html/2611.24482v1)
- IDQL (critic-based resampling of diffusion samples) is the generic precedent for QSIA's rejection sampling. — arXiv 2304.10573 (as listed in the LAPIS bibliography)

### Inferences
- Value-guided selection over *video or subgoal futures* with an *action-free* value appears unoccupied in the VLA literature. WAV comes closest but uses demo-trained values and no hierarchy. This supports QSIA's planned "value-guided hierarchy over video subgoals" follow-up.
- LAPIS† shows that critic-based sample selection gives large gains in the action-free regime. That is indirect evidence for QSIA's rejection-sampling design.

### Gaps
- The full Guided Action Flow and V-VLAPS papers were not read. The reward labels of the V-VLAPS value and the exact critic data of Guided Action Flow were not verified.

## Q5. Gaps in the field (what remains open for QSIA follow-ups)

### Takeaway
The open space is the combination of **hierarchy + action-free value + robustness + real video**. Each surveyed method covers at most one or two of these.

### Cited Findings
- **No hierarchy:** LAPIS is flat, and its own Table 1 shows LAM+HIQL beating it on antmaze at 5% labels. — [LAPIS](https://arxiv.org/html/2611.24482v1)
- **Determinism assumption:** HIQL's action-free value is unbiased only under deterministic dynamics ([HIQL](https://arxiv.org/abs/2307.11949)). LAPIS's transfer theorem also assumes determinism, and teleport violates it ([LAPIS App. F.4, G.2](https://arxiv.org/html/2611.24482v1)).
- **Exogenous noise and distractors:** LAOM shows latent actions fail with action-correlated distractors unless about 2.5% labels supervise them ([arXiv 2502.00379](https://arxiv.org/abs/2502.00379)). LAPIS does not evaluate distractors and does not cite LAOM.
- **Real video and real robots:** V-PTR uses real human video plus a real WidowX, but it is flat ([arXiv 2309.13041](https://arxiv.org/abs/2309.13041)). LAPIS is simulation only (G.2). WAV and Guided Action Flow run on real robots, but their values use action-labeled demos or rollouts.
- **Language:** LAPIS lists language-conditioned control as future work. — [LAPIS G.1](https://arxiv.org/html/2611.24482v1)

### Inferences
- **Controllable intentions:** ICVF (value-defined intentions) and LAPIS (state-dependent realizability of latents: 73% of cross-state transfers fail) are the key references.
  - QSIA's forward-dynamics intention should be tested for state-dependent realizability, and compared with ICVF-style intentions.
  - It should also be tested under LAOM-style distractors.
- **Baseline set for the follow-up:** LAPIS / LAPIS†, LAM+HIQL, SS-ORL, VPT-RL, goal-conditioned LAOM, SHARSA, ICVF-based representation, plus TMD or TD-InfoNCE as flat action-free critics.

### Gaps
- No work was found that trains a hierarchical value on real action-free video for subgoal selection on OGBench-like tasks. This absence is based on limited searching (about 15 queries) and is not exhaustive.
