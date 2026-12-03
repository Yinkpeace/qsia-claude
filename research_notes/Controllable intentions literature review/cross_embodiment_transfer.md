# Cross-Embodiment Intention Transfer: Human and Other-Embodiment Video to Robot Policies and VLAs (2022-2026)

Date compiled: 2026-11-27. Papers from the last 6 months (June-Nov 2026) are tagged **[RECENT]**.

Verification legend:
- **[V-fetched]**: I opened the arXiv abstract page or a search result quoting it during this session.
- **[V-memory]**: the arXiv ID and content are from my training knowledge (cutoff June 2026) and were not re-fetched this session. I am confident in them, but spot-check before citing.
- **[UNVERIFIED]**: the ID or details are uncertain.

Scope note: I opened only abstract pages, not full PDFs. Where a mechanism detail (a loss term, for example) is not in the abstract, I say so.

---

## Q1. Embodiment-invariant latent actions and plans: how is invariance enforced?

### Takeaway
Almost every latent action model (LAM) gets "embodiment invariance" implicitly, not by an explicit invariance constraint. They use an inverse/forward-dynamics bottleneck between frames (LAPA, IGOR, Moto, villa-X, CLAM, LAOF, GR00T), sometimes with task or language conditioning to drop task-irrelevant dynamics (UniVLA). Invariance is then hoped to come from bottleneck capacity plus mixed human and robot training data. Newer work (2026) adds stronger cross-embodiment anchors: contrastive alignment to a robot-action vocabulary (CLAP), a unified end-effector geometry representation (GALA), optical flow (LAOF), and behavior-aligned intermediates (end-effector traces). None of these defines invariance as "same latent under an embodiment intervention with fixed intention". That framing is open.

### Cited Findings

**Foundational LAMs**
- **Genie** (Bruce et al., 2024) learns discrete latent actions from unlabeled internet video using a VQ inverse-dynamics model and a dynamics model. It is the template LAPA, IGOR and Moto build on. — [arXiv:2402.15391](https://arxiv.org/abs/2402.15391) [V-memory]
- **LAPO** (Schmidt & Jiang, ICLR 2024) recovers latent actions from observation-only data with an IDM/FDM pair and a bottleneck. A small labeled set then decodes the latents to real actions. The setting is single-embodiment (Procgen). This is the closest conceptual ancestor of QSIA's "latent from action-free data, decode with few labels". — [arXiv:2312.10812](https://arxiv.org/abs/2312.10812) [V-memory]
- **LAPA** (Ye et al., ICLR 2025) does VQ-VAE latent-action quantization on video, pretrains a VLM to predict latent actions, and fine-tunes on a small amount of robot action data. It reports that pretraining on human manipulation video (Something-Something v2) transfers to robots. Invariance is implicit: the latent encodes the visual delta between frames whoever the agent is. — [arXiv:2410.11758](https://arxiv.org/abs/2410.11758) [V-memory]
- **IGOR** (Chen et al., 2024, Microsoft) learns "Image-GOal Representations" as a shared latent action space for humans and robots. It trains on mixed robot and human video and demonstrates "motion transfer": a latent action extracted from a human video is applied to a robot frame through the world model. Invariance is implicit through the shared compressed latent space. — [arXiv:2411.00785](https://arxiv.org/abs/2411.00785) [V-memory]
- **Moto** (Chen et al., 2024) uses a latent motion tokenizer (VQ) over video. A GPT is pretrained autoregressively on motion tokens, then co-fine-tuned with robot actions. Tokens are claimed to be embodiment-agnostic "motion language". — [arXiv:2412.04445](https://arxiv.org/abs/2412.04445) [V-memory]

**Task-centric and structured LAMs**
- **UniVLA** (Bu et al., RSS 2025) learns "task-centric" latent actions in DINOv2 feature space rather than pixels. It uses two stages: first, latents conditioned on the language instruction absorb task-irrelevant dynamics such as camera motion and distractors; then task-centric latents are learned. This is the most explicit attempt to *factor out* nuisance dynamics. Invariance to embodiment and to distractors comes from the feature space plus language conditioning, not from an embodiment-specific loss. Evaluated on LIBERO, CALVIN, SimplerEnv-Bridge, R2R navigation and real robots. — [arXiv:2505.06111](https://arxiv.org/abs/2505.06111) [V-memory]
- **villa-X** (2025) adds proprioceptive/end-effector supervision to the latent action model, so latents are grounded in physical motion. A joint latent-action expert and robot-action expert sit inside a VLA. Evaluated on SimplerEnv and LIBERO. — [arXiv:2507.23682](https://arxiv.org/abs/2507.23682) [V-memory]
- **CLAM** (Liang et al., USC, 2025) argues latent actions should be *continuous*, not discretized, for fine-grained control. It trains the action decoder *jointly* with the LAM on a small labeled set, so the latent stays decodable. It reports a 2-3x success improvement over the best baseline on DMControl, MetaWorld and a real WidowX. — [arXiv:2505.04999](https://arxiv.org/abs/2505.04999) [V-fetched via search snippet]; [project page](https://clamrobot.github.io/)
- **LAOF** (Bu et al., CVPR 2026) adds an optical-flow decoder from latent actions. Flow pseudo-labels come from a pretrained flow foundation model. The physical-motion constraint makes latents robust to distractors. The LAOF-Action variant uses action supervision where labels exist and flow elsewhere. Without action labels, it matches or beats action-supervised methods trained with 1% of labels. Benchmarks are LIBERO, RL tasks, and a real ARX-R5 drawer task. — [arXiv:2511.16407](https://arxiv.org/abs/2511.16407) [V-fetched via search snippet]
- **Latent action learning under distractors** (Nikulin et al., 2025) shows standard LAMs fail with action-correlated distractors. Small amounts of action supervision during LAM training fix much of this. This is relevant to QSIA's few-label decoder design. — [arXiv:2502.00379](https://arxiv.org/abs/2502.00379) [V-memory; title and ID fairly confident]
- **Motus** (Dec 2025, CVPR 2026) is a "unified latent action world model". It uses a Mixture-of-Transformers combining a video generator (Wan2.2-5B) and a VLM (Qwen3-VL-2B), about 8B parameters in total, and pixel-level "delta action" latent actions. Training has three phases: video pretraining, latent action pretraining, then *embodiment-specific action fine-tuning*. That last phase matches the "shared latent, embodiment-specific decoder" split. Reported gains are +15-45% in simulation and +11-48% in the real world over prior SOTA. — [arXiv:2512.13030](https://arxiv.org/abs/2512.13030) [V-fetched via search snippet]
- **GR00T N1** (NVIDIA, 2025) is a humanoid foundation VLA. Action-free human and "neural" (video-generated) trajectories are labeled with latent actions from a VQ latent-action model, or with an IDM. The LAM is then used as a separate "embodiment" token during pretraining. Invariance is implicit and the latent is treated as one more embodiment. — [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) [V-memory]
- **CLAP** (Zhang et al., Jan 2026) first learns an action-token vocabulary from *robot* trajectories (Act-VAE). It then contrastively aligns human visual transitions to those tokens, so human video maps into a "physically grounded" latent action space rather than an appearance-reconstruction space. The goal is to reduce the "visual entanglement" of earlier LAMs. It adds a rectified-flow action head (CLAP-RF) and Knowledge Matching regularization. This is the most explicit *alignment-based* invariance mechanism among LAMs. The abstract gives no benchmark names. — [arXiv:2601.04061](https://arxiv.org/abs/2601.04061) [V-fetched]
- **GALA** (Liu, Yuan, Zhu, Guo, Chen; submitted 18 Sep 2026) **[RECENT]** argues image-based LAMs miss fine end-effector (finger-level) motion. It adds geometric latent actions from 3D point-cloud end-effector motion. Naive point clouds give fine but poorly *shared* latents, so GALA introduces a **Unified End-effector Motion Representation (UEMR)** to make geometric latents cross-embodiment. It uses two streams: visual latents (scene dynamics) plus geometric latents (shared end-effector articulation). It trains on multi-embodiment data including egocentric human video and reports 68.3% on RoboCasa-GR1 and 75.5% in the real world. It also evaluates cross-embodiment retrieval, a useful invariance metric. The abstract does not specify the loss that enforces invariance. — [arXiv:2609.21948](https://arxiv.org/abs/2609.21948) [V-fetched]
- **What Matters for Latent Actions in Robot Learning** (Bu et al., Aug 2026) **[RECENT]** is the first large empirical study. It puts LAMs in a common autoencoding framework and tests 41 design choices across modeling paradigm, objectives/regularization, and integration strategy. It also tests four proxy metrics of latent quality for whether they predict downstream success. The main conclusion is that fine-tuning VLM backbones with latent actions gives the best initialization. The abstract names neither the benchmarks ("three widely used") nor any cross-embodiment findings. — [arXiv:2608.19613](https://arxiv.org/abs/2608.19613) [V-fetched]

**Cross-embodiment VLAs with explicit human-robot unification**
- **Emergence of Human to Robot Transfer in VLAs** (Kareer, Pertsch, ..., Levine, Finn, Nair; Dec 2025) co-trains a VLA on human video plus robot data. Human-to-robot transfer *emerges only after* enough diverse robot pretraining (scenes, tasks, embodiments), which yields embodiment-agnostic representations. It nearly doubles performance on generalization settings seen only in human data. No explicit invariance loss is used: invariance is claimed to emerge from scale and diversity. — [arXiv:2512.22414](https://arxiv.org/abs/2512.22414) [V-fetched]
- **Being-H0.5** (Jan 2026): "Scaling Human-Centric Robot Learning for Cross-Embodiment Generalization". I saw the title only in search results and did not read the abstract. — [arXiv:2601.12993](https://arxiv.org/abs/2601.12993) [title V-fetched; content UNVERIFIED]
- **Data Analogies Enable Efficient Cross-Embodiment Transfer** (Mar 2026). Title only, from search. — [arXiv:2603.06450](https://arxiv.org/abs/2603.06450) [content UNVERIFIED]
- **Learning Action Priors for Cross-embodiment Robot Manipulation** (Jun 2026) **[RECENT]**. Title only, from search. — [arXiv:2606.26095](https://arxiv.org/abs/2606.26095) [content UNVERIFIED]

### Inferences
- Invariance mechanisms fall into five groups:
  1. **Bottleneck only**: LAPA, IGOR, Moto, Genie, GR00T.
  2. **Nuisance factorization through conditioning**: UniVLA uses language to absorb task-irrelevant dynamics.
  3. **Physical grounding anchors**: villa-X (proprioception), LAOF (flow), GALA (unified end-effector geometry).
  4. **Contrastive alignment to a robot action vocabulary**: CLAP.
  5. **Emergent from scale**: Kareer et al. 2025.
- Groups 3 and 4 are closest to "intention invariant, decoder embodiment-specific". Even these constrain the *motion* latent, not the *intention* or *goal*. A human hand latent and a gripper latent can share an intention while their motions differ. That is exactly where QSIA's value-defined intention (rather than a frame-delta latent) differs.
- Motus's three-phase recipe (shared latent, then embodiment-specific action fine-tuning) and CLAM/LAPO's joint few-label decoder are the closest structural analogues to the proposed "only the decoder is embodiment-specific" design.
- Cross-embodiment retrieval (GALA) and proxy-metric studies (What Matters...) are candidate *invariance metrics* that a QSIA follow-up could report.

### Gaps
- I could not confirm the exact loss in GALA's UEMR, or which LAMs and benchmarks "What Matters..." compares, without the full PDFs.
- I found no LAM that adds an explicit embodiment-invariance penalty (adversarial embodiment classifier, HSIC/MMD across embodiments, or a counterfactual consistency loss). This is absent from the abstracts I saw, but I have not ruled it out.

---

## Q2. Human-video-to-robot transfer through intermediate representations

### Takeaway
The intermediate representations are point or object tracks, flow, end-effector traces, subgoal images or videos, hand poses, and retargeted demonstrations. The recurring 2026 finding is that **end-effector traces and object-centric motion transfer best across embodiments**. Pixel subgoals need an embodiment-specific grounding step: an IDM, goal-conditioned exploration, or tracking.

### Cited Findings

**Tracks, flow, keypoints**
- **ATM, Any-point Trajectory Modeling** (Wen et al., RSS 2024) pretrains a track predictor on action-free video, predicting future trajectories of arbitrary 2D points. A track-guided policy is then trained with few demonstrations. Evaluated on LIBERO-derived suites and includes human-video transfer experiments. — [arXiv:2401.00025](https://arxiv.org/abs/2401.00025) [V-memory]
- **Track2Act** (Bharadhwaj et al., 2024) predicts point tracks from web video conditioned on a goal image. The predicted tracks turn into a rigid transform for the robot, and a residual policy is learned from a little robot data. It works zero-shot across embodiments because tracks are object-centric. — [arXiv:2405.01527](https://arxiv.org/abs/2405.01527) [V-memory]
- **Im2Flow2Act** (Xu et al., CoRL 2024) generates *object flow* from human video and executes it with a flow-conditioned policy trained in simulation. The robot does not need to see human motion: invariance comes from object-centricity. — [arXiv:2407.15208](https://arxiv.org/abs/2407.15208) [V-memory]
- **AMPLIFY** (Collins et al., 2025) gives actionless motion priors. It tokenizes keypoint tracks into a compact motion code (forward model trained on any video) and decodes with an inverse model trained on few robot actions. The design separates "what moves" (embodiment-agnostic, from human or any video) from "how to act" (embodiment-specific). That is structurally the same split as the QSIA follow-up. — [arXiv:2506.14198](https://arxiv.org/abs/2506.14198) [V-memory; ID supplied by user, content from memory]
- **AVDC** (Ko et al., ICLR 2024) synthesizes a video and derives actions from dense correspondences (flow) without action labels. — [arXiv:2310.08576](https://arxiv.org/abs/2310.08576) [V-memory]
- **TrajSkill** (Oct 2025) conditions on sparse 2D trajectories extracted from human demos to "abstract away embodiment" and generate robot-executable videos. — [arXiv:2510.07773](https://arxiv.org/abs/2510.07773) [V-fetched via search snippet]
- **SeeTraceAct** (Son et al., Jun 2026, CoRL 2026) **[RECENT]** is a demo-conditioned VLA. It conditions on one demonstration video from a *different embodiment* (human or humanoid) and predicts visibility-aware future end-effector traces. It introduces the **RoboCasa-DC** benchmark, which pairs RoboCasa robot trajectories with new humanoid demos and has 4 settings. It is best on all RoboCasa-DC settings and gains +9.5 pp in the real world with a Franka conditioned on human demos. — [arXiv:2606.02745](https://arxiv.org/abs/2606.02745) [V-fetched]
- **Cross-Embodiment Transfer via Behavior-Aligned Representations** (Sridhar, Gao, Yang, Mercat, Belkhale, Sadigh; Jul 2026) **[RECENT]** compares bounding boxes, language motions and end-effector traces as intermediates in VLAs. It introduces the **RoboCasa-X** simulation benchmark: three RoboCasa pick-and-place/faucet tasks plus "Flip Mug Upright", with prior datasets XP-900 and XP-3K of 300 or 1000 demos per task per embodiment. Policies pretrain on source robots and co-fine-tune on the target. End-effector traces are "particularly beneficial for transfer". Representations help more with larger priors and can exploit action-free data. Sim-to-real gain is +28% task progress. — [arXiv:2607.27549](https://arxiv.org/abs/2607.27549) [V-fetched]

**Subgoal images and videos (video models as planners)**
- **UniPi** (Du et al., NeurIPS 2023) does text-conditioned video generation as a policy, with an IDM to extract actions. — [arXiv:2302.00111](https://arxiv.org/abs/2302.00111) [V-memory]
- **SuSIE** (Black et al., ICLR 2024) uses an image-editing diffusion model (InstructPix2Pix), fine-tuned on video, to propose subgoal images. A low-level goal-conditioned policy reaches them. It reports CALVIN SOTA at the time and real-robot results. — [arXiv:2310.10639](https://arxiv.org/abs/2310.10639) [V-memory]
- **Video Language Planning (VLP)** (Du et al., 2023) runs tree search over video-model rollouts guided by a VLM policy and a VLM *heuristic value function*, then uses goal-conditioned policies to execute. — [arXiv:2310.10625](https://arxiv.org/abs/2310.10625) [V-memory]
- **Grounding Video Models to Actions through Goal-Conditioned Exploration** (Luo & Du, ICLR 2025 Spotlight) uses generated video frames as visual goals for exploration. It learns continuous actions with *no* rewards, action labels or masks, and needs no IDM trained on embodiment-specific data. Evaluated on LIBERO (8 tasks), MetaWorld (6), CALVIN (4) and iTHOR navigation (12). — [arXiv:2411.07223](https://arxiv.org/abs/2411.07223) [V-fetched]
- **Gen2Act** (Bharadhwaj et al., 2024) generates a *human* video of the task zero-shot with a web video model. A robot policy conditioned on that generated human video, with an auxiliary track-prediction loss, executes it. The human video is an embodiment-agnostic intention carrier. — [arXiv:2409.16283](https://arxiv.org/abs/2409.16283) [V-memory]
- **Dreamitate** (Liang et al., 2024) fine-tunes a video generator on human demos with a tracked tool. It "imagines" the tool trajectory and tracks it with the robot, so the tool is the invariant intermediate. — [arXiv:2406.16862](https://arxiv.org/abs/2406.16862) [V-memory]
- **DreamGen / GR00T-Dreams** (NVIDIA, 2025) fine-tunes a video world model to generate "neural trajectories", which are labeled with latent actions or an IDM for policy training. — [arXiv:2505.12705](https://arxiv.org/abs/2505.12705) [V-memory; ID fairly confident]
- **Video Generators are Robot Policies** (2025) trains video and action generation jointly end-to-end. — [arXiv:2508.00795](https://arxiv.org/abs/2508.00795) [V-fetched via search snippet]
- **VISTA**: I could not identify the specific VISTA paper meant, so I give no arXiv link. — [UNVERIFIED]

**Human-robot alignment objectives**
- **XSkill** (Xu et al., CoRL 2023) discovers cross-embodiment skill prototypes from unlabeled human and robot video. It uses self-supervised clustering with a Sinkhorn/prototype objective and temporal augmentation to force human and robot clips into a *shared skill space*, then conditions a diffusion policy on the skills. It is one of the few with an explicit invariance objective. — [arXiv:2307.09955](https://arxiv.org/abs/2307.09955) [V-memory]
- **MimicPlay** (Wang et al., CoRL 2023) trains a high-level latent planner on human play data (3D hand trajectories) and a low-level robot policy on a small amount of teleop data. The latent plan is the shared intention. — [arXiv:2302.12422](https://arxiv.org/abs/2302.12422) [V-memory]
- **EgoMimic** (Kareer et al., 2024) co-trains on egocentric human (Aria glasses) and robot data. It aligns them through a unified action space (normalized hand and end-effector 3D trajectories), visual masking of embodiment, and shared encoders. — [arXiv:2410.24221](https://arxiv.org/abs/2410.24221) [V-memory]
- **Phantom** (Lepert et al., 2025) trains robot policies from human video alone. It maps human hand poses to end-effector actions and inpaints (overlays) a rendered robot over the human, so observations are embodiment-swapped. This is effectively an *explicit counterfactual edit of the observation*. — [arXiv:2503.00779](https://arxiv.org/abs/2503.00779) [V-memory]
- **EgoVLA** (Yang et al., 2025) pretrains a VLA on egocentric human video with predicted wrist and hand actions, then maps to robot hands by retargeting and fine-tunes on a few robot demos. It introduces an Isaac-based humanoid bimanual benchmark. — [arXiv:2507.12440](https://arxiv.org/abs/2507.12440) [V-memory]
- **UniSkill** (2025) learns embodiment-agnostic skill representations from large-scale video for cross-embodiment imitation. — [arXiv:2505.08787](https://arxiv.org/abs/2505.08787) [UNVERIFIED ID]
- **Mirage** (Chen et al., 2024) does zero-shot robot-to-robot transfer by "cross-painting": rendering the source robot over the target robot at test time. This is another observation-level embodiment intervention. — [arXiv:2402.19249](https://arxiv.org/abs/2402.19249) [V-memory]
- **H2RBench** analysis (via search snippet): human and robot trajectories from current methods form "partly separated clusters", i.e. incomplete cross-embodiment alignment. — [arXiv:2609.24778](https://arxiv.org/abs/2609.24778) [snippet-level; not in the abstract I fetched]

**Surveys**
- **From Human Videos to Robot Manipulation** (Feng, Li, ..., Mees, Pollefeys, Yang, Guo; May 2026, IJCAI 2026 Survey Track) groups methods by what they extract from human video: (1) latent action representations, (2) predictive world models, (3) explicit 2D supervision, (4) explicit 3D reconstruction. Open challenges it names: structuring unstructured video into episodes, *grounding video-derived supervision into robot actions across embodiment and viewpoint gaps*, and evaluation protocols that predict real-world transfer. — [arXiv:2606.00054](https://arxiv.org/abs/2606.00054) [V-fetched]
- **From Egocentric Human Video to Robot Manipulation in the Era of Embodied Intelligence** (Wang et al., 10 Nov 2026) **[RECENT]** names the area "Ego2Robot". Its four paradigms are explicit embodiment transfer (convert to robot demos), explicit action/task supervision, egocentric representation pretraining, and latent action/dynamics modeling. Its open challenges are physical feasibility, agent coordination, in-context adaptation, *controlled evaluation*, and *predictive control*. — [arXiv:2611.13610](https://arxiv.org/abs/2611.13610) [V-fetched]
- **Towards Generalist Robot Learning from Internet Video: A Survey** (2024). — [arXiv:2404.19664](https://arxiv.org/abs/2404.19664) [V-fetched via search snippet]

### Inferences
- There are two schools. **Object/effect-centric** methods (Im2Flow2Act, Track2Act, Dreamitate, AMPLIFY, object tracks) get invariance for free by ignoring the agent. **Agent-motion-centric** methods (EgoMimic, EgoVLA, Phantom, end-effector traces) need retargeting or masking. QSIA's "what the human achieved" maps more naturally onto the effect-centric school, which is a useful positioning.
- The convergence on end-effector traces (RoboCasa-X, SeeTraceAct, GALA) suggests a strong baseline representation for any invariance claim. The proposal should beat or complement it.

### Gaps
- None of the intermediate-representation papers I reviewed *learns* which parts of the representation are embodiment-invariant. The invariant part is chosen by hand (objects, tracks, end-effector).
- VISTA was not identified.

---

## Q3. Causal or counterfactual framings (embodiment as intervention, invariant intention)

### Takeaway
This framing is nearly unexplored. The only explicit "causal" cross-embodiment paper I found is **CBST (Oct 2026)**, and it uses causal-beam context selection, not do-interventions on embodiment. Counterfactual *observation edits* (Phantom, Mirage) and counterfactual-action world models (DREAMTRUE) exist, but none frames "what would the robot do to achieve what the human did" as an intervention with an invariant intention variable. The proposed follow-up would be novel.

### Cited Findings
- **Cross-Embodiment Causal Transfer from Human Videos to Robot Manipulation (CBST)** (Zhang, Li, Guo, Hu, Zheng, Qiang; 15 Oct 2026) **[RECENT]**:
  - It asks which knowledge in human video should transfer across morphology and control differences.
  - It learns manipulation representations from human video, grounds them in *task-level semantic variables* using robot demos, and uses "causal beam" constraints to choose which contextual conditions to keep. Retained inputs must sustain local mechanism outputs while staying responsive.
  - The chosen semantics condition a *world-action model* that generates robot actions from the robot's own observations, "without requiring human-robot motion correspondence".
  - The abstract names no benchmarks and gives no numbers, only gains over world-action-model baselines.
  - It does not describe embodiment as an explicit intervention.
  - Source: [arXiv:2610.21798](https://arxiv.org/abs/2610.21798) [V-fetched]
- **DREAMTRUE** (Oct 2026) **[RECENT]** is a multi-view, cross-embodiment robot world model. It is evaluated under recorded *and counterfactual actions* for action-faithful video prediction. It uses counterfactuals over actions, not over embodiment. — [arXiv:2610.12468](https://arxiv.org/abs/2610.12468) [search snippet only; UNVERIFIED detail]
- **X-WBC** (Sep 2026) **[RECENT]** separates shared human motion semantics from embodiment-specific execution for humanoid whole-body control. "Causal" there refers to a causal Transformer, not causal inference. — [arXiv:2609.15213](https://arxiv.org/abs/2609.15213) [search snippet]
- **Phantom** ([arXiv:2503.00779](https://arxiv.org/abs/2503.00779)) and **Mirage** ([arXiv:2402.19249](https://arxiv.org/abs/2402.19249)) perform observation-level embodiment swaps (human to robot overlay, robot A to robot B cross-painting). Neither uses causal language. [V-memory]
- Related causal-RL background, not cross-embodiment: "The Essential Role of Causality in Foundation World Models for Embodied AI" (position paper) — [arXiv:2402.06665](https://arxiv.org/abs/2402.06665); "Causal Counterfactuals for Improving the Robustness of RL" — [arXiv:2211.05551](https://arxiv.org/abs/2211.05551) [search results only]
- **Latent intentions from passive data**: ICVF (Ghosh, Bhateja, Levine, ICML 2023) learns *intention-conditioned value functions* from action-free video as a representation for downstream RL. It is the closest prior to "latent intention from action-free data with value", but it has no cross-embodiment or causal component. — [arXiv:2304.04782](https://arxiv.org/abs/2304.04782) [V-memory]

### Inferences
- The causal/counterfactual framing is a real gap. A QSIA follow-up could formalize these:
  - **Intention I** is a value-defined goal or effect variable.
  - **Embodiment E** is an intervention do(E = robot).
  - **Invariance** means p(effect | I, do(E)) is invariant while p(action | I, E) is embodiment-specific.
- Possible operationalizations: an IRM/REx-style invariance penalty across embodiments, counterfactual consistency (Phantom-style rendered swaps as data augmentation for invariance), or cross-embodiment retrieval of intentions.
- Phantom/Mirage-style edits could serve as *interventional data generators* for that framing.

### Gaps
- I did not read the full CBST text, so I cannot say whether it formalizes interventions. This needs checking before claiming novelty.
- I found no paper using IRM, invariant causal prediction, or counterfactual-consistency losses for human-to-robot intention. This is absent from my searches, but my searches were limited (about 20 tool calls).

---

## Q4. Video generation plus value or critic selection hierarchies

### Takeaway
Several hierarchies pair a video or subgoal generator with a scorer: VLP (VLM heuristic value with tree search), RoboTALES (VLM critic over imagined futures), Cosmos Policy (video model plus value plus world-model planning), and ViVa (video generator as value model). None uses an **action-free, goal-conditioned offline RL critic** (HIQL/ICVF-style) to select generated subgoals. That slot is open for QSIA.

### Cited Findings
- **VLP** (2023): a video model proposes futures and a VLM heuristic value function guides tree search. A goal-conditioned policy executes. — [arXiv:2310.10625](https://arxiv.org/abs/2310.10625) [V-memory]
- **SuSIE** (2023): a diffusion model proposes subgoals, with no value selection in the original. — [arXiv:2310.10639](https://arxiv.org/abs/2310.10639) [V-memory]
- **Cosmos Policy** (Jan 2026): fine-tunes a video foundation model for visuomotor control. It also trains a value function and a world model, and plans by scoring rollouts. — [arXiv:2601.16163](https://arxiv.org/abs/2601.16163) [V-fetched via search snippet]
- **ViVa** (Apr 2026): a video-generative value model that jointly predicts future proprioception and a scalar value. Replacing a VLM value with ViVa improves RL across tasks. — [arXiv:2604.08168](https://arxiv.org/abs/2604.08168) [V-fetched via search snippet]
- **RoboTALES** (Jul 2026) **[RECENT]**: a planner produces semantic subgoal tokens that condition a video diffusion model. A *frozen VLM critic* (CycleReward or SBERT embeddings) scores the imagined rollouts against the instruction. The authors list a learnable critic as future work. The critic steers or ranks generations. — [arXiv:2607.06018](https://arxiv.org/abs/2607.06018) [V-fetched via search snippet]
- **RoboFQE** (Oct 2026) **[RECENT]**: rollout-free evaluation of visual policies from offline trajectories (FQE-style critic). It could be relevant as an offline critic. — [arXiv:2610.18699](https://arxiv.org/abs/2610.18699) [title from search; UNVERIFIED detail]
- **HIQL** (Park et al., NeurIPS 2023): hierarchical implicit Q-learning from offline data. A high-level policy outputs subgoal representations, and the value is learnable from action-free data. This is the action-free value backbone relevant to QSIA. — [arXiv:2307.11949](https://arxiv.org/abs/2307.11949) [V-memory]
- **ICVF** ([arXiv:2304.04782](https://arxiv.org/abs/2304.04782)) and **VIP** (Ma et al., 2022: value-implicit pretraining on Ego4D human video, giving an embodiment-agnostic goal-conditioned value/reward) — [arXiv:2210.00030](https://arxiv.org/abs/2210.00030) — and **LIV** ([arXiv:2306.00958](https://arxiv.org/abs/2306.00958)) are action-free value functions learned from human video. They are natural "action-free critics" for scoring video-model subgoals. [V-memory]

### Inferences
- Existing critics are VLM-based (VLP, RoboTALES), trained with rewards or rollouts (Cosmos Policy, ViVa), or used as rewards without subgoal selection (VIP/LIV).
- Using an *action-free goal-conditioned value* (HIQL/ICVF/QSIA) to select among video-model subgoal proposals across embodiments appears unclaimed. It also connects naturally to VIP/LIV, which showed human-video value functions transfer to robots.

### Gaps
- I did not verify whether RoboTALES or Cosmos Policy select among *multiple* subgoal candidates (best-of-N) or only score rollouts.

---

## Q5. Benchmarks and datasets; suitability for academic compute

### Takeaway
Single-embodiment benchmarks (LIBERO, CALVIN, MetaWorld, SimplerEnv) are cheap and standard for LAM papers but do not test embodiment invariance. The new cross-embodiment sim benchmarks are **RoboCasa-X** (multi-robot priors to target robot), **RoboCasa-DC** (humanoid demo to robot), **H2RBench** (real human video plus simulated robot, CoRL 2026, sim-real r = 0.89), **RoboCasa-GR1** (GALA), and RoboTwin 2.0 (same tasks, multiple robots). These are the best fit for an academic-compute invariance study. For human video, SSv2 (LAPA) and EgoDex/Ego4D (VIP, EgoVLA) are the standard sources.

### Cited Findings
- **LIBERO** (130 language-conditioned tasks, single Franka; used by ATM, UniVLA, LAOF, villa-X, Luo & Du) — [arXiv:2306.03310](https://arxiv.org/abs/2306.03310) [V-memory]
- **CALVIN** (long-horizon language-conditioned; SuSIE, UniVLA, Luo & Du) — [arXiv:2112.03227](https://arxiv.org/abs/2112.03227) [V-memory]
- **SimplerEnv** (real-to-sim evaluation of Google Robot / WidowX-Bridge policies; LAPA, UniVLA, villa-X) — [arXiv:2405.05941](https://arxiv.org/abs/2405.05941) [V-memory]
- **MetaWorld** (CLAM, Luo & Du) — [arXiv:1910.10897](https://arxiv.org/abs/1910.10897) [V-memory]
- **RoboCasa** (kitchen simulation with multiple robots, including the GR1 humanoid) — [arXiv:2406.02523](https://arxiv.org/abs/2406.02523) [V-fetched via search]
- **RoboCasa-X** (in [arXiv:2607.27549](https://arxiv.org/abs/2607.27549)) **[RECENT]**: 4 tasks; XP-900 and XP-3K priors; per-embodiment demos; pretrain on source robots, co-fine-tune on the target. [V-fetched]
- **RoboCasa-DC** (in [arXiv:2606.02745](https://arxiv.org/abs/2606.02745)) **[RECENT]**: RoboCasa robot trajectories paired with new humanoid demonstrations; 4 demo-conditioned settings; released for reproducibility. [V-fetched]
- **RoboCasa-GR1**: GALA reports 68.3% — [arXiv:2609.21948](https://arxiv.org/abs/2609.21948) [V-fetched]
- **H2RBench** (Xiao, ..., Held; CoRL 2026) **[RECENT]**: real-to-sim reconstructed scenes, real human video paired with simulated robot demos, 4 manipulation tasks. Methods differ substantially in how well they exploit human data. Sim predicts real with Pearson 0.89, Spearman 0.85, MMRV 0.06. Task and simulator names are not in the abstract. — [arXiv:2609.24778](https://arxiv.org/abs/2609.24778) [V-fetched]
- **RoboTwin 2.0**: bimanual simulation with teleop/scripted demos for multiple robots on the same tasks. EgoWAM ([arXiv:2607.08436](https://arxiv.org/abs/2607.08436), **[RECENT]**) uses it as a robot-to-robot replication. — RoboTwin 2.0 at [arXiv:2506.18088](https://arxiv.org/abs/2506.18088) [ID V-memory, fairly confident]
- **EgoVLA's Isaac humanoid benchmark** — [arXiv:2507.12440](https://arxiv.org/abs/2507.12440) [V-memory]
- **Open X-Embodiment** (22 embodiments, 1M+ trajectories; RT-X) — [arXiv:2310.08864](https://arxiv.org/abs/2310.08864) [V-memory]
- **Human video datasets**:
  - **Something-Something v2** (LAPA human pretraining) — [arXiv:1706.04261](https://arxiv.org/abs/1706.04261) [V-memory]
  - **Ego4D** (VIP) — [arXiv:2110.07058](https://arxiv.org/abs/2110.07058) [V-memory]
  - **EPIC-KITCHENS** — [arXiv:1804.02748](https://arxiv.org/abs/1804.02748) (100: [arXiv:2006.13256](https://arxiv.org/abs/2006.13256)) [V-memory]
  - **EgoDex** (Apple, about 829 h egocentric dexterous video with 3D hand pose) — [arXiv:2505.11709](https://arxiv.org/abs/2505.11709) [V-memory]
- **DMControl** (CLAM locomotion) — [arXiv:1801.00690](https://arxiv.org/abs/1801.00690) [V-memory]

### Inferences
- A cheap, controlled "same task, different morphology" protocol for an academic-compute study, in increasing order of cost:
  1. **LIBERO/MetaWorld** for the single-embodiment QSIA baseline.
  2. **RoboCasa-X or RoboCasa-DC** (multiple robots or humanoid-to-arm on identical tasks) for embodiment-as-intervention. You can hold the intention (task/goal) fixed and vary the embodiment, which is exactly the needed controlled intervention.
  3. **H2RBench** for human-video-to-robot transfer with a validated sim-real correlation.
  4. Optionally, **SSv2 or EgoDex subsets** as action-free human data for the latent intention.
- RoboCasa-based benchmarks share one simulator (robosuite/MuJoCo), so they are feasible on a few GPUs.
- Full VLA-scale studies (Motus about 8B, GR00T, Kareer et al.) are beyond academic compute. Small LAMs on LIBERO (LAOF, CLAM, UniVLA's LAM stage) are feasible.
- The 2026 survey ([arXiv:2611.13610](https://arxiv.org/abs/2611.13610)) and H2RBench both flag "controlled evaluation" as a gap. A benchmark protocol that measures intention invariance under embodiment intervention could itself be a contribution.

### Gaps
- I did not confirm H2RBench's simulator, its task names, or whether its code and data are released.
- I did not confirm RoboCasa-X public release or its exact robot set.
- I did not verify compute costs reported by any of these papers.
