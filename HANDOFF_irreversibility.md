# Handoff: "Intentions are irreversible currents": a new direction after QSIA-C (2026-12-01)

Read this first if you are picking up the research. `HANDOFF_controllable_intentions.md` (formerly `HANDOFF.md`) holds the previous direction (QSIA-C,
controllable intentions); it is closed, and this file says why and what replaces it. Status: **theory plus a literature
search only. No code written and no experiment run for this direction yet.** The GPU is idle; all stage-2 jobs were killed
on 2026-11-30 by the user's request.

---

## 1. Why the previous direction was stopped (evidence, in one place)

Repo: `/home/admin1/Documents/qsia-c` (QSIA = hierarchical action-free offline GCRL on OGBench; paper under revision at
TMLR, https://openreview.net/forum?id=HIYwI8gykw). Server: RTX 5090, conda env `qsia`. Details of every number below are
in `HANDOFF.md` sections 0 and 11-11.3.

| Claim of the old direction | Result |
|---|---|
| G1: QSIA's intention z leaks exogenous noise | **False.** z -> noise-innovation R^2 <= 0.04 at the default horizon, for every task (antmaze-large, cube-double, scene) and noise type (iid, markov rho=0.95, scaled x0.3/x3, orthogonally mixed). actdriven "leakage" is fully explained by the agent's own actions. |
| Leakage causes the success drop | **Not shown.** Forcing leakage (K=1: cube iid 0.46) does not change success relative to clean at the same K. |
| Noise hurts QSIA | Partly: cube clearly (clean 0.17 -> 0.05-0.09); antmaze actdriven 0.31 and markov x3 0.36 vs 0.44, scene iid 0.22 vs 0.31: borderline at 2 seeds. |
| The damage is the high level reacting to noise at test time | **False.** Overwriting the noise of goal / subgoals with e_t recovers nothing (24 runs). The critic is noise-sensitive and its argmax flips 30-70%, but success does not move. |
| QSIA-C (high level in a label-learned controllable latent phi) fixes it | **Architecture fails even on clean** (antmaze 0.08, cube 0.00, scene 0.03 vs QSIA 0.44/0.17/0.31). Ablations (raw high-level state, phi dim 64, frozen phi) do not rescue it (best antmaze 0.23, cube 0 throughout). phi itself is clean (noise R^2 <= 0.06). |
| Structural horizon bound f(K) = rho^(2(K-1))(1-rho^2)/(1-rho^(2K)) governs leakage | **Supported** (cube/scene; replicated on cube with seed 1: markov K=3 0.27 -> 0.31). Antmaze never leaks (psi drops the noise). Upper bound, modulated by how much noise psi keeps. |

Salvage regardless of what follows: E0 + the bound + B probes are a robustness section for the QSIA revision.

## 2. The new idea

**Re-define an intention as the time-irreversible part of the observed dynamics, not as a surrogate for the missing action.**
Action-free data cannot reveal actions, but it does reveal the direction of time: the probability current
J(s->s') = p(s,s') - p(s',s). Goal-directed behaviour breaks detailed balance; stationary Gaussian exogenous noise does not.

### 2.1 Why this explains E0 (the motivating observation)
- Every exogenous preset we tested (iid, Gaussian AR(1), scaled, orthogonally mixed) is **time-reversible**: for
  stationary Gaussian ARMA processes reversibility holds, and among linear processes it is essentially unique to Gaussians
  (Weiss 1975; Breidt & Davis 1992). So QSIA was robust to noise that carries no current.
- We never tested **directed exogenous change** (another agent pursuing its own goals, drifting/falling objects, a conveyor,
  non-Gaussian-innovation processes). The theory predicts that this, not noise, is the hard regime for any action-free method.
- Conjecture: the leakage bound f(K) is a corollary. Hindsight goal conditioning gives the exogenous path a current only
  through the correlation of e_t and e_{t+K}, which decays like rho^K. (To prove.)

### 2.2 Hodge decomposition of behaviour (combinatorial Hodge theory, as in HodgeRank)
Any edge flow on a state graph splits orthogonally into gradient (+) curl (+) harmonic parts:

| Component | Interpretation for control | Conjecture |
|---|---|---|
| gradient, grad V | flow down a potential | the goal-conditioned potential is the value / log-desirability of Todorov's linearly solvable MDPs: learnable without TD bootstrapping, composable across goals (desirabilities add) |
| harmonic | circulation around holes of the state space | encodes topology (which way around an obstacle). **Hierarchy/subgoals are needed exactly to choose a homotopy class**; flat policies suffice on simply connected spaces (likely needs qualification: long horizons matter too) |
| curl | local cycles | habits / loops in play data, irrelevant to goal reaching |
| zero current | reversible change | exogenous Gaussian noise; provably invisible to anything built from the current |

**Role of labels in this picture:** action-free data identifies the current (where the agent can go and why); labels
identify which re-weightings of the passive flow are realizable by actions (the LMDP "controlled transition" set). This
gives a cleaner division of labour than "labels decode the latent".

**Algorithm sketch:** a goal-conditioned arrow-of-time classifier (forward vs reversed transitions) constrained to
A_g(s,s') ~= V(s',g) - V(s,g) + residual. The potential is the value; the residual is curl + harmonic. Plug into QSIA as the
high-level value (replacing / regularizing SARSA), keep QSIA's intention and low level.

### 2.3 Known problems (state them in any write-up)
1. **Time reversal in mechanics flips velocities.** OGBench states contain velocities; the reversed trajectory is
   (q, -v), not (q, v). All reversed samples must apply this involution, or backward transitions are physically impossible
   and the classifier learns a trivial cue.
2. **Play data (cube, scene) is near-reversible**; its current comes mostly from hindsight goal conditioning, so estimates may
   be weak there. Navigate datasets have a strong current.
3. **Non-Gaussian exogenous noise is irreversible** (Weiss 1975), so "exogenous = zero current" holds only for the
   Gaussian/reversible class. The theory must be stated for that class, and this gives a cheap falsification test (AR(1)
   with skewed / Laplace innovations).
4. Homotopy notions become trivial for stochastic policies under TV/KL distances (noted in Transfer RL across Homotopy
   Classes, arXiv 2102.05207): the "hierarchy iff holes" conjecture must be phrased for deterministic or concentrated flows.
5. Hodge splits on continuous domains depend on boundary conditions (Helmholtz-Hodge survey, Bhatia et al. 2013).

## 3. Literature search (2026-11-30/12-01)

**Verification level:** everything below comes from search-engine snippets and abstracts; **no full text was read**.
Read the starred items in full before any novelty claim.

### 3.1 Closest prior work (threats to novelty)
- * **Zhang, Tang, Lan, "Cochain Perspectives on Temporal-Difference Signals for Learning Beyond Markov Dynamics"**,
  arXiv 2602.06939 (Feb 2026); apparently also ICML 2026 as "HodgeFlow Policy Search by Topologically Dissecting
  Temporal-Difference Signals in Non-Markovian Environments". Treats TD errors as cochains; Hodge-type
  "Bellman-de Rham" split into integrable part + topological residual; algorithm TBD. **Closest Hodge+RL work.** Differs:
  decomposes TD errors for non-Markovian settings, not the behaviour current of action-free data; no exogenous noise,
  no reversibility, no hierarchy claim. Must be cited and distinguished.
- * **Connolly, "Reinforcement Learning as (Discrete) Potential Theory"**, arXiv 2608.17181 (Aug 2026). Potential-
  theoretic view of RL under a fixed policy; value functions of absorbing MDPs are harmonic; success-maximizing policies
  ascend the value gradient. Supports the "value = potential" part; no current/irreversibility/Hodge split found in the
  abstract.
- **Jenner, van Hoof, Gleave, "Calculus on MDPs: Potential Shaping as a Gradient"**, arXiv 2208.09570 (2022). Discrete
  calculus on MDP graphs with discount; reward shaping = gradient. Precedent for the discrete-calculus language.
- * **Rahaman et al., "Learning the Arrow of Time for Problems in RL"**, ICLR 2020 (arXiv 1907.01285). Learns an
  h-potential that increases along irreversible transitions; used for reachability, side-effect detection, intrinsic reward.
  Closest to the classifier. Differs: not goal-conditioned, not used as a value, no exogenous-noise or hierarchy claim.
- **"There Is No Turning Back"** (reversibility-aware RL, 2021): self-supervised temporal-order ranking to flag irreversible
  transitions for safe exploration.
- **Quasimetric RL** (Wang & Isola, ICML 2023; TMD arXiv 2509.20478; ProQ 2506.18847; MQE 2511.07730; Minimum Action
  Distance 2506.09276): asymmetric temporal distances. Their asymmetric part is closely related to irreversibility; none
  frames it as a current or Hodge component as far as the snippets show. Strong baselines for the value part.
- **Action-free value learning:** VIP (arXiv 2210.00030, dual value objective without actions), ICVF (Ghosh et al., ICML
  2023, intention-conditioned value from passive data), contrastive RL / C-learning. Baselines; none uses reversibility.
- **DTRC, "Directed Temporal Representations for Offline Visual Control"**, arXiv 2610.08960 (Oct 2026): directed
  quasimetric on frozen visual features; uses action-conditioned consistency.

### 3.2 Exogenous agents / distractors in latent-action learning
- **Lee et al., "Why Latent Actions Fail, and How to Prevent It"**, arXiv 2605.20223: reconstruction makes latents absorb
  exogenous motion (names other agents as the example). Already in the old review.
- **Segment to Focus (MaskLAM)**, arXiv 2602.02259: restrict reconstruction to agent pixels (SAM masks).
- **Object-centric latent actions**, arXiv 2502.09680.
- * **Nam et al., "Latent Actions from Factorized Transition Effects under Agent Ambiguity"** (OTF-LAM), arXiv 2606.30544,
  ICML 2026 workshop: factorizes transitions into primitives under agent ambiguity. Relevant to the "exogenous agent"
  prediction; none of these uses time-reversal as the separating principle.

### 3.3 Physics / math foundations (support, not threats)
- Entropy production = KL(path || time-reversed path), zero iff detailed balance; estimating it from partial observations:
  Nature Comms 2019 "Inferring broken detailed balance in the absence of observable currents"; coarse-graining perspective
  arXiv 2412.02675; directed networks arXiv 2402.19157.
- Current decompositions for irreversible Markov chains: Kaiser, Jack, Zimmer, "Canonical structure and orthogonality of
  forces and currents in irreversible Markov chains", arXiv 1708.01453 (gradient vs divergence-free cycle part via the
  incidence matrix); torus particle systems with gradient + circulation + harmonic parts, arXiv 2004.01548.
- Goal-directed behaviour as a subsystem whose entropy decreases (philosophical-physics argument), arXiv 1702.08421. No
  empirical test of irreversibility as an agency detector was found.
- LMDPs: Todorov (passive dynamics, desirability, compositionality); Z-learning learns desirability from passively sampled
  transitions; Ang Li IJCAI 2013 learns passive dynamics; Dvijotham & Todorov ICML 2010 inverse optimal control.
  **This is close to "control from action-free data"; the realizability-by-labels framing must be checked against it.**
- Weiss 1975 (J. Appl. Prob. 12(4)): time-reversibility of ARMA is unique to Gaussian processes; Breidt & Davis 1992.
- Hodge/Helmholtz background: Bhatia et al. 2013 survey; HHD-GP (NeurIPS 2024, learned curl-free/div-free parts).

### 3.4 Gaps (where the novelty would be, if the full-text reading confirms it)
1. No work found that decomposes the **behaviour current of action-free data** into gradient/curl/harmonic parts and
   assigns them control roles.
2. No work found that uses **time-reversibility as the principle separating intentions from exogenous change**, or that
   predicts directed (irreversible) exogenous change as the hard case for latent-action methods.
3. No work found linking **hierarchy / subgoal necessity to state-space topology** (Betti numbers, harmonic flows).
4. No work found using a **goal-conditioned arrow-of-time potential as a value function** for GCRL.

## 4. Plan (cheap tests first, each with a stop criterion)

| # | Step | Cost | Continue only if |
|---|---|---|---|
| 0 | Full-text read of the starred papers (3.1, 3.2) + a search for LMDP/Z-learning from observation-only data | ~0.5 day, no GPU | none already frames the behaviour current / reversibility this way |
| 1 | Grid pilot: bin antmaze-large-navigate (`~/.ogbench/data/antmaze-large-navigate-v0.npz`, xy = obs[:, :2]) into cells, count transitions, form J, Hodge-decompose on the grid graph (incidence-matrix least squares; triangles = grid squares). Also goal-conditioned J_g for a few goal regions | minutes, CPU | harmonic part circulates around maze walls; gradient potential of J_g correlates with true shortest-path distance to g |
| 2 | Directed exogenous noise preset in `exo/noise.py` (e.g. a phantom point mass navigating to its own random goals; also AR(1) with Laplace/skewed innovations) run through the existing QSIA pipeline (`experiments/stage1_e0.sh` pattern) | ~1 day GPU | QSIA leakage rises and/or success drops clearly, unlike Gaussian markov |
| 3 | Goal-conditioned arrow-of-time potential (with velocity flipping) vs QSIA's value, clean vs Gaussian vs directed noise | a few GPU hours | potential tracks the value and ignores reversible noise |
| 4 | Theory: prove (a) zero-current invariance for reversible exogenous factors in an Ex-BMDP, (b) f(K) as a corollary, (c) the gradient potential = log-desirability under LMDP assumptions | weeks | (a) and (b) hold |

Practical notes for the next agent: run jobs in tmux; `WANDB_MODE=disabled`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`;
use 4-5 seeds for any success claim (seed spread on clean reaches 0.1-0.19); do not `pkill -f` a pattern that matches
your own shell command (it killed the tool shell once).
