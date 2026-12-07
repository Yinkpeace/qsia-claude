# Cross-benchmark check of the OGBench findings (2026-12-07)

Question: every finding so far comes from state-based OGBench. Before choosing a paper direction, check whether it
holds on visual Franka Kitchen or similar benchmarks.

Scope:
- Offline decoding tests, with no QSIA training, on:
  - Franka Kitchen (59-d state and 64x64 pixels);
  - RoboMimic Lift, Can and Square, which have natural label sources.
- A benchmark and literature survey (workflow `wf_befd2b7a-388`).
- Closed-loop claims (regime ranking, budget curves, k-center placement, representation reshaping) are still
  OGBench-only. They need a QSIA port.

Files:
- Scripts are in `experiments/crossbench/`, copied from the session scratchpad. Paths inside them point at
  `/tmp/claude-1000/s/095813784245/scratchpad` and `/home/admin1/datasets/robomimic`.
- Logs, CSVs and `aggregate.txt` are in `results/crossbench_2026-12-07/`.
- The 2026-12-05 OGBench probes are in `experiments/offline_review_2026-12-05/`.

## Setup facts

### Franka Kitchen
- Stack: Gymnasium-Robotics `FrankaKitchen-v1` (1.4.2) on MuJoCo 3.17, in conda env `qsia-ext`.
  - It needs `kitchen_compat.py`: the env compares `np.int32` joint types with `in (...)`, which fails on MuJoCo 3.17.
- Data: Minari `D4RL/kitchen/partial-v2`, 621 episodes and 156,560 transitions. `mixed-v2` holds the same transitions.
- Observation, 59 dims: robot qpos 9, robot qvel 9, object qpos 21, object qvel 20.
- Action: 9-D joint velocity in [-1, 1], dt 0.08 s.
- Open-loop replay of 12 random demos reproduces the completed-subtask set in 9 of 12. The misses drop one contact
  subtask through drift.
- 18 episodes are 2-step fragments.
- **File order is grouped by task set** (46 sets, 82 changes). A sequential "last 10%" label split would contain 0%
  kettle and 100% microwave demos, so a port needs random or stratified episode splits.
- The 64x64 frames used here come from a free camera of my own (`render_kitchen.py`), not HILP's. For comparable
  numbers a port must use HILP's camera: distance 1.86, lookat [-0.3, 0.5, 2.0], azimuth 90, elevation -60, rendered
  from qpos with zero qvel.

### RoboMimic
- Files: v1.5 low_dim from the HF mirror. Can and Lift: PH, MH, MG. Square: PH, MH.
- Every source declares the same controller: OSC_POSE, delta, world frame, kp 150, 20 Hz.
- MG files are ordered by SAC checkpoint. Success per 300-rollout chunk rises from 0 to 0.68 on Can and from 0 to
  0.78 on Lift.
- MG "early" means chunks with success <= 0.05; MG "late" means success >= 0.30.

## Method
The method matches the 2026-12-05 OGBench probe.
- Model: an MLP (3x512, LayerNorm, GELU), or a CNN on pixels.
- Target: a_t, predicted from one of:
  - s_t (k=0);
  - (s_t, s_t+1 - s_t), the one-step IDM (k=1);
  - (s_t, s_t+k - s_t), the QSIA-style intention input (k=10, 25).
- Training: on one label source, with the checkpoint chosen on held-out demos of that source.
- Scoring: R2 on clean held-out target labels.
- Seeds: 3; each seed changes the episode split, the subsample and the initialisation.
- **Gap** = in-domain R2 minus source R2, paired by seed. Values are arm R2 (Kitchen joints 0-6, RoboMimic dims 0-5),
  mean over 3 seeds.
- Sources are matched in training pairs: RoboMimic Can 10k, Square 12k, Lift 4k, cross-task 6k.

## 1. At matched coverage, k-step decoding is the part that cares who produced the labels (replicates)

| Benchmark | Label source vs target | k=1 gap | k=10 gap | k=25 gap |
|---|---|---|---|---|
| OGBench cube-double (12-05) | noisy vs play | 0.086 | 0.295 | – |
| OGBench scene (12-05) | noisy vs play | 0.064 | 0.318 | – |
| Kitchen, robot-only state | demos never doing the kettle, scored on kettle steps | 0.034±0.012 | 0.101±0.004 | 0.147±0.015 |
| Kitchen, robot-only state | demos never doing the microwave, scored on microwave steps | 0.073±0.005 | 0.264±0.032 | 0.375±0.046 |
| Kitchen, 64x64 pixels | other task, kettle | 0.244±0.035 | 0.323±0.047 | 0.516±0.043 |
| Kitchen, 64x64 pixels | other task, microwave | 0.329±0.030 | 0.461±0.122 | 0.842±0.377 |
| RoboMimic Can | MH-better / okay / worse vs PH | 0.003 / 0.024 / 0.029 | 0.009 / 0.049 / 0.107 | 0.015 / 0.088 / 0.140 |
| RoboMimic Square | MH-better / okay / worse vs PH | -0.005 / 0.055 / 0.061 | -0.014 / 0.105 / 0.094 | -0.025 / 0.134 / 0.153 |
| RoboMimic Lift | MH-better / okay / worse vs PH | 0.012 / 0.019 / 0.036 | 0.064 / 0.269 / 0.217 | – |
| RoboMimic cross-task, proprio only | Lift PH, Lift MH, Square PH, Square MH -> Can PH | 0.43 / 0.25 / 0.13 / 0.12 | 0.77 / 0.51 / 0.26 / 0.25 | – |

- The one-step IDM's gap is the smallest in every row.
- MH-better labels are as good as PH labels at every k.

## 2. What breaks the one-step IDM is coverage, not policy (new; not visible on OGBench)

**RoboMimic MG (SAC).** Every decoder fails on the PH target, the IDM included.
- Arm R2 at k=1: Can -0.26 (early) and -0.97 (late); Lift -2.4 and -3.5. The failure is in the position dims too, not
  only rotation.
- Lift IDM transfer (`mg_check.py`), position R2:

  | IDM trained on | PH test | MG test |
  |---|---|---|
  | PH | 0.985 | -0.19 |
  | MG-late | -1.46 | 0.78 |
  | PH + MG | 0.977 | 0.78 |

- So the dynamics mapping is shared: same controller, no misalignment (`next_obs[t] == obs[t+1]` exactly). MG simply
  does not cover PH's states. The SAC arm moves at about 3x PH's joint speed (mean |qd| 0.50 vs 0.17).
- In PH the commanded delta correlates 0.91-0.99 with the realised end-effector motion; in MG only 0.22-0.53.
- On OGBench the noisy source happened to cover play's states.

**Kitchen full state** (all 59 dims; normalisation statistics from all states, no labels).
- The kettle IDM gap is 0.62±0.21. Robot-only it is 0.03.
- Kettle coordinates are almost constant in demos that never touch the kettle: 20-30 sd out of range under
  source-only statistics. The network has never seen them vary.
- An earlier version (`kitchen_identifiability.py`, full state, source-only statistics) is confounded by this. Use
  the robot-only rows of `kitchen_othertask_v2.py`.

**Cross-task, proprio only.** The IDM transfers only partly (0.56-0.87 vs 0.986 in-domain).
- Lift covers little of Can's workspace; Square covers more and transfers better.

## 3. Decoding through effects closes most of the gap offline (supports Paper A)

- Composite decoder: a_t = IDM(s_t, s_t + F(s_t, s_t+k)).
  - F predicts s_t+1 - s_t. It is trained only on target-domain action-free states.
  - The IDM is trained on source labels.
- QSIA already trains such an F: `dynamics_loss`, `agents/qsia.py:100-110`, maps (psi(s_t), z) -> psi(s_t+1). The
  current low level decodes from z alone (`low_actor_flow(z)`, L151-156).
- Script: `effects_decoding.py`. Arm R2, 3 seeds.

| Setting | k | In-domain direct | Source direct | Source IDM ∘ F | Source IDM on the true s_t+1 | Gap: direct -> composite |
|---|---|---|---|---|---|---|
| Kitchen kettle, robot-only | 10 | 0.948 | 0.856 | 0.921 | 0.962 | 0.092 -> 0.027 |
| Kitchen kettle, robot-only | 25 | 0.942 | 0.798 | 0.913 | 0.961 | 0.144 -> 0.030 |
| Kitchen microwave, robot-only | 10 | 0.906 | 0.726 | 0.821 | 0.889 | 0.180 -> 0.085 |
| Kitchen microwave, robot-only | 25 | 0.915 | 0.597 | 0.820 | 0.876 | 0.318 -> 0.095 |
| Kitchen kettle, full state | 25 | 0.917 | 0.610 | 0.617 | 0.681 | 0.308 -> 0.301 (the IDM itself fails; section 2) |
| Kitchen microwave, full state | 25 | 0.913 | 0.602 | 0.798 | 0.848 | 0.312 -> 0.115 |
| Lift, MH-okay / worse | 10 | 0.81 | 0.495 / 0.491 | 0.794 / 0.786 | 0.94 / 0.93 | 0.317 -> 0.017 / 0.318 -> 0.023 |
| Square, MH-okay / worse | 25 | 0.83 | 0.678 / 0.672 | 0.780 / 0.786 | 0.89 | 0.156 -> 0.054 / 0.163 -> 0.049 |
| Can, MH-okay / worse | 25 | 0.93 | 0.831 / 0.785 | 0.918 / 0.913 | 0.98 / 0.97 | 0.094 -> 0.007 / 0.142 -> 0.015 |
| Can, MG-late | 25 | 0.92 | -2.04 | -0.95 | -0.88 | still fails (coverage) |

Reading:
- The composite fails exactly where the IDM lacks coverage: MG, and the full-state kettle.
- Elsewhere it removes 60-95% of the gap.
- F's prediction error costs 0.04-0.06 R2 relative to the true next state.

## 4. Early stopping on held-out source labels (replicates)
Synthetic label noise, sigma 0.2, arm R2:

| Setting | Early-stopped | Final, no early stopping | Clean |
|---|---|---|---|
| Kitchen state, k=1 | 0.965 | 0.811 | 0.988 |
| Kitchen state, k=10 | 0.926 | 0.757 | 0.950 |
| Can, k=1 | 0.941 | 0.567 | 0.983 |
| Can, k=10 | 0.905 | 0.519 | 0.934 |
| Square, k=1 | 0.844 | 0.217 | 0.922 |
| Square, k=10 | 0.779 | 0.129 | 0.823 |
| Lift, k=1 | 0.804 | 0.278 | 0.978 |
| Lift, k=10 | 0.455 | -1.345 | 0.723 |

- Kitchen gripper R2 is 0.85 with early stopping and -1.95 without.

## 5. Other observations
- **Pixels.** In-domain Kitchen arm R2: k=1 0.914 from 64x64 pixels vs 0.988 from state; k=25 0.836 vs 0.949. Pixel
  transfer at k=25 collapses: the microwave gap is 0.84±0.38.
- **Action from the current state alone (k=0)** is already high in human demos: Kitchen 0.93 (state) and 0.82
  (pixels), Can 0.90, Lift 0.84, Square 0.77. State includes joint velocity, and human control is smooth.
- **Gripper transfer is the weak spot everywhere.**
  - Kitchen robot-only kettle, k=1: 0.955 -> 0.774.
  - RoboMimic cross-task: 0.12-0.42 vs 0.96.
  - This is the aliasing ("Case C") seen in OGBench noisy data, now on natural data.

## 6. OGBench visual: the pixel twin of the 12-05 state probe (seed 0 only)
- Script: `visual_ogbench_probe.py`.
- Data: last 100 trajectories of `visual-<env>-{play,noisy}-v0`, scored on `visual-<env>-play-v0-val`. 64x64 RGB; the
  arm is rendered semi-transparent (alpha 0.1).
- Arm R2 (gripper R2 in brackets):

| Env | k=0 play / noisy | k=1 play / noisy | k=10 play / noisy | State twin (12-05), k=1 / k=10, play / noisy |
|---|---|---|---|---|
| visual-cube-double | 0.03 / -0.12 | 0.73 (0.46) / 0.52 (-3.9) | 0.54 (0.59) / 0.21 (-3.4) | 0.997 / 0.911 ; 0.924 / 0.629 |
| visual-scene | 0.12 / -0.22 | 0.70 (0.62) / 0.47 (-4.3) | 0.53 (0.73) / 0.21 (-4.1) | 0.979 / 0.915 ; 0.901 / 0.583 |

- The ordering holds on pixels: k=10 gap 0.31-0.33 vs k=1 gap 0.21-0.23.
- **But the pixel IDM is weak even in-domain** (0.70-0.75 vs 0.98-0.997 from state).
  - 24k training steps instead of 6k change cube-double only from 0.729 to 0.745, so this is not undertraining.
  - The Kitchen pixel IDM, with an opaque arm, reaches 0.914. This fits LAPIS's VPT-RL collapse on visual scene and
    cube-double.
  - The visual npz files include qpos/qvel, so state twins on the same trajectories are possible.
- **Implication for Paper A on pixels:** decoding through effects needs the effect to be observable. That means
  proprioception, an opaque arm, or a pretrained encoder.
- The noisy-source gripper is catastrophic on pixels too (R2 -3.4 to -4.3).

## Verification of the survey's load-bearing claims (16 skeptic agents)
All 8 claims held on the facts. Two skeptics flagged wording: one on the framing of claim 7, one on the
observation-content detail in claim 0. Corrections that matter:

**LAPIS**
- Kitchen results exist only at 100% and 5% labels.
- VPT-RL and SS-ORL were run only on OGBench, so there is **no IDM baseline on Kitchen**.
- LAPIS "mixed" is the partial-trained policy evaluated on the mixed target set.

**Published Kitchen numbers are not a like-for-like disagreement.**
- HILP's GC-IQL is the value-only variant (GCIVL); LAPIS's GCIQL is a different algorithm.
- The little-headroom point stands: GC-BC scores 63.2 / 57.5 on visual Kitchen (HILP, 8 seeds).

**D4RL v0 Kitchen**
- Observations are 60-d: qpos 30 plus goal 30.
- Uniform observation noise is applied to all 30 qpos dims, including ±0.01 on gripper fingers whose range is 0-0.04.
  This limits gripper decoding.

**Session information exists in the raw RPL logs.**
- There are 25 folders, each an instructed 4-object subset, recorded on 2019-06-28 and 2019-07-11 with timestamps.
- This allows a weak natural session/day split.

**Environments**
- The legacy D4RL Kitchen sibling env needs ml_dtypes 0.5.x for numpy 1.26, plus D4RL's own pins. The shared
  `~/.local` numpy 2.2.6 will interfere.
- robosuite fails on MuJoCo >= 3.10. Unmerged PR #849 reports passing on 3.17 with a small patch; on >= 3.12 it also
  needs a joint-type fix, the same class of bug as `kitchen_compat.py`.

**OGBench visual**
- Trajectories are separate random draws from the state datasets (same commands, unseeded).
- The arm is semi-transparent, not invisible.

## What this establishes and what it does not
Established offline, on three benchmarks with two robots, two control modes, and human and machine sources:
- The k-step decoder's provenance sensitivity.
- The one-step IDM's robustness under shared coverage.
- Coverage as the boundary condition.
- Early stopping under label noise.
- The effects-decoding composite.

Not established:
- Any closed-loop QSIA result outside OGBench.
- Whether a latent IDM on QSIA's psi transfers like the robot-only state IDM.
- Whether a pixel IDM on a pretrained encoder does better than the from-scratch CNN here. From scratch, pixel IDMs
  are weak on OGBench visual (0.70-0.75), with its semi-transparent arm, but fine on Kitchen (0.91).

## Literature notes (workflow `wf_befd2b7a-388`; LAPIS and HILP details fetched directly)
- **LAPIS**, arXiv 2611.24482 (18 Nov 2026), Ki et al., Korea Univ. and MSRA: "Latent Action Policies from Suboptimal
  Data".
  - Setting: action-free GCRL with 1%/5% labels on visual OGBench (cube, scene, antmaze) and 64x64 visual D4RL Kitchen.
  - Baselines: VPT-RL and SS-ORL. No code was found.
  - Kitchen at 5% labels: 44±6 (partial) and 41±5 (mixed). These numbers came via a model-extracted summary; check them
    against the PDF before quoting.
  - It uses only play/navigate data, so label provenance is untested there.
- **arXiv 2602.02762** (ICML 2026), Morin et al.: IDM labelling wins because the true IDM is simpler and less
  stochastic than the policy. This overlaps the "one-step IDM transfers" point. Position against it: our new parts
  are the k-step/one-step decomposition, provenance and coverage, and aliasing.
- **The visual Kitchen protocol** used by HILP, TempDATA and LAPIS:
  - D4RL v0 data re-rendered with HILP's `dataset_render.py` camera;
  - goal = objects at their targets, robot in its initial posture;
  - 280 steps, 25 points per subtask.
  - The original D4RL simulator fails on MuJoCo >= 3.2 (a kettle XML default class). Either use a sibling env with
    mujoco 3.1.6 and dm_control 1.0.20 (untested), or FrankaKitchen-v1 (works here, but is not identical to the
    simulator LAPIS used).
- **RoboMimic closed loop** needs robosuite 1.5 with MuJoCo < 3.10, so a separate env.
- **QSIA on pixels.** The subgoal flow generates raw observation vectors (`goal_dim`, `agents/qsia.py:287-302`). A
  pixel port must move the high level onto encoder latents.
