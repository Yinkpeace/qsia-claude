# W2a: effect readers, F_e heads, IDMs, offline probes O1–O4

PLAN_2026-12-07.md, item W2a; it feeds gate G-O. Started on 12-08.

## Files

**`utils/effects.py`**
- Effect readers: `effect_dims`.
  - cube and scene use proprio dims 0–18.
  - antmaze uses obs[2:].
  - `space='full'` gives the E-full ablation.
- Action slices for R² and the position/velocity effect groups.
- `EffectModel`: one pickle per model, holding the statistics. It can be called on raw inputs and works under jit, so
  W2b can call it inside `sample_actions`.
- `fit_mlp`: standardised MSE regression on the GPU with checkpoint selection.
- `Backbone`: batched ψ, z, the planner and K. These copy `QSIAAgent.sample_actions`.

**`train_effects.py`**: trains one kind of model per call.

| Model | Trained on | Selection |
|---|---|---|
| IDM_h | source labels | The W1 hold-out of the label file. It is the same split the K runs use. |
| F_e,h | the target's 900k action-free split, with the frozen backbone's ψ and hindsight z | The target val split's states. No actions are read. |

**`experiments/w2a/offline_probes.py`**: O1–O4 and the G-O readout. Definitions are in its docstring.

**`experiments/w2a/run_o_queue.sh`**: the full O-queue.
- It trains 15 backbones' F_e heads and the IDMs for seeds 0–4.
- It waits for k_rest, then runs the probes.
- It runs from a code snapshot.

## Design choices made in W2a (dev data, selection signals allowed by §3)

**IDM size: 64×64, up to 20k steps. The §3 draft was 512×3, up to 8k steps.**
- The held-out source loss falls in every tested cell when going to the smaller net:
  - cube noisy10k: 0.060 → 0.031;
  - antmaze explore10k: 0.45 → 0.14.
- Target R² was read only afterwards. Arm R², 512×3 → 64×64:

  | Source cell | 512×3 | 64×64 |
  |---|---|---|
  | cube noisy10k | 0.78 | 0.92 |
  | scene noisy10k | 0.83 | 0.89 |
  | antmaze explore10k | 0.63 | 0.85 |

- The large IDM overfits 9k labels. Its error concentrates on the target's small actions: it predicts 3.6× their size,
  which is the source prior filling in where the data is thin.

**Effect space: robot effects beat the full state for the IDM.** cube 10k, arm R²:

| Source | Robot effects | Full state |
|---|---|---|
| noisy | 0.78 | 0.75 |
| play | 0.98 | 0.95 |

**F_e: 512×3, up to 20k steps, selected on target val.**
- About 26 s per head.
- The selected steps were 4k–13k in the cube smoke test.

## How a G-O reading looks (cube, backbone 0, smoke test; not the gate)

| | Planner z | Hindsight z |
|---|---|---|
| K id10k / noisy10k | 0.850 / 0.603 | 0.930 / 0.696 |
| E with the noisy10k IDM | 0.734 | 0.839 |
| IDM on the true next effect | 0.918 | 0.918 |
| Closure of K's gap | 0.53 | 0.61 |
| IDM on true − E | 0.18 | 0.079 |
| D_off | 0.16 | 0.15 |

- O1: the noisy10k IDM has arm R² 0.918. The id10k IDM has 0.996.
- O4, the IDM_h gap (in − noisy) by horizon:

  | h | 1 | 2 | 5 | 10 |
  |---|---|---|---|---|
  | gap | 0.078 | 0.099 | 0.178 | 0.272 |

  It grows with h, as P2 predicts.
- **Open question for G-O.** The criterion "within 0.08 of IDM-on-true" probably cannot be met with planner z, for
  any decoder.
  - The planner's subgoal is not the data's future: subgoal-vs-s_{t+k} R² is 0.85.
  - Even in-domain K drops 0.08 from hindsight to planner z.
  - With hindsight z the composite is at 0.079. That is F_e's error cost, comparable to the crossbench 0.04–0.06.
  - Proposed reading: apply the 0.08 bound with hindsight z (F_e's error), and the closure criterion with planner z
    (K under the same z as the reference).
- **antmaze.** The in-domain id10k IDM reaches arm R² 0.84 at 10k labels, below 0.90. antmaze is a secondary family.

## Run
```
setsid nohup bash experiments/w2a/run_o_queue.sh > logs/w2a_o_queue.log 2>&1 < /dev/null &
```
- Outputs: `results/w2a/offline_{cube,scene,antmaze}.{csv,txt}`.
- Models: `checkpoints/effects/{fe,idm}/`. They are not in git.
