# W9: pixel data (PLAN_2026-12-07 W9; built 12-10, ahead of the plan date, Thu 12-17)

## Data on this machine (`~/.ogbench/data`)
| File | What | Check |
|---|---|---|
| `visual-{cube-double,scene}-play-v0-{900k,100k}.npz` | `split_dataset.py -p 10 -l 1001`, the state recipe | Sources md5-identical to `experiments/server/data_hashes.txt`. Content hashes (`results/w9_visual_split_hashes.txt`) **match the workstation's** (`logs/server_remote/.../2_data.log`), so these are the splits the HIQL-pix backbones were pretrained on. |
| `visual-{cube-double,scene}-noisy-v0-{900k,100k}.npz` | Same recipe, noisy source | Content hashes recorded |
| `visual-*-{play,noisy}-v0-100k-n10000-random-m{0,1}.npz` | id10k / noisy10k masks: `make_label_mask.py --budget_n 10000 --mode random --mask_seed m --clip_budget`, as state | 100 trajectories, 100k candidates, 10k labelled, as state |
| `npy/visual-{cube-double,scene}-play-v0-900k/` | Uncompressed copy for mmap (`to_npy.py`), each array checked equal on write | `get_dataset` uses it only if the DONE marker matches the `.npz` size and mtime |
| `proprio/<name>.npy` | Rebuilt robot proprio (N × 19, float32; dim 18 NaN) for the visual val, 100k (play, noisy) and 900k (play) files | See below |

**The visual datasets are not renders of the state datasets.** qpos and actions differ from the first rows on. So the visual masks are their own draws, under the same rule and seed.

## Code
- **`envs/env_utils.make_env_and_val`:** env plus val split only, loaded exactly as ogbench loads the val split.
  - `main_finetune.py` and `main.py` use it when `--train_dataset` is given; `main.py` gains `--train_dataset`.
  - This fixes the double load: peak RSS before training goes from 16.7 to 1.9 GB on visual and from 1.1 to 0.7 GB on state.
  - `check_env_val.py` passes on cube, scene, visual cube and visual scene: identical val arrays, and an identical env reset with the task fixed. Without `task_id`, ogbench draws the task from an RNG that `reset(seed=)` does not seed, even between two fresh envs.
- **`envs/env_utils.get_dataset`:** memory-maps the `npy/` copy when it is present and fresh.
  - Arrays are file-backed: after 51 batches, RssAnon is 0.4 GB and RssFile 3.7 GB. Parallel pixel runs share the page cache instead of each holding the 11 GB of frames.
- **Regression:** `experiments/w6a/check_heldout.py` reproduces the recorded loss (relative difference 0). State K and pixel HIQL-K fine-tunes and a pixel HIQL pretraining run end to end (300 steps; pixel K peak RSS 6.9 GB).

## Proprio rebuild (`proprio.py`)
Dims 0–18 of the state observation are the robot effect E uses.
- **Dims 0–11 and 17** (joint pos/vel, gripper opening) come straight from qpos/qvel.
- **Dims 12–16** (effector pos, yaw) are site kinematics:
  - Cube steps without a final `mj_forward`, so they lag qpos by one physics substep and are rebuilt from `qpos − timestep·qvel` on hinge/slide joints.
  - Scene refreshes them after the step, so they come from qpos.
  - Measured on the four state val files (20k rows each): max |diff| ≤ 1.2e-6 for dims 0–17.
- **Dim 18** (gripper contact = |cfrc_ext| of the right pad / 50) depends on contact forces, hence on the controls, which the datasets do not store. It is **not rebuildable** and is NaN.

## Open, for the pixel E/PL design (W10/W11, not W9)
- **Contact dim:** a pixel E or PL with the privileged proprio channel has the effect dims 0–17 only. Contact is nonzero in 21–46% of rows.
  - Options: drop it, take it from the frames, or record it in new data.
  - This is a design choice; the state E uses dims 0–18.
- **`utils.effects.pl_dataset`** turns target observations into float32 and concatenates them. For 900k frames that is about 44 GB per run.
  - Pixel PL needs a frame-aware path: uint8 frames, effects from `proprio/`, and no concatenation copy.
