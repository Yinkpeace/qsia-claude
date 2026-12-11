# W7: Franka Kitchen port (design, 12-12)

PLAN_2026-12-07 W7: "Kitchen: v1 loader, splits, HILP goal, 0–100 metric, evaluator registry in `parallel_eval`, Kitchen effect readers". Feeds S6 (pretraining QSIA ×7 + HIQL ×5 on the workstation, batch 2), the Kitchen pilot and grid (here), E3 and G-K.

E3 is fixed in `PREREG_S9.md` §4: in = id5%, src = nokettle; seeds 2–6 confirmatory (0–1 dev pilot, which fixes k ∈ {10, 25} on held-out offline loss); score 0–100 (25 × subtasks); read at G-K, which also requires K_in ≥ 25.

## Stack

- **Runtime:** Kitchen jobs run in conda env **`qsia-ext`**. It has the same JAX 0.6.2 and flax 0.10.7 as `qsia`, plus gymnasium-robotics 1.4.2 and minari 0.5.3. `qsia` is not modified.
- **MuJoCo 3.17 patch:** joint-type comparison, from `experiments/crossbench/kitchen/kitchen_compat.py`. It moves into `envs/kitchen.py` and is applied on import.
- **Pretraining** reads only the converted `.npz` (no simulator). The workstation therefore needs no new packages for batch 2: the data file ships with the package (about 40 MB).

## Data

- **Source:** Minari `D4RL/kitchen/partial-v2`.
  - 621 demos, 156,560 transitions (`mixed-v2` holds the same transitions).
  - Env FrankaKitchen-v1; tasks microwave, kettle, light switch, slide cabinet.
- **Observation:** 59-d = robot qpos 9 | robot qvel 9 | object qpos 21 | object qvel 20. **Action:** 9-d in [−1, 1].
- **Converted file:** `~/.ogbench/data/kitchen-partial-v2.npz`, in OGBench's file layout (`observations`, `actions`, `terminals`; the loader adds `valids = 1 − terminals`, as OGBench's compact load does). Converter: `experiments/w7/make_kitchen_data.py` (qsia-ext).
  - One row per observation: T + 1 rows per demo.
  - The last row of each demo has a placeholder action 0 and `terminals = 1`.
  - Actions are clipped to ±(1 − 1e-5), as `make_env_and_datasets_from_path` does.
  - The 18 two-step fragments stay in the pretraining file; label draws use the 603 demos with ≥ 10 actions.
- **Action-free pretraining data:** all 621 demos. This is the standard semi-supervised setting, and LAPIS's: labels reveal actions on a subset of the same demos. Pretraining never reads actions.
- **Task sets:** each demo's completed-task set is recomputed from object-qpos thresholds (the env's own BONUS_THRESH against OBS_ELEMENT_GOALS) and stored per demo in the converter's JSON.
- **Label files** (`kitchen-partial-v2-<cell>-m<s>.npz`, s = 0–6, + `.json` with the demo list): the full file plus `valids` = 1 on the non-final rows of the labelled demos; actions are kept on every row. This is the contract of `make_label_mask.py`: the same code reads them. Seed s = backbone seed, so each unit gets its own independent draw.
  - `id5`: a random 5% of all demos (31).
  - `nokettle5`: 31 random demos among those whose task set excludes the kettle.
  - `nomicrowave5`: the same, for the microwave.
  - `sig5`: id5's demos with actions clip(a + 0.2·N(0, 1), −1, 1), one noise draw for all s (the `make_anoise_pools` convention).
  - `all`: every demo.
- **W1 hold-out:** `--val_frac 0.1 --val_seed 0` picks 10% of the *labelled* demos for early stopping and selection, as on OGBench.

## Environment and metric (`envs/kitchen.py`)

- **`KitchenGoalEnv`:** FrankaKitchen-v1 with the 4 partial tasks, `terminate_on_tasks_completed=True`, 280 steps. It returns the flat 59-d observation. The env's default observation noise is kept and reported.
- **Goal (HILP construction):** the reset observation with each of the 4 task objects at OBS_ELEMENT_GOALS, the robot in its initial posture, and zero velocities.
- **One task** (`task_infos = [{'task_name': 'partial'}]`):
  - `info['success']`: all 4 done.
  - `info['score']`: 25 × completed subtasks.
  - `info['subtask_<name>']`: one 0/1 flag per subtask (a subtask stays counted once done).
- **Factory and evaluator registry:** `envs.env_utils.make_env(name)` returns the Kitchen env for `kitchen-*` and `ogbench.make_env_and_datasets(name, env_only=True)` otherwise. It replaces the three direct calls: `utils/parallel_eval.py` workers, `make_env_and_val`, and `main_effects.py`. `main_finetune` and `main_effects` log `score` next to `success` when the env reports it. OGBench output is unchanged.

## Effect readers (`utils/effects.py`)

- **Family:** `kitchen`.
- **e_t:** robot qpos 9 + qvel 9 = obs[0:18] (PLAN §4: "Kitchen: qpos 9 + qvel 9"). This is the robot-only space, which transfers across tasks; the full-state contrast (E-full) is the C4 coverage row.
- **Effect groups:** arm qpos 0–6, gripper qpos 7–8, arm qvel 9–15, gripper qvel 16–17. **Action slices:** arm 0:7, gripper 7:9.

## Decisions for the user (before the pilot)

1. **Label budget: equal demo counts (31 = 5%) for id5 and nokettle5.**
   - PREREG §4 names the cells but not the budget. Equal budgets are the OGBench rule (id10k vs noisy10k: 10k each), so D is not confounded with label quantity.
   - Transition counts differ by task set; the converter reports them.
2. **Pretraining length: 500k steps,** batch 1024, checkpoints at 300k/400k/500k (OGBench state: 900k).
   - Kitchen has 156k transitions against 900k, so 900k steps is 5.9k epochs.
   - S6's budget (9.6 GPU-h for 12 runs) implies about 500k.
   - The pilot reads the offline losses at 300k/400k/500k on backbones 0–1 before batch 2's confirmatory seeds.
3. **k ∈ {10, 25}: a fine-tune-time choice** (as `--agent.subgoal_steps` on cube). Backbones 0–1 are pretrained at the k they will use: the pilot pretrains both k on seeds 0–1 (4 runs). It picks k by K's held-out action loss (W1 hold-out, final checkpoint) on id5, averaged over the 2 seeds.
   - So batch 2 = pilot (QSIA 4: k × seeds 0–1) → then QSIA seeds 2–6 at the chosen k + HIQL ×5.
   - The plan's "QSIA ×7" becomes 9.
4. **Episode length: 280 steps,** as HILP. The demos run up to 450, and FrankaKitchen-v1's default is 280.

## Tests (before batch 2)

12-12: T1–T3 pass (`test_kitchen_env.py`, `test_kitchen_data.py`). T2: 11/12 demos (demo 408 loses the slide cabinet to open-loop drift). Converter: 621 demos, 603 eligible, 19 complete all 4 tasks; pools id5 603, nokettle5 270, nomicrowave5 236; 31 demos ≈ 7.6k–8.4k labelled transitions per cell.


- T1: env reset/step; goal construction; the 4 subtask flags.
- T2: demo replay reproduces the completed task set (12-07: 9/12).
- T3: converter round trip: rows, valids, terminals, task sets; label files' budgets.
- T4: OGBench unchanged: a cube fine-tune of 300 steps writes the same eval.csv columns as before.
- T5: QSIA pretrain 2k steps on Kitchen; K fine-tune 300 steps + evaluation of 2 episodes; F_e + IDM fit; main_effects for 2 episodes; PL for 300 steps.
