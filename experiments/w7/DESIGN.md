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

## Protocol (the S9 arms, Kitchen data)

- **Jobs:** `experiments/w7/make_jobs_w7.py` (run_queue format; every command runs in `qsia-ext`).
  - K: trainable low_actor_flow, intention_rep, state_rep; 50k steps; W1 hold-out; final checkpoint, ES evaluated too.
  - K-AWR: K + `--agent.low_awr_alpha=3.0`. PL: K + `--pl_idm` (E's IDM) `--pl_dataset=kitchen-partial-v2.npz --pl_mode=union`.
  - E: `main_effects`, h = 1, gripper rule `idm` (the only rule Kitchen allows: the gripper is two finger dims, and the other rules act on one dim; refused in code).
- **F_e:** the W2a recipe (512×3, 20k steps), h = 1, trained on `kitchen-partial-v2-noval.npz` (561 demos) and selected on `-val.npz` (60 demos), action-free (decision 5).
- **IDM:** the D-GO-2 grid (32×32, 64×64, 128×128, 256×256, 64×64×64; 40k steps) per label file and seed, chosen by `experiments/w2a/select_idm.py` on held-out source loss → `checkpoints/effects/idm_sel_kitchen`.
- **HIQL backbones:** agent defaults (`actor_subgoal_steps` 25), as the antmaze HIQL backbones.
- **Readouts:** `experiments/w7/readout_w7.py pick_k` (decision 3's rule; last line `chosen k = …`) and `dev` (dev D, K_in against the G-K floor of 25; descriptive only).
- **Pilot chain:** `experiments/w7/pilot_chain.sh` (not launched). Code snapshot (git archive HEAD) → pretrain QSIA k ∈ {10, 25} × seeds 0–1 → K on id5 (8 runs) → pick k → F_e + IDM grid (40 fits) → dev arms at the chosen k (28 runs) → dev readout. Estimated 3–3.5 h on the 5090 box, all on dev seeds.

## Decisions (approved by the user 12-12: "yes", all as recommended; pilot launched 06:09 from f3870b5)

1. **Label budget: equal demo counts (31 = 5%) for id5 and nokettle5.**
   - PREREG §4 names the cells but not the budget. Equal budgets are the OGBench rule (id10k vs noisy10k: 10k each), so D is not confounded with label quantity.
   - Transition counts differ by task set; the converter reports them (7.6k–8.4k per cell).
2. **Pretraining length: 500k steps,** batch 1024, checkpoints every 100k (OGBench state: 900k).
   - Kitchen has 156k transitions against 900k, so 900k steps is 5.9k epochs.
   - S6's budget (9.6 GPU-h for 12 runs) implies about 500k.
   - The pilot reports the pretraining losses at 300k/400k/500k as a plateau check; it does not select on them.
3. **k ∈ {10, 25}: chosen by the pilot** (as `--agent.subgoal_steps` on cube). The pilot pretrains both k on seeds 0–1 (4 runs) and picks k by K's held-out action loss (W1 hold-out, final checkpoint) on id5, mean over seeds 0–1 × masks m0–m1.
   - Confirmatory: QSIA seeds 2–6 at the chosen k + HIQL ×5. The plan's "QSIA ×7" becomes 9.
4. **Episode length: 280 steps,** as HILP. The demos run up to 450, and FrankaKitchen-v1's default is 280.
5. **F_e split: train F_e on the 561 non-val demos, select on the 60 val demos.** The backbones still pretrain on all 621 demos (the LAPIS setting above).
   - Otherwise F_e would select on rows it trains on, unlike OGBench, where `-val` is a separate split.
   - The alternative, pretraining on the 561 demos too, mirrors OGBench exactly but drops 10% of Kitchen's data.
6. **Masks: dev backbones 0–1 use m0 and m1; confirmatory backbones 2–6 use m2 and m3, as in S9.** The masks are averaged within a backbone, which is the unit. Masks m4–m6 are spare.
7. **Evaluation: 250 episodes per run** (= the 5 tasks × 50 of an OGBench run), seed = backbone index.
   - The score moves in steps of 25. Episodes cost about 4.6 s, so 250 episodes take about 1.6 min with 12 workers.
8. **Where it runs: here, now.** S9 is done and the 5090 box is idle. The plan routed Kitchen pretraining to the workstation (batch 2) only because this box was busy.
   - The pilot runs here (3–3.5 h).
   - After it, the confirmatory pretraining (QSIA seeds 2–6 at the chosen k + HIQL ×5, about 3 h at 4 at a time) also runs here: no package or relay needed.
   - The plain `qsia` env can pretrain on Kitchen (checked), so the workstation stays an option.

## Tests (before batch 2)

12-12: T1–T5 pass (`test_kitchen_env.py`, `test_kitchen_data.py`, `test_kitchen_pipeline.sh`). T4: the cube K eval.csv (10 columns), eval_selected.csv (11) and E eval.csv (25) have the same columns as S9's. T5: QSIA and HIQL pretraining, K, F_e, IDM, E, PL and the gripper guard run end to end (2.5 min); the job maker, queue and both readouts pass a smoke run. T2: 11/12 demos (demo 408 loses the slide cabinet to open-loop drift). Converter: 621 demos, 603 eligible, 19 complete all 4 tasks; pools id5 603, nokettle5 270, nomicrowave5 236; 31 demos ≈ 7.6k–8.4k labelled transitions per cell.


- T1: env reset/step; goal construction; the 4 subtask flags.
- T2: demo replay reproduces the completed task set (12-07: 9/12).
- T3: converter round trip: rows, valids, terminals, task sets; label files' budgets.
- T4: OGBench unchanged: a cube fine-tune of 300 steps writes the same eval.csv columns as before.
- T5: QSIA pretrain 2k steps on Kitchen; K fine-tune 300 steps + evaluation of 2 episodes; F_e + IDM fit; main_effects for 2 episodes; PL for 300 steps.
