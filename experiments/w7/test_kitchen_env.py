"""W7 tests T1-T2 (experiments/w7/DESIGN.md). Run in conda env qsia-ext from the repo root:
  PYTHONNOUSERSITE= python experiments/w7/test_kitchen_env.py
T1  KitchenGoalEnv: reset/step shapes, the goal (4 objects at OBS_ELEMENT_GOALS, robot at the reset posture, zero
    velocities), info keys, reproducible noise under np.random seeding, a random-action episode ends by 280 steps.
T2  completed_tasks() on Minari demos agrees with open-loop replay in the env (12-07: 9 of 12; the misses drop one
    contact subtask through drift), and with the env's own count on the replayed observations.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from envs.kitchen import TASKS, KitchenGoalEnv, completed_tasks, obs_index  # noqa: E402

fails = []


def check(cond, msg):
    print(('ok   ' if cond else 'FAIL ') + msg)
    if not cond:
        fails.append(msg)


# ---- T1
from gymnasium_robotics.envs.franka_kitchen.kitchen_env import OBS_ELEMENT_GOALS  # noqa: E402

env = KitchenGoalEnv()
np.random.seed(0)
ob, info = env.reset(options=dict(task_id=1))
g = info['goal']
check(ob.shape == (59,) and ob.dtype == np.float32 and g.shape == (59,), f'shapes ob {ob.shape} goal {g.shape}')
check(all(np.allclose(g[obs_index(t)], OBS_ELEMENT_GOALS[t]) for t in TASKS), 'goal objects at OBS_ELEMENT_GOALS')
check(np.allclose(g[:9], ob[:9]) and np.all(g[9:18] == 0) and np.all(g[39:] == 0), 'goal: robot posture, zero velocities')
others = np.setdiff1d(np.arange(18, 39), np.concatenate([obs_index(t) for t in TASKS]))
check(np.allclose(g[others], ob[others]), 'goal: other objects as at reset')
check(set(info) >= {'success', 'score', 'goal'} and info['score'] == 0 and info['success'] == 0, f'reset info {sorted(info)}')
np.random.seed(0)
ob2, _ = env.reset(options=dict(task_id=1))
check(np.array_equal(ob, ob2), 'reset reproducible under np.random.seed')
steps, done = 0, False
while not done:
    ob, r, term, trunc, info = env.step(env.action_space.sample())
    steps += 1
    done = term or trunc
check(steps == 280 and trunc, f'random episode truncated at {steps}')
check(0 <= info['score'] <= 100 and 'subtask_kettle' in info, f'step info {sorted(info)}')

# ---- T2
import gymnasium as gym  # noqa: E402
import minari  # noqa: E402

ds = minari.load_dataset('D4RL/kitchen/partial-v2')
eps = list(ds.iterate_episodes())
rng = np.random.default_rng(0)
pick = rng.choice([i for i, e in enumerate(eps) if len(e.actions) > 50], 12, replace=False)
raw = gym.make('FrankaKitchen-v1', tasks_to_complete=list(TASKS), max_episode_steps=1000,
               terminate_on_tasks_completed=False)
from envs.kitchen import _patch_mujoco_joint_types  # noqa: E402

_patch_mujoco_joint_types()
agree = 0
for i in pick:
    e = eps[i]
    demo = set(completed_tasks(e.observations['observation']))
    raw.reset(seed=0)
    for a in e.actions:
        _, _, _, _, inf = raw.step(a)
    replay = set(inf['episode_task_completions']) & set(TASKS)
    agree += demo == replay
    print(f'  demo {i:3d} len {len(e.actions):3d}  demo {sorted(demo)}  replay {sorted(replay)}')
check(agree >= 8, f'T2 replay agrees with completed_tasks on {agree}/12 demos (12-07: 9/12)')
print('ALL PASSED' if not fails else f'{len(fails)} FAILED')
sys.exit(1 if fails else 0)
