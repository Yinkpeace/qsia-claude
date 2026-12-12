"""Franka Kitchen for QSIA (PLAN_2026-12-07 W7; experiments/w7/DESIGN.md).

FrankaKitchen-v1 (gymnasium-robotics 1.4.2, MuJoCo 3.17; conda env qsia-ext) wrapped with the OGBench interface that
utils/evaluation.py and utils/parallel_eval.py use: a flat 59-d observation, reset(options=dict(task_id=...)) with
info['goal'], and info['success'] on every step.

  observation (59) = robot qpos 9 | robot qvel 9 | object qpos 21 | object qvel 20
  goal (HILP construction) = the reset observation with the 4 task objects at OBS_ELEMENT_GOALS, the robot in its
      initial posture, all velocities 0
  one task, 'partial' (Minari D4RL/kitchen/partial-v2): microwave, kettle, light switch, slide cabinet
  info['success'] = all 4 completed; info['score'] = 25 x completed (0-100); info['subtask_<name>'] = 0/1
A subtask counts once its object is within BONUS_THRESH of the goal (the env's own rule) and stays counted.
Episodes last at most 280 steps and end when all 4 are done (the env defaults).

Dataset names start with 'kitchen-' (e.g. kitchen-partial-v2); envs.env_utils.make_env dispatches them here.
"""
import numpy as np

TASKS = ('microwave', 'kettle', 'light switch', 'slide cabinet')
OBS_DIM, ACTION_DIM = 59, 9
ROBOT_QPOS, ROBOT_QVEL = slice(0, 9), slice(9, 18)
EPISODE_STEPS = 280


def _patch_mujoco_joint_types():
    """gymnasium-robotics 1.4.2 compares np.int32 joint types with `in (mjtJoint, ...)`, which is False on MuJoCo
    >= 3.17, so get_joint_qpos/qvel assert. Compare as ints (experiments/crossbench/kitchen/kitchen_compat.py)."""
    import sys

    import mujoco
    free, ball = int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL)
    hinge, slide = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)

    def span(model, name, adr_field, free_dim, ball_dim):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert jid != -1, f"Joint with name '{name}' is not part of the model!"
        jt = int(model.jnt_type[jid])
        n = free_dim if jt == free else ball_dim if jt == ball else 1
        assert jt in (free, ball, hinge, slide), jt
        start = int(getattr(model, adr_field)[jid])
        return start, start + n

    def get_joint_qpos(model, data, name):
        a, b = span(model, name, 'jnt_qposadr', 7, 4)
        return data.qpos[a:b].copy()

    def get_joint_qvel(model, data, name):
        a, b = span(model, name, 'jnt_dofadr', 6, 3)
        return data.qvel[a:b].copy()

    for mod in list(sys.modules.values()):
        if mod is not None and getattr(mod, '__name__', '').startswith('gymnasium_robotics'):
            for fname, fn in (('get_joint_qpos', get_joint_qpos), ('get_joint_qvel', get_joint_qvel)):
                if getattr(mod, fname, None) is not None:
                    setattr(mod, fname, fn)


def obs_index(task):
    """Indices of a task's object in the 59-d observation (OBS_ELEMENT_INDICES index the full qpos; the observation
    holds robot qpos 9 + qvel 9, then qpos[9:], so qpos index i sits at i + 9)."""
    from gymnasium_robotics.envs.franka_kitchen.kitchen_env import OBS_ELEMENT_INDICES
    return OBS_ELEMENT_INDICES[task] + 9


def completed_tasks(observations, tasks=TASKS):
    """Tasks whose object comes within BONUS_THRESH of its goal at some step (the env's completion rule, applied to a
    demo's observations). Returns the list in completion order."""
    from gymnasium_robotics.envs.franka_kitchen.kitchen_env import BONUS_THRESH, OBS_ELEMENT_GOALS
    first = {}
    for task in tasks:
        d = np.linalg.norm(observations[:, obs_index(task)] - OBS_ELEMENT_GOALS[task], axis=1)
        hit = np.nonzero(d < BONUS_THRESH)[0]
        if len(hit):
            first[task] = int(hit[0])
    return sorted(first, key=first.get)


class KitchenGoalEnv:
    """OGBench-style goal-conditioned wrapper (not a gymnasium.Wrapper: evaluate() needs only reset/step/render)."""

    def __init__(self, tasks=TASKS, max_episode_steps=EPISODE_STEPS, render_mode=None, noise=True):
        import gymnasium as gym
        import gymnasium_robotics
        gym.register_envs(gymnasium_robotics)
        _patch_mujoco_joint_types()
        self.tasks = tuple(tasks)
        extra = {} if noise else dict(robot_noise_ratio=0.0, object_noise_ratio=0.0)  # diagnostic only (DEV_E)
        self.env = gym.make('FrankaKitchen-v1', tasks_to_complete=list(self.tasks), max_episode_steps=max_episode_steps,
                            render_mode=render_mode, **extra)
        self.noise = noise
        _patch_mujoco_joint_types()  # modules imported by gym.make
        self.task_infos = [dict(task_name='partial', tasks=list(self.tasks))]
        self.observation_space = self.env.observation_space['observation']
        self.action_space = self.env.action_space
        self.goal = None

    @property
    def unwrapped(self):
        return self

    def make_goal(self, obs):
        from gymnasium_robotics.envs.franka_kitchen.kitchen_env import OBS_ELEMENT_GOALS
        goal = np.array(obs, dtype=np.float32, copy=True)
        goal[ROBOT_QVEL] = 0.0
        goal[18 + 21:] = 0.0  # object velocities
        for task in self.tasks:
            goal[obs_index(task)] = OBS_ELEMENT_GOALS[task]
        return goal

    def _info(self, info):
        done = set(info.get('episode_task_completions', []))
        out = {f'subtask_{t.replace(" ", "_")}': float(t in done) for t in self.tasks}
        out['score'] = 100.0 * len(done & set(self.tasks)) / len(self.tasks)
        out['success'] = float(done >= set(self.tasks))
        return out

    def reset(self, *, seed=None, options=None):
        # The env's observation noise draws from its own RNG: seed it from np.random, which the evaluation seeds per
        # job (utils/parallel_eval.py), so an evaluation is reproducible.
        seed = int(np.random.randint(2**31 - 1)) if seed is None else seed
        obs, info = self.env.reset(seed=seed)
        ob = obs['observation'].astype(np.float32)
        self.goal = self.make_goal(ob)
        out = self._info(info)
        out['goal'] = self.goal.copy()
        if options and options.get('render_goal'):
            out['goal_rendered'] = None
        return ob, out

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(np.asarray(action, dtype=np.float64))
        return obs['observation'].astype(np.float32), float(reward), bool(terminated), bool(truncated), self._info(info)

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


def make_env(dataset_name):
    """The evaluation env for a Kitchen dataset name (kitchen-partial-v2[...]): the partial task set."""
    assert dataset_name.startswith('kitchen-'), dataset_name
    import os
    noise = os.environ.get('KITCHEN_NOISE', '1') != '0'  # KITCHEN_NOISE=0: no observation noise (dev diagnostic only)
    return KitchenGoalEnv(noise=noise)
