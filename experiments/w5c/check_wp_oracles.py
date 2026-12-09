"""Checks for experiments/w5c/wp_oracles.py: shift 0 == OGBench's plan oracles; shift 0.1 moves only approach waypoints.

  python experiments/w5c/check_wp_oracles.py
For cube-double and scene, over 30 task resets each: the plan (and the actions along an open-loop rollout of 200 steps)
of the shift-0 oracle equals OGBench's original under the same random state. The shift-0.1 keyframes differ from the
original only in z, by exactly 0 or 0.1 m (at least one waypoint raised), with the same grasps and the same keyframe
times, except button, whose approach time OGBench scales with the distance to the press-start waypoint. Prints ALL OK
or exits non-zero.
"""
import os
import sys

import gymnasium
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ogbench.manipspace  # noqa: E402,F401
from ogbench.manipspace.oracles.plan.button_plan import ButtonPlanOracle  # noqa: E402
from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle  # noqa: E402
from ogbench.manipspace.oracles.plan.drawer_plan import DrawerPlanOracle  # noqa: E402
from ogbench.manipspace.oracles.plan.window_plan import WindowPlanOracle  # noqa: E402
from wp_oracles import make_agents  # noqa: E402

ORIG = {'cube': CubePlanOracle, 'button': ButtonPlanOracle, 'drawer': DrawerPlanOracle, 'window': WindowPlanOracle}


def plan_of(agent, ob, info, state):
    np.random.set_state(state)
    agent.reset(ob, info)
    return agent._plan.copy()


def keyframes_of(agent, ob, info, state):
    """(times, poses as [x, y, z, yaw], grasps) of the keyframes agent.reset computes from this random state."""
    out = {}
    orig = agent.compute_keyframes

    def capture(plan_input):
        out['kf'] = orig(plan_input)
        return out['kf']

    agent.compute_keyframes = capture
    try:
        np.random.set_state(state)
        agent.reset(ob, info)
    finally:
        del agent.compute_keyframes
    times, poses, grasps = out['kf']
    names = list(times)
    return (np.array([times[n] for n in names]),
            np.array([[*poses[n].translation(), poses[n].rotation().compute_yaw_radians()] for n in names]),
            np.array([grasps[n] for n in names]))


def main():
    fails = []
    for env_id in ('cube-double-v0', 'scene-v0'):
        env = gymnasium.make(env_id, terminate_at_goal=False, mode='data_collection', max_episode_steps=1001)
        wp0, wp1 = make_agents(env, env_id, shift=0.0), make_agents(env, env_id, shift=0.1)
        orig = {k: ORIG[k](env=env, noise=0.1, noise_smoothing=0.5) for k in wp0}
        np.random.seed(0)
        ob, info = env.reset(seed=0)
        seen, max_dz = set(), {}
        for i in range(30):
            task = info['privileged/target_task']
            seen.add(task)
            state = np.random.get_state()
            p_orig = plan_of(orig[task], ob, info, state)
            p0 = plan_of(wp0[task], ob, info, state)
            if p_orig.shape != p0.shape or not np.array_equal(p_orig, p0):
                fails.append(f'{env_id} {task} reset {i}: shift 0 plan differs from OGBench')
            t_o, x_o, g_o = keyframes_of(orig[task], ob, info, state)
            t_1, x_1, g_1 = keyframes_of(wp1[task], ob, info, state)
            dz = x_1[:, 2] - x_o[:, 2]
            if np.abs(x_1[:, [0, 1, 3]] - x_o[:, [0, 1, 3]]).max() > 1e-9 or not np.array_equal(g_1, g_o):
                fails.append(f'{env_id} {task} reset {i}: shift 0.1 changes a keyframe x, y, yaw or grasp')
            if not np.all((np.abs(dz) < 1e-9) | (np.abs(dz - 0.1) < 1e-9)) or dz.max() < 0.1 - 1e-9:
                fails.append(f'{env_id} {task} reset {i}: keyframe z changes {np.round(dz, 4)} (want 0 or 0.1)')
            if task != 'button' and np.abs(t_1 - t_o).max() > 1e-9:
                fails.append(f'{env_id} {task} reset {i}: shift 0.1 changes keyframe times')
            max_dz[task] = max(max_dz.get(task, 0.0), float(dz.max()))
            # Same actions along an open-loop rollout of the shift-0 and original oracles.
            np.random.set_state(state)
            orig[task].reset(ob, info)
            np.random.set_state(state)
            wp0[task].reset(ob, info)
            o, inf = ob, info
            for _ in range(200):
                a_o, a_0 = orig[task].select_action(o, inf), wp0[task].select_action(o, inf)
                if not np.array_equal(np.asarray(a_o), np.asarray(a_0)):
                    fails.append(f'{env_id} {task} reset {i}: shift 0 action differs')
                    break
                o, _, _, _, inf = env.step(np.clip(a_o, -1, 1))
                if orig[task].done:
                    break
            ob, info = env.unwrapped.set_new_target(p_stack=0.5 if 'scene' in env_id else 0.1)
        print(f'{env_id}: tasks {sorted(seen)}; max z raise of shift 0.1 by task '
              f'{ {k: round(v, 3) for k, v in sorted(max_dz.items())} }')
        for task, v in max_dz.items():
            if v < 0.05:
                fails.append(f'{env_id} {task}: shift 0.1 barely moves the plan (max dz {v:.3f})')
    if fails:
        print('\n'.join(['FAIL'] + fails[:20]))
        sys.exit(1)
    print('ALL OK')


if __name__ == '__main__':
    main()
