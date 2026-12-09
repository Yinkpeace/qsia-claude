"""Check the gain-shift oracles (experiments/w5c/gain_oracles.py) against OGBench's markov oracles.

  python experiments/w5c/check_gain_oracles.py [--steps 3003]
For cube-double-v0 and scene-v0, OGBench's original oracles drive the env (with the collector's noise model). At every
step the same (ob, info) is also given to oracle copies with gain 5, 2.5 and 10; every reset is replayed with the same
np.random state, so all copies sit in the same phase with the same random targets. Pass if gain 5 equals the original
exactly on every step (all task types that occurred), and gains 2.5 and 10 differ from it on a share of steps.
"""
import argparse
import os
import sys

import gymnasium
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ogbench.manipspace  # noqa: E402,F401
from gain_oracles import make_agents  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=3003)
    args = ap.parse_args()
    ok = True
    for env_id in ('cube-double-v0', 'scene-v0'):
        env = gymnasium.make(env_id, terminate_at_goal=False, mode='data_collection', max_episode_steps=1001)
        sets = {name: make_agents(env, env_id, gain_pos=g) for name, g in
                (('orig', None), ('g5', 5.0), ('g2.5', 2.5), ('g10', 10.0))}
        np.random.seed(0)
        ob, info = env.reset(seed=0)
        task = info['privileged/target_task']

        def reset_all(ob, info):
            state = np.random.get_state()
            for agents in sets.values():
                np.random.set_state(state)
                agents[task].reset(ob, info)

        reset_all(ob, info)
        worst5, differ, tasks = 0.0, {'g2.5': 0, 'g10': 0}, set()
        for _ in range(args.steps):
            acts = {name: np.array(agents[task].select_action(ob, info)) for name, agents in sets.items()}
            tasks.add(task)
            worst5 = max(worst5, float(np.abs(acts['g5'] - acts['orig']).max()))
            for name in differ:
                differ[name] += int(np.abs(acts[name] - acts['orig']).max() > 1e-6)
            xi = 0.05
            action = np.clip(acts['orig'] + np.random.normal(0, [xi, xi, xi, xi * 3, xi * 10], 5), -1, 1)
            ob, _, terminated, truncated, info = env.step(action)
            dones = {name: agents[task].done for name, agents in sets.items()}
            if len(set(dones.values())) != 1:
                print(f'  {env_id}: done flags diverged {dones}')
                ok = False
                break
            if terminated or truncated:
                ob, info = env.reset()
                task = info['privileged/target_task']
                reset_all(ob, info)
            elif dones['orig']:
                ob, info = env.unwrapped.set_new_target(p_stack=0.5)
                task = info['privileged/target_task']
                reset_all(ob, info)
        share = {k: round(v / args.steps, 3) for k, v in differ.items()}
        good = worst5 == 0.0 and all(v > 0.05 for v in share.values())
        ok &= good
        print(f'{env_id}: tasks seen {sorted(tasks)}; gain 5 vs OGBench max |diff| {worst5:.1e}; '
              f'share of steps changed by gain 2.5 / 10: {share["g2.5"]} / {share["g10"]}  {"ok" if good else "FAIL"}')
    print('ALL OK' if ok else 'SOME CHECKS FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
