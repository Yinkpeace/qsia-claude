"""Collect the waypoint-height play pool (PLAN_2026-12-07.md W5c, R3 test; user 12-10): <fam>-wphigh-v0-100k.npz.

  python experiments/w5c/collect_wp.py --env cube-double [--shift 0.1] [--seed 0] [--episodes 100]
Mirrors OGBench's generate_manipspace.py for 'play' datasets (plan oracles, plan noise 0.1, noise smoothing 0.5,
p_random_action 0, no per-step action noise, clip to [-1, 1]; a new target whenever the oracle is done, p_stack ~
U(0, 0.25) for cube-double and 0.5 for scene; 1001-step episodes; scene episodes that fail OGBench's health check are
discarded and recollected), with one change: every approach waypoint is raised by --shift metres
(experiments/w5c/wp_oracles.py; 0.1 fixed before any data). 100 episodes = 100,100 rows, the size of the id10k / noisy10k
/ gain pools the 10k masks are drawn from, so the pools match in coverage. Seeding: np.random.seed(seed) and
env.reset(seed=seed) on the first reset. Writes a JSON sidecar with the settings and behaviour statistics.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import gymnasium
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ogbench  # noqa: E402
import ogbench.manipspace  # noqa: E402,F401  (registers the envs)
from wp_oracles import make_agents  # noqa: E402

ENVS = {'cube-double': 'cube-double-v0', 'scene': 'scene-v0'}


def collect(env_id, shift, seed, episodes, noise=0.1, noise_smoothing=0.5, max_episode_steps=1001, log_every=10):
    env = gymnasium.make(env_id, terminate_at_goal=False, mode='data_collection', max_episode_steps=max_episode_steps)
    agents = make_agents(env, env_id, shift=shift, noise=noise, noise_smoothing=noise_smoothing)
    has_button_states = hasattr(env.unwrapped, '_cur_button_states')
    np.random.seed(seed)
    first = True
    data = defaultdict(list)
    tasks_done, retries, t0 = [], 0, time.time()
    for ep in range(episodes):
        while True:
            ob, info = env.reset(seed=seed) if first else env.reset()
            first = False
            p_stack = np.random.uniform(0.0, 0.25) if 'double' in env_id else 0.5
            agent = agents[info['privileged/target_task']]
            agent.reset(ob, info)
            done, step, ep_qpos, n_tasks = False, 0, [], 0
            while not done:
                action = np.clip(np.array(agent.select_action(ob, info)), -1, 1)
                next_ob, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                if agent.done:
                    n_tasks += 1
                    agent_ob, agent_info = env.unwrapped.set_new_target(p_stack=p_stack)
                    agent = agents[agent_info['privileged/target_task']]
                    agent.reset(agent_ob, agent_info)
                data['observations'].append(ob)
                data['actions'].append(action)
                data['terminals'].append(done)
                data['qpos'].append(info['prev_qpos'])
                data['qvel'].append(info['prev_qvel'])
                if has_button_states:
                    data['button_states'].append(info['prev_button_states'])
                ep_qpos.append(info['prev_qpos'])
                ob = next_ob
                step += 1
            healthy = True
            if 'scene' in env_id:  # OGBench's health check: the cube stays visible unless it is in the drawer
                xyz = np.array(ep_qpos)[:, 14:17]
                if (xyz[:, 1] >= 0.29).any() or ((xyz[:, 1] <= -0.3) & ((xyz[:, 2] < 0.06) | (xyz[:, 2] > 0.08))).any():
                    healthy = False
            if healthy:
                break
            retries += 1
            for k in data:
                data[k] = data[k][:-step]
        tasks_done.append(n_tasks)
        if log_every and (ep + 1) % log_every == 0:
            print(f'  {env_id} shift {shift:g}: {ep + 1}/{episodes} episodes, {time.time() - t0:.0f} s', flush=True)
    out = {}
    for k, v in data.items():
        dtype = bool if k == 'terminals' else np.int64 if k == 'button_states' else np.float32
        out[k] = np.array(v, dtype=dtype)
    a = out['actions']
    stats = dict(rows=int(len(a)), episodes=episodes, unhealthy_retries=retries, seconds=round(time.time() - t0, 1),
                 tasks_per_episode=float(np.mean(tasks_done)),
                 action_abs_mean=[round(float(x), 4) for x in np.abs(a).mean(0)],
                 arm_saturated_frac=float((np.abs(a[:, :3]) > 0.999).mean()))
    return out, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', required=True, choices=sorted(ENVS))
    ap.add_argument('--shift', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--out_dir', default='~/.ogbench/data')
    ap.add_argument('--name', default=None, help='output file name (default <fam>-wphigh-v0-100k.npz)')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    out_dir = os.path.expanduser(args.out_dir)
    name = args.name or f'{args.env}-wphigh-v0-100k.npz'
    path = os.path.join(out_dir, name)
    if os.path.exists(path) and not args.overwrite:
        sys.exit(f'{path} exists (use --overwrite)')
    data, stats = collect(ENVS[args.env], args.shift, args.seed, args.episodes)
    os.makedirs(out_dir, exist_ok=True)
    tmp = path[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)
    meta = dict(file=name, env_id=ENVS[args.env], waypoint_shift_m=args.shift, seed=args.seed, noise=0.1,
                noise_smoothing=0.5, p_random_action=0.0, max_episode_steps=1001,
                oracle='OGBench plan (play) oracles, approach waypoints raised (experiments/w5c/wp_oracles.py)',
                ogbench_version=getattr(ogbench, '__version__', 'unknown'), written_at=time.strftime('%Y-%m-%d %H:%M:%S'),
                **stats)
    with open(path[:-4] + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
