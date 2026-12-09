"""Collect a gain-shift label pool (PLAN_2026-12-07.md W5c; B cells): <fam>-gain<g>-v0-100k.npz in ~/.ogbench/data.

  python experiments/w5c/collect_gain.py --env cube-double --gain 2.5 [--seed 0] [--episodes 100]
Mirrors OGBench's generate_manipspace.py for markov ('noisy') datasets, with two changes:
  - the oracles' position gain is --gain instead of 5 (experiments/w5c/gain_oracles.py);
  - no uniformly random actions (p_random_action 0; OGBench's noisy datasets use 0.1).
The rest is OGBench's: per-episode noise level xi ~ U(0, --noise = 0.1), Gaussian action noise with std
[xi, xi, xi, 3 xi, 10 xi], clip to [-1, 1]; a new target whenever the oracle is done (p_stack ~ U(0, 0.25) for
cube-double, 0.5 for scene); 1001-step episodes; scene episodes that fail OGBench's health check are discarded and
recollected. 100 episodes = 100,100 rows, the size and layout of the existing 100k pools (observations, actions,
terminals, qpos, qvel; scene also button_states; same dtypes). Seeding: np.random.seed(seed) and env.reset(seed=seed)
on the first reset, so a pool is reproducible from (env, gain, seed). Writes a JSON sidecar with the settings and
behaviour statistics (tasks completed per episode, action magnitude and saturation).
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
from gain_oracles import make_agents  # noqa: E402

ENVS = {'cube-double': 'cube-double-v0', 'scene': 'scene-v0'}


def gain_tag(g):
    return f'{g:g}'.replace('.', 'p')


def collect(env_id, gain, seed, episodes, noise=0.1, min_norm=0.4, p_random_action=0.0, max_episode_steps=1001,
            log_every=10):
    env = gymnasium.make(env_id, terminate_at_goal=False, mode='data_collection', max_episode_steps=max_episode_steps)
    agents = make_agents(env, env_id, gain_pos=gain, min_norm=min_norm)
    has_button_states = hasattr(env.unwrapped, '_cur_button_states')
    np.random.seed(seed)
    first = True
    data = defaultdict(list)
    tasks_done, retries, t0 = [], 0, time.time()
    for ep in range(episodes):
        while True:
            ob, info = env.reset(seed=seed) if first else env.reset()
            first = False
            if 'double' in env_id:
                p_stack = np.random.uniform(0.0, 0.25)
            else:
                p_stack = 0.5
            xi = np.random.uniform(0, noise)
            agent = agents[info['privileged/target_task']]
            agent.reset(ob, info)
            done, step, ep_qpos, n_tasks = False, 0, [], 0
            while not done:
                if np.random.rand() < p_random_action:
                    action = env.action_space.sample()
                else:
                    action = np.array(agent.select_action(ob, info))
                    action = action + np.random.normal(0, [xi, xi, xi, xi * 3, xi * 10], action.shape)
                action = np.clip(action, -1, 1)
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
            print(f'  {env_id} gain {gain:g}: {ep + 1}/{episodes} episodes, {time.time() - t0:.0f} s', flush=True)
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
    ap.add_argument('--gain', type=float, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--noise', type=float, default=0.1)
    ap.add_argument('--out_dir', default='~/.ogbench/data')
    ap.add_argument('--name', default=None, help='output file name (default <fam>-gain<g>-v0-100k.npz)')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    out_dir = os.path.expanduser(args.out_dir)
    name = args.name or f'{args.env}-gain{gain_tag(args.gain)}-v0-100k.npz'
    path = os.path.join(out_dir, name)
    if os.path.exists(path) and not args.overwrite:
        sys.exit(f'{path} exists (use --overwrite)')
    data, stats = collect(ENVS[args.env], args.gain, args.seed, args.episodes, noise=args.noise)
    os.makedirs(out_dir, exist_ok=True)
    tmp = path[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)
    meta = dict(file=name, env_id=ENVS[args.env], gain_pos=args.gain, gain_yaw=3, seed=args.seed, noise=args.noise,
                noise_model='xi ~ U(0, noise) per episode; std [xi, xi, xi, 3 xi, 10 xi]', p_random_action=0.0,
                min_norm=0.4, max_episode_steps=1001, oracle='OGBench markov oracles (experiments/w5c/gain_oracles.py)',
                ogbench_version=getattr(ogbench, '__version__', 'unknown'), written_at=time.strftime('%Y-%m-%d %H:%M:%S'),
                **stats)
    with open(path[:-4] + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
