"""W7 data: Minari D4RL/kitchen/partial-v2 -> OGBench-layout files in ~/.ogbench/data (experiments/w7/DESIGN.md).
Run in conda env qsia-ext from the repo root:  PYTHONNOUSERSITE= python experiments/w7/make_kitchen_data.py [--seeds 0-6]

Writes (refuses to overwrite unless --overwrite):
  kitchen-partial-v2.npz        all 621 demos: observations (N, 59) float32, actions (N, 9) float32 clipped to
                                +-(1 - 1e-5), terminals (N,) bool. One row per observation (T + 1 per demo); the last
                                row of a demo holds a placeholder action (0) and terminals = 1, as in OGBench files.
                                Action-free pretraining reads this file (pretraining never reads actions).
  kitchen-partial-v2.json       per demo: first row, length (actions), completed tasks in order (envs.kitchen
                                completed_tasks, the env's own rule); counts per task set; the cell pools.
  kitchen-partial-v2-val.npz    10% of the eligible demos (seed 0, 60) with valids: make_env_and_val's val split, and
                                F_e's selection data (train_effects.py fe; target states, no actions).
  kitchen-partial-v2-noval.npz  every other demo (561): F_e's training data (train_effects.py fe --data), so F_e
                                selects on demos it did not train on, as with OGBench's -val files.
  kitchen-partial-v2-<cell>-m<s>.npz (+ .json) label files, one per cell and seed s (= backbone seed): the full file
                                plus valids = 1 on the non-final rows of the labelled demos (the contract of
                                make_label_mask.py; actions are kept everywhere, valids select the labels).
      id5           a random 5% of the eligible demos (round(0.05 * 621) = 31)
      nokettle5     31 random demos among the eligible ones whose task set excludes the kettle
      nomicrowave5  the same for the microwave
      sig5          id5's demos, actions + 0.2 N(0, 1) clipped to [-1, 1] (one noise draw, seed 0, for all s)
      all           every eligible demo
Eligible = demos with at least 10 actions (the 18 two-step fragments stay in the pretraining file only).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from envs.kitchen import TASKS, completed_tasks  # noqa: E402

D = os.path.expanduser('~/.ogbench/data')
NAME = 'kitchen-partial-v2'
MIN_LEN, FRAC, SIGMA, EPS = 10, 0.05, 0.2, 1e-5


def ints(spec):
    out = []
    for part in spec.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    return out


def save(path, overwrite, **arrays):
    if os.path.exists(path) and not overwrite:
        raise SystemExit(f'{path} exists; pass --overwrite')
    np.savez_compressed(path, **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0-6')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    import minari
    ds = minari.load_dataset('D4RL/kitchen/partial-v2')
    obs, act, term, demos = [], [], [], []
    row = 0
    for i, e in enumerate(ds.iterate_episodes()):
        o = np.asarray(e.observations['observation'], np.float32)
        a = np.clip(np.asarray(e.actions, np.float32), -1 + EPS, 1 - EPS)
        T = len(a)
        assert o.shape == (T + 1, 59) and a.shape == (T, 9), (i, o.shape, a.shape)
        obs.append(o)
        act.append(np.concatenate([a, np.zeros((1, 9), np.float32)]))
        t = np.zeros(T + 1, bool)
        t[-1] = True
        term.append(t)
        demos.append(dict(demo=i, start=row, length=T, tasks=completed_tasks(o)))
        row += T + 1
    obs, act, term = np.concatenate(obs), np.concatenate(act), np.concatenate(term)
    n = len(term)
    assert n == sum(d['length'] + 1 for d in demos) and int(term.sum()) == len(demos)
    print(f'{len(demos)} demos, {sum(d["length"] for d in demos)} transitions, {n} rows')

    elig = [d['demo'] for d in demos if d['length'] >= MIN_LEN]
    budget = int(round(FRAC * len(demos)))
    pools = {
        'id5': elig,
        'nokettle5': [i for i in elig if 'kettle' not in demos[i]['tasks']],
        'nomicrowave5': [i for i in elig if 'microwave' not in demos[i]['tasks']],
        'all': elig,
    }
    sets = {}
    for d in demos:
        key = ' + '.join(sorted(d['tasks'])) or '(none)'
        sets[key] = sets.get(key, 0) + 1
    summary = dict(demos=len(demos), transitions=int(sum(d['length'] for d in demos)), rows=n, eligible=len(elig),
                   fragments=len(demos) - len(elig), budget_demos=budget,
                   pool_sizes={k: len(v) for k, v in pools.items()},
                   demos_with_task={t: sum(t in d['tasks'] for d in demos) for t in TASKS},
                   all_four=sum(set(TASKS) <= set(d['tasks']) for d in demos), task_sets=sets)
    print(json.dumps({k: v for k, v in summary.items() if k != 'task_sets'}))

    save(os.path.join(D, f'{NAME}.npz'), args.overwrite, observations=obs, actions=act, terminals=term)
    with open(os.path.join(D, f'{NAME}.json'), 'w') as f:
        json.dump(dict(summary=summary, pools=pools, demos=demos), f, indent=1)

    def valids_for(ids):
        v = np.zeros(n, np.float32)
        for i in ids:
            s, T = demos[i]['start'], demos[i]['length']
            v[s:s + T] = 1.0  # rows with an action and a next observation; the demo's last row stays 0
        return v

    def rows_of(ids):
        return np.concatenate([np.arange(demos[i]['start'], demos[i]['start'] + demos[i]['length'] + 1) for i in ids])

    val_ids = sorted(np.random.default_rng(0).choice(elig, int(round(0.1 * len(elig))), replace=False).tolist())
    r = rows_of(val_ids)
    save(os.path.join(D, f'{NAME}-val.npz'), args.overwrite, observations=obs[r], actions=act[r], terminals=term[r],
         valids=valids_for(val_ids)[r])
    r = rows_of(sorted(set(range(len(demos))) - set(val_ids)))
    save(os.path.join(D, f'{NAME}-noval.npz'), args.overwrite, observations=obs[r], actions=act[r], terminals=term[r])
    with open(os.path.join(D, f'{NAME}.json')) as f:
        info = json.load(f)
    info['val_demos'] = val_ids
    with open(os.path.join(D, f'{NAME}.json'), 'w') as f:
        json.dump(info, f, indent=1)

    noise = np.random.default_rng(0).standard_normal(act.shape).astype(np.float32)
    act_sig = np.clip(act + SIGMA * noise, -1.0, 1.0).astype(np.float32)
    for s in ints(args.seeds):
        for cell in ('id5', 'nokettle5', 'nomicrowave5', 'sig5', 'all'):
            pool = pools['id5' if cell == 'sig5' else cell]
            if cell == 'all':
                ids = list(pool)
            else:  # sig5 draws exactly id5's demos (same seed, same pool)
                ids = sorted(np.random.default_rng(1000 + s).choice(pool, budget, replace=False).tolist())
            v = valids_for(ids)
            a = act_sig if cell == 'sig5' else act
            out = os.path.join(D, f'{NAME}-{cell}-m{s}.npz')
            save(out, args.overwrite, observations=obs, actions=a, terminals=term, valids=v)
            meta = dict(source=f'{NAME}.npz', cell=cell, mask_seed=s, demos=ids, n_demos=len(ids),
                        n_valid=int(v.sum()), pool_size=len(pool), sigma=SIGMA if cell == 'sig5' else 0.0,
                        tasks_covered={t: sum(t in demos[i]['tasks'] for i in ids) for t in TASKS})
            with open(out.replace('.npz', '.json'), 'w') as f:
                json.dump(meta, f, indent=1)
            print(f'{os.path.basename(out)}: {len(ids)} demos, {int(v.sum())} labels, tasks {meta["tasks_covered"]}')


if __name__ == '__main__':
    main()
