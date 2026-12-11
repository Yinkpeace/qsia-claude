"""W7 test T3 (experiments/w7/DESIGN.md): the converter's files against the Minari source and the label-file contract.
Run in conda env qsia-ext from the repo root:  PYTHONNOUSERSITE= python experiments/w7/test_kitchen_data.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from envs.kitchen import TASKS  # noqa: E402

D = os.path.expanduser('~/.ogbench/data')
NAME = 'kitchen-partial-v2'
CELLS = ('id5', 'nokettle5', 'nomicrowave5', 'sig5', 'all')
EPS = 1e-5


def main(seeds=range(7)):
    import minari
    src = minari.load_dataset('D4RL/kitchen/partial-v2')
    full = dict(np.load(os.path.join(D, f'{NAME}.npz')))
    with open(os.path.join(D, f'{NAME}.json')) as f:
        info = json.load(f)
    demos, pools = info['demos'], info['pools']
    obs, act, term = full['observations'], full['actions'], full['terminals']
    assert set(full) == {'observations', 'actions', 'terminals'}
    assert obs.dtype == np.float32 and act.dtype == np.float32 and term.dtype == bool
    n = len(term)

    # 1. every demo round-trips: observations exact, actions = clip(source, +-(1 - eps)), placeholder last row
    for d, e in zip(demos, src.iterate_episodes(), strict=True):
        s, T = d['start'], d['length']
        assert np.array_equal(obs[s:s + T + 1], np.asarray(e.observations['observation'], np.float32)), d['demo']
        assert np.array_equal(act[s:s + T], np.clip(np.asarray(e.actions, np.float32), -1 + EPS, 1 - EPS)), d['demo']
        assert not act[s + T].any() and term[s + T] and not term[s:s + T].any(), d['demo']
    assert demos[-1]['start'] + demos[-1]['length'] + 1 == n and int(term.sum()) == len(demos)
    assert np.abs(act).max() <= 1 - EPS
    print(f'T3.1 ok: {len(demos)} demos round-trip, {n} rows')

    # 2. pools: eligibility and task exclusion
    elig = {d['demo'] for d in demos if d['length'] >= 10}
    assert set(pools['id5']) == set(pools['all']) == elig
    for cell, task in (('nokettle5', 'kettle'), ('nomicrowave5', 'microwave')):
        assert set(pools[cell]) == {i for i in elig if task not in demos[i]['tasks']}
    print(f'T3.2 ok: pools {{{", ".join(f"{k}: {len(v)}" for k, v in pools.items())}}}')

    # 3. label files: contract of make_label_mask.py
    noise = np.random.default_rng(0).standard_normal(act.shape).astype(np.float32)
    act_sig = np.clip(act + 0.2 * noise, -1.0, 1.0).astype(np.float32)
    masks = {}
    for s in seeds:
        for cell in CELLS:
            path = os.path.join(D, f'{NAME}-{cell}-m{s}.npz')
            lab = dict(np.load(path))
            with open(path.replace('.npz', '.json')) as f:
                meta = json.load(f)
            assert set(lab) == {'observations', 'actions', 'terminals', 'valids'}, path
            assert np.array_equal(lab['observations'], obs) and np.array_equal(lab['terminals'], term), path
            assert np.array_equal(lab['actions'], act_sig if cell == 'sig5' else act), path
            v = lab['valids']
            assert v.dtype == np.float32 and set(np.unique(v)) <= {0.0, 1.0}, path
            assert not (v[term] > 0).any(), f'{path}: a terminal row is labelled'
            ids = meta['demos']
            want = np.zeros(n, np.float32)
            for i in ids:
                want[demos[i]['start']:demos[i]['start'] + demos[i]['length']] = 1
            assert np.array_equal(v, want) and meta['n_valid'] == int(v.sum()), path
            pool = set(pools['id5' if cell == 'sig5' else cell])
            assert set(ids) <= pool and len(set(ids)) == len(ids), path
            assert len(ids) == (len(pool) if cell == 'all' else 31), path
            if cell in ('nokettle5', 'nomicrowave5'):
                task = 'kettle' if cell == 'nokettle5' else 'microwave'
                assert not any(task in demos[i]['tasks'] for i in ids), path
                assert meta['tasks_covered'][task] == 0
            masks[cell, s] = tuple(ids)
        assert masks['sig5', s] == masks['id5', s]
    for cell in ('id5', 'nokettle5', 'nomicrowave5'):
        assert len({masks[cell, s] for s in seeds}) == len(seeds), f'{cell}: masks repeat across seeds'
    print(f'T3.3 ok: {len(masks)} label files follow the contract; masks differ across seeds')

    # 4. val file: whole demos of the full file, labelled on non-final rows
    val = dict(np.load(os.path.join(D, f'{NAME}-val.npz')))
    vt = val['terminals']
    assert int(vt.sum()) == round(0.1 * len(elig)) and vt[-1]
    assert np.array_equal(val['valids'], (~vt).astype(np.float32))
    noval = dict(np.load(os.path.join(D, f'{NAME}-noval.npz')))
    val_ids = info['val_demos']
    assert set(val_ids) <= elig and len(val_ids) == int(vt.sum())
    want = np.concatenate([obs[d['start']:d['start'] + d['length'] + 1] for d in demos if d['demo'] in val_ids])
    assert np.array_equal(val['observations'], want)
    rest = [d for d in demos if d['demo'] not in val_ids]
    want = np.concatenate([obs[d['start']:d['start'] + d['length'] + 1] for d in rest])
    assert np.array_equal(noval['observations'], want) and int(noval['terminals'].sum()) == len(rest)
    assert len(want) + len(vt) == n
    print(f'T3.4 ok: val file {int(vt.sum())} demos ({len(vt)} rows), noval file {len(rest)} demos ({len(want)} rows), '
          f'disjoint and together the full file')

    # 5. the repo's loaders read the files (qsia's Dataset, holdout split used by --val_frac)
    from envs.env_utils import get_dataset
    from utils.protocol import holdout_by_trajectory
    ds = get_dataset(f'{NAME}-id5-m2.npz')
    fields = dict(ds)
    valids, val_idxs, hinfo = holdout_by_trajectory(fields, 0.1, 0)
    assert valids.sum() > 0 and len(val_idxs) > 0
    print(f'T3.5 ok: get_dataset + holdout_by_trajectory ({json.dumps({k: v for k, v in hinfo.items() if k != "val_trajectories"})})')
    print('T3 ALL PASSED')


if __name__ == '__main__':
    main()
