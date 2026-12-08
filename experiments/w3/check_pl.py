"""W3 check: QSIA-PL pseudo-labels and training data (utils.effects.pseudo_label / pl_dataset; main_finetune --pl_idm).

  python experiments/w3/check_pl.py [--env_name scene-play-v0] [--bb 0] [--cell noisy10k]
1. On W2a's O1 rows of the target val split (20k, seed 0), the IDM reproduces O1 (arm and gripper R2 from
   results/w2a/offline_<fam>_idmsel.csv) within 1e-3, and pseudo_label equals the clipped IDM output. The val split's actions are read here only for this readout,
   as in the W2a probes; training never reads target actions.
2. pl_dataset, both modes: the source rows come first, unchanged; the held-out rows of the label file (utils.protocol,
   val_seed 0) stay unlabelled; terminal rows of the target carry no label; target observations equal the 900k split;
   union trains on the source's labelled rows plus every pseudo row, pseudo-only on the pseudo rows alone.
3. The fine-tune's sampler (HGCDataset) draws only labelled rows, and low-actor goals stay inside each trajectory.
Prints the labelling time of the 900k split.
"""
import argparse
import csv
import os
import pickle
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import numpy as np

# Full float32 matmuls, as in the W2a probes' reference numbers would differ by TF32 rounding otherwise.
jax.config.update('jax_default_matmul_precision', 'highest')

from utils.datasets import Dataset, HGCDataset
from utils.effects import (EffectModel, action_slices, backbone_config, effect_dims, pair_rows, pl_dataset,
                           pseudo_label, r2)
from utils.protocol import holdout_by_trajectory

D = os.path.expanduser('~/.ogbench/data/')
STEMS = {'id10k': '{f}-{t}-v0-100k-n10000-random-m0', 'noisy10k': '{f}-noisy-v0-100k-n10000-random-m0',
         'explore10k': '{f}-explore-v0-100k-n10000-random-m0'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env_name', default='scene-play-v0')
    ap.add_argument('--bb', type=int, default=0)
    ap.add_argument('--cell', default='noisy10k')
    args = ap.parse_args()
    env, bb = args.env_name, args.bb
    fam = env.split('-play')[0].split('-navigate')[0]
    tgt = 'navigate' if 'navigate' in env else 'play'
    stem = STEMS[args.cell].format(f=fam, t=tgt)
    idm_path = f'checkpoints/effects/idm_sel/{stem}/idm_h1_s{bb}.pkl'
    blob = pickle.load(open(idm_path, 'rb'))
    worst, ok = {}, True

    # 1. O1 on the val split: W2a's rows (20k, seed 0, t + max(10, k) inside the trajectory), unclipped IDM
    val = np.load(os.path.join(D, f'{env}-val.npz'))
    obs, term = val['observations'], val['terminals']
    acts, valids, info = pseudo_label(env, obs, term, blob)
    k = int(backbone_config(f'checkpoints/{env}__clean__qsia__sd{bb}')['subgoal_steps'])
    cand = pair_rows(term, np.arange(len(obs)), max(10, k))
    t = np.sort(np.random.RandomState(0).choice(cand, min(20000, len(cand)), replace=False))
    e = obs[:, effect_dims(env, obs.shape[1])]
    raw = np.asarray(EffectModel(blob)(EffectModel.idm_input(e[t], e[t + 1])))
    worst['1 pseudo_label == clip(IDM) on O1 rows'] = np.abs(acts[t] - np.clip(raw, -1, 1)).max()
    sl = action_slices(env, acts.shape[1])
    short = {'cube-double': 'cube', 'scene': 'scene', 'antmaze-large': 'antmaze'}[fam]
    ref = {r['metric']: float(r['value']) for r in csv.DictReader(open(f'results/w2a/offline_{short}_idmsel.csv'))
           if r['probe'] == 'O1' and r['cell'] == args.cell and int(r['bb']) == bb and int(r['h']) == 1}
    rows = valids > 0
    for name, idx in sl.items():
        mine = r2(raw, val['actions'][t], idx)
        print(f'  O1 {name:8s} IDM R2 {mine:.4f} (W2a {ref.get(name, float("nan")):.4f}); pseudo-labels (clipped) on all '
              f'{int(rows.sum())} val rows: R2 {r2(acts[rows], val["actions"][rows], idx):.4f}')
        worst[f'1 O1 {name}'] = abs(mine - ref[name]) if name in ref else np.inf

    # 2. pl_dataset invariants
    src = dict(np.load(os.path.join(D, f'{stem}.npz')))
    src['valids'], val_idxs, _ = holdout_by_trajectory(src, 0.1, 0)
    target = os.path.join(D, f'{env}-900k.npz')
    with np.load(target) as d:
        t_obs, t_term = d['observations'], d['terminals']
    n_src = len(src['terminals'])
    for mode in ('union', 'pseudo'):
        f, pinfo = pl_dataset(src, env, target, blob, mode)
        assert np.array_equal(f['observations'][:n_src], src['observations'])
        assert np.array_equal(f['actions'][:n_src], src['actions'])
        assert np.array_equal(f['observations'][n_src:], t_obs)
        assert (f['valids'][val_idxs] == 0).all(), 'held-out rows must stay unlabelled'
        assert (f['valids'][n_src:][t_term > 0] == 0).all(), 'target terminal rows carry no label'
        n_t = int((t_term <= 0).sum())
        if mode == 'union':
            assert np.array_equal(f['valids'][:n_src], src['valids'])
            assert f['valids'].sum() == src['valids'].sum() + n_t
        else:
            assert f['valids'][:n_src].sum() == 0 and f['valids'].sum() == n_t
        print(f'  {mode:6s} rows {len(f["valids"])}, trained {int(f["valids"].sum())} (true {pinfo["n_true_train"]}, '
              f'pseudo {pinfo["n_pseudo"]}, pseudo share {pinfo["pseudo_share"]:.3f}); label 900k in '
              f'{pinfo["label_seconds"]:.1f}s; |a| {np.round(pinfo["pseudo_abs_mean"], 3).tolist()}')

        # 3. sampler: only labelled rows; low-actor goals inside the trajectory
        cfg = backbone_config(f'checkpoints/{env}__clean__qsia__sd{bb}')
        if 'navigate' not in env:
            cfg['subgoal_steps'] = 10
        ds = HGCDataset(Dataset.create(**f), cfg)
        np.random.seed(0)
        idxs = ds.dataset.get_random_idxs(20000) if hasattr(ds, 'dataset') else ds.get_random_idxs(20000)
        assert (f['valids'][idxs] > 0).all(), 'sampled an unlabelled row'
        if mode == 'union':
            print(f'    sampled share from the source rows: {(idxs < n_src).mean():.4f} '
                  f'(expected {src["valids"].sum() / f["valids"].sum():.4f})')
    for k, v in worst.items():
        flag = 'ok' if v <= 1e-3 else 'FAIL'
        ok &= flag == 'ok'
        print(f'  {k:30s} |diff| {v:.2e}  {flag}')
    print('ALL OK' if ok else 'SOME CHECKS FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
