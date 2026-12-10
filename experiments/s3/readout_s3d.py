"""Readout of S3 part d (experiments/s3/s3d_chain.sh): E-psi (F and IDM on psi = state_rep) against E (robot effect) and K.

  python experiments/s3/readout_s3d.py [--out results/s3d_readout.txt]
Success in points (E has no training steps; K at 50k), dev backbones 0-4, mask m0, mean +- 95% t over backbones;
differences paired by backbone. gap = id10k - noisy10k; D = K gap - gap. Also the selected IDM configurations
(results/s3/idm_grid_s3d.txt) and F_e's held-out loss for psi against the robot effect.
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w5c'))
from readout_bias import ROOT, ci, one, success  # noqa: E402

ENVS = {'cubedouble': 'cube-double-play-v0', 'sceneplay': 'scene-play-v0'}


def run(short, arm, cell, bb):
    groups = {'K': ('s0', 'k_rest'), 'E': ('s2_e',), 'Epsi': ('s3_epsi',)}[arm]
    for g in groups:
        r = one(f'{ROOT}/{g}/{short}_{arm}_{cell}_m0_sd{bb}')
        if r:
            return r
    return None


def pos(x):
    return f'{sum(1 for y in x if y is not None and y > 0)}/{sum(1 for y in x if y is not None)}'


def diff(a, b):
    return [x - y if x is not None and y is not None else None for x, y in zip(a, b)]


def fe_loss(env, bb, suffix):
    p = f'checkpoints/effects/fe/{env}__clean__qsia__sd{bb}{suffix}/fe_h1.pkl'
    if not os.path.exists(p):
        return None
    return float(pickle.load(open(p, 'rb'))['selected_loss'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/s3d_readout.txt')
    args = ap.parse_args()
    bbs = range(5)
    L = ['S3 part d: E-psi (F and IDM on psi = state_rep) vs E (robot effect) and K; dev backbones 0-4, mask m0 (informational)',
         'success in points, mean +- 95% t over backbones; differences paired by backbone (pos = backbones > 0)', '']
    for short, env in ENVS.items():
        v = {(a, c): [success(run(short, a, c, b)) for b in bbs] for a in ('K', 'E', 'Epsi') for c in ('id10k', 'noisy10k')}
        kgap = diff(v[('K', 'id10k')], v[('K', 'noisy10k')])
        L.append(short)
        L.append(f'  {"arm":8s} {"id10k":14s} {"noisy10k":14s} {"gap":20s} {"D = K gap - gap":20s}')
        for a in ('K', 'E', 'Epsi'):
            g = diff(v[(a, 'id10k')], v[(a, 'noisy10k')])
            d = diff(kgap, g)
            L.append(f'  {a:8s} {ci(v[(a, "id10k")])} {ci(v[(a, "noisy10k")])} {ci(g)} {pos(g):5s} '
                     + (f'{ci(d)} {pos(d)}' if a != 'K' else ''))
        for c in ('id10k', 'noisy10k'):
            x = diff(v[('Epsi', c)], v[('E', c)])
            L.append(f'  {c:9s} E-psi - E {ci(x)} {pos(x)}')
        fr = [fe_loss(env, b, '') for b in bbs]
        ff = [fe_loss(env, b, '__psi') for b in bbs]
        L.append(f'  F_e h = 1 held-out loss (standardised MSE): robot {ci(fr)}  psi {ci(ff)}')
        L.append('')
    text = '\n'.join(L)
    open(args.out, 'w').write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
