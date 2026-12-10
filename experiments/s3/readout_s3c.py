"""Readout of S3 part c (experiments/s3/s3c_chain.sh): A7 (IDM trained with F_e-residual input noise) and A1 (IDM
trained on F_e-predicted next effects) against E (IDM on true next effects) and K.

  python experiments/s3/readout_s3c.py [--out results/s3c_readout.txt]
Success in points, dev backbones 0-4, mask m0, mean +- 95% t over backbones; differences paired by backbone.
gap = id10k - noisy10k; D = K gap - gap. The IDMs' held-out source losses (variant inputs) are listed alongside.
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w5c'))
from readout_bias import ROOT, ci, one, success  # noqa: E402

ENVS = {'cubedouble': 'cube-double-play-v0', 'sceneplay': 'scene-play-v0'}
ARMS = [('K', ('s0', 'k_rest')), ('E', ('s2_e',)), ('EA7x0p5', ('s3_a7',)), ('EA7x1', ('s3_a7',)), ('EA1', ('s3_a1',))]


def run(short, arm, cell, bb):
    for g in dict(ARMS)[arm]:
        r = one(f'{ROOT}/{g}/{short}_{arm}_{cell}_m0_sd{bb}')
        if r:
            return r
    return None


def pos(x):
    return f'{sum(1 for y in x if y is not None and y > 0)}/{sum(1 for y in x if y is not None)}'


def diff(a, b):
    return [x - y if x is not None and y is not None else None for x, y in zip(a, b)]


def lossfmt(xs):  # IDM losses are ~0.01-0.1: mean +- sd over backbones, 4 decimals
    xs = [x for x in xs if x is not None]
    return f'{np.mean(xs):.4f} +- {np.std(xs, ddof=1):.4f}' if len(xs) > 1 else 'n/a'


def idm_loss(env, cell, tag, bb):
    lab = {'id10k': f'{env}-100k-n10000-random-m0', 'noisy10k': f'{env.replace("play", "noisy")}-100k-n10000-random-m0'}[cell]
    p = (f'checkpoints/effects/idm_sel/{lab}/idm_h1_s{bb}.pkl' if tag == '' else
         f'checkpoints/effects/idm_var/{lab}{tag}/idm_h1_s{bb}.pkl')
    return float(pickle.load(open(p, 'rb'))['selected_loss']) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/s3c_readout.txt')
    args = ap.parse_args()
    bbs = range(5)
    L = ['S3 part c: A7 (IDM input noise from bootstrap F_e residuals, x0.5 / x1) and A1 (IDM on F_e-predicted next '
         'effects); dev backbones 0-4, mask m0 (informational)',
         'success in points, mean +- 95% t over backbones; differences paired by backbone (pos = backbones > 0)', '']
    for short, env in ENVS.items():
        v = {(a, c): [success(run(short, a, c, b)) for b in bbs] for a, _ in ARMS for c in ('id10k', 'noisy10k')}
        kgap = diff(v[('K', 'id10k')], v[('K', 'noisy10k')])
        L.append(short)
        L.append(f'  {"arm":9s} {"id10k":14s} {"noisy10k":14s} {"gap":20s} {"D = K gap - gap":20s} {"id10k - E":20s} '
                 f'{"noisy10k - E":20s}')
        for a, _ in ARMS:
            g = diff(v[(a, 'id10k')], v[(a, 'noisy10k')])
            d = diff(kgap, g)
            line = f'  {a:9s} {ci(v[(a, "id10k")])} {ci(v[(a, "noisy10k")])} {ci(g)} {pos(g):5s} '
            if a != 'K':
                line += f'{ci(d)} {pos(d):5s} '
                if a != 'E':
                    xi, xs = diff(v[(a, 'id10k')], v[('E', 'id10k')]), diff(v[(a, 'noisy10k')], v[('E', 'noisy10k')])
                    line += f'{ci(xi)} {pos(xi):5s} {ci(xs)} {pos(xs)}'
            L.append(line)
        for cell in ('id10k', 'noisy10k'):
            parts = [f'{lab} {lossfmt([idm_loss(env, cell, t, b) for b in bbs])}'
                     for lab, t in (('clean', ''), ('A7x0.5', '__a7x0p5'), ('A7x1', '__a7x1'), ('A1', '__a1'))]
            L.append(f'  IDM held-out loss {cell:9s} ' + '  '.join(parts))
        L.append('')
    text = '\n'.join(L)
    open(args.out, 'w').write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
