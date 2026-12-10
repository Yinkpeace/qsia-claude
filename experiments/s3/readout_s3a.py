"""Readout of S3 part a (experiments/s3/s3a_chain.sh): E-h and PL-pseudo.

  python experiments/s3/readout_s3a.py [--out results/s3a_readout.txt]
Success in points at the protocol checkpoint (50k; E has no training steps), dev backbones 0-4, mask m0, mean +- 95% t over
backbones; differences paired by backbone (pos = backbones > 0).
E-h (PLAN §2 C3 horizon): E at h = 1 (the method, s2_e), 2, 5, 10 (s3_eh) on id10k and noisy10k.
  gap_h = E(id10k) - E(noisy10k); D_h = K gap - gap_h (K at 50k, s0/k_rest).
  Slopes: within-backbone OLS on h in points per step of h (in-domain criterion: flat, |slope| <= 1).
  Page trend test on gap_h over the ordered h (H1: the gap grows with h); p by Monte Carlo over within-backbone rank
  permutations (200k draws, seed 0). The plan's E-h cell was B10k; there is none (R3), so noisy10k is descriptive here.
PL-pseudo: pseudo-labels only (s3_plpseudo) vs PL union (s2_pl), E (s2_e), K; D_PLpseudo = K gap - PL-pseudo gap.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w5c'))
from readout_bias import ROOT, ci, one, success  # noqa: E402

ENVS = ('cubedouble', 'sceneplay')
HS = (1, 2, 5, 10)


def run(short, arm, cell, bb):
    groups = {'K': ('s0', 'k_rest'), 'E': ('s2_e',), 'PL': ('s2_pl',), 'PLpseudo': ('s3_plpseudo',)}.get(arm, ('s3_eh',))
    for g in groups:
        r = one(f'{ROOT}/{g}/{short}_{arm}_{cell}_m0_sd{bb}')
        if r:
            return r
    return None


def pos(x):
    return f'{sum(1 for y in x if y is not None and y > 0)}/{sum(1 for y in x if y is not None)}'


def diff(a, b):
    return [x - y if x is not None and y is not None else None for x, y in zip(a, b)]


def slope(rows):
    """rows: per backbone, the values at HS (None if missing) -> per-backbone OLS slope on h."""
    out = []
    for r in rows:
        if any(v is None for v in r):
            out.append(None)
        else:
            out.append(float(np.polyfit(HS, r, 1)[0]))
    return out


def page(rows, draws=200000, seed=0):
    """Page's L for an increasing trend over the ordered columns; Monte Carlo p under within-row exchangeability."""
    x = np.array([r for r in rows if all(v is not None for v in r)], float)
    if len(x) < 2:
        return float('nan'), float('nan')
    ranks = np.argsort(np.argsort(x, axis=1), axis=1) + 1.0  # ties are measure-zero here
    w = np.arange(1, x.shape[1] + 1)
    L = float((ranks.sum(0) * w).sum())
    rng = np.random.default_rng(seed)
    k = x.shape[1]
    perm = np.argsort(rng.random((draws, len(x), k)), axis=2) + 1.0
    Ls = (perm.sum(1) * w).sum(1)
    return L, float((Ls >= L - 1e-9).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/s3a_readout.txt')
    args = ap.parse_args()
    bbs = range(5)
    L = ['S3 part a: E-h and PL-pseudo; protocol checkpoint 50k, dev backbones 0-4, mask m0 (informational)',
         'success in points, mean +- 95% t over backbones; differences paired by backbone (pos = backbones > 0)', '']
    for short in ENVS:
        e = {(h, c): [success(run(short, 'E' if h == 1 else f'Eh{h}', c, b)) for b in bbs]
             for h in HS for c in ('id10k', 'noisy10k')}
        k = {c: [success(run(short, 'K', c, b)) for b in bbs] for c in ('id10k', 'noisy10k')}
        kgap = diff(k['id10k'], k['noisy10k'])
        L.append(short)
        L.append(f'  E-h        {"id10k":14s} {"noisy10k":14s} {"gap (id - noisy)":20s} {"D_h = K gap - gap":20s}')
        gaps = {}
        for h in HS:
            g = diff(e[(h, 'id10k')], e[(h, 'noisy10k')])
            gaps[h] = g
            d = diff(kgap, g)
            L.append(f'    h = {h:<4d} {ci(e[(h, "id10k")])} {ci(e[(h, "noisy10k")])} {ci(g)} {pos(g):5s} {ci(d)} {pos(d)}')
        L.append(f'    K (50k)  {ci(k["id10k"])} {ci(k["noisy10k"])} {ci(kgap)} {pos(kgap)}')
        rows_in = [[e[(h, 'id10k')][b] for h in HS] for b in bbs]
        rows_src = [[e[(h, 'noisy10k')][b] for h in HS] for b in bbs]
        rows_gap = [[gaps[h][b] for h in HS] for b in bbs]
        s_in, s_src, s_gap = slope(rows_in), slope(rows_src), slope(rows_gap)
        Lp, p = page(rows_gap)
        L.append(f'    slope on h (pts per step of h): id10k {ci(s_in)} {pos(s_in)} (flat if |slope| <= 1);'
                 f' noisy10k {ci(s_src)}; gap {ci(s_gap)} {pos(s_gap)}')
        L.append(f'    Page trend on the gap over h = {HS}: L = {Lp:.0f}, p = {p:.4f} (Monte Carlo)')
        pl = {(a, c): [success(run(short, a, c, b)) for b in bbs] for a in ('PL', 'PLpseudo') for c in ('id10k', 'noisy10k')}
        L.append(f'  PL-pseudo  {"id10k":14s} {"noisy10k":14s} {"gap":20s} {"D (K gap - gap)":20s}')
        for a, lab in (('K', 'K'), ('E', 'E (h = 1)'), ('PL', 'PL union'), ('PLpseudo', 'PL pseudo')):
            vi = k['id10k'] if a == 'K' else e[(1, 'id10k')] if a == 'E' else pl[(a, 'id10k')]
            vs = k['noisy10k'] if a == 'K' else e[(1, 'noisy10k')] if a == 'E' else pl[(a, 'noisy10k')]
            g = diff(vi, vs)
            d = diff(kgap, g)
            L.append(f'    {lab:10s} {ci(vi)} {ci(vs)} {ci(g)} {pos(g):5s} '
                     + (f'{ci(d)} {pos(d)}' if a != 'K' else ''))
        for c in ('id10k', 'noisy10k'):
            x = diff(pl[('PLpseudo', c)], pl[('PL', c)])
            y = diff(pl[('PLpseudo', c)], e[(1, c)])
            L.append(f'    {c:9s} PL pseudo - PL union {ci(x)} {pos(x):5s}   PL pseudo - E {ci(y)} {pos(y)}')
        L.append('')
    text = '\n'.join(L)
    open(args.out, 'w').write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
