"""Readout of the antmaze additions (experiments/s3/am_extra_chain.sh): HIQL-PL and E-h on antmaze-large.

  python experiments/s3/readout_am_extra.py [--out results/am_extra_readout.txt]

Success is in points at the protocol checkpoint (50k; E has no training steps), mean +- 95% t over dev backbones 0-4,
mask m0. Differences are paired by backbone (pos = backbones > 0). gap = id10k - explore10k.
- HIQL host (s5_hiql): HIQL-K, HIQL-E, HIQL-PL. D = K gap - E gap; D_PL = K gap - PL gap.
- E-h, QSIA host:
  - E at h = 1 is s4_e; E at h = 2, 5, 10 is s3_eh; K at 50k is s0/k_rest.
  - D_h = K gap - gap_h.
  - In-domain criterion: flat on h (|slope| <= 1 pt per step of h).
  - Page trend test on gap_h over the ordered h (H1: the gap grows with h), as experiments/s3/readout_s3a.py.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'w5c'))
sys.path.insert(0, HERE)
from readout_bias import ROOT, ci, one, success  # noqa: E402
from readout_s3a import HS, diff, page, pos, slope  # noqa: E402

S = 'antmazelarge'
CELLS = ('id10k', 'explore10k')


def run(arm, cell, b):
    groups = {'K': ('s0', 'k_rest'), 'E': ('s4_e',), 'HK': ('s5_hiql',), 'HE': ('s5_hiql',), 'HPL': ('s5_hiql',),
              'PL': ('s4_pl', 's2_pl')}.get(arm, ('s3_eh',))
    for g in groups:
        r = one(f'{ROOT}/{g}/{S}_{arm}_{cell}_m0_sd{b}')
        if r:
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    bbs = range(5)
    L = [__doc__.split('\n\n', 1)[1].strip(), '']
    v = {(a, c): [success(run(a, c, b)) for b in bbs] for a in ('HK', 'HE', 'HPL', 'K', 'E', 'PL') for c in CELLS}
    g = {a: diff(v[(a, 'id10k')], v[(a, 'explore10k')]) for a in ('HK', 'HE', 'HPL', 'K', 'E', 'PL')}
    L.append('HIQL host, antmaze-large')
    L.append(f'  {"arm":10s} {"id10k":14s} {"explore10k":14s} {"gap":20s} D vs HIQL-K')
    for a, lab in (('HK', 'HIQL-K'), ('HE', 'HIQL-E'), ('HPL', 'HIQL-PL')):
        d = diff(g['HK'], g[a])
        L.append(f'  {lab:10s} {ci(v[(a, "id10k")])} {ci(v[(a, "explore10k")])} {ci(g[a])} {pos(g[a]):5s} '
                 + ('' if a == 'HK' else f'{ci(d)} {pos(d)}'))
    for c in CELLS:
        x = diff(v[('HE', c)], v[('HPL', c)])
        L.append(f'  {c:10s} HIQL-E - HIQL-PL {ci(x)} {pos(x)}')
    L.append('  QSIA host for comparison (K s0/k_rest, E s4_e, PL s4_pl):')
    for a in ('K', 'E', 'PL'):
        L.append(f'  {a:10s} {ci(v[(a, "id10k")])} {ci(v[(a, "explore10k")])} {ci(g[a])} {pos(g[a])}')
    L.append('')

    e = {(h, c): [success(run('E' if h == 1 else f'Eh{h}', c, b)) for b in bbs] for h in HS for c in CELLS}
    kgap = g['K']
    L.append('E-h, QSIA host, antmaze-large')
    L.append(f'  {"":8s} {"id10k":14s} {"explore10k":14s} {"gap (id - explore)":20s} {"D_h = K gap - gap":20s}')
    gaps = {}
    for h in HS:
        gh = diff(e[(h, 'id10k')], e[(h, 'explore10k')])
        gaps[h] = gh
        d = diff(kgap, gh)
        L.append(f'  h = {h:<4d} {ci(e[(h, "id10k")])} {ci(e[(h, "explore10k")])} {ci(gh)} {pos(gh):5s} {ci(d)} {pos(d)}')
    L.append(f'  K (50k)  {ci(v[("K", "id10k")])} {ci(v[("K", "explore10k")])} {ci(kgap)} {pos(kgap)}')
    rows_in = [[e[(h, 'id10k')][b] for h in HS] for b in bbs]
    rows_src = [[e[(h, 'explore10k')][b] for h in HS] for b in bbs]
    rows_gap = [[gaps[h][b] for h in HS] for b in bbs]
    s_in, s_src, s_gap = slope(rows_in), slope(rows_src), slope(rows_gap)
    Lp, p = page(rows_gap)
    L.append(f'  slope on h (pts per step of h): id10k {ci(s_in)} {pos(s_in)} (flat if |slope| <= 1); '
             f'explore10k {ci(s_src)}; gap {ci(s_gap)} {pos(s_gap)}')
    L.append(f'  Page trend on the gap over h = {HS}: L = {Lp:.0f}, p = {p:.4f} (Monte Carlo)')
    text = '\n'.join(L)
    print(text)
    if args.out:
        open(args.out, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
