"""Readout of the Thursday chain (experiments/w5c/thu_chain.sh): S2-rest mask-b, and the waypoint cell if it ran.

  python experiments/w5c/readout_s2more.py [--out results/s2more_readout.txt]
Success in points at the protocol checkpoint (50k), dev backbones 0-4, mean +- 95% t; differences paired by backbone.
mask-b   K, E (plain IDM), PL on id10k and noisy10k with the dev masks m0 (s0 / k_rest, s2_e, s2_pl) and m1 (s2_maskb).
         Per PLAN §3 the unit is the backbone: masks are averaged within each backbone first. Shows, per mask and for the
         mask mean, D = (K_in - K_src) - (E_in - E_src) (in = id10k, src = noisy10k: the BN interaction, E2), D_PL, the
         K gap, E_in - K_in, and E - PL on the source.
waypoint wphigh_10k (s2_wp, m0) vs id10k (m0), as experiments/w5c/readout_bias.py, if those runs exist.
"""
import argparse
import os

import numpy as np

from readout_bias import ROOT, ci, one, success

GROUPS_M0 = {'K': ('s0', 'k_rest'), 'E': ('s2_e',), 'PL': ('s2_pl',)}


def run(short, arm_tag, cell, mask, bb):
    if cell == 'wphigh_10k':
        groups = ('s2_wp',)
    elif mask == 1:
        groups = ('s2_maskb',)
    else:
        groups = GROUPS_M0[arm_tag]
    for g in groups:
        r = one(f'{ROOT}/{g}/{short}_{arm_tag}_{cell}_m{mask}_sd{bb}')
        if r:
            return r
    return None


def pos(x):
    return f'{sum(1 for y in x if y is not None and y > 0)}/{sum(1 for y in x if y is not None)}'


def diff(a, b):
    return [x - y if x is not None and y is not None else None for x, y in zip(a, b)]


def interaction(v, k_in, k_src, x_in, x_src):
    return [((a - b) - (c - d)) if None not in (a, b, c, d) else None
            for a, b, c, d in zip(v[k_in], v[k_src], v[x_in], v[x_src])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/s2more_readout.txt')
    args = ap.parse_args()
    bbs = range(5)
    lines = ['S2-rest mask-b (dev masks m0, m1) and the R3 waypoint cell; protocol checkpoint 50k, dev backbones 0-4',
             'success in points, mean +- 95% t over backbones; differences paired by backbone (pos = backbones > 0)', '']
    for short in ('cubedouble', 'sceneplay'):
        v = {}
        for a in ('K', 'E', 'PL'):
            for c in ('id10k', 'noisy10k'):
                for m in (0, 1):
                    v[(a, c, m)] = [success(run(short, a, c, m, b)) for b in bbs]
                both = [[x, y] for x, y in zip(v[(a, c, 0)], v[(a, c, 1)])]
                v[(a, c, 'mean')] = [float(np.mean(p)) if None not in p else None for p in both]
        lines.append(f'{short}')
        lines.append(f'  {"mask":5s} {"cell":9s} {"K":14s} {"E":14s} {"PL":14s}')
        for m in (0, 1, 'mean'):
            for c in ('id10k', 'noisy10k'):
                lines.append(f'  {str(m):5s} {c:9s} {ci(v[("K", c, m)])} {ci(v[("E", c, m)])} {ci(v[("PL", c, m)])}')
        lines.append(f'  {"mask":5s} {"D (E2)":20s} {"D_PL":20s} {"K gap":20s} {"E_in - K_in":20s} {"E - PL (src)":20s}')
        for m in (0, 1, 'mean'):
            d = interaction({'Ki': v[('K', 'id10k', m)], 'Ks': v[('K', 'noisy10k', m)],
                             'Ei': v[('E', 'id10k', m)], 'Es': v[('E', 'noisy10k', m)]}, 'Ki', 'Ks', 'Ei', 'Es')
            dpl = interaction({'Ki': v[('K', 'id10k', m)], 'Ks': v[('K', 'noisy10k', m)],
                               'Pi': v[('PL', 'id10k', m)], 'Ps': v[('PL', 'noisy10k', m)]}, 'Ki', 'Ks', 'Pi', 'Ps')
            kg = diff(v[('K', 'id10k', m)], v[('K', 'noisy10k', m)])
            eki = diff(v[('E', 'id10k', m)], v[('K', 'id10k', m)])
            ep = diff(v[('E', 'noisy10k', m)], v[('PL', 'noisy10k', m)])
            lines.append(f'  {str(m):5s} {ci(d)} {pos(d):5s} {ci(dpl)} {pos(dpl):5s} {ci(kg)} {pos(kg):5s} '
                         f'{ci(eki)} {pos(eki):5s} {ci(ep)} {pos(ep):5s}')
        # Waypoint cell, only if it ran.
        w = {a: [success(run(short, a, 'wphigh_10k', 0, b)) for b in bbs] for a in ('K', 'E', 'PL')}
        if any(x is not None for a in w for x in w[a]):
            kes = [success(run(short, 'K', 'wphigh_10k', 0, b), selected=True) for b in bbs]
            vi = {a: v[(a, 'id10k', 0)] for a in ('K', 'E', 'PL')}
            d = interaction({'Ki': vi['K'], 'Ks': w['K'], 'Ei': vi['E'], 'Es': w['E']}, 'Ki', 'Ks', 'Ei', 'Es')
            dpl = interaction({'Ki': vi['K'], 'Ks': w['K'], 'Pi': vi['PL'], 'Ps': w['PL']}, 'Ki', 'Ks', 'Pi', 'Ps')
            kg = diff(vi['K'], w['K'])
            lines.append(f'  waypoint wphigh_10k (m0) vs id10k (m0): K {ci(w["K"])} K@ES {ci(kes)} E {ci(w["E"])} '
                         f'PL {ci(w["PL"])}')
            lines.append(f'    D (E1) {ci(d)} {pos(d)}   D_PL {ci(dpl)} {pos(dpl)}   K gap {ci(kg)} {pos(kg)}   '
                         f'E - K {ci(diff(w["E"], w["K"]))}   E - PL {ci(diff(w["E"], w["PL"]))}')
        lines.append('')
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    open(args.out, 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
