"""Readout of S2-bias (gain-shift B cells) against the in-domain id10k arms; the B half of G1-final (PLAN §7).

  python experiments/w5c/readout_bias.py [--out results/bias_readout.txt]
Per env and gain cell, success in points at the protocol checkpoint (50k), mean +- 95% t over dev backbones 0-4:
  K_src, E_src, PL_src   s2_bias (E: plain IDM)            K_src@ES   K's early-stopping checkpoint (C5 row)
  K_in, E_in, PL_in      id10k: s0 / k_rest, s2_e (gripper idm), s2_pl
  D    = (K_in - K_src) - (E_in - E_src)     the plan's interaction (C3), paired by backbone
  D_PL = (K_in - K_src) - (PL_in - PL_src)   the same for PL
  also E - K and PL - K on the source cell, and E - PL.
G1-final, B half (dev, informational): D >= 5 on >= 1 env (with the BN half: E_in >= K_in - 5 in every env).
"""
import argparse
import csv
import glob
import os

import numpy as np

ROOT = 'exp/offlinerl-finetune'
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci(x):
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) == 0:
        return '   n/a        '
    if len(x) == 1:
        return f'{x[0]:6.1f}        '
    return f'{x.mean():6.1f} +- {T975.get(len(x) - 1, 2.0) * x.std(ddof=1) / np.sqrt(len(x)):4.1f}'


def one(pattern):
    runs = glob.glob(pattern)
    return runs[0] if len(runs) == 1 else None


def success(run, selected=False):
    if run is None:
        return None
    path = os.path.join(run, 'eval_selected.csv' if selected else 'eval.csv')
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None
    if 'evaluation/overall_success' in rows[0]:
        if selected:
            return float(rows[-1]['evaluation/overall_success']) * 100
        v = [float(r['evaluation/overall_success']) for r in rows if int(float(r['step'])) == 50000]
        return v[-1] * 100 if v else None
    v = [float(r['overall_success']) for r in rows if r.get('gripper') == 'idm']  # main_effects
    return v[0] * 100 if v else None


def arm(short, arm_tag, cell, bb):
    if cell == 'id10k':
        groups = {'K': '{s0,k_rest}', 'E': 's2_e', 'PL': 's2_pl'}[arm_tag]
        pats = [f'{ROOT}/{g}/{short}_{arm_tag}_{cell}_m0_sd{bb}' for g in groups.strip('{}').split(',')]
        return next((one(p) for p in pats if one(p)), None)
    return one(f'{ROOT}/s2_bias/{short}_{arm_tag}_{cell}_m0_sd{bb}')


def paired(a, b):
    return [x - y for x, y in zip(a, b) if x is not None and y is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/bias_readout.txt')
    args = ap.parse_args()
    bbs = range(5)
    lines = ['S2-bias (gain-shift B cells) vs in-domain id10k, protocol checkpoint 50k, dev backbones 0-4 (informational)',
             'success in points, mean +- 95% t; differences paired by backbone (pos = backbones with a positive one)', '']
    for short in ('cubedouble', 'sceneplay'):
        v = {(a, c): [success(arm(short, a, c, b)) for b in bbs] for a in ('K', 'E', 'PL')
             for c in ('id10k', 'gain2p5_10k', 'gain10_10k')}
        lines.append(f'{short}: in-domain K {ci(v[("K", "id10k")])}  E {ci(v[("E", "id10k")])}  PL {ci(v[("PL", "id10k")])}')
        lines.append(f'  {"cell":12s} {"K_src":14s} {"K_src@ES":14s} {"E_src":14s} {"PL_src":14s} {"D":18s} '
                     f'{"D_PL":18s} {"E - K":18s} {"E - PL":18s}')
        for cell in ('gain2p5_10k', 'gain10_10k'):
            kes = [success(arm(short, 'K', cell, b), selected=True) for b in bbs]
            k_gap = paired(v[('K', 'id10k')], v[('K', cell)])
            d = [((ki - ks) - (ei - es)) if None not in (ki, ks, ei, es) else None for ki, ks, ei, es in
                 zip(v[('K', 'id10k')], v[('K', cell)], v[('E', 'id10k')], v[('E', cell)])]
            dpl = [((ki - ks) - (pi - ps)) if None not in (ki, ks, pi, ps) else None for ki, ks, pi, ps in
                   zip(v[('K', 'id10k')], v[('K', cell)], v[('PL', 'id10k')], v[('PL', cell)])]
            ek = paired(v[('E', cell)], v[('K', cell)])
            ep = paired(v[('E', cell)], v[('PL', cell)])
            pos = lambda x: f'{sum(1 for y in x if y is not None and y > 0)}/{sum(1 for y in x if y is not None)}'
            lines.append(f'  {cell:12s} {ci(v[("K", cell)])} {ci(kes)} {ci(v[("E", cell)])} {ci(v[("PL", cell)])} '
                         f'{ci(d)} {pos(d)} {ci(dpl)} {pos(dpl)} {ci(ek)} {pos(ek)} {ci(ep)} {pos(ep)}')
            lines.append(f'  {"":12s} K gap (K_in - K_src) {ci(k_gap)} {pos(k_gap)}')
        lines.append('')
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    open(args.out, 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
