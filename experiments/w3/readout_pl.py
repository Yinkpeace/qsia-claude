"""Readout of the QSIA-PL arms against K and QSIA-E (protocol checkpoint 50k; W3, PLAN_2026-12-07.md).

  python experiments/w3/readout_pl.py [--groups s2_pl,s4_pl] [--out results/pl_readout.txt]
PL: exp/offlinerl-finetune/<group>/<short>_PL(p)_<cell>_m0_sd<bb>/eval.csv at step 50000.
K:  the same cell and backbone in s0 / k_rest at 50k. E: s2_e / s4_e, rule idm.
Success in points, mean +- 95% t over backbones; paired differences by backbone (pos = backbones with a positive one).
Cost: pseudo-labelling seconds (pl.json) and training seconds (train.csv time/total_time at the last log row, before
the final evaluation).
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

ROOT = 'exp/offlinerl-finetune'
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
CELLS = ['noisy10k', 'explore10k', 'id10k', 'sig10k', 'noisy100k', 'explore100k', 'id100k']


def ci(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return '   n/a        '
    if len(x) == 1:
        return f'{x[0]:6.1f}        '
    return f'{x.mean():6.1f} +- {T975.get(len(x) - 1, 2.0) * x.std(ddof=1) / np.sqrt(len(x)):4.1f}'


def at50(run):
    path = os.path.join(run, 'eval.csv')
    if not os.path.exists(path):
        return None
    v = [float(r['evaluation/overall_success']) for r in csv.DictReader(open(path)) if int(float(r['step'])) == 50000]
    return v[-1] * 100 if v else None


def one(pattern):
    runs = glob.glob(pattern)
    return runs[0] if len(runs) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', default='s2_pl,s4_pl')
    ap.add_argument('--out', default='results/pl_readout.txt')
    args = ap.parse_args()
    cells = defaultdict(dict)
    cost = defaultdict(lambda: defaultdict(list))
    for g in args.groups.split(','):
        for d in sorted(glob.glob(f'{ROOT}/{g}/*_PL*_*_m0_sd*')):
            m = re.match(r'(\w+?)_(PLp?)_(\w+?)_m0_sd(\d+)$', os.path.basename(d))
            pl = at50(d)
            if not m or pl is None:
                continue
            short, tag, cell, bb = m.group(1), m.group(2), m.group(3), int(m.group(4))
            k = next((at50(r) for r in [one(f'{ROOT}/s0/{short}_K_{cell}_m0_sd{bb}'),
                                         one(f'{ROOT}/k_rest/{short}_K_{cell}_m0_sd{bb}')] if r), None)
            e = None
            er = one(f'{ROOT}/s[24]_e/{short}_E_{cell}_m0_sd{bb}')
            if er:
                e = next((float(r['overall_success']) * 100 for r in csv.DictReader(open(os.path.join(er, 'eval.csv')))
                          if r['gripper'] == 'idm'), None)
            cells[(short, tag, cell)][bb] = (pl, k, e)
            pj = os.path.join(d, 'pl.json')
            if os.path.exists(pj):
                cost[short]['pseudo-labelling s'].append(json.load(open(pj))['label_seconds'])
            tr = list(csv.DictReader(open(os.path.join(d, 'train.csv'))))
            if tr:
                cost[short]['PL training s (50k steps)'].append(float(tr[-1]['time/total_time']))

    lines = ['QSIA-PL vs K and E (protocol checkpoint 50k), success in points, mean +- 95% t over backbones',
             'PL - K and E - PL paired by backbone; pos = backbones with a positive difference', '',
             f'{"env":13s} {"arm":4s} {"cell":11s} {"n":>2s}  {"PL":14s}  {"K@50k":14s}  {"E":14s}  {"PL - K":14s} pos  '
             f'{"E - PL":14s} pos']
    for key in sorted(cells, key=lambda k: (k[0], k[1], CELLS.index(k[2]))):
        short, tag, cell = key
        v = [x for _, x in sorted(cells[key].items()) if x[1] is not None]
        pl = np.array([x[0] for x in v])
        k = np.array([x[1] for x in v])
        e = np.array([x[2] for x in v if x[2] is not None])
        dk = pl - k
        de = (e - np.array([x[0] for x in v if x[2] is not None])) if len(e) else np.array([])
        lines.append(f'{short:13s} {tag:4s} {cell:11s} {len(v):2d}  {ci(pl)}  {ci(k)}  {ci(e)}  {ci(dk)} '
                     f'{int((dk > 0).sum())}/{len(dk)}  {ci(de)} {int((de > 0).sum())}/{len(de)}')
    lines += ['', 'Cost (median over runs; min-max)']
    for short, c in sorted(cost.items()):
        for name, vals in c.items():
            lines.append(f'  {short:13s} {name:28s} {np.median(vals):9.1f}  ({np.min(vals):.1f}-{np.max(vals):.1f})')
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    open(args.out, 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
