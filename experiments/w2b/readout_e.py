"""Readout of the QSIA-E arms against K at the protocol checkpoint (PLAN_2026-12-07.md §3; W2b pilot).

  python experiments/w2b/readout_e.py [--groups s2_e,s4_e] [--out results/e_readout.txt]
E: exp/offlinerl-finetune/<group>/<short>_E_<cell>_m0_sd<bb>/eval.csv, one row per gripper rule (and IDM).
K: the same cell and backbone in groups s0 / k_rest: success at 50k (eval.csv, the protocol checkpoint) and at the ES
step (eval_selected.csv, secondary). Success in points (0-100), mean +- 95% t over backbones; D = E - K paired by
backbone. Also: closed-loop effect tracking (standardised MSE; F_e's offline loss alongside) and per-step decision time.
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
ROOT = 'exp/offlinerl-finetune'


def ci(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return '   n/a        '
    if len(x) == 1:
        return f'{x[0]:6.1f}        '
    return f'{x.mean():6.1f} +- {T975.get(len(x) - 1, 2.0) * x.std(ddof=1) / np.sqrt(len(x)):4.1f}'


def k_success(short, cell, bb):
    runs = [d for g in ('s0', 'k_rest') for d in glob.glob(f'{ROOT}/{g}/{short}_K_{cell}_m0_sd{bb}')]
    if len(runs) != 1:
        return None, None
    rows = list(csv.DictReader(open(os.path.join(runs[0], 'eval.csv'))))
    at50 = [float(r['evaluation/overall_success']) for r in rows if int(float(r['step'])) == 50000]
    es = None
    sel = os.path.join(runs[0], 'eval_selected.csv')
    if os.path.exists(sel):
        es = float(list(csv.DictReader(open(sel)))[-1]['evaluation/overall_success']) * 100
    return (at50[-1] * 100 if at50 else None), es


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', default='s2_e,s4_e')
    ap.add_argument('--out', default='results/e_readout.txt')
    args = ap.parse_args()

    e = defaultdict(dict)        # (short, cell, rule) -> bb -> row
    for g in args.groups.split(','):
        for d in sorted(glob.glob(f'{ROOT}/{g}/*_E_*_m0_sd*')):
            m = re.match(r'(\w+?)_E_(\w+?)_m0_sd(\d+)$', os.path.basename(d))
            path = os.path.join(d, 'eval.csv')
            if not m or not os.path.exists(path):
                continue
            short, cell, bb = m.group(1), m.group(2), int(m.group(3))
            for r in csv.DictReader(open(path)):
                e[(short, cell, r['gripper'])][bb] = r

    lines = ['QSIA-E vs K (protocol checkpoint 50k), success in points, mean +- 95% t over backbones',
             'D = E - K paired by backbone; pos = backbones with D > 0; tracking = closed-loop sMSE of F_e (offline loss)',
             '']
    hdr = f'{"env":13s} {"cell":11s} {"rule":5s} {"n":>2s}  {"E":14s}  {"K@50k":14s}  {"D":14s} pos  {"K_es":14s}  tracking (F_e off)   act ms'
    lines.append(hdr)
    g1 = []
    for key in sorted(e, key=lambda k: (k[0], ['noisy10k', 'explore10k', 'id10k', 'sig10k', 'noisy100k',
                                                'explore100k', 'id100k'].index(k[1]), ['idm', 'sign', 'k'].index(k[2]))):
        short, cell, rule = key
        es, ks, kes, tr, fo, act = [], [], [], [], [], []
        for bb, r in sorted(e[key].items()):
            k50, kes_v = k_success(short, cell, bb)
            if k50 is None:
                continue
            es.append(float(r['overall_success']) * 100)
            ks.append(k50)
            if kes_v is not None:
                kes.append(kes_v)
            if r.get('effect/track_smse'):
                tr.append(float(r['effect/track_smse']))
                fo.append(float(r['fe_offline_smse']))
            if r.get('time/act_ms'):
                act.append(float(r['time/act_ms']))
        d = np.array(es) - np.array(ks)
        trs = f'{np.mean(tr):5.3f} ({np.mean(fo):5.3f})' if tr else ' ' * 13
        lines.append(f'{short:13s} {cell:11s} {rule:5s} {len(es):2d}  {ci(es)}  {ci(ks)}  {ci(d)} {int((d > 0).sum())}/{len(d)}'
                     f'  {ci(kes)}  {trs:18s}  {np.mean(act) if act else float("nan"):5.1f}')
        if rule == 'idm':
            g1.append((short, cell, d, np.array(es), np.array(ks)))

    lines += ['', 'G1-prelim / G1-final reading (rule idm; informational until the confirmatory backbones):']
    for short in sorted({x[0] for x in g1}):
        rows = {c: (d, es_, ks_) for s, c, d, es_, ks_ in g1 if s == short}
        src = 'noisy10k' if 'noisy10k' in rows else 'explore10k'
        if src in rows:
            d = rows[src][0]
            lines.append(f'  {short:13s} D on {src}: {d.mean():+.1f} pts, D > 0 on {int((d > 0).sum())}/{len(d)} backbones')
        if 'id10k' in rows:
            es_, ks_ = rows['id10k'][1], rows['id10k'][2]
            lines.append(f'  {short:13s} E_in - K_in (id10k): {np.mean(es_ - ks_):+.1f} pts (G1-final needs >= -5)')
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
