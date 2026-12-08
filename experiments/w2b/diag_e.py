"""Diagnostics of the QSIA-E pilot (W2b): per-task success, closed-loop tracking by group, gripper commands, cost.

  python experiments/w2b/diag_e.py [--out results/e_diagnostics.txt]
Reads exp/offlinerl-finetune/{s2_e,s4_e}/*_E_*/eval.csv and cost.json (main_effects.py). Means over backbones 0-4.
Cost: K's training time is read from the K run's train.csv; S0 runs evaluated 7 checkpoints during training, so their
time/total_time includes evaluation. The fair K training time is k_rest's (evaluation only after training), and
time/epoch_time x 50k steps for S0.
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
CELLS = ['noisy10k', 'explore10k', 'sig10k', 'noisy100k', 'explore100k', 'id10k', 'id100k']


def k_train_seconds(run):
    rows = list(csv.DictReader(open(os.path.join(run, 'train.csv'))))
    if '/s0/' in run:  # total_time includes the 7 evaluations; median step time x steps instead
        return float(np.median([float(r['time/epoch_time']) for r in rows[len(rows) // 2:]])) * 50000
    return float(rows[-1]['time/total_time'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/e_diagnostics.txt')
    args = ap.parse_args()

    agg = defaultdict(lambda: defaultdict(list))
    cost = defaultdict(lambda: defaultdict(list))
    for d in sorted(glob.glob(f'{ROOT}/s[24]_e/*_E_*_m0_sd*')):
        m = re.match(r'(\w+?)_E_(\w+?)_m0_sd(\d+)$', os.path.basename(d))
        if not m or not os.path.exists(os.path.join(d, 'eval.csv')):
            continue
        short, cell = m.group(1), m.group(2)
        for r in csv.DictReader(open(os.path.join(d, 'eval.csv'))):
            for k, v in r.items():
                try:
                    agg[(short, cell, r['gripper'])][k].append(float(v))
                except (TypeError, ValueError):
                    pass
        j = json.load(open(os.path.join(d, 'cost.json')))
        c = cost[short]
        c['IDM fit s'].append(j['idm'][0]['fit_seconds'])
        c['IDM params'].append(j['idm'][0]['n_params'])
        c['F_e fit s (per backbone, shared)'].append(j['fe']['fit_seconds'])
        c['F_e params'].append(j['fe']['n_params'])
        if j.get('k'):
            c['K train s (50k steps)'].append(k_train_seconds(j['k']['run']))
            c['K trainable params'].append(j['k']['trainable_params'])
        for e in j['eval']:
            c[f'act ms in eval ({e["variant"].split("|")[1]})'].append(e['act_ms'])

    lines = ['QSIA-E pilot diagnostics (dev backbones 0-4; means over backbones)', '',
             'Per-task success (points), closed-loop tracking sMSE by group, clipped-action share, mean |gripper action|']
    for short in sorted({k[0] for k in agg}):
        lines.append(f'\n{short}')
        keys = sorted([k for k in agg if k[0] == short],
                      key=lambda k: (CELLS.index(k[1]), ['idm', 'sign', 'k'].index(k[2])))
        for key in keys:
            m = agg[key]
            tasks = sorted(k for k in m if k.startswith('task'))
            ts = ' '.join(f'{np.mean(m[t]) * 100:5.1f}' for t in tasks)
            groups = ' '.join(f'{g[len("effect/track_smse_"):]} {np.mean(m[g]):.3f}'
                              for g in sorted(m) if g.startswith('effect/track_smse_'))
            grip = f' grip|a| {np.mean(m["action/gripper_abs"]):.3f}' if 'action/gripper_abs' in m else ''
            lines.append(f'  {key[1]:11s} {key[2]:4s} succ {np.mean(m["overall_success"]) * 100:5.1f} | tasks {ts} | '
                         f'{groups} | clip {np.mean(m["action/clip_frac"]):.3f}{grip}')
        lines.append('  tasks: ' + ', '.join(t[len('task'):-len('_success')] for t in tasks))

    lines += ['', 'Cost (median over runs; min-max)']
    for short, c in sorted(cost.items()):
        lines.append(f'  {short}')
        for k, v in c.items():
            lines.append(f'    {k:38s} {np.median(v):12.1f}  ({np.min(v):.1f}-{np.max(v):.1f})')
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
