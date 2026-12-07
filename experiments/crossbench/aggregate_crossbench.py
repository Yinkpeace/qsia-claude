"""Aggregate the cross-benchmark identifiability runs (Franka Kitchen logs, RoboMimic CSVs) over seeds.
Prints mean +- sd and the transfer gap (in-domain minus source, same k and seed). stdout only."""
import csv
import glob
import re
from collections import defaultdict

import numpy as np

S = '/tmp/claude-1000/s/095813784245/scratchpad'


def ms(v):
    v = np.asarray(v, float)
    return f'{v.mean():6.3f}±{v.std(ddof=1) if len(v) > 1 else 0:5.3f} (n={len(v)})'


# ---------------- Franka Kitchen ----------------
pat = re.compile(r'^(.*?)\s+(state|pixel)\s+k=(\d+)\s+arm R2\s+(-?[\d.]+)\s+gripper R2\s+(-?[\d.]+)')
pat_noise = re.compile(r'^noisy labels, early stop=(True|False)\s+state k=(\d+)\s+arm R2\s+(-?[\d.]+)\s+gripper R2\s+(-?[\d.]+)')
K = defaultdict(list)
for seed, f in [(0, f'{S}/kitchen/ident.log'), (1, f'{S}/kitchen/ident_s1.log'), (2, f'{S}/kitchen/ident_s2.log')]:
    try:
        lines = open(f).read().splitlines()
    except FileNotFoundError:
        continue
    for ln in lines:
        m = pat_noise.match(ln)
        if m:
            K[(f'noise0.2 ES={m.group(1)}', 'state', int(m.group(2)))].append((seed, float(m.group(3)), float(m.group(4))))
            continue
        m = pat.match(ln)
        if m:
            K[(m.group(1).strip(), m.group(2), int(m.group(3)))].append((seed, float(m.group(4)), float(m.group(5))))

print('=== Franka Kitchen (621 human demos), arm / gripper R2 on held-out target steps, mean±sd over seeds')
for key in sorted(K, key=lambda x: (x[0].split(':')[0], x[1], x[0], x[2])):
    v = K[key]
    print(f'{key[0]:38s} {key[1]:5s} k={key[2]:<2d} arm {ms([a for _, a, _ in v])}  grip {ms([g for _, _, g in v])}')

print('\n--- Kitchen other-task transfer gap (reference with X minus labels without X), arm R2, per-seed paired')
for X in ('kettle', 'microwave'):
    for kind in ('state', 'pixel'):
        cells = []
        for k in (1, 10, 25):
            ref = {s: a for s, a, _ in K.get((f'{X}: reference, labels with {X}', kind, k), [])}
            src = {s: a for s, a, _ in K.get((f'{X}: labels without {X}', kind, k), [])}
            gaps = [ref[s] - src[s] for s in ref if s in src]
            if gaps:
                cells.append(f'k={k}: {ms(gaps)}')
        print(f'{X:10s} {kind:5s} ' + ' | '.join(cells))

# ---------------- RoboMimic ----------------
rows = []
for f in [x for x in sorted(glob.glob(f'{S}/robomimic/rm_*.csv')) if 'crashed' not in x]:
    rows += list(csv.DictReader(open(f)))
for r in rows:
    for c in r:
        if c.startswith('r2_') or c in ('k', 'seed', 'sel_step'):
            r[c] = float(r[c])
R = defaultdict(list)
for r in rows:
    R[(r['exp'], r['task'], r['source'], int(r['k']))].append(r)

for exp, task in sorted({(r['exp'], r['task']) for r in rows}):
    print(f'\n=== RoboMimic {exp} / target = {task} PH held-out demos: R2 (early-stopped on source) mean±sd over seeds')
    ks = sorted({int(r['k']) for r in rows if r['exp'] == exp and r['task'] == task})
    srcs = []
    for r in rows:
        if r['exp'] == exp and r['task'] == task and r['source'] not in srcs:
            srcs.append(r['source'])
    for metric in ('r2_arm', 'r2_grip', 'r2_arm_final'):
        print(f'  [{metric}]')
        for s in srcs:
            cells = []
            for k in ks:
                v = R.get((exp, task, s, k))
                cells.append(f'k={k}: {ms([r[metric] for r in v])}' if v else f'k={k}: {"-":>22s}')
            print(f'  {s:28s} ' + ' | '.join(cells))
    ind = [s for s in srcs if 'in-domain' in s][0]
    print(f'  [transfer gap in arm R2 vs "{ind}", paired by seed]')
    for s in srcs:
        if s == ind:
            continue
        cells = []
        for k in ks:
            a = {r['seed']: r['r2_arm'] for r in R.get((exp, task, s, k), [])}
            b = {r['seed']: r['r2_arm'] for r in R.get((exp, task, ind, k), [])}
            g = [b[x] - a[x] for x in a if x in b]
            cells.append(f'k={k}: {ms(g)}' if g else f'k={k}: {"-":>22s}')
        print(f'  {s:28s} ' + ' | '.join(cells))
