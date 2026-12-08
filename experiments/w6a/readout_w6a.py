"""Readout of the W6a arms (experiments/w6a/make_jobs_w6a.py) against QSIA's K and E, protocol checkpoint 50k.

  python experiments/w6a/readout_w6a.py [--out results/w6a_readout.txt]
Arms: s3_kvar (Ks, Kawr), s5_gcbc (GCBC, GCBCPL), s5_gcivl (GCIVL, GCIVLPL; also the ES checkpoint), s5_hiql (HK, HPL,
HE), s5_full (HKfull, GCBCfull, GCIVLfull). Success in points, mean +- 95% t over backbones (seeds for GCBC).
Paired differences by index (= backbone and evaluation seed; for GCBC the seed index, which shares the evaluation seed):
  vs K   QSIA's K@50k of the same cell (s0 / k_rest)      vs E   QSIA-E plain IDM (s2_e / s4_e)
  vs HK  HIQL-K of the same cell and backbone (HIQL arms only)
pos = indices with a positive difference. Rows with fewer than 2 runs show the single value.
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

ROOT = 'exp/offlinerl-finetune'
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
CELLS = ['noisy10k', 'explore10k', 'B10k', 'id10k', 'sig10k', 'noisy100k', 'explore100k', 'id100k', 'full']
ARMS = ['Ks', 'Kawr', 'GCBC', 'GCBCPL', 'GCIVL', 'GCIVL@ES', 'GCIVLPL', 'GCIVLPL@ES', 'HK', 'HPL', 'HE',
        'HKfull', 'GCBCfull', 'GCIVLfull', 'GCIVLfull@ES']
GROUPS = ['s3_kvar', 's5_gcbc', 's5_gcivl', 's5_hiql', 's5_full']


def ci(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return '   n/a        '
    if len(x) == 1:
        return f'{x[0]:6.1f}        '
    return f'{x.mean():6.1f} +- {T975.get(len(x) - 1, 2.0) * x.std(ddof=1) / np.sqrt(len(x)):4.1f}'


def at50(run, fname='eval.csv'):
    path = os.path.join(run, fname)
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    if fname == 'eval_selected.csv':
        return float(rows[-1]['evaluation/overall_success']) * 100 if rows else None
    if rows and 'evaluation/overall_success' in rows[0]:
        v = [float(r['evaluation/overall_success']) for r in rows if int(float(r['step'])) == 50000]
        return v[-1] * 100 if v else None
    v = [float(r['overall_success']) for r in rows if r.get('gripper') == 'idm']  # main_effects (HE)
    return v[0] * 100 if v else None


def one(pattern):
    runs = glob.glob(pattern)
    return runs[0] if len(runs) == 1 else None


def ref_k(short, cell, i):
    for r in (one(f'{ROOT}/s0/{short}_K_{cell}_m0_sd{i}'), one(f'{ROOT}/k_rest/{short}_K_{cell}_m0_sd{i}')):
        if r and at50(r) is not None:
            return at50(r)
    return None


def ref_e(short, cell, i):
    r = one(f'{ROOT}/s[24]_e/{short}_E_{cell}_m0_sd{i}')
    return at50(r) if r else None


def paired(vals, ref):
    """vals, ref: {index: value}; differences over the indices both have."""
    idx = sorted(i for i in vals if ref.get(i) is not None)
    return np.array([vals[i] - ref[i] for i in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/w6a_readout.txt')
    args = ap.parse_args()
    res = defaultdict(dict)  # (short, arm, cell) -> {index: success}
    for g in GROUPS:
        for d in sorted(glob.glob(f'{ROOT}/{g}/*_sd*')):
            base = os.path.basename(d)
            m = re.match(r'(\w+?)_([A-Za-z]+)_(\w+?)_m0_sd(\d+)$', base) or re.match(r'(\w+?)_([A-Za-z]+full)_sd(\d+)$', base)
            if not m:
                continue
            if len(m.groups()) == 4:
                short, arm, cell, i = m.group(1), m.group(2), m.group(3), int(m.group(4))
            else:
                short, arm, cell, i = m.group(1), m.group(2), 'full', int(m.group(3))
            v = at50(d)
            if v is not None:
                res[(short, arm, cell)][i] = v
            if arm.startswith('GCIVL'):
                es = at50(d, 'eval_selected.csv')
                if es is not None:
                    res[(short, arm + '@ES', cell)][i] = es

    lines = ['W6a arms vs QSIA K@50k and QSIA-E (plain IDM); success in points, mean +- 95% t over backbones / seeds',
             'paired differences by index (backbone = evaluation seed); pos = indices with a positive difference', '',
             f'{"env":13s} {"arm":12s} {"cell":11s} {"n":>2s}  {"success":14s}  {"- K":14s} pos  {"- E":14s} pos  '
             f'{"- HIQL-K":14s} pos']
    for key in sorted(res, key=lambda k: (k[0], CELLS.index(k[2]) if k[2] in CELLS else 99,
                                          ARMS.index(k[1]) if k[1] in ARMS else 99)):
        short, arm, cell = key
        vals = res[key]
        x = np.array([vals[i] for i in sorted(vals)])
        if cell == 'full':
            dk = de = np.array([])
        else:
            dk = paired(vals, {i: ref_k(short, cell, i) for i in vals})
            de = paired(vals, {i: ref_e(short, cell, i) for i in vals})
        dh = paired(vals, res.get((short, 'HK', cell), {})) if arm in ('HPL', 'HE') else np.array([])
        cols = ''.join(f'  {ci(d)} {int((d > 0).sum())}/{len(d)}' if len(d) else f'  {ci(d)} ---' for d in (dk, de, dh))
        lines.append(f'{short:13s} {arm:12s} {cell:11s} {len(x):2d}  {ci(x)}{cols}')
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    open(args.out, 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
