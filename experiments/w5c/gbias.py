"""Gate G-bias (PLAN_2026-12-07.md §7, Mon 12-14): does the gain-shift source carry a k-step bias without a one-step one?

  python experiments/w5c/gbias.py [--csv results/w5c/offline_cube_gain.csv,results/w5c/offline_scene_gain.csv]
      [--out results/w5c/gbias.txt]
Reads the W2a offline probes (experiments/w2a/offline_probes.py) run on the gain cells. For each source cell and
horizon h, the gap is (in-domain arm R2) - (source arm R2) of IDM_h on the TRUE effect e_{t+h} (decoder IDMtrue: probe
O1 at h = 1, O4 at h > 1), on the same target val rows, paired by backbone (= IDM seed), mean +- 95% t over backbones.
Criterion (§7): k = 10 gap >= 0.10 and k = 1 gap <= 0.03 (means). The noisy10k (BN) cell is shown for comparison, and
gain5_10k (OGBench's gain, no random actions) separates "markov oracle vs play oracle" from "gain". The E composite gap
(hindsight z) is shown alongside. Gripper R2 is reported, not gated (gripper aliasing is a separate boundary, C4).
"""
import argparse
import csv
from collections import defaultdict

import numpy as np

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return f'{x.mean():+.3f}' if len(x) else 'n/a'
    return f'{x.mean():+.3f} +- {T95.get(len(x) - 1, 2.0) * x.std(ddof=1) / np.sqrt(len(x)):.3f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='results/w5c/offline_cube_gain.csv,results/w5c/offline_scene_gain.csv')
    ap.add_argument('--out', default='results/w5c/gbias.txt')
    args = ap.parse_args()
    val = {}
    for path in args.csv.split(','):
        for r in csv.DictReader(open(path)):
            if r['decoder'] in ('IDMtrue', 'E') and r['z'] in ('-', 'hind'):
                val[(r['env'], int(r['bb']), r['cell'], int(r['h']), r['decoder'], r['metric'])] = float(r['value'])
    envs = sorted({k[0] for k in val})
    lines = ['G-bias: in-domain minus source R2 of IDM_h on the true effect (IDMtrue) and of the composite E (hind z),',
             'target val rows, paired by backbone; criterion: arm gap at h = 10 >= 0.10 and at h = 1 <= 0.03', '']
    verdict = {}
    for env in envs:
        bbs = sorted({k[1] for k in val if k[0] == env})
        cells = sorted({k[2] for k in val if k[0] == env and k[2] != 'id10k'},
                       key=lambda c: (not c.startswith('gain'), float(c[4:].split('_')[0].replace('p', '.'))
                                      if c.startswith('gain') else 0))
        hs = sorted({k[3] for k in val if k[0] == env})
        lines.append(f'{env} (backbones {bbs})')
        lines.append(f'  {"cell":12s} {"h":>3s}  {"arm gap IDMtrue":18s} {"arm gap E":18s} {"gripper gap IDMtrue":20s} '
                     f'{"src arm R2":10s}')
        for cell in cells:
            gaps = defaultdict(list)
            for h in hs:
                for bb in bbs:
                    for dec, met in (('IDMtrue', 'arm'), ('E', 'arm'), ('IDMtrue', 'gripper')):
                        a, b = val.get((env, bb, 'id10k', h, dec, met)), val.get((env, bb, cell, h, dec, met))
                        if a is not None and b is not None:
                            gaps[(h, dec, met)].append(a - b)
                    s = val.get((env, bb, cell, h, 'IDMtrue', 'arm'))
                    if s is not None:
                        gaps[(h, 'src', 'arm')].append(s)
                if gaps[(h, 'IDMtrue', 'arm')]:
                    lines.append(f'  {cell:12s} {h:3d}  {ci(gaps[(h, "IDMtrue", "arm")]):18s} {ci(gaps[(h, "E", "arm")]):18s} '
                                 f'{ci(gaps[(h, "IDMtrue", "gripper")]):20s} {np.mean(gaps[(h, "src", "arm")]):.3f}')
            g1, g10 = np.mean(gaps[(1, 'IDMtrue', 'arm')] or [np.nan]), np.mean(gaps[(10, 'IDMtrue', 'arm')] or [np.nan])
            ok = bool(g10 >= 0.10 and g1 <= 0.03)
            verdict[(env, cell)] = ok
            lines.append(f'  {cell:12s} G-bias: h=10 gap {g10:+.3f} (>= 0.10), h=1 gap {g1:+.3f} (<= 0.03) -> '
                         f'{"PASS" if ok else "fail"}')
        lines.append('')
    text = '\n'.join(lines) + '\n'
    with open(args.out, 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
