"""Two readouts that S9's pre-registration needs (PLAN_2026-12-07.md §3; the 12-11 update block).

1. K-best on antmaze (dev). E1 moved to antmaze explore10k on 12-11 (R3 option 1). The dev K-best (K-AWR,
   --agent.low_awr_alpha=3.0) was only run on cube and scene, so the strongest k-step control on antmaze had no dev
   basis. This reads K-AWR (s3_kvar) against K (s0 / k_rest) on {id10k, explore10k} x backbones 0-4, m0, final
   checkpoint, and D against each (E from s4_e).
2. --smoke: the S9 smoke (group s9_smoke, dev backbone 0, m0, 300 steps, 2 episodes per task) wrote every output file.

  python experiments/s9/readout_kbest_am.py [--out results/s9/kbest_antmaze.txt]
  python experiments/s9/readout_kbest_am.py --smoke experiments/s9/jobs_s9_smoke.tsv
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'w5c'))
from readout_bias import ROOT, ci, success  # noqa: E402

SHORT = 'antmazelarge'
CELLS = ('id10k', 'explore10k')


def run(groups, name):
    hits = [p for g in groups for p in glob.glob(f'{ROOT}/{g}/{name}')]
    return hits[0] if len(hits) == 1 else None


def kbest():
    lines = ['K-best on antmaze-large (dev backbones 0-4, m0, final checkpoint; success in points)', '']
    v = {}
    for cell in CELLS:
        for b in range(5):
            v['K', cell, b] = success(run(('s0', 'k_rest'), f'{SHORT}_K_{cell}_m0_sd{b}'))
            v['Kawr', cell, b] = success(run(('s3_kvar',), f'{SHORT}_Kawr_{cell}_m0_sd{b}'))
            v['E', cell, b] = success(run(('s4_e',), f'{SHORT}_E_{cell}_m0_sd{b}'))
    lines.append(f'{"cell":11s} {"K":>14s} {"K-AWR":>14s} {"K-AWR - K":>14s}  pos   {"E":>14s}')
    for cell in CELLS:
        k = [v['K', cell, b] for b in range(5)]
        a = [v['Kawr', cell, b] for b in range(5)]
        e = [v['E', cell, b] for b in range(5)]
        d = [y - x for x, y in zip(k, a) if x is not None and y is not None]
        lines.append(f'{cell:11s} {ci(k)} {ci(a)} {ci(d)}  {sum(x > 0 for x in d)}/{len(d)}   {ci(e)}')
    lines.append('')
    lines.append('Gap and D with each k-step control (in = id10k, src = explore10k; D = gap_ctrl - gap_E, paired by backbone)')
    for ctrl in ('K', 'Kawr'):
        gap, dd, guard = [], [], []
        for b in range(5):
            x = [v[ctrl, 'id10k', b], v[ctrl, 'explore10k', b], v['E', 'id10k', b], v['E', 'explore10k', b]]
            if None in x:
                continue
            gap.append(x[0] - x[1])
            dd.append((x[0] - x[1]) - (x[2] - x[3]))
            guard.append(x[2] - x[0])
        lines.append(f'  {ctrl:5s} gap {ci(gap)}   D {ci(dd)} ({sum(x > 0 for x in dd)}/{len(dd)} > 0)   '
                     f'E_in - ctrl_in {ci(guard)}')
    missing = [k for k, x in v.items() if x is None]
    lines.append('')
    lines.append(f'missing runs: {missing if missing else "none"}')
    return lines


def smoke(jobs):
    names = [l.split('\t')[0] for l in open(jobs) if l.strip()]
    bad = []
    for n in names:
        d = run(('s9_smoke',), n)
        need = ['flags.json', 'eval.csv'] + (['eval_selected.csv'] if '_K_' in n else []) \
            + (['cost.json', 'run_meta.json'] if '_E_' in n else []) + (['pl.json'] if '_PL_' in n else [])
        miss = [f for f in need if d is None or not os.path.exists(os.path.join(d, f))]
        rows = list(csv.DictReader(open(os.path.join(d, 'eval.csv')))) if d and 'eval.csv' not in miss else []
        if miss or not rows:
            bad.append((n, miss or 'empty eval.csv'))
    return [f'S9 smoke: {len(names)} jobs, {len(names) - len(bad)} complete'] + [f'  BAD {n}: {m}' for n, m in bad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--smoke', default=None, help='job file of the smoke run')
    args = ap.parse_args()
    lines = smoke(args.smoke) if args.smoke else kbest()
    text = '\n'.join(lines) + '\n'
    print(text, end='')
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        open(args.out, 'w').write(text)
    if args.smoke and any(l.startswith('  BAD') for l in lines):
        sys.exit(1)


if __name__ == '__main__':
    main()
