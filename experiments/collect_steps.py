#!/usr/bin/env python
"""Tabulate evaluation success across steps for every run of a group: python experiments/collect_steps.py <group> [--csv out]."""
import argparse, csv, glob, os
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument('group')
ap.add_argument('--csv', default=None, help='also write results/<group>_steps.csv (default: results/<group>_steps.csv)')
args = ap.parse_args()
res = defaultdict(dict)
for f in sorted(glob.glob(f'exp/offlinerl-finetune/{args.group}/*/eval.csv')):
    name = f.split('/')[-2]
    for r in csv.DictReader(open(f)):
        res[name][int(float(r['step']))] = float(r['evaluation/overall_success'])
steps = sorted({s for d in res.values() for s in d})
print(f"{'run':46s}" + ''.join(f"{s//1000:>6d}k" for s in steps))
for name in sorted(res, key=lambda n: (n.split('_')[0], n.split('_')[1], n)):
    print(f"{name:46s}" + ''.join(f"{res[name][s]:7.3f}" if s in res[name] else '      -' for s in steps))
out = args.csv or f'results/{args.group}_steps.csv'
os.makedirs('results', exist_ok=True)
with open(out, 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['exp_name'] + [f'step_{s}' for s in steps])
    for name in sorted(res):
        w.writerow([name] + [res[name].get(s, '') for s in steps])
print(f'\nwritten {out}')
