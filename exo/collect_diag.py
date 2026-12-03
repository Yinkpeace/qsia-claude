"""Collect exo/diagnose_high.py outputs into results/<group>/summary.csv (+ the raw JSONs).

  python -m exo.collect_diag --group stage2_diag
"""
import argparse
import csv
import glob
import json
import os
import shutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--group', required=True)
    p.add_argument('--exp_dir', default='exp')
    p.add_argument('--out_dir', default='results')
    args = p.parse_args()

    out = os.path.join(args.out_dir, args.group)
    os.makedirs(os.path.join(out, 'runs'), exist_ok=True)
    rows = []
    for path in sorted(glob.glob(os.path.join(args.exp_dir, 'diagnose', args.group, '*.json'))):
        name = os.path.basename(path)[:-5]
        task, preset, agent, seed = (name.split('__') + [''] * 4)[:4]
        d = json.load(open(path))
        row = dict(run=name, task=task, preset=preset, agent=agent, seed=seed.replace('sd', ''))
        row.update({k: v for k, v in d.items() if not isinstance(v, (dict, list))})
        base = d.get('success/base')
        for v in ('goal', 'subgoal', 'both'):
            if base is not None and f'success/{v}' in d:
                row[f'gain/{v}'] = d[f'success/{v}'] - base
        rows.append(row)
        shutil.copy(path, os.path.join(out, 'runs', os.path.basename(path)))

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} runs -> {out}/summary.csv')


if __name__ == '__main__':
    main()
