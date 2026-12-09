"""D-GO-2: pick the IDM configuration per label file and horizon by HELD-OUT SOURCE LOSS only (§3-legal).

Rule (fixed before any target R2 of the grid is read): for each (label file, h), the grid configuration with the
lowest selected held-out loss (standardised MSE on the W1 hold-out of the label file), averaged over seeds 0-4. Only
configurations with all seeds present compete. Target data are never read here.

  python experiments/w2a/select_idm.py --grid checkpoints/effects/idm_grid --out_dir checkpoints/effects/idm_sel \
      --report results/w2a/idm_grid.txt
  -> <out_dir>/<stem>/idm_h<h>_s<seed>.pkl  (symlinks to the chosen grid files) and the report table
"""
import argparse
import collections
import glob
import os
import pickle
import re

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', default='checkpoints/effects/idm_grid')
    ap.add_argument('--out_dir', default='checkpoints/effects/idm_sel')
    ap.add_argument('--report', default='results/w2a/idm_grid.txt')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]

    rec = collections.defaultdict(dict)      # (stem, h) -> cfg -> {seed: (loss, step, steps, path)}
    for path in glob.glob(os.path.join(args.grid, '*', '*', 'idm_h*_s*.pkl')):
        cfg, stem, fname = path.split(os.sep)[-3:]
        h, seed = map(int, re.match(r'idm_h(\d+)_s(\d+)\.pkl', fname).groups())
        with open(path, 'rb') as f:
            b = pickle.load(f)
        rec[(stem, h)].setdefault(cfg, {})[seed] = (b['selected_loss'], b['selected_step'], b['final_step'],
                                                    os.path.abspath(path))

    lines = ['IDM grid (D-GO-2): held-out source loss (standardised MSE), mean +- sd over seeds; * = chosen',
             'selection uses source labels only; target R2 is read afterwards by the probes', '']
    chosen = {}
    for (stem, h) in sorted(rec):
        row = []
        best = None
        for cfg in sorted(rec[(stem, h)], key=lambda c: (len(c), c)):
            d = rec[(stem, h)][cfg]
            if any(s not in d for s in seeds):
                row.append(f'{cfg} incomplete ({len(d)}/{len(seeds)})')
                continue
            loss = np.array([d[s][0] for s in seeds])
            step = int(np.median([d[s][1] for s in seeds]))
            capped = step >= 0.95 * d[seeds[0]][2]
            row.append((cfg, loss.mean(), loss.std(ddof=1), step, capped))
            if best is None or loss.mean() < best[1]:
                best = (cfg, loss.mean())
        if best is None:
            lines.append(f'{stem} h={h}: no complete configuration')
            continue
        chosen[(stem, h)] = best[0]
        lines.append(f'{stem}  h={h}')
        for r in row:
            if isinstance(r, str):
                lines.append(f'    {r}')
            else:
                cfg, m, s, step, capped = r
                lines.append(f'  {"*" if cfg == best[0] else " "} {cfg:12s} {m:.4f} +- {s:.4f}   median step {step:6d}'
                             f'{"  (at the cap)" if capped else ""}')
        for seed in seeds:
            dst = os.path.join(args.out_dir, stem, f'idm_h{h}_s{seed}.pkl')
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            target = rec[(stem, h)][best[0]][seed][3]
            if os.path.islink(dst) and os.readlink(dst) == target:
                continue  # unchanged: leave it alone (running jobs may be reading it)
            tmp = dst + '.tmp'
            if os.path.lexists(tmp):
                os.remove(tmp)
            os.symlink(target, tmp)
            os.replace(tmp, dst)  # atomic: a reader never sees the link missing

    lines += ['', 'Chosen configuration per label file and h:']
    lines += [f'  {stem:55s} h={h:<3d} {cfg}' for (stem, h), cfg in sorted(chosen.items())]
    os.makedirs(os.path.dirname(args.report) or '.', exist_ok=True)
    with open(args.report, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
