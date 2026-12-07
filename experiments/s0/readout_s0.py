"""S0 readout for G0 (PLAN_2026-12-07.md §3 and §7): does selection on held-out source labels work, and where to cap.

For every finished run in <root>/<group>/ (run_meta.json, eval.csv, eval_selected.csv):
  - success (in points, 0-100) at each fixed evaluation step and at the selected step;
  - regret = best evaluated (fixed steps and the selected one) - selected;
  - selected - final (the legacy 50k protocol).
Per cell (env x label set), averaged over backbones, with a t interval when n >= 2. Then the G0 numbers:
  - mean regret over cells, and over runs with a 95% t upper bound (cap rule: mean <= 2 pts and upper bound <= 4);
  - share of selected steps <= 20k, and the best evaluated step <= 20k against the best overall;
  - the K gap (in-domain id10k minus a source) under the selected and the 50k checkpoints, per env and backbone.

Usage: python experiments/s0/readout_s0.py [--root exp/offlinerl-finetune] [--group s0] [--out results/s0_readout.txt]
"""
import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 35: 2.030}


def t95(df):
    if df <= 0:
        return float('nan')
    keys = sorted(T95)
    return T95[max(k for k in keys if k <= df)] if df < 40 else 1.96


def mean_ci(xs):
    n = len(xs)
    if n == 0:
        return float('nan'), float('nan'), 0
    m = sum(xs) / n
    if n < 2:
        return m, float('nan'), n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, t95(n - 1) * sd / math.sqrt(n), n


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def load_run(d):
    meta = json.load(open(os.path.join(d, 'run_meta.json')))
    evals = {int(r['step']): 100 * float(r['evaluation/overall_success']) for r in read_csv(os.path.join(d, 'eval.csv'))}
    sel_rows = read_csv(os.path.join(d, 'eval_selected.csv'))
    sel = 100 * float(sel_rows[0]['evaluation/overall_success'])
    name = os.path.basename(os.path.normpath(d))
    m = re.match(r'(?P<env>[a-z]+)_K_(?P<cell>[a-z0-9]+)_m(?P<mask>\d+)_sd(?P<bb>\d+)$', name)
    return dict(name=name, env=m['env'], cell=m['cell'], mask=int(m['mask']), bb=int(m['bb']), meta=meta, evals=evals,
                sel=sel, sel_step=int(meta['selected_step']), final_step=int(meta['final_step']),
                reused=int(float(sel_rows[0].get('selected/reused', 0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='exp/offlinerl-finetune')
    ap.add_argument('--group', default='s0')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    runs, pending = [], []
    for d in sorted(glob.glob(os.path.join(args.root, args.group, '*_K_*'))):
        if os.path.exists(os.path.join(d, 'eval_selected.csv')):
            runs.append(load_run(d))
        else:
            pending.append(os.path.basename(d))
    lines = []
    out = lines.append
    out(f'S0 readout: {len(runs)} finished runs, {len(pending)} started but unfinished, root {args.root}/{args.group}')
    if not runs:
        print('\n'.join(lines))
        return
    steps = sorted({s for r in runs for s in r['evals']})

    out('\nPer run: success (pts) at the fixed steps | selected step: success | regret | selected - 50k')
    out(f"{'run':38s} " + ' '.join(f'{s // 1000 if s >= 1000 else s / 1000:>5g}k' for s in steps) +
        '   sel_step   sel  regret  sel-50k')
    for r in sorted(runs, key=lambda r: (r['env'], r['cell'], r['bb'])):
        best = max(list(r['evals'].values()) + [r['sel']])
        r['regret'] = best - r['sel']
        r['sel_minus_final'] = r['sel'] - r['evals'].get(r['final_step'], float('nan'))
        r['best_le20k'] = max([v for s, v in r['evals'].items() if s <= 20000] +
                              ([r['sel']] if r['sel_step'] <= 20000 else []))
        r['best_all'] = best
        out(f"{r['name']:38s} " + ' '.join(f"{r['evals'].get(s, float('nan')):6.1f}" for s in steps) +
            f"   {r['sel_step']:>8d}{'*' if r['reused'] else ' '} {r['sel']:5.1f}  {r['regret']:6.1f}  {r['sel_minus_final']:7.1f}")
    out('(* = the selected step was one of the fixed steps; its evaluation was reused)')

    cells = defaultdict(list)
    for r in runs:
        cells[(r['env'], r['cell'])].append(r)
    out('\nPer cell (mean over backbones, +- 95% t half-width)')
    out(f"{'env':14s} {'cell':11s} {'n':>2s}  {'selected':>13s}  {'at 50k':>13s}  {'regret':>13s}  sel steps")
    cell_regrets = []
    for (env, cell), rs in sorted(cells.items()):
        ms, hs, n = mean_ci([r['sel'] for r in rs])
        mf, hf, _ = mean_ci([r['evals'].get(r['final_step'], float('nan')) for r in rs])
        mr, hr, _ = mean_ci([r['regret'] for r in rs])
        cell_regrets.append(mr)
        out(f"{env:14s} {cell:11s} {n:2d}  {ms:6.1f} +- {hs:4.1f}  {mf:6.1f} +- {hf:4.1f}  {mr:6.1f} +- {hr:4.1f}  "
            f"{sorted(r['sel_step'] for r in rs)}")

    mr_runs, hr_runs, n_runs = mean_ci([r['regret'] for r in runs])
    mc, hc, n_cells = mean_ci(cell_regrets)
    out('\nG0 numbers')
    out(f'  mean regret over cells: {mc:.2f} pts (95% upper bound {mc + hc:.2f}, n = {n_cells} cells)')
    out(f'  mean regret over runs:  {mr_runs:.2f} pts (95% upper bound {mr_runs + hr_runs:.2f}, n = {n_runs} runs)')
    out(f'  cap rule (mean <= 2 and upper bound <= 4) on cells: {"MET" if mc <= 2 and mc + hc <= 4 else "NOT MET"}')
    le20 = sum(r['sel_step'] <= 20000 for r in runs)
    out(f'  selected step <= 20k in {le20}/{len(runs)} runs; median selected step '
        f"{sorted(r['sel_step'] for r in runs)[len(runs) // 2]}")
    m20, h20, _ = mean_ci([r['best_all'] - r['best_le20k'] for r in runs])
    out(f'  best evaluated overall - best evaluated at <= 20k: {m20:.2f} +- {h20:.2f} pts')
    msf, hsf, _ = mean_ci([r['sel_minus_final'] for r in runs])
    out(f'  selected - 50k (legacy): {msf:.2f} +- {hsf:.2f} pts')

    out('\nK gap = id10k - source, per env and backbone (pts): selected checkpoint | 50k checkpoint')
    by = {(r['env'], r['cell'], r['bb']): r for r in runs}
    for env in sorted({r['env'] for r in runs}):
        for cell in sorted({r['cell'] for r in runs if r['env'] == env and r['cell'] != 'id10k'}):
            gs, gf = [], []
            for bb in sorted({r['bb'] for r in runs}):
                a, b = by.get((env, 'id10k', bb)), by.get((env, cell, bb))
                if a and b:
                    gs.append(a['sel'] - b['sel'])
                    gf.append(a['evals'].get(a['final_step'], float('nan')) - b['evals'].get(b['final_step'], float('nan')))
            if gs:
                m1, h1, n = mean_ci(gs)
                m2, h2, _ = mean_ci(gf)
                out(f'  {env:14s} id10k - {cell:11s} n={n}: selected {m1:6.1f} +- {h1:4.1f} | 50k {m2:6.1f} +- {h2:4.1f}')
    if pending:
        out(f'\nUnfinished: {", ".join(pending)}')
    text = '\n'.join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w') as f:
            f.write(text + '\n')


if __name__ == '__main__':
    main()
