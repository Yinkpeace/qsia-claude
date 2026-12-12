"""E3 readout (PREREG_S9.md §4 and §11): the CSV the frozen analysis reads, and Kitchen's secondary rows.

  python experiments/w7/readout_e3.py --csv results/e3/e3.csv --out results/e3/secondary.txt [--group e3]
  python experiments/w13/s9_stats.py --kitchen results/e3/e3.csv --out results/e3/stats.txt ...   # E1-E3 under Holm

CSV (experiments/w13/s9_stats.py `kitchen()`): arm in {K, E}, cell in {in, src}, seed, score; score = the mean over
masks m2, m3 of the run's 0-100 score at the protocol checkpoint (K: the final 50k eval; E: main_effects' eval).
in = id5, src = nokettle5, seeds (backbones) 2-6. A missing run is an error unless --allow_missing (then the seed is
left out of E3 by s9_stats, which lists it).
Secondary (deciding nothing): D against K-best (K-AWR, PREREG D4) and with PL in E's place; the kettle subtask
alone (exploratory, not pre-registered: the provenance cell removes exactly the kettle); K's ES-checkpoint gap.
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy import stats

ROOT = 'exp/offlinerl-finetune'
CELLS = {'in': 'id5', 'src': 'nokettle5'}


def last_row(path):
    rows = list(csv.DictReader(open(path)))
    return max(rows, key=lambda r: int(float(r['step']))) if 'step' in rows[0] else rows[0]


def score(run, arm, key='score'):
    """0-100 score (or a subtask rate x 100) at the protocol checkpoint."""
    if arm == 'E':
        r = list(csv.DictReader(open(os.path.join(run, 'eval.csv'))))[0]
        col = 'overall_score' if key == 'score' else f'overall_subtask_{key}'
    else:
        r = last_row(os.path.join(run, 'eval.csv'))
        col = 'evaluation/overall_score' if key == 'score' else f'evaluation/overall_subtask_{key}'
    v = float(r[col])
    return v if key == 'score' else 100.0 * v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--group', default='e3')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--seeds', default='2,3,4,5,6')
    ap.add_argument('--masks', default='2,3')
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--allow_missing', action='store_true')
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(',')]
    masks = [int(x) for x in args.masks.split(',')]
    g = os.path.join(ROOT, args.group)
    val, missing = {}, []
    for arm in ('K', 'Kawr', 'PL', 'E'):
        for c, cell in CELLS.items():
            for s in seeds:
                for key in ('score', 'kettle'):
                    vs = []
                    for m in masks:
                        run = os.path.join(g, f'kitchen_{arm}_k{args.k}_{cell}_m{m}_sd{s}')
                        try:
                            vs.append(score(run, arm, key))
                        except (OSError, KeyError, ValueError, IndexError) as e:
                            if key == 'score':
                                missing.append(f'{run}: {e!r}')
                    if len(vs) == len(masks):
                        val[arm, c, s, key] = float(np.mean(vs))
    if missing and not args.allow_missing:
        sys.exit('missing E3 runs:\n  ' + '\n  '.join(missing))
    os.makedirs(os.path.dirname(args.csv) or '.', exist_ok=True)
    with open(args.csv, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['arm', 'cell', 'seed', 'score'])
        for arm in ('K', 'E'):
            for c in CELLS:
                for s in seeds:
                    if (arm, c, s, 'score') in val:
                        w.writerow([arm, c, s, f'{val[arm, c, s, "score"]:.6f}'])
    lines = [f'E3 secondary rows (group {args.group}, k={args.k}, seeds {seeds}, masks {masks}); deciding nothing', '',
             '  mean score (0-100)      in (id5)   src (nokettle5)']
    for arm in ('K', 'Kawr', 'PL', 'E'):
        a = [val.get((arm, 'in', s, 'score'), np.nan) for s in seeds]
        b = [val.get((arm, 'src', s, 'score'), np.nan) for s in seeds]
        lines.append(f'  {arm:5s}                  {np.nanmean(a):7.1f}   {np.nanmean(b):7.1f}')
    lines.append('')

    def d_row(label, ctrl, treat, key):
        d = [(val[ctrl, 'in', s, key] - val[ctrl, 'src', s, key]) - (val[treat, 'in', s, key] - val[treat, 'src', s, key])
             for s in seeds if all((x, c, s, key) in val for x in (ctrl, treat) for c in CELLS)]
        if len(d) < 2:
            return f'  {label}: n = {len(d)}'
        t = stats.ttest_1samp(d, 0.0, alternative='greater')
        half = stats.t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / np.sqrt(len(d))
        return (f'  {label}: mean {np.mean(d):+.1f} [{np.mean(d) - half:+.1f}, {np.mean(d) + half:+.1f}]  '
                f'{sum(x > 0 for x in d)}/{len(d)} > 0  p(D>0) {t.pvalue:.4f}   per seed ' + ' '.join(f'{x:+.1f}' for x in d))
    lines += ['  D = (ctrl_in - ctrl_src) - (treat_in - treat_src), units = seeds',
              d_row('D (K vs E), score  [= E3 primary]', 'K', 'E', 'score'),
              d_row('D (K-best = K-AWR vs E), score', 'Kawr', 'E', 'score'),
              d_row('D_PL (K vs PL), score', 'K', 'PL', 'score'),
              '', '  kettle subtask only (exploratory, % of episodes):']
    for arm in ('K', 'Kawr', 'PL', 'E'):
        a = [val.get((arm, 'in', s, 'kettle'), np.nan) for s in seeds]
        b = [val.get((arm, 'src', s, 'kettle'), np.nan) for s in seeds]
        lines.append(f'  {arm:5s}  in {np.nanmean(a):6.1f}   src {np.nanmean(b):6.1f}')
    lines += [d_row('D_kettle (K vs E)', 'K', 'E', 'kettle'), d_row('D_kettle (K vs PL)', 'K', 'PL', 'kettle')]
    if missing:
        lines += ['', 'missing runs:'] + [f'  {x}' for x in missing]
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    open(args.out, 'w').write(text)
    print(text, end='')


if __name__ == '__main__':
    main()
