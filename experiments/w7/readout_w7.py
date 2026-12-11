"""Kitchen pilot readouts (experiments/w7/DESIGN.md).

  python experiments/w7/readout_w7.py pick_k [--group w7_pilot]   # decision 3: k by K's held-out action loss on id5
  python experiments/w7/readout_w7.py dev --k <k> [--group w7_dev]  # dev D on backbones 0-1 (descriptive)

pick_k: for each k, the final-checkpoint held-out low-actor loss (W1 hold-out of the label file, val.csv) of K on id5,
averaged over the (backbone, mask) units; the lower mean wins (PREREG_S9.md §4, E3: "fixes k on held-out offline
loss"). Closed-loop scores are printed for information and play no part in the choice. The last line is
'chosen k = <k>' (the pilot chain reads it).
dev: score (0-100) at the protocol checkpoint (final, 50k) per arm and cell, averaged over masks within a backbone;
D = (K_in - K_src) - (E_in - E_src) with in = id5, src = nokettle5, and the same with PL and K-AWR in place of E.
"""
import argparse
import csv
import os
import sys

import numpy as np

ROOT = 'exp/offlinerl-finetune'


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def final_row(path, step=None):
    r = rows(path)
    if step is not None:
        r = [x for x in r if int(float(x['step'])) == step] or r
    return max(r, key=lambda x: int(float(x['step'])))


def k_score(run, final_step=None):
    """K / K-AWR / PL score at the final checkpoint (eval.csv row of the last step)."""
    return float(final_row(os.path.join(run, 'eval.csv'), final_step)['evaluation/overall_score'])


def e_score(run):
    return float(rows(os.path.join(run, 'eval.csv'))[0]['overall_score'])


def pick_k(args):
    ks, seeds, masks = args.k, args.seeds, args.masks
    loss, score, sel = {}, {}, {}
    missing = []
    for k in ks:
        for s in seeds:
            for m in masks:
                run = os.path.join(ROOT, args.group, f'kitchen_K_k{k}_id5_m{m}_sd{s}{args.suffix}')
                try:
                    loss[k, s, m] = float(final_row(os.path.join(run, 'val.csv'))['heldout/low_actor_loss'])
                    score[k, s, m] = k_score(run)
                    es = os.path.join(run, 'eval_selected.csv')
                    sel[k, s, m] = float(rows(es)[-1]['evaluation/overall_score']) if os.path.exists(es) else np.nan
                except (OSError, KeyError, ValueError, IndexError) as e:
                    missing.append(f'{run}: {e!r}')
    if missing:
        sys.exit('incomplete pilot:\n  ' + '\n  '.join(missing))
    print('K on id5, final checkpoint (50k): held-out low-actor loss (selects k) | score 0-100 final / ES (information)')
    for s in seeds:
        for m in masks:
            print(f'  sd{s} m{m}  ' + '   '.join(f'k={k}: loss {loss[k, s, m]:.4f} score {score[k, s, m]:5.1f} / '
                                               f'{sel[k, s, m]:5.1f}' for k in ks))
    means = {k: float(np.mean([loss[k, s, m] for s in seeds for m in masks])) for k in ks}
    for k in ks:
        sc = [score[k, s, m] for s in seeds for m in masks]
        print(f'  k={k}: mean loss {means[k]:.4f}; mean score {np.mean(sc):.1f} (min {min(sc):.1f}, max {max(sc):.1f})')
    if len(ks) == 2:
        a, b = ks
        d = [loss[a, s, m] - loss[b, s, m] for s in seeds for m in masks]
        print(f'  paired loss difference k={a} - k={b}: {np.mean(d):+.4f} ({sum(x < 0 for x in d)}/{len(d)} units favour k={a})')
    best = min(ks, key=lambda k: means[k])
    print(f'chosen k = {best}')


def dev(args):
    k, seeds, masks = args.k, args.seeds, args.masks
    g = os.path.join(ROOT, args.group)
    pilot = os.path.join(ROOT, args.pilot_group)
    tab, missing = {}, []
    for arm in ('K', 'Kawr', 'PL', 'E'):
        for cell in ('id5', 'nokettle5'):
            for s in seeds:
                for m in masks:
                    name = f'kitchen_{arm}_k{k}_{cell}_m{m}_sd{s}{args.suffix}'
                    run = os.path.join(g, name)
                    if arm == 'K' and not os.path.isdir(run) and os.path.isdir(os.path.join(pilot, name)):
                        run = os.path.join(pilot, name)  # K on id5 ran in the pilot
                    try:
                        tab[arm, cell, s, m] = e_score(run) if arm == 'E' else k_score(run)
                    except (OSError, KeyError, ValueError, IndexError) as e:
                        missing.append(f'{run}: {e!r}')
    if missing:
        sys.exit('incomplete dev set:\n  ' + '\n  '.join(missing))
    unit = {key: float(np.mean([tab[key + (m,)] for m in masks])) for key in {k_[:3] for k_ in tab}}
    print(f'Kitchen dev (k={k}, backbones {seeds}, masks {masks}): score 0-100 at 50k, mask-averaged per backbone')
    print('  arm    ' + '  '.join(f'{c}:sd{s}' for c in ('id5', 'nokettle5') for s in seeds))
    for arm in ('K', 'Kawr', 'PL', 'E'):
        print(f'  {arm:5s}  ' + '  '.join(f'{unit[arm, c, s]:9.1f}' for c in ('id5', 'nokettle5') for s in seeds))
    for alt in ('E', 'PL', 'Kawr'):
        d = [(unit['K', 'id5', s] - unit['K', 'nokettle5', s]) - (unit[alt, 'id5', s] - unit[alt, 'nokettle5', s])
             for s in seeds]
        print(f'  D vs {alt:4s}: ' + '  '.join(f'sd{s} {x:+.1f}' for s, x in zip(seeds, d)) + f'   mean {np.mean(d):+.1f}')
    kin = [unit['K', 'id5', s] for s in seeds]
    print(f'  K_in (G-K needs >= 25 on the confirmatory seeds): mean {np.mean(kin):.1f}')
    ek = [unit['E', 'id5', s] - unit['K', 'id5', s] for s in seeds]
    print(f'  E_in - K_in: mean {np.mean(ek):+.1f}')


def ints(s):
    return [int(x) for x in s.split(',') if x != '']


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['pick_k', 'dev'])
    ap.add_argument('--group', default=None)
    ap.add_argument('--pilot_group', default='w7_pilot')
    ap.add_argument('--k', type=ints, default=None)
    ap.add_argument('--seeds', type=ints, default=[0, 1])
    ap.add_argument('--masks', type=ints, default=[0, 1])
    ap.add_argument('--suffix', default='', help="run-name suffix (smoke: '_smoke')")
    a = ap.parse_args()
    if a.what == 'pick_k':
        a.group, a.k = a.group or 'w7_pilot', a.k or [10, 25]
        pick_k(a)
    else:
        if not a.k or len(a.k) != 1:
            ap.error('dev needs one --k')
        a.group, a.k = a.group or 'w7_dev', a.k[0]
        dev(a)
