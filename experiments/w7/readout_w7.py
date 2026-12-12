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


VARIANTS = (  # (label, name tag, group, number of changes from the frozen recipe); experiments/w7/DEV_E.md
    ('V0 frozen (qpos+qvel, hind z)', '', 'w7_dev', 0),
    ('V1 pos reader', 'pos', 'w7_deve', 1),
    ('V2 F_e on planner z', 'zplan', 'w7_deve', 1),
    ('V3 pos + planner z', 'poszplan', 'w7_deve', 2),
)


def dev_e(args):
    """DEV_E readout: dev E variants, the selection rule, and the diagnostics (which select nothing)."""
    k, seeds, masks = args.k, args.seeds, args.masks
    R = lambda grp, name: os.path.join(ROOT, grp, name)

    def unit_mean(fn):
        return [float(np.mean([fn(s, m) for m in masks])) for s in seeds]

    def kname(cell, s, m):
        return R('w7_pilot' if cell == 'id5' else 'w7_dev', f'kitchen_K_k{k}_{cell}_m{m}_sd{s}')
    k_in = unit_mean(lambda s, m: k_score(kname('id5', s, m)))
    k_src = unit_mean(lambda s, m: k_score(kname('nokettle5', s, m)))
    print(f'Kitchen DEV_E (k={k}, backbones {seeds}, masks {masks}); score 0-100; K_in {np.mean(k_in):.1f}, K_src {np.mean(k_src):.1f}')
    print('  variant                          E_in   E_src  D(mean, per bb)          E_in-K_in')
    res = {}
    for label, tag, grp, nchg in VARIANTS:
        try:
            e_in = unit_mean(lambda s, m: e_score(R(grp, f'kitchen_E{tag}_k{k}_id5_m{m}_sd{s}')))
            e_src = unit_mean(lambda s, m: e_score(R(grp, f'kitchen_E{tag}_k{k}_nokettle5_m{m}_sd{s}')))
        except (OSError, KeyError, ValueError, IndexError) as ex:
            print(f'  {label:32s} incomplete ({ex!r})')
            continue
        d = [(a - b) - (c - e) for a, b, c, e in zip(k_in, k_src, e_in, e_src)]
        res[label] = (float(np.mean(e_in)), nchg)
        print(f'  {label:32s} {np.mean(e_in):5.1f}  {np.mean(e_src):5.1f}  {np.mean(d):+6.1f} ({", ".join(f"{x:+.1f}" for x in d)})'
              f'   {np.mean(e_in) - np.mean(k_in):+6.1f}')
    v0 = VARIANTS[0][0]
    if v0 in res and len(res) == len(VARIANTS):
        best = max(v for v, _ in res.values())
        near = [lab for lab, (v, n) in res.items() if v >= best - 1.0]
        pick = min(near, key=lambda lab: (res[lab][1], -res[lab][0]))
        if pick != v0 and res[pick][0] < res[v0][0] + 5.0:
            pick = v0
        print(f'rule (DEV_E.md): highest dev E_in; replaces V0 only if >= V0 + 5; within 1 point -> fewer changes')
        print(f'chosen recipe = {pick}')
    else:
        print('chosen recipe = (incomplete: no choice)')
    print('diagnostics (select nothing):')
    for label, fn in (
        ('PL with the pos IDM (id5 / nokettle5)', lambda cell: unit_mean(lambda s, m: k_score(R('w7_deve', f'kitchen_PLpos_k{k}_{cell}_m{m}_sd{s}')))),
    ):
        try:
            a, b = fn('id5'), fn('nokettle5')
            print(f'  {label}: {np.mean(a):.1f} / {np.mean(b):.1f}')
        except (OSError, KeyError, ValueError, IndexError) as ex:
            print(f'  {label}: incomplete ({ex!r})')
    try:
        ka = [k_score(R('w7_deve', f'kitchen_K_k{k}_all_m0_sd{s}')) for s in seeds]
        print(f'  K with all 603 demos labelled: {np.mean(ka):.1f} ({", ".join(f"{x:.1f}" for x in ka)})')
    except (OSError, KeyError, ValueError, IndexError) as ex:
        print(f'  K-all: incomplete ({ex!r})')
    try:
        en = unit_mean(lambda s, m: e_score(R('w7_deve', f'kitchen_Enonoise_k{k}_id5_m{m}_sd{s}')))
        kn = unit_mean(lambda s, m: k_score(R('w7_deve', f'kitchen_Knonoise_k{k}_id5_m{m}_sd{s}')))
        print(f'  no observation noise, id5: E {np.mean(en):.1f} (with noise {res.get(v0, (float("nan"),))[0]:.1f}), '
              f'K {np.mean(kn):.1f} (with noise {np.mean(k_in):.1f})')
    except (OSError, KeyError, ValueError, IndexError) as ex:
        print(f'  noise-off: incomplete ({ex!r})')


SUBTASKS = ('kettle', 'light_switch', 'microwave', 'slide_cabinet')


def subtasks(run, is_e):
    r = rows(os.path.join(run, 'eval.csv'))[0] if is_e else final_row(os.path.join(run, 'eval.csv'))
    pre = 'overall_subtask_' if is_e else 'evaluation/overall_subtask_'
    return [float(r[pre + t]) for t in SUBTASKS]


def dev_x(args):
    """DEV_X readout (experiments/w7/DEV_E.md, "Next"): is the frozen backbone's z the cap (Kfz), or the IDM's labels (E-all)?"""
    k, seeds, masks = args.k, args.seeds, args.masks
    R = lambda grp, name: os.path.join(ROOT, grp, name)
    where = {  # arm -> (group for id5, group for nokettle5, is_e, name stem)
        'K': ('w7_pilot', 'w7_dev', False, 'K'), 'Kfz': ('w7_devx', 'w7_devx', False, 'Kfz'),
        'E': ('w7_dev', 'w7_dev', True, 'E'), 'PL': ('w7_dev', 'w7_dev', False, 'PL'),
        'Evel': ('w7_devv', 'w7_devv', True, 'Evel'), 'PLvel': ('w7_devv', 'w7_devv', False, 'PLvel')}  # DEV_V: vel reader
    print(f'Kitchen DEV_X (k={k}, backbones {seeds}, masks {masks}); score 0-100; subtask success rates')
    print('  arm   cell        score (per bb)        kettle light micro slide')
    unit = {}
    for arm, (g_in, g_src, is_e, stem) in where.items():
        for cell, grp in (('id5', g_in), ('nokettle5', g_src)):
            try:
                runs = {(s, m): R(grp, f'kitchen_{stem}_k{k}_{cell}_m{m}_sd{s}') for s in seeds for m in masks}
                sc = {key: (e_score(r) if is_e else k_score(r)) for key, r in runs.items()}
                st = np.mean([subtasks(r, is_e) for r in runs.values()], axis=0)
            except (OSError, KeyError, ValueError, IndexError) as ex:
                print(f'  {arm:5s} {cell:10s} incomplete ({ex!r})')
                continue
            unit[arm, cell] = [float(np.mean([sc[s, m] for m in masks])) for s in seeds]
            print(f'  {arm:5s} {cell:10s} {np.mean(unit[arm, cell]):5.1f} ({", ".join(f"{x:.1f}" for x in unit[arm, cell])})'
                  f'   ' + ' '.join(f'{x:5.2f}' for x in st))
    for alt in ('Kfz', 'E', 'PL', 'Evel', 'PLvel'):
        if all((a, c) in unit for a in ('K', alt) for c in ('id5', 'nokettle5')):
            d = [(a - b) - (c - e) for a, b, c, e in zip(unit['K', 'id5'], unit['K', 'nokettle5'],
                                                        unit[alt, 'id5'], unit[alt, 'nokettle5'])]
            print(f'  D vs {alt:4s} {np.mean(d):+6.1f} ({", ".join(f"{x:+.1f}" for x in d)});  {alt}_in - K_in '
                  f'{np.mean(unit[alt, "id5"]) - np.mean(unit["K", "id5"]):+.1f}')
    print('label-rich references (all 603 demos labelled, mask m0):')
    for label, grp, stem, is_e in (('K-all', 'w7_deve', 'K', False), ('E-all (IDM on all labels)', 'w7_devx', 'E', True)):
        try:
            sc = [(e_score if is_e else k_score)(R(grp, f'kitchen_{stem}_k{k}_all_m0_sd{s}')) for s in seeds]
            st = np.mean([subtasks(R(grp, f'kitchen_{stem}_k{k}_all_m0_sd{s}'), is_e) for s in seeds], axis=0)
            print(f'  {label:26s} {np.mean(sc):5.1f} ({", ".join(f"{x:.1f}" for x in sc)})   ' + ' '.join(f'{x:5.2f}' for x in st))
        except (OSError, KeyError, ValueError, IndexError) as ex:
            print(f'  {label}: incomplete ({ex!r})')


def ints(s):
    return [int(x) for x in s.split(',') if x != '']


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['pick_k', 'dev', 'dev_e', 'dev_x'])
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
    elif a.what == 'dev_e':
        a.k = (a.k or [10])[0]
        dev_e(a)
    elif a.what == 'dev_x':
        a.k = (a.k or [10])[0]
        dev_x(a)
    else:
        if not a.k or len(a.k) != 1:
            ap.error('dev needs one --k')
        a.group, a.k = a.group or 'w7_dev', a.k[0]
        dev(a)
