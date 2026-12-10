"""Readout of A10 and the region-hole cells (experiments/w5b/a10_hole_chain.sh).

  python experiments/w5b/readout_a10_hole.py [--out results/a10_hole_readout.txt]
Success in points at the protocol checkpoint (50k), dev backbones 0-4, mask m0, mean +- 95% t over backbones; differences
paired by backbone (pos = backbones > 0). References at m0: id10k (K s0/k_rest, E s2_e), sigma10k (same groups).
A10 (PLAN §2 C4 aliasing)
  loss_x = id10k - x for x in {arm-only, gripper-only, sigma10k (both)}, per arm (K, E).
  gripper share = mean loss_grip / (mean loss_arm + mean loss_grip) (ratio of means; PLAN §4: a gated gripper fallback
  is considered only if A10 puts >= 50% of E's residual loss on the gripper). Additivity: loss_sig - (loss_arm + loss_grip).
Region-hole (PLAN §2 C4 coverage)
  drop_d = id10k - hole_d per arm; E drop - K drop (positive: E loses more to the hole).
  Per-task: within each backbone, regress the per-task drop (5 tasks x 3 doses) on the task's hole exposure
  (results/w5b/task_exposure.json, fixed before the runs); slope in points per unit exposure, per arm and E - K.
  The plan's pass reading: E's drop grows with dose and concentrates on exposed tasks; K's does not depend on the hole.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w5c'))
from readout_bias import ROOT, ci, one, success  # noqa: E402

ENVS = {'cubedouble': 'cube-double-play-v0', 'sceneplay': 'scene-play-v0'}
DOSES = (25, 50, 75)


def run(short, arm, cell, bb):
    if cell in ('id10k', 'sig10k'):
        groups = ('s0', 'k_rest') if arm == 'K' else ('s2_e',)
    elif cell.startswith('a10'):
        groups = ('s3_a10',)
    else:
        groups = ('s2_hole',)
    for g in groups:
        r = one(f'{ROOT}/{g}/{short}_{arm}_{cell}_m0_sd{bb}')
        if r:
            return r
    return None


def task_success(r):
    """Per-task success (points) at the protocol checkpoint, keyed by OGBench task name."""
    if r is None or not os.path.exists(os.path.join(r, 'eval.csv')):
        return None
    rows = list(csv.DictReader(open(os.path.join(r, 'eval.csv'))))
    if not rows:
        return None
    if 'evaluation/overall_success' in rows[0]:
        rows = [x for x in rows if int(float(x['step'])) == 50000]
        pre = 'evaluation/'
    else:
        rows = [x for x in rows if x.get('gripper') == 'idm']
        pre = ''
    if not rows:
        return None
    row = rows[-1]
    return {k[len(pre):-len('_success')]: float(v) * 100 for k, v in row.items()
            if k.startswith(pre + 'task') and k.endswith('_success')}


def pos(x):
    return f'{sum(1 for y in x if y is not None and y > 0)}/{sum(1 for y in x if y is not None)}'


def diff(a, b):
    return [x - y if x is not None and y is not None else None for x, y in zip(a, b)]


def mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/a10_hole_readout.txt')
    args = ap.parse_args()
    exposure = json.load(open('results/w5b/task_exposure.json'))
    bbs = range(5)
    L = ['A10 and region-hole, protocol checkpoint 50k, dev backbones 0-4, mask m0 (informational)',
         'success in points, mean +- 95% t over backbones; differences paired by backbone (pos = backbones > 0)', '']
    for short, env in ENVS.items():
        v = {(a, c): [success(run(short, a, c, b)) for b in bbs]
             for a in ('K', 'E') for c in ('id10k', 'sig10k', 'a10arm', 'a10grip') + tuple(f'hole{d}' for d in DOSES)}
        L.append(f'{short}')
        L.append('  A10: success                       K              E')
        for c, lab in (('id10k', 'id10k (clean)'), ('a10arm', 'arm-only sigma 0.2'), ('a10grip', 'gripper-only sigma 0.2'),
                       ('sig10k', 'sigma10k (both)')):
            L.append(f'    {lab:30s} {ci(v[("K", c)])} {ci(v[("E", c)])}')
        L.append('  A10: loss vs id10k                 K                    E                    E - K')
        loss = {}
        for c, lab in (('a10arm', 'arm-only'), ('a10grip', 'gripper-only'), ('sig10k', 'both')):
            for a in ('K', 'E'):
                loss[(a, c)] = diff(v[(a, 'id10k')], v[(a, c)])
            ek = diff(loss[('E', c)], loss[('K', c)])
            L.append(f'    {lab:30s} {ci(loss[("K", c)])} {pos(loss[("K", c)]):5s} {ci(loss[("E", c)])} '
                     f'{pos(loss[("E", c)]):5s} {ci(ek)} {pos(ek)}')
        for a in ('K', 'E'):
            la, lg, ls = mean(loss[(a, 'a10arm')]), mean(loss[(a, 'a10grip')]), mean(loss[(a, 'sig10k')])
            share = lg / (la + lg) if (la + lg) > 0 else float('nan')
            L.append(f'    {a}: gripper share {share:.2f} (arm {la:.1f}, gripper {lg:.1f}); '
                     f'both - (arm + gripper) = {ls - la - lg:+.1f}')
        L.append('  region-hole: success               K              E              K drop               E drop'
                 '               E drop - K drop')
        L.append(f'    {"id10k":30s} {ci(v[("K", "id10k")])} {ci(v[("E", "id10k")])}')
        for d in DOSES:
            c = f'hole{d}'
            kd, ed = diff(v[('K', 'id10k')], v[('K', c)]), diff(v[('E', 'id10k')], v[('E', c)])
            x = diff(ed, kd)
            L.append(f'    {c:30s} {ci(v[("K", c)])} {ci(v[("E", c)])} {ci(kd)} {pos(kd):5s} {ci(ed)} {pos(ed):5s} '
                     f'{ci(x)} {pos(x)}')
        # per-task drop vs exposure, slope within backbone
        ex = exposure[env]
        tasks = list(ex)
        slopes = {}
        for a in ('K', 'E'):
            s = []
            for b in bbs:
                ref = task_success(run(short, a, 'id10k', b))
                xs, ys = [], []
                for d in DOSES:
                    t = task_success(run(short, a, f'hole{d}', b))
                    if ref is None or t is None:
                        continue
                    for task in tasks:
                        xs.append(ex[task]['exposure'][str(d)])
                        ys.append(ref[task] - t[task])
                s.append(float(np.polyfit(xs, ys, 1)[0]) if len(set(xs)) > 1 else None)
            slopes[a] = s
        L.append('  region-hole per task: slope of drop on exposure (pts per unit exposure), within backbone')
        L.append(f'    K {ci(slopes["K"])} {pos(slopes["K"])}   E {ci(slopes["E"])} {pos(slopes["E"])}   '
                 f'E - K {ci(diff(slopes["E"], slopes["K"]))} {pos(diff(slopes["E"], slopes["K"]))}')
        L.append('    per-task drop (mean over backbones), K / E, by dose; exposure in brackets')
        for task in tasks:
            parts = []
            for d in DOSES:
                dk = mean([(lambda r, t: r[task] - t[task] if r and t else None)(task_success(run(short, 'K', 'id10k', b)),
                                                                              task_success(run(short, 'K', f'hole{d}', b)))
                           for b in bbs])
                de = mean([(lambda r, t: r[task] - t[task] if r and t else None)(task_success(run(short, 'E', 'id10k', b)),
                                                                              task_success(run(short, 'E', f'hole{d}', b)))
                           for b in bbs])
                parts.append(f'hole{d} [{ex[task]["exposure"][str(d)]:.2f}] {dk:+6.1f} / {de:+6.1f}')
            L.append(f'      {task:24s} ' + '   '.join(parts))
        L.append('')
    text = '\n'.join(L)
    open(args.out, 'w').write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
