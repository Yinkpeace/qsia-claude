"""Readout of the arm/gripper swap on scene noisy10k (experiments/w2b/swap_queue.sh; user 12-09).

  python experiments/w2b/readout_swap.py [--out results/e_swap.txt]
Four E cells per dev backbone, all with the same evaluation seeds (= backbone):
  NN  noisy-source IDM for arm and gripper   W2b pilot, s2_e/sceneplay_E_noisy10k_m0_sd<bb>, rule idm
  NI  noisy arm + in-domain (id10k) gripper  swap_e, rule idm2
  IN  in-domain arm + noisy gripper          swap_e, rule idm2
  II  in-domain IDM for both                 W2b pilot, s2_e/sceneplay_E_id10k_m0_sd<bb>, rule idm
2x2 decomposition of the loss L = II - NN (success points): arm main effect ((IN - NN) + (II - NI)) / 2, gripper main
effect ((NI - NN) + (II - IN)) / 2 (they sum to L), interaction II - IN - NI + NN. The gripper share is
gripper main / L, as the ratio of the backbone means. PLAN §4: a gated gripper fallback is considered only if the
gripper accounts for >= 50% of E's loss.
"""
import argparse
import csv
import os

import numpy as np

ROOT = 'exp/offlinerl-finetune'
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return f'{x.mean():6.1f}        ' if len(x) else '   n/a        '
    return f'{x.mean():6.1f} +- {T975.get(len(x) - 1, 2.0) * x.std(ddof=1) / np.sqrt(len(x)):4.1f}'


def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/e_swap.txt')
    args = ap.parse_args()
    cells = {c: {} for c in ('NN', 'NI', 'IN', 'II')}
    for bb in range(5):
        for cell, run in (('NN', 'noisy10k'), ('II', 'id10k')):
            r = [x for x in rows(f'{ROOT}/s2_e/sceneplay_E_{run}_m0_sd{bb}/eval.csv') if x['gripper'] == 'idm']
            if r:
                cells[cell][bb] = r[0]
        for r in rows(f'{ROOT}/swap_e/sceneplay_Eswap_noisy10k_m0_sd{bb}/eval.csv'):
            if r['gripper'] == 'idm2':
                cells['NI' if 'scene-noisy' in r['idm'] else 'IN'][bb] = r
    bbs = sorted(set.intersection(*(set(v) for v in cells.values())))
    get = lambda c, k: np.array([float(cells[c][b][k]) for b in bbs])
    s = {c: get(c, 'overall_success') * 100 for c in cells}

    lines = [f'Arm/gripper swap, scene noisy10k, dev backbones {bbs} (success in points, mean +- 95% t)', '',
             f'{"cell":4s} {"arm IDM":9s} {"gripper IDM":11s}  {"success":14s}  tracking  |gripper a|  per backbone']
    names = dict(NN=('noisy', 'noisy'), NI=('noisy', 'in-domain'), IN=('in-domain', 'noisy'), II=('in-domain', 'in-domain'))
    for c in ('NN', 'NI', 'IN', 'II'):
        lines.append(f'{c:4s} {names[c][0]:9s} {names[c][1]:11s}  {ci(s[c])}  {get(c, "effect/track_smse").mean():8.3f}  '
                     f'{get(c, "action/gripper_abs").mean():10.3f}  ' + ' '.join(f'{v:5.1f}' for v in s[c]))
    loss = s['II'] - s['NN']
    arm = ((s['IN'] - s['NN']) + (s['II'] - s['NI'])) / 2
    grip = ((s['NI'] - s['NN']) + (s['II'] - s['IN'])) / 2
    inter = s['II'] - s['IN'] - s['NI'] + s['NN']
    lines += ['', f'loss L = II - NN          {ci(loss)}',
              f'arm main effect           {ci(arm)}',
              f'gripper main effect       {ci(grip)}',
              f'interaction               {ci(inter)}',
              f'gripper share of L        {grip.mean() / loss.mean():.2f} (ratio of means; PLAN §4 threshold 0.50)',
              f'  from the noisy arm:     NI - NN = {ci(s["NI"] - s["NN"])}',
              f'  from the in-domain arm: II - IN = {ci(s["II"] - s["IN"])}']
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    open(args.out, 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
