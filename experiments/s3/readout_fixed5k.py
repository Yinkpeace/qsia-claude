"""Readout of the S3 fixed-5k robustness row (experiments/s3/fixed5k_chain.sh).

  python experiments/s3/readout_fixed5k.py [--out results/fixed5k_readout.txt]

Success is in points, mean +- 95% t over dev backbones 0-4 (mask m0). Differences are paired by backbone
(pos = backbones > 0).
- K5k and PL5k: trained 5,000 steps and evaluated at 5,000 (s3_fixed5k).
- K and PL at 50k: the protocol checkpoint (s0/k_rest, s2_pl).
- E: s2_e. E has no policy training steps.
- K@5k in S0: the 5k evaluation inside S0's 50k K run (cross-check only; S0 has id10k and noisy10k).
- gap = in - src (id10k - noisy10k).
- D = K gap - E gap; D_PL = K gap - PL gap.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w5c'))
from readout_bias import ROOT, ci, one, success  # noqa: E402

ENVS = ('cubedouble', 'sceneplay')
CELLS = ('id10k', 'noisy10k')


def at_step(run, step):
    if run is None or not os.path.exists(os.path.join(run, 'eval.csv')):
        return None
    v = [float(r['evaluation/overall_success']) for r in csv.DictReader(open(os.path.join(run, 'eval.csv')))
         if int(float(r['step'])) == step]
    return v[-1] * 100 if v else None


def get(short, arm, cell, bb):
    if arm in ('K5k', 'PL5k'):
        return at_step(one(f'{ROOT}/s3_fixed5k/{short}_{arm}_{cell}_m0_sd{bb}'), 5000)
    if arm == 'K@5k(S0)':
        return at_step(one(f'{ROOT}/s0/{short}_K_{cell}_m0_sd{bb}'), 5000)
    groups = {'K': ('s0', 'k_rest'), 'PL': ('s2_pl',), 'E': ('s2_e',)}[arm]
    for g in groups:
        r = one(f'{ROOT}/{g}/{short}_{arm}_{cell}_m0_sd{bb}')
        if r:
            return success(r)
    return None


def diff(a, b):
    return [x - y if x is not None and y is not None else None for x, y in zip(a, b)]


def pos(x):
    return f'{sum(1 for y in x if y is not None and y > 0)}/{sum(1 for y in x if y is not None)}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    L = [__doc__.split('\n\n', 1)[1].strip(), '']
    arms = ('K5k', 'PL5k', 'E', 'K', 'PL', 'K@5k(S0)')
    for short in ENVS:
        v = {(a, c): [get(short, a, c, b) for b in range(5)] for a in arms for c in CELLS}
        L.append(short)
        L.append(f'  {"arm":10s} ' + '  '.join(f'{c:>14s}' for c in CELLS) + f'  {"gap (in - src)":>20s}')
        for a in arms:
            g = diff(v[(a, 'id10k')], v[(a, 'noisy10k')])
            L.append(f'  {a:10s} ' + '  '.join(ci(v[(a, c)]) for c in CELLS) + f'  {ci(g)} {pos(g)}')
        gk5, gpl5, ge = (diff(v[(a, 'id10k')], v[(a, 'noisy10k')]) for a in ('K5k', 'PL5k', 'E'))
        gk, gpl = (diff(v[(a, 'id10k')], v[(a, 'noisy10k')]) for a in ('K', 'PL'))
        L.append(f'  D at 5k    (K5k gap - E gap)    {ci(diff(gk5, ge))} {pos(diff(gk5, ge))}')
        L.append(f'  D at 50k   (K gap - E gap)      {ci(diff(gk, ge))} {pos(diff(gk, ge))}')
        L.append(f'  D_PL at 5k (K5k gap - PL5k gap) {ci(diff(gk5, gpl5))} {pos(diff(gk5, gpl5))}')
        L.append(f'  D_PL 50k   (K gap - PL gap)     {ci(diff(gk, gpl))} {pos(diff(gk, gpl))}')
        L.append(f'  E_in - K5k_in                   {ci(diff(v[("E", "id10k")], v[("K5k", "id10k")]))}')
        L.append(f'  PL5k - E at the source          {ci(diff(v[("PL5k", "noisy10k")], v[("E", "noisy10k")]))} '
                 f'{pos(diff(v[("PL5k", "noisy10k")], v[("E", "noisy10k")]))}')
        L.append(f'  K5k - K@5k(S0), both cells      '
                 f'{ci(diff(v[("K5k", "id10k")] + v[("K5k", "noisy10k")], v[("K@5k(S0)", "id10k")] + v[("K@5k(S0)", "noisy10k")]))}')
        L.append('')
    text = '\n'.join(L)
    print(text)
    if args.out:
        open(args.out, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
