"""Apply the pre-fixed B10k rule to the R3 waypoint test (user, 12-10 01:40; PLAN_2026-12-07.md W5c).

  python experiments/w5c/wp_decide.py [--csv results/w5c/offline_cube_wp.csv,results/w5c/offline_scene_wp.csv]
      [--cell wphigh_10k] [--out results/w5c/b10k_decision.txt]
Rule: the waypoint source becomes B10k if it passes G-bias (§7: in-domain minus source arm R2 of IDM_h on the true
effect, paired by backbone, mean gap at h = 10 >= 0.10 and at h = 1 <= 0.03) on BOTH cube-double and scene; otherwise
R3 option 1 stands (E1 -> antmaze explore + cs, tagged T). Exit 0 on PASS, 3 on fail, 1 on missing data.
"""
import argparse
import csv
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='results/w5c/offline_cube_wp.csv,results/w5c/offline_scene_wp.csv')
    ap.add_argument('--cell', default='wphigh_10k')
    ap.add_argument('--out', default='results/w5c/b10k_decision.txt')
    args = ap.parse_args()
    val = {}
    for path in args.csv.split(','):
        for r in csv.DictReader(open(path)):
            if r['decoder'] == 'IDMtrue' and r['z'] == '-' and r['metric'] == 'arm':
                val[(r['env'], int(r['bb']), r['cell'], int(r['h']))] = float(r['value'])
    envs = sorted({k[0] for k in val})
    lines = [f'B10k decision for {args.cell} ({time.strftime("%Y-%m-%d %H:%M")}), rule fixed by the user 12-10 before '
             'any data: PASS on both envs -> B10k; else R3 option 1', '']
    ok_all = len(envs) == 2
    for env in envs:
        bbs = sorted({k[1] for k in val if k[0] == env})
        gaps = {}
        for h in (1, 10):
            d = [val[(env, bb, 'id10k', h)] - val[(env, bb, args.cell, h)] for bb in bbs
                 if (env, bb, 'id10k', h) in val and (env, bb, args.cell, h) in val]
            gaps[h] = (float(np.mean(d)) if d else float('nan'), len(d))
        ok = gaps[10][1] == 5 and gaps[1][1] == 5 and gaps[10][0] >= 0.10 and gaps[1][0] <= 0.03
        ok_all &= ok
        lines.append(f'{env}: h=10 gap {gaps[10][0]:+.3f} (n={gaps[10][1]}, need >= 0.10), '
                     f'h=1 gap {gaps[1][0]:+.3f} (n={gaps[1][1]}, need <= 0.03) -> {"PASS" if ok else "fail"}')
    if len(envs) != 2:
        lines.append(f'missing data: envs {envs}')
    lines += ['', f'DECISION: {"PASS -> B10k = " + args.cell if ok_all else "fail -> R3 option 1 (E1 -> antmaze explore + cs, T)"}']
    text = '\n'.join(lines) + '\n'
    open(args.out, 'w').write(text)
    print(text)
    sys.exit(0 if ok_all else (1 if len(envs) != 2 else 3))


if __name__ == '__main__':
    main()
