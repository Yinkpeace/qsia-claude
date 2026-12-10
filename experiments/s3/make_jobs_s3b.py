"""Job file for S3 part b: A6 E-full (PLAN_2026-12-07 §4 "E-psi / E-full", §2 C4 coverage contrast; run ahead of the
plan dates, user 12-10).

  python experiments/s3/make_jobs_s3b.py [--code DIR] > experiments/s3/jobs_s3b.tsv
  E-full   E with F_e and the IDM on the full state observation (utils.effects space='full') instead of the robot effect,
           h = 1, x {id10k, noisy10k} (m0) x cube-double, scene x dev backbones 0-4 = 20 runs, group s3_efull.
           F_e: checkpoints/effects/fe/<backbone>__full/fe_h1.pkl (train_effects.py fe --space=full, defaults as W2a).
           IDM: the D-GO-2 grid with --space=full on the same label file, selected by select_idm.py
           (checkpoints/effects/idm_sel/<label>__full/idm_h1_s<bb>.pkl). agents/qsia_e.py takes the effect dims from F_e
           and checks the IDM's, so no other code changes.
The plan lists A6 as 10 runs (one cell); both cells are run so that E-full has its own in-domain reference and gap
(PLAN's D needs both), 10 runs over the plan count.
"""
import argparse
import os
import sys

ENVS = {'cubedouble': 'cube-double-play-v0', 'sceneplay': 'scene-play-v0'}
DATA = os.path.expanduser('~/.ogbench/data')


def label(env, cell):
    return {'id10k': f'{env}-100k-n10000-random-m0.npz',
            'noisy10k': f'{env.replace("play", "noisy")}-100k-n10000-random-m0.npz'}[cell]


def need(p):
    if not os.path.exists(p):
        sys.exit(f'missing {p}')
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', default='logs/s3/code_s3b')
    args = ap.parse_args()
    c = args.code
    rows = []
    for short, env in ENVS.items():
        for cell in ('id10k', 'noisy10k'):
            lab = label(env, cell)
            need(os.path.join(DATA, lab))
            for bb in range(5):
                bbdir = f'checkpoints/{env}__clean__qsia__sd{bb}'
                fe = need(f'checkpoints/effects/fe/{env}__clean__qsia__sd{bb}__full/fe_h1.pkl')
                idm = need(f'checkpoints/effects/idm_sel/{lab[:-4]}__full/idm_h1_s{bb}.pkl')
                name = f'{short}_Efull_{cell}_m0_sd{bb}'
                rows.append((name, 12,
                             f'python {c}/main_effects.py --env_name={env} --restore_path={bbdir} --train_dataset={lab} '
                             f'--seed={bb} --h=1 --fe={fe} --idm={idm} --gripper=idm --eval_episodes=50 --eval_workers=12 '
                             f'--run_group=s3_efull --exp_name={name} --require_gpu=True'))
    for name, mem, cmd in rows:
        print(f'{name}\t{mem}\t{cmd}')
    print(f'{len(rows)} jobs', file=sys.stderr)


if __name__ == '__main__':
    main()
