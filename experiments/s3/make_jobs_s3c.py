"""S3 part c: A7 and A1 (PLAN_2026-12-07 §4 "True vs F-predicted next effect for IDM training"; run ahead of the plan
dates, user 12-10). Design fixed 12-10 before any A7/A1 run.

  python experiments/s3/make_jobs_s3c.py --idm_cmds [--code DIR]   -> one train_effects.py command per line (50 IDMs)
  python experiments/s3/make_jobs_s3c.py [--code DIR] > experiments/s3/jobs_s3c.tsv   -> the E runs (50)
A7  IDM trained on the true next effect plus c x a bootstrap F_e residual, c in {0.5, 1}: residual vectors
    (e_{t+1} - e_t) - F_e,1(psi, e_t, z) on the target val split (no actions), drawn uniformly per row, fresh every training
    batch; the held-out selection set gets one fixed draw (seed + 1000). Cells {id10k, noisy10k} (m0) x cube-double, scene
    x dev backbones 0-4 = 40 runs, group s3_a7.
A1  IDM trained on F_e's predicted next effect F_e,1(psi, e_t, z_hindsight) instead of the true one (z from the label
    file's own trajectory, as F_e was trained), on target-support states only: id10k (m0) x 2 envs x 5 = 10 runs, s3_a1.
Both: the IDM serving backbone b uses that backbone's h = 1 F_e and seed b, and the configuration (hidden widths, 40k
steps) that the D-GO-2 selection chose for the clean IDM of the same label file and seed (read from the idm_sel link),
so only the input changes. E is run as the method (plain IDM gripper, h = 1) with --idm pointing at the variant file.
"""
import argparse
import os
import pickle
import re
import sys

ENVS = {'cubedouble': 'cube-double-play-v0', 'sceneplay': 'scene-play-v0'}
DATA = os.path.expanduser('~/.ogbench/data')
VAR_ROOT = 'checkpoints/effects/idm_var'
SPECS = [('A7x0p5', 'a7', 0.5, ('id10k', 'noisy10k'), 's3_a7'), ('A7x1', 'a7', 1.0, ('id10k', 'noisy10k'), 's3_a7'),
         ('A1', 'a1', 1.0, ('id10k',), 's3_a1')]


def label(env, cell):
    return {'id10k': f'{env}-100k-n10000-random-m0.npz',
            'noisy10k': f'{env.replace("play", "noisy")}-100k-n10000-random-m0.npz'}[cell]


def need(p):
    if not os.path.exists(p):
        sys.exit(f'missing {p}')
    return p


def selected_config(lab, bb):
    link = need(f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h1_s{bb}.pkl')
    cfg = os.path.basename(os.path.dirname(os.path.dirname(os.path.realpath(link))))
    widths = re.fullmatch(r'c([\dx]+)', cfg).group(1).replace('x', ',')
    with open(link, 'rb') as f:
        steps = int(pickle.load(f)['final_step'])
    return widths, steps


def variant_path(lab, var, scale, bb):
    tag = '__a1' if var == 'a1' else f'__a7x{scale:g}'.replace('.', 'p')
    return f'{VAR_ROOT}/{lab[:-4]}{tag}/idm_h1_s{bb}.pkl'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', default='logs/s3/code_s3c')
    ap.add_argument('--idm_cmds', action='store_true')
    args = ap.parse_args()
    c = args.code
    rows = []
    for short, env in ENVS.items():
        for name_tag, var, scale, cells, group in SPECS:
            for cell in cells:
                lab = label(env, cell)
                need(os.path.join(DATA, lab))
                for bb in range(5):
                    fe = need(f'checkpoints/effects/fe/{env}__clean__qsia__sd{bb}/fe_h1.pkl')
                    if args.idm_cmds:
                        widths, steps = selected_config(lab, bb)
                        rows.append(f'python {c}/train_effects.py idm --env_name={env} --train_dataset={lab} --h=1 '
                                    f'--seed={bb} --hidden={widths} --steps={steps} --variant={var} --noise_scale={scale:g} '
                                    f'--fe_blob={fe} --out_dir={VAR_ROOT}')
                        continue
                    idm = need(variant_path(lab, var, scale, bb))
                    bbdir = f'checkpoints/{env}__clean__qsia__sd{bb}'
                    name = f'{short}_E{name_tag}_{cell}_m0_sd{bb}'
                    rows.append(f'{name}\t12\tpython {c}/main_effects.py --env_name={env} --restore_path={bbdir} '
                                f'--train_dataset={lab} --seed={bb} --h=1 --idm={idm} --gripper=idm --eval_episodes=50 '
                                f'--eval_workers=12 --run_group={group} --exp_name={name} --require_gpu=True')
    print('\n'.join(rows))
    print(f'{len(rows)} {"IDM commands" if args.idm_cmds else "jobs"}', file=sys.stderr)


if __name__ == '__main__':
    main()
