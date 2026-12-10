"""Job file for A10 and the region-hole cells (user 12-10: "launch A10 and region-hole tonight"; PLAN §6 S3 A10 40 runs,
S2-rest region-hole 60 runs).

  python experiments/w5b/make_jobs_a10_hole.py [--code DIR] [--dry] > experiments/w5b/jobs_a10_hole.tsv
  A10          {K, E} x {anoise0p2arm, anoise0p2grip} (m0) x cube-double, scene x dev backbones 0-4 = 40 runs, group s3_a10
  region-hole  {K, E} x {hole25, hole50, hole75} (m0) x cube-double, scene x dev backbones 0-4 = 60 runs, group s2_hole
Label files: experiments/w5b/make_a10_labels.py, experiments/w5b/make_hole_masks.py. Commands are the existing arms'
(experiments/w5c/make_jobs_s2more.py): K as k_rest (50k steps, W1 hold-out, the ES checkpoint also evaluated); E with the
plain IDM (D-GO-4) selected by the D-GO-2 grid on the same label file (checkpoints/effects/idm_sel/<label>/idm_h1_s<bb>.pkl;
a missing one is an error unless --dry). References (id10k, sigma10k at m0) exist: K in s0/k_rest, E in s2_e.
"""
import argparse
import os
import sys

ENVS = {'cubedouble': 'cube-double-play-v0', 'sceneplay': 'scene-play-v0'}
DATA = os.path.expanduser('~/.ogbench/data')
CELLS = [('a10arm', 'anoise0p2arm', 's3_a10'), ('a10grip', 'anoise0p2grip', 's3_a10'),
         ('hole25', 'hole25', 's2_hole'), ('hole50', 'hole50', 's2_hole'), ('hole75', 'hole75', 's2_hole')]


def label(env, tag):
    return f'{env}-100k-{tag}-n10000-random-m0.npz'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', default='logs/w5b/code')
    ap.add_argument('--dry', action='store_true', help='skip the IDM existence check (before the grid has run)')
    args = ap.parse_args()
    c = args.code
    rows = []
    for short, env in ENVS.items():
        for cell, tag, group in CELLS:
            lab = label(env, tag)
            if not os.path.exists(os.path.join(DATA, lab)):
                sys.exit(f'missing label file {lab}')
            for bb in range(5):
                bbdir = f'checkpoints/{env}__clean__qsia__sd{bb}'
                name = f'{short}_{{arm}}_{cell}_m0_sd{bb}'
                common = (f'--restore_path={bbdir} --restore_epoch=900000 --seed={bb} --offline_steps=50000 '
                          f'--eval_steps=50000 --eval_episodes=50 --video_episodes=0 --eval_workers=12 --require_gpu=True '
                          f'--save_agent=False --val_frac=0.1 --val_seed=0 --run_group={group}')
                rows.append((name.format(arm='K'), 36,
                             f'python {c}/main_finetune.py --env_name={env} --train_dataset={lab} '
                             f'--agent={c}/agents/qsia.py --agent.subgoal_steps=10 '
                             f'--trainable_modules=low_actor_flow,intention_rep,state_rep {common} '
                             f'--exp_name={name.format(arm="K")}'))
                idm = f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h1_s{bb}.pkl'
                if not args.dry and not os.path.exists(idm):
                    sys.exit(f'missing {idm} (the IDM grid and select_idm run first in a10_hole_chain.sh)')
                rows.append((name.format(arm='E'), 12,
                             f'python {c}/main_effects.py --env_name={env} --restore_path={bbdir} --train_dataset={lab} '
                             f'--seed={bb} --gripper=idm --eval_episodes=50 --eval_workers=12 --run_group={group} '
                             f'--exp_name={name.format(arm="E")} --require_gpu=True'))
    for name, mem, cmd in rows:
        print(f'{name}\t{mem}\t{cmd}')
    print(f'{len(rows)} jobs', file=sys.stderr)


if __name__ == '__main__':
    main()
