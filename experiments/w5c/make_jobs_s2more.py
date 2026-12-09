"""Job file for the Thursday 12-10 chain (experiments/w5c/thu_chain.sh): S2-rest mask-b, plus the R3 waypoint cell if
it passed G-bias.

  python experiments/w5c/make_jobs_s2more.py [--wp] [--code DIR] > experiments/w5c/jobs_s2more.tsv
  mask-b  {K, E, PL} x {id10k, noisy10k} with the second dev mask (m1) x cube-double, scene x dev backbones 0-4
          = 60 runs, group s2_maskb (PLAN §6 S2-rest; masks m0/m1 are dev, m2/m3 confirmatory)
  --wp    {K, E, PL} x wphigh_10k (m0) x cube-double, scene x dev backbones 0-4 = 30 runs, group s2_wp; only when the
          waypoint source passed G-bias on both envs (user rule 12-10: it then becomes B10k)
Commands are the existing arms' (as experiments/w5c/make_jobs_bias.py): K as k_rest (50k steps, W1 hold-out, the ES
checkpoint also evaluated); PL union with the selected IDM of the same label file, final checkpoint; E with the plain
IDM (the method, D-GO-4). E and PL need checkpoints/effects/idm_sel/<label>/idm_h1_s<bb>.pkl: a missing one is an error.
"""
import argparse
import os
import sys

ENVS = {'cubedouble': ('cube-double-play-v0', 'cube-double'), 'sceneplay': ('scene-play-v0', 'scene')}
DATA = os.path.expanduser('~/.ogbench/data')


def label(env, fam, cell, mask):
    if cell == 'id10k':
        return f'{env}-100k-n10000-random-m{mask}.npz'
    if cell == 'noisy10k':
        return f'{env.replace("play", "noisy")}-100k-n10000-random-m{mask}.npz'
    if cell == 'wphigh_10k':
        return f'{fam}-wphigh-v0-100k-n10000-random-m{mask}.npz'
    raise ValueError(cell)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', default='logs/w5c/code_thu')
    ap.add_argument('--wp', action='store_true', help='add the waypoint cell (only if it passed G-bias)')
    args = ap.parse_args()
    c = args.code
    specs = [('id10k', 1, 's2_maskb'), ('noisy10k', 1, 's2_maskb')]
    if args.wp:
        specs.append(('wphigh_10k', 0, 's2_wp'))
    rows = []
    for short, (env, fam) in ENVS.items():
        for cell, mask, group in specs:
            lab = label(env, fam, cell, mask)
            if not os.path.exists(os.path.join(DATA, lab)):
                sys.exit(f'missing label file {lab}')
            for bb in range(5):
                bbdir = f'checkpoints/{env}__clean__qsia__sd{bb}'
                name = f'{short}_{{arm}}_{cell}_m{mask}_sd{bb}'
                common = (f'--restore_path={bbdir} --restore_epoch=900000 --seed={bb} --offline_steps=50000 '
                          f'--eval_steps=50000 --eval_episodes=50 --video_episodes=0 --eval_workers=12 --require_gpu=True '
                          f'--save_agent=False --val_frac=0.1 --val_seed=0 --run_group={group}')
                k_args = (f'python {c}/main_finetune.py --env_name={env} --train_dataset={lab} --agent={c}/agents/qsia.py '
                          f'--agent.subgoal_steps=10 --trainable_modules=low_actor_flow,intention_rep,state_rep {common}')
                rows.append((name.format(arm='K'), 36, f'{k_args} --exp_name={name.format(arm="K")}'))
                idm = f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h1_s{bb}.pkl'
                if not os.path.exists(idm):
                    sys.exit(f'missing {idm} (the IDM grid and select_idm run first in thu_chain.sh)')
                rows.append((name.format(arm='PL'), 36,
                             f'{k_args} --eval_selected=False --pl_idm={idm} --pl_mode=union '
                             f'--exp_name={name.format(arm="PL")}'))
                rows.append((name.format(arm='E'), 12,
                             f'python {c}/main_effects.py --env_name={env} --restore_path={bbdir} --train_dataset={lab} '
                             f'--seed={bb} --gripper=idm --eval_episodes=50 --eval_workers=12 --run_group={group} '
                             f'--exp_name={name.format(arm="E")} --require_gpu=True'))
    for name, mem, cmd in rows:
        print(f'{name}\t{mem}\t{cmd}')
    print(f'{len(rows)} jobs', file=sys.stderr)


if __name__ == '__main__':
    main()
