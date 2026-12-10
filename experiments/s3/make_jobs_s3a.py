"""Job file for S3 part a: E-h and PL-pseudo (PLAN_2026-12-07 §6 S3 controls; run ahead of the plan dates, user 12-10).

  python experiments/s3/make_jobs_s3a.py [--code DIR] > experiments/s3/jobs_s3a.tsv
  E-h        E with IDM_h(e_t, e_t + F_e,h(psi, e_t, z)), h in {2, 5, 10} x {id10k, noisy10k} (m0) x cube-double, scene x dev
             backbones 0-4 = 60 runs, group s3_eh. h = 1 is the method (s2_e). The IDM_h files come from the D-GO-2 selection
             of the same label file (checkpoints/effects/idm_sel/<label>/idm_h<h>_s<bb>.pkl), F_e,h from
             checkpoints/effects/fe/<backbone>/fe_h<h>.pkl.
             PLAN §2 designed E-h on {id10k, B10k}; there is no B cell (G-bias failed, R3). id10k is the registered half;
             noisy10k is run as a candidate for the second cell, which the user chooses at G1-final.
  PL-pseudo  QSIA-PL with --pl_mode=pseudo (pseudo-labels only on the 900k target, VPT style) x {id10k, noisy10k} (m0)
             x cube-double, scene x dev backbones 0-4 = 20 runs, group s3_plpseudo. Command as PL union
             (experiments/w5c/make_jobs_s2more.py) except the mode.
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
    ap.add_argument('--code', default='logs/s3/code_s3a')
    args = ap.parse_args()
    c = args.code
    rows = []
    for short, env in ENVS.items():
        for cell in ('id10k', 'noisy10k'):
            lab = label(env, cell)
            need(os.path.join(DATA, lab))
            for bb in range(5):
                bbdir = f'checkpoints/{env}__clean__qsia__sd{bb}'
                for h in (2, 5, 10):
                    need(f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h{h}_s{bb}.pkl')
                    need(f'checkpoints/effects/fe/{env}__clean__qsia__sd{bb}/fe_h{h}.pkl')
                    name = f'{short}_Eh{h}_{cell}_m0_sd{bb}'
                    rows.append((name, 12,
                                 f'python {c}/main_effects.py --env_name={env} --restore_path={bbdir} --train_dataset={lab} '
                                 f'--seed={bb} --h={h} --gripper=idm --eval_episodes=50 --eval_workers=12 '
                                 f'--run_group=s3_eh --exp_name={name} --require_gpu=True'))
                idm = need(f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h1_s{bb}.pkl')
                name = f'{short}_PLpseudo_{cell}_m0_sd{bb}'
                rows.append((name, 36,
                             f'python {c}/main_finetune.py --env_name={env} --train_dataset={lab} --agent={c}/agents/qsia.py '
                             f'--agent.subgoal_steps=10 --trainable_modules=low_actor_flow,intention_rep,state_rep '
                             f'--restore_path={bbdir} --restore_epoch=900000 --seed={bb} --offline_steps=50000 '
                             f'--eval_steps=50000 --eval_episodes=50 --video_episodes=0 --eval_workers=12 --require_gpu=True '
                             f'--save_agent=False --val_frac=0.1 --val_seed=0 --run_group=s3_plpseudo '
                             f'--eval_selected=False --pl_idm={idm} --pl_mode=pseudo --exp_name={name}'))
    for name, mem, cmd in rows:
        print(f'{name}\t{mem}\t{cmd}')
    print(f'{len(rows)} jobs', file=sys.stderr)


if __name__ == '__main__':
    main()
