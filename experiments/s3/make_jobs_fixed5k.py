"""Job file for the S3 fixed-5k robustness row (PLAN_2026-12-07 §3 "one row runs every method at a common fixed 5k-step
budget"; cells decided by the user 12-11, "go with your recommendation").

  python experiments/s3/make_jobs_fixed5k.py [--code DIR] > experiments/s3/jobs_fixed5k.tsv
  {K, PL} trained for exactly 5,000 steps and evaluated at step 5,000 only (no early-stopped checkpoint)
  x {id10k, noisy10k} (m0) x cube-double, scene x dev backbones 0-4 = 40 runs, group s3_fixed5k.
  Commands are the S2 K and PL-union arms (experiments/w5c/make_jobs_s2more.py) with --offline_steps=5000
  --eval_steps=5000 --eval_selected=False. E has no policy training steps; its S2 runs (s2_e) are reused.
"""
import argparse
import os
import sys

ENVS = {'cubedouble': 'cube-double-play-v0', 'sceneplay': 'scene-play-v0'}
DATA = os.path.expanduser('~/.ogbench/data')
STEPS = 5000


def label(env, cell):
    return {'id10k': f'{env}-100k-n10000-random-m0.npz',
            'noisy10k': f'{env.replace("play", "noisy")}-100k-n10000-random-m0.npz'}[cell]


def need(p):
    if not os.path.exists(p):
        sys.exit(f'missing {p}')
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', default='logs/s3/code_fixed5k')
    args = ap.parse_args()
    c = args.code
    rows = []
    for short, env in ENVS.items():
        for cell in ('id10k', 'noisy10k'):
            lab = label(env, cell)
            need(os.path.join(DATA, lab))
            for bb in range(5):
                bbdir = need(f'checkpoints/{env}__clean__qsia__sd{bb}')
                k_args = (f'python {c}/main_finetune.py --env_name={env} --train_dataset={lab} --agent={c}/agents/qsia.py '
                          f'--agent.subgoal_steps=10 --trainable_modules=low_actor_flow,intention_rep,state_rep '
                          f'--restore_path={bbdir} --restore_epoch=900000 --seed={bb} --offline_steps={STEPS} '
                          f'--eval_steps={STEPS} --eval_selected=False --eval_episodes=50 --video_episodes=0 '
                          f'--eval_workers=12 --require_gpu=True --save_agent=False --val_frac=0.1 --val_seed=0 '
                          f'--run_group=s3_fixed5k')
                name = f'{short}_K5k_{cell}_m0_sd{bb}'
                rows.append((name, 36, f'{k_args} --exp_name={name}'))
                idm = need(f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h1_s{bb}.pkl')
                name = f'{short}_PL5k_{cell}_m0_sd{bb}'
                rows.append((name, 36, f'{k_args} --pl_idm={idm} --pl_mode=union --exp_name={name}'))
    for name, mem, cmd in rows:
        print(f'{name}\t{mem}\t{cmd}')
    print(f'{len(rows)} jobs', file=sys.stderr)


if __name__ == '__main__':
    main()
