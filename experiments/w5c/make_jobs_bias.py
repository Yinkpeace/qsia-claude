"""Job file for S2-bias (PLAN_2026-12-07.md §6): {K, E, PL} x {gain2p5_10k, gain10_10k} x cube-double, scene x dev
backbones 0-4 = 60 runs, group s2_bias.

  python experiments/w5c/make_jobs_bias.py [--code logs/w5c/code_bias] > experiments/w5c/jobs_bias.tsv
Commands are the existing arms' with the gain label file (<fam>-gain<g>-v0-100k-n10000-random-m0.npz, W5c):
  K   experiments/s0/make_jobs_k_rest.sh (50k steps, W1 hold-out; the ES checkpoint is also evaluated, as in the K arms)
  E   experiments/w2b/make_jobs_e.py with the plain IDM only (the method, D-GO-4); IDM from idm_sel (W5c grid)
  PL  experiments/w3/make_jobs_pl.py (union, final checkpoint)
E needs the selected IDMs; a missing IDM is an error (run experiments/w5c/idm_gbias.sh first), unless --allow_missing_idm.
"""
import argparse
import os
import sys

ENVS = {'cubedouble': ('cube-double-play-v0', 'cube-double'), 'sceneplay': ('scene-play-v0', 'scene')}
CELLS = {'gain2p5_10k': 'gain2p5', 'gain10_10k': 'gain10'}
DATA = os.path.expanduser('~/.ogbench/data')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', default='logs/w5c/code_bias')
    ap.add_argument('--allow_missing_idm', action='store_true')
    args = ap.parse_args()
    c = args.code
    rows = []
    for short, (env, fam) in ENVS.items():
        for cell, src in CELLS.items():
            lab = f'{fam}-{src}-v0-100k-n10000-random-m0.npz'
            if not os.path.exists(os.path.join(DATA, lab)):
                sys.exit(f'missing label file {lab}')
            for bb in range(5):
                bbdir = f'checkpoints/{env}__clean__qsia__sd{bb}'
                common = (f'--restore_path={bbdir} --restore_epoch=900000 --seed={bb} --offline_steps=50000 '
                          f'--eval_steps=50000 --eval_episodes=50 --video_episodes=0 --eval_workers=12 --require_gpu=True '
                          f'--save_agent=False --val_frac=0.1 --val_seed=0 --run_group=s2_bias')
                k_args = (f'python {c}/main_finetune.py --env_name={env} --train_dataset={lab} --agent={c}/agents/qsia.py '
                          f'--agent.subgoal_steps=10 --trainable_modules=low_actor_flow,intention_rep,state_rep {common}')
                rows.append((f'{short}_K_{cell}_m0_sd{bb}', 36, f'{k_args} --exp_name={short}_K_{cell}_m0_sd{bb}'))
                idm = f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h1_s{bb}.pkl'
                if not os.path.exists(idm) and not args.allow_missing_idm:
                    sys.exit(f'missing {idm} (run experiments/w5c/idm_gbias.sh first)')
                rows.append((f'{short}_PL_{cell}_m0_sd{bb}', 36,
                             f'{k_args} --eval_selected=False --pl_idm={idm} --pl_mode=union '
                             f'--exp_name={short}_PL_{cell}_m0_sd{bb}'))
                rows.append((f'{short}_E_{cell}_m0_sd{bb}', 12,
                             f'python {c}/main_effects.py --env_name={env} --restore_path={bbdir} --train_dataset={lab} '
                             f'--seed={bb} --gripper=idm --eval_episodes=50 --eval_workers=12 --run_group=s2_bias '
                             f'--exp_name={short}_E_{cell}_m0_sd{bb} --require_gpu=True'))
    for name, mem, cmd in rows:
        print(f'{name}\t{mem}\t{cmd}')
    print(f'{len(rows)} jobs', file=sys.stderr)


if __name__ == '__main__':
    main()
