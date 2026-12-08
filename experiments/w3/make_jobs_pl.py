"""Job file for the QSIA-PL arms (W3; PLAN_2026-12-07.md S2-core PL arms + S4 antmaze PL), mode union.

  python experiments/w3/make_jobs_pl.py [--code logs/w3/code_pl] > experiments/w3/jobs_pl.tsv
cube-double, scene: {noisy10k, id10k, sig10k, noisy100k, id100k} x backbones 0-4; antmaze-large: {explore10k, id10k,
explore100k, id100k} x backbones 0-4. The command is K's (experiments/s0/make_jobs_k_rest.sh: same label file, backbone,
seed, trainable modules, 50k steps, W1 hold-out) plus --pl_idm (the D-GO-2 IDM of the cell and backbone, the file QSIA-E
uses) and --pl_mode=union. Read at the final checkpoint (G0); the ES step is recorded, not evaluated (the plan
evaluates ES only in the K arms). Primary cells first.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'w2b'))
from make_jobs_e import ENVS, label  # noqa: E402

MEM_GB = 36


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', default='logs/w3/code_pl')
    ap.add_argument('--mode', default='union')
    args = ap.parse_args()
    rows = []
    for short, (env, fam, cells, _) in ENVS.items():
        group = ('s4_pl' if short == 'antmazelarge' else 's2_pl') + ('' if args.mode == 'union' else f'_{args.mode}')
        tag = 'PL' if args.mode == 'union' else 'PLp'
        sub = '' if short == 'antmazelarge' else ' --agent.subgoal_steps=10'
        for cell in cells:
            lab = label(fam, cell)
            for bb in range(5):
                idm = f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h1_s{bb}.pkl'
                if not os.path.exists(idm):
                    sys.exit(f'missing {idm}')
                name = f'{short}_{tag}_{cell}_m0_sd{bb}'
                cmd = (f'python {args.code}/main_finetune.py --env_name={env} --train_dataset={lab} '
                       f'--agent={args.code}/agents/qsia.py{sub} --trainable_modules=low_actor_flow,intention_rep,state_rep '
                       f'--restore_path=checkpoints/{env}__clean__qsia__sd{bb} --restore_epoch=900000 --seed={bb} '
                       f'--offline_steps=50000 --eval_steps=50000 --eval_episodes=50 --video_episodes=0 --eval_workers=12 '
                       f'--require_gpu=True --save_agent=False --val_frac=0.1 --val_seed=0 --eval_selected=False '
                       f'--pl_idm={idm} --pl_mode={args.mode} --run_group={group} --exp_name={name}')
                rows.append((cell.startswith(('noisy10k', 'explore10k')), cell == 'id10k', name, cmd))
    rows.sort(key=lambda r: (not r[0], not r[1]))
    for _, _, name, cmd in rows:
        print(f'{name}\t{MEM_GB}\t{cmd}')


if __name__ == '__main__':
    main()
