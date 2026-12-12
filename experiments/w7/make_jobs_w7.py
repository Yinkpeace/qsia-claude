"""Job files for the Kitchen runs (W7 / S6, experiments/w7/DESIGN.md), in experiments/server/run_queue.py format
(name, RAM to keep free in GB, command). Every Kitchen command runs in conda env qsia-ext (the simulator); pretraining
needs no simulator, but uses the same env here so one interpreter serves the whole chain.

  python experiments/w7/make_jobs_w7.py pretrain --algo qsia --k 10,25 --seeds 0,1        # pilot backbones
  python experiments/w7/make_jobs_w7.py finetune --k 10,25 --seeds 0,1 --masks 0,1 --cells id5 --arms K --group w7_pilot
  python experiments/w7/make_jobs_w7.py finetune --k <chosen> --seeds 0,1 --masks 0,1 --cells id5,nokettle5 \
      --arms K,Kawr,PL,E --group w7_dev                                                   # dev arms at the chosen k

Backbones: checkpoints/kitchen-partial-v2__qsia_k<k>__sd<s> (QSIA; k = subgoal_steps, pretrained and fine-tuned at the same
k) and checkpoints/kitchen-partial-v2__hiql__sd<s> (agent defaults); main_pretrain writes them to
exp/action-free-pretraining/w7_pt/<name>, and the launcher links them into checkpoints/.
Arms follow the S9 protocol (experiments/s9/make_jobs_s9.py) with Kitchen's data names:
  K      trainable low_actor_flow, intention_rep, state_rep; 50k steps; W1 hold-out (val_frac 0.1, val_seed 0); final
         checkpoint, ES checkpoint evaluated too
  Kawr   K + --agent.low_awr_alpha=3.0, --eval_selected=False
  PL     K + --pl_idm (the IDM file E uses) --pl_dataset=kitchen-partial-v2.npz --pl_mode=union, --eval_selected=False
  E      main_effects, h = 1, gripper rule idm (Kitchen allows only idm: two finger dims)
  Kfz    diagnostic (DEV_X): K with only low_actor_flow trainable, i.e. the decoder reads the frozen backbone's z,
         as E does (QSIA only)
Evaluation: the one task 'partial', --episodes per run (default 250 = the 5 x 50 of an OGBench run), seed = backbone.
A missing backbone, checkpoint, label file, IDM or F_e is an error (exit 1).
"""
import argparse
import os
import sys

DATA = os.path.expanduser('~/.ogbench/data')
D = 'kitchen-partial-v2'
PY = '/home/admin1/anaconda3/envs/qsia-ext/bin/python'
MEM_PT, MEM_FT, MEM_E = 8, 36, 12
ARMS = ('K', 'Kawr', 'PL', 'E', 'Kfz')
CELLS = ('id5', 'nokettle5', 'nomicrowave5', 'sig5', 'all')


def ints(s):
    return [int(x) for x in s.split(',') if x != '']


def backbone_name(algo, k, s):
    return f'{D}__qsia_k{k}__sd{s}' if algo == 'qsia' else f'{D}__hiql__sd{s}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['pretrain', 'finetune'])
    ap.add_argument('--code', default='.', help='code snapshot the commands run from')
    ap.add_argument('--algo', default='qsia', choices=['qsia', 'hiql'])
    ap.add_argument('--k', type=ints, default=[25], help='QSIA subgoal_steps (pretraining and fine-tuning)')
    ap.add_argument('--seeds', type=ints, default=[0, 1])
    ap.add_argument('--steps', type=int, default=500000, help='pretrain: steps')
    ap.add_argument('--save_every', type=int, default=100000, help='pretrain: checkpoint interval')
    ap.add_argument('--epoch', type=int, default=500000, help='finetune: backbone checkpoint')
    ap.add_argument('--masks', type=ints, default=[0, 1])
    ap.add_argument('--cells', default='id5')
    ap.add_argument('--arms', default='K')
    ap.add_argument('--episodes', type=int, default=250)
    ap.add_argument('--idm_root', default='checkpoints/effects/idm_sel_kitchen')
    ap.add_argument('--group', default='w7_pilot')
    ap.add_argument('--smoke', action='store_true', help='300 steps, 2 episodes; names get _smoke')
    ap.add_argument('--tag', default='', help='name tag after the arm (dev variants, DEV_E): kitchen_<arm><tag>_...')
    ap.add_argument('--fe_suffix', default='', help='E: F_e variant directory suffix (__pos, __zplan, __pos__zplan)')
    ap.add_argument('--idm_suffix', default='', help="IDM stem suffix of a non-default effect space, e.g. __pos")
    ap.add_argument('--prefix', default='', help="command prefix, e.g. 'env KITCHEN_NOISE=0' (diagnostic)")
    args = ap.parse_args()
    c = args.code
    ks = args.k if args.algo == 'qsia' else [None]
    jobs, missing = [], []

    def need(path):
        if not os.path.exists(path):
            missing.append(path)
        return path

    if args.stage == 'pretrain':
        steps, save = (300, 300) if args.smoke else (args.steps, args.save_every)
        agent = f'{c}/agents/{args.algo}.py'
        for k in ks:
            for s in args.seeds:
                name = backbone_name(args.algo, k, s) + ('_smoke' if args.smoke else '')
                sub = f' --agent.subgoal_steps={k}' if k is not None else ''
                jobs.append((name, MEM_PT, f'{PY} {c}/main_pretrain.py --dataset_name={need(f"{DATA}/{D}.npz")[len(DATA) + 1:]} '
                                           f'--agent={agent}{sub} --offline_steps={steps} --save_interval={save} '
                                           f'--log_interval=10000 --seed={s} --save_dir=exp --run_group=w7_pt '
                                           f'--exp_name={name}'))
    else:
        arms = [a for a in args.arms.split(',') if a]
        cells = [x for x in args.cells.split(',') if x]
        bad = [a for a in arms if a not in ARMS] + [x for x in cells if x not in CELLS]
        if bad:
            ap.error(f'unknown arm or cell: {bad}')
        steps, episodes, workers = (300, 2, 2) if args.smoke else (50000, args.episodes, 12)
        common = (f'--restore_epoch={args.epoch} --offline_steps={steps} --eval_steps={steps} --eval_episodes={episodes} '
                  f'--video_episodes=0 --eval_workers={workers} --require_gpu=True --save_agent=False --val_frac=0.1 '
                  f'--val_seed=0 --run_group={args.group}')
        ft, ev = [], []
        for k in ks:
            for s in args.seeds:
                bb_name = backbone_name(args.algo, k, s)
                bb = need(f'checkpoints/{bb_name}')
                need(f'{bb}/params_{args.epoch}.pkl')
                if args.algo == 'qsia':
                    agent = f'--agent={c}/agents/qsia.py --agent.subgoal_steps={k} ' \
                            f'--trainable_modules=low_actor_flow,intention_rep,state_rep'
                    pre = ''
                else:
                    agent, pre = f'--agent={c}/agents/hiql.py', 'H'
                fe_path = f'checkpoints/effects/fe/{bb_name}{args.fe_suffix}/fe_h1.pkl'
                if 'E' in arms:
                    need(fe_path)
                for m in args.masks:
                    for cell in cells:
                        lab = f'{D}-{cell}-m{m}.npz'
                        need(f'{DATA}/{lab}')
                        idm = f'{args.idm_root}/{lab[:-4]}{args.idm_suffix}/idm_h1_s{s}.pkl'
                        if 'PL' in arms or 'E' in arms:
                            need(idm)
                        ktag = f'_k{k}' if k is not None else ''
                        tail = f'{ktag}_{cell}_m{m}_sd{s}' + ('_smoke' if args.smoke else '')
                        py = f'{args.prefix} {PY}'.strip()
                        base = (f'{py} {c}/main_finetune.py --env_name={D} --train_dataset={lab} {agent} '
                                f'--restore_path={bb} --seed={s} {common}')
                        for arm in arms:
                            name = f'kitchen_{pre}{arm}{args.tag}{tail}'  # pre 'H' for HIQL backbones
                            if arm == 'K':
                                ft.append((name, MEM_FT, f'{base} --exp_name={name}'))
                            elif arm == 'Kfz':
                                assert args.algo == 'qsia', 'Kfz is defined for QSIA backbones only'
                                full = '--trainable_modules=low_actor_flow,intention_rep,state_rep'
                                assert full in base
                                ft.append((name, MEM_FT, base.replace(full, '--trainable_modules=low_actor_flow')
                                           + f' --exp_name={name}'))
                            elif arm == 'Kawr':
                                ft.append((name, MEM_FT, f'{base} --agent.low_awr_alpha=3.0 --eval_selected=False '
                                                         f'--exp_name={name}'))
                            elif arm == 'PL':
                                ft.append((name, MEM_FT, f'{base} --eval_selected=False --pl_idm={idm} '
                                                         f'--pl_dataset={D}.npz --pl_mode=union --exp_name={name}'))
                            elif arm == 'E':
                                ev.append((name, MEM_E, f'{py} {c}/main_effects.py --env_name={D} --restore_path={bb} '
                                                        f'--restore_epoch={args.epoch} --train_dataset={lab} --seed={s} '
                                                        f'--fe={fe_path} '
                                                        f'--h=1 --gripper=idm --idm={idm} '
                                                        f'--eval_episodes={episodes} --eval_workers={workers} '
                                                        f'--run_group={args.group} --exp_name={name} --require_gpu=True'))
        jobs = ft + ev
    if missing:
        sys.exit('missing inputs:\n  ' + '\n  '.join(sorted(set(missing))))
    names = [j[0] for j in jobs]
    assert len(set(names)) == len(names), 'duplicate job names'
    for name, mem, cmd in jobs:
        print(f'{name}\t{mem}\t{cmd}')
    print(f'{len(jobs)} jobs ({args.stage})', file=sys.stderr)


if __name__ == '__main__':
    main()
