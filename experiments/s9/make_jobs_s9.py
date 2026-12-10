"""Job file for S9, the confirmatory runs (PLAN_2026-12-07.md §3, §6; cells as decided Fri 12-11, the 01:10 update block).

  python experiments/s9/make_jobs_s9.py --code logs/s9/code > experiments/s9/jobs_s9.tsv          # the confirmatory set
  python experiments/s9/make_jobs_s9.py --backbones 0 --masks 0 --smoke --group s9_smoke ...      # smoke on a dev unit

Default set (240 runs): backbones 5-9 x masks m2 and m3 (the unit is the backbone; masks are averaged within it, §3) x
  cube-double, scene  {K, K-best = K-AWR, E, PL} x {id10k, noisy10k}     160
  antmaze-large       {K, K-best = K-AWR, E, PL} x {id10k, explore10k}    80  (K-AWR here: PREREG_S9.md D4, user 12-11)
Every arm follows its dev protocol exactly; only the backbone, the mask and the IDM root change:
  K      main_finetune, trainable low_actor_flow, intention_rep, state_rep; 50k steps; W1 hold-out (val_frac 0.1, val_seed 0);
         final checkpoint, and the ES checkpoint is evaluated too (eval_selected default True; PLAN §3, C5)   [S0 / k_rest]
  Kawr   K + --agent.low_awr_alpha=3.0, --eval_selected=False                                          [s3_kvar, W6a]
  PL     K + --pl_idm (the IDM file E uses) --pl_mode=union, --eval_selected=False                       [s2_pl / s4_pl, W3]
  E      main_effects, h = 1, gripper rule idm (the method; the sign and k rules were dev diagnostics, D-GO-4)  [s2_e / s4_e]
cube and scene set --agent.subgoal_steps=10 (antmaze keeps the agent default, 25), as on dev.
IDMs: backbones 5-9 read checkpoints/effects/idm_sel_conf (D-GO-2 grid, seeds 5-9, selected on held-out source loss by
experiments/s9/idm_conf.sh); backbones 0-4 read the dev selection checkpoints/effects/idm_sel. F_e: checkpoints/effects/fe/
<backbone>/fe_h1.pkl. A missing backbone, label file, IDM or F_e is an error (exit 1): S9 must not run with a hole.
Order: fine-tunes before E runs (E reads nothing from them), antmaze first within each (longest episodes).
Columns: name, RAM to keep free (GB), command (experiments/server/run_queue.py format).
"""
import argparse
import os
import sys

DATA = os.path.expanduser('~/.ogbench/data')
MEM_FT, MEM_E = 36, 12
ENVS = {  # key: (env, run-name prefix, {cell: label-file family-source}, subgoal flag)
    'antmaze': ('antmaze-large-navigate-v0', 'antmazelarge',
                {'id10k': 'antmaze-large-navigate', 'explore10k': 'antmaze-large-explore'}, ''),
    'cube': ('cube-double-play-v0', 'cubedouble', {'id10k': 'cube-double-play', 'noisy10k': 'cube-double-noisy'},
             ' --agent.subgoal_steps=10'),
    'scene': ('scene-play-v0', 'sceneplay', {'id10k': 'scene-play', 'noisy10k': 'scene-noisy'},
              ' --agent.subgoal_steps=10'),
}
ARMS = ('K', 'Kawr', 'PL', 'E')


def ints(s):
    return [int(x) for x in s.split(',') if x != '']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--code', default='.', help='code snapshot the commands run from (the launcher copies the tree)')
    ap.add_argument('--backbones', type=ints, default=[5, 6, 7, 8, 9])
    ap.add_argument('--masks', type=ints, default=[2, 3])
    ap.add_argument('--envs', default='antmaze,cube,scene')
    ap.add_argument('--arms', default='K,Kawr,PL,E')
    ap.add_argument('--kawr_antmaze', action='store_true',
                    help='no effect since D4 (12-11: K-AWR runs on every env); kept so older launchers still parse')
    ap.add_argument('--group', default='s9')
    ap.add_argument('--smoke', action='store_true', help='300 steps, 2 episodes per task: checks the commands run; '
                    'run names get the suffix _smoke, so they never collide with real runs in one queue')
    args = ap.parse_args()
    arms = [a for a in args.arms.split(',') if a]
    bad = [a for a in arms if a not in ARMS] + [e for e in args.envs.split(',') if e not in ENVS]
    if bad:
        ap.error(f'unknown arm or env: {bad}')
    steps, episodes, workers = (300, 2, 2) if args.smoke else (50000, 50, 12)
    c = args.code
    common = (f'--trainable_modules=low_actor_flow,intention_rep,state_rep --restore_epoch=900000 '
              f'--offline_steps={steps} --eval_steps={steps} --eval_episodes={episodes} --video_episodes=0 '
              f'--eval_workers={workers} --require_gpu=True --save_agent=False --val_frac=0.1 --val_seed=0')
    missing, ft, ev = [], [], []

    def need(path):
        if not os.path.exists(path):
            missing.append(path)
        return path

    for key in args.envs.split(','):
        env, short, cells, sub = ENVS[key]
        for bb in args.backbones:
            backbone = need(f'checkpoints/{env}__clean__qsia__sd{bb}')
            need(f'{backbone}/params_900000.pkl')
            need(f'checkpoints/effects/fe/{env}__clean__qsia__sd{bb}/fe_h1.pkl')
            idm_root = 'checkpoints/effects/idm_sel_conf' if bb >= 5 else 'checkpoints/effects/idm_sel'
            for m in args.masks:
                for cell, src in cells.items():
                    lab = f'{src}-v0-100k-n10000-random-m{m}.npz'
                    need(f'{DATA}/{lab}')
                    idm = need(f'{idm_root}/{lab[:-4]}/idm_h1_s{bb}.pkl')
                    tail = f'_{cell}_m{m}_sd{bb}' + ('_smoke' if args.smoke else '')
                    base = (f'python {c}/main_finetune.py --env_name={env} --train_dataset={lab} '
                            f'--agent={c}/agents/qsia.py{sub} --restore_path={backbone} --seed={bb} {common} '
                            f'--run_group={args.group}')
                    for arm in arms:
                        name = f'{short}_{arm}{tail}'
                        if arm == 'K':
                            ft.append((name, MEM_FT, f'{base} --exp_name={name}'))
                        elif arm == 'Kawr':
                            ft.append((name, MEM_FT, base.replace(f'qsia.py{sub}', f'qsia.py{sub} --agent.low_awr_alpha=3.0')
                                       + f' --eval_selected=False --exp_name={name}'))
                        elif arm == 'PL':
                            ft.append((name, MEM_FT, f'{base} --eval_selected=False --pl_idm={idm} --pl_mode=union '
                                                     f'--exp_name={name}'))
                        elif arm == 'E':
                            ev.append((name, MEM_E, f'python {c}/main_effects.py --env_name={env} --restore_path={backbone} '
                                                    f'--train_dataset={lab} --seed={bb} --h=1 --gripper=idm '
                                                    f'--idm_root={idm_root} --eval_episodes={episodes} '
                                                    f'--eval_workers={workers} --run_group={args.group} --exp_name={name} '
                                                    f'--require_gpu=True'))
    if missing:
        sys.exit('missing inputs:\n  ' + '\n  '.join(sorted(set(missing))))
    for name, mem, cmd in ft + ev:
        print(f'{name}\t{mem}\t{cmd}')
    print(f'{len(ft)} fine-tunes + {len(ev)} E runs', file=sys.stderr)


if __name__ == '__main__':
    main()
