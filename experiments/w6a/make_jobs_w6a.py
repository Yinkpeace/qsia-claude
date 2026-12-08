"""Job files for the W6a arms (PLAN_2026-12-07.md §4: S3 controls K-s / K-AWR, S5 baselines and full-label references).

  python experiments/w6a/make_jobs_w6a.py ARM [--cells noisy10k,id10k] [--code logs/w6a/code] [--label CELL=FILE]
      > experiments/w6a/jobs_<arm>.tsv
Columns: name, RAM to keep free (GB), command (experiments/server/run_queue.py format). Every command runs from the code
snapshot --code (the launcher copies the tree there), so the working tree can change while a queue runs.

ARM      runs                                                                                   group
kvar     K-s (--agent.low_state_dims=19, e_t = obs[0:19]) and K-AWR (--agent.low_awr_alpha=3.0)  s3_kvar
         on the QSIA backbones 0-4: K's command (experiments/w3/make_jobs_pl.py without
         --pl_idm); cube, scene x cells
gcbc     GCBC and GCBC+PL (union, the IDM file QSIA-E uses), seeds 0-4, no backbone;           s5_gcbc
         cube, scene x cells
hiql_fe  F_e (h = 1) on each HIQL state backbone (server: checkpoints/<env>__hiql__sd<s>)       (train_effects.py)
hiql     HIQL-K and HIQL-PL (main_finetune, trainable low_actor) and HIQL-E (main_effects,      s5_hiql
         plain IDM, the same IDM file as QSIA-E) on the HIQL backbones 0-4; cube, scene x
         cells; antmaze-large explore10k, id10k: K and E only (PLAN §5 S5: "HIQL antmaze 20")
gcivl    GCIVL-dagger and GCIVL-dagger+PL (agents/gcivl_h.py) on the HIQL backbones 0-4;        s5_gcivl
         cube, scene x cells; ES and final checkpoints evaluated (selection signal: BC term)
full     Full-label references: HIQL-K, GCBC, GCIVL-dagger on <env>.npz (OGBench's 1M-transition s5_full
         dataset, every action true), 3 envs x seeds 0-4 (45)

Protocol (PLAN §3): 50k steps, 10% trajectory hold-out of the label file (val_seed 0), read at the final checkpoint
(G0); --eval_selected=True only for GCIVL-dagger. 50 episodes per task, evaluation seed = backbone or seed index.
Cells: noisy10k, id10k by default; B10k once W5c writes its label files (--cells noisy10k,id10k,B10k
--label 'B10k={fam}-<...>.npz'). antmaze always uses explore10k, id10k. A missing label file, IDM, backbone or F_e
leaves its job out with a note on stderr; --strict makes that an error (exit 1).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'w2b'))
from make_jobs_e import ENVS, label  # noqa: E402

DATA = os.path.expanduser('~/.ogbench/data')
MEM_FT, MEM_E, MEM_FE = 36, 12, 24
COMMON = ('--offline_steps=50000 --eval_steps=50000 --eval_episodes=50 --video_episodes=0 --eval_workers=12 '
          '--require_gpu=True --save_agent=False --val_frac=0.1 --val_seed=0')
missing = []


def need(path, what):
    ok = os.path.exists(path)
    if not ok:
        missing.append(f'{what}: {path}')
    return ok


def lab_file(fam, cell, overrides):
    return overrides[cell].format(fam=fam) if cell in overrides else label(fam, cell)


def idm_of(lab, seed):
    return f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h1_s{seed}.pkl'


def sub_flag(short, key):
    """subgoal flags as in the backbones' pretraining (QSIA: subgoal_steps; HIQL server: actor_subgoal_steps)."""
    return '' if short == 'antmazelarge' else f' --agent.{key}=10'


def cells_of(short, args):
    return ['explore10k', 'id10k'] if short == 'antmazelarge' else args.cells


def finetune(code, env, lab, agent, extra, trainable, seed, restore, group, name, pl_idm=None, es=False):
    cmd = (f'python {code}/main_finetune.py --env_name={env} --train_dataset={lab} --agent={code}/agents/{agent}.py{extra} '
           f'--trainable_modules={trainable} ' + (f'--restore_path={restore} --restore_epoch=900000 ' if restore else '') +
           f'--seed={seed} {COMMON} --eval_selected={es} ' + (f'--pl_idm={pl_idm} --pl_mode=union ' if pl_idm else '') +
           f'--run_group={group} --exp_name={name}')
    return name, MEM_FT, cmd


def jobs(arm, args):
    code = args.code
    out = []
    for short, (env, fam, _, _) in ENVS.items():
        hiql_bb = [f'checkpoints/{env}__hiql__sd{s}' for s in range(5)]
        if arm == 'full':
            lab = f'{env}.npz'
            if not need(os.path.join(DATA, lab), 'full-label file'):
                continue
            for s in range(5):
                if need(f'{hiql_bb[s]}/params_900000.pkl', 'HIQL backbone'):
                    out.append(finetune(code, env, lab, 'hiql', sub_flag(short, 'actor_subgoal_steps'), 'low_actor', s,
                                        hiql_bb[s], 's5_full', f'{short}_HKfull_sd{s}'))
                    out.append(finetune(code, env, lab, 'gcivl_h', sub_flag(short, 'actor_subgoal_steps'), 'flat_actor',
                                        s, hiql_bb[s], 's5_full', f'{short}_GCIVLfull_sd{s}', es=True))
                out.append(finetune(code, env, lab, 'gcbc', '', 'actor', s, None, 's5_full', f'{short}_GCBCfull_sd{s}'))
            continue
        if arm == 'hiql_fe':
            for s in range(5):
                if need(f'{hiql_bb[s]}/params_900000.pkl', 'HIQL backbone'):
                    name = f'fe_{env}__hiql__sd{s}'
                    out.append((name, MEM_FE, f'python {code}/train_effects.py fe --env_name={env} '
                                              f'--backbone={hiql_bb[s]} --h=1'))
            continue
        if short == 'antmazelarge' and arm in ('kvar', 'gcbc', 'gcivl'):
            continue  # cube and scene only (PLAN §4)
        for cell in cells_of(short, args):
            lab = lab_file(fam, cell, args.label)
            if not need(os.path.join(DATA, lab), f'label file ({cell})'):
                continue
            for s in range(5):
                tag = f'{cell}_m0_sd{s}'
                idm = idm_of(lab, s)
                if arm == 'kvar':
                    qsia = f'checkpoints/{env}__clean__qsia__sd{s}'
                    if need(f'{qsia}/params_900000.pkl', 'QSIA backbone'):
                        sub = sub_flag(short, 'subgoal_steps')
                        tm = 'low_actor_flow,intention_rep,state_rep'
                        out.append(finetune(code, env, lab, 'qsia', sub + ' --agent.low_state_dims=19', tm, s, qsia,
                                            's3_kvar', f'{short}_Ks_{tag}'))
                        out.append(finetune(code, env, lab, 'qsia', sub + ' --agent.low_awr_alpha=3.0', tm, s, qsia,
                                            's3_kvar', f'{short}_Kawr_{tag}'))
                elif arm == 'gcbc':
                    out.append(finetune(code, env, lab, 'gcbc', '', 'actor', s, None, 's5_gcbc', f'{short}_GCBC_{tag}'))
                    if need(idm, 'IDM'):
                        out.append(finetune(code, env, lab, 'gcbc', '', 'actor', s, None, 's5_gcbc',
                                            f'{short}_GCBCPL_{tag}', pl_idm=idm))
                elif arm == 'gcivl':
                    if need(f'{hiql_bb[s]}/params_900000.pkl', 'HIQL backbone'):
                        sub = sub_flag(short, 'actor_subgoal_steps')
                        out.append(finetune(code, env, lab, 'gcivl_h', sub, 'flat_actor', s, hiql_bb[s], 's5_gcivl',
                                            f'{short}_GCIVL_{tag}', es=True))
                        if need(idm, 'IDM'):
                            out.append(finetune(code, env, lab, 'gcivl_h', sub, 'flat_actor', s, hiql_bb[s], 's5_gcivl',
                                                f'{short}_GCIVLPL_{tag}', pl_idm=idm, es=True))
                elif arm == 'hiql':
                    if not need(f'{hiql_bb[s]}/params_900000.pkl', 'HIQL backbone'):
                        continue
                    sub = sub_flag(short, 'actor_subgoal_steps')
                    out.append(finetune(code, env, lab, 'hiql', sub, 'low_actor', s, hiql_bb[s], 's5_hiql',
                                        f'{short}_HK_{tag}'))
                    if short != 'antmazelarge' and need(idm, 'IDM'):
                        out.append(finetune(code, env, lab, 'hiql', sub, 'low_actor', s, hiql_bb[s], 's5_hiql',
                                            f'{short}_HPL_{tag}', pl_idm=idm))
                    fe = f'checkpoints/effects/fe/{env}__hiql__sd{s}/fe_h1.pkl'
                    if need(idm, 'IDM') and (need(fe, 'HIQL F_e (run the hiql_fe arm first)') or args.allow_missing_fe):
                        out.append((f'{short}_HE_{tag}', MEM_E,
                                    f'python {code}/main_effects.py --env_name={env} --restore_path={hiql_bb[s]} '
                                    f'--train_dataset={lab} --seed={s} --gripper=idm --eval_episodes=50 --eval_workers=12 '
                                    f'--run_group=s5_hiql --exp_name={short}_HE_{tag} --require_gpu=True'))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('arm', choices=['kvar', 'gcbc', 'hiql_fe', 'hiql', 'gcivl', 'full'])
    ap.add_argument('--cells', default='noisy10k,id10k')
    ap.add_argument('--label', action='append', default=[], help="CELL=FILE, FILE may contain {fam}")
    ap.add_argument('--code', default='logs/w6a/code')
    ap.add_argument('--strict', action='store_true')
    ap.add_argument('--allow_missing_fe', action='store_true',
                    help='emit HIQL-E jobs before F_e exists (a queue that trains F_e first)')
    args = ap.parse_args()
    args.cells = args.cells.split(',')
    args.label = dict(kv.split('=', 1) for kv in args.label)
    rows = jobs(args.arm, args)
    # primary source cells first, then id10k, then the rest (stable within each class)
    rows.sort(key=lambda r: (not any(c in r[0] for c in ('noisy10k', 'explore10k', 'B10k')), 'id10k' not in r[0]))
    for name, mem, cmd in rows:
        print(f'{name}\t{mem}\t{cmd}')
    for m in sorted(set(missing)):
        print(f'missing {m}', file=sys.stderr)
    print(f'{args.arm}: {len(rows)} jobs, {len(set(missing))} missing inputs', file=sys.stderr)
    sys.exit(1 if args.strict and missing else 0)


if __name__ == '__main__':
    main()
