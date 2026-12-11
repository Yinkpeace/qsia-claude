"""QSIA-E / HIQL-E closed loop (PLAN_2026-12-07.md, W2b, W6a): evaluate a frozen backbone with effects decoding.
The backbone's flags.json decides the host (QSIA or HIQL); F_e must have been trained on that host's features.

  python main_effects.py --env_name=cube-double-play-v0 --restore_path=checkpoints/cube-double-play-v0__clean__qsia__sd0 \
      --train_dataset=cube-double-noisy-v0-100k-n10000-random-m0.npz --seed=0 --gripper=idm,sign,k \
      --k_run=exp/offlinerl-finetune/s0/cubedouble_K_noisy10k_m0_sd0 --run_group=w2b --exp_name=cubedouble_E_noisy10k_m0_sd0

Nothing is trained here. The run loads
  F_e,h   --fe, default checkpoints/effects/fe/<backbone name>/fe_h<h>.pkl  (action-free, one per backbone and h)
  IDM_h   --idm, default <idm_root>/<label file stem>/idm_h<h>_s<seed>.pkl  (selected on held-out source labels; the
          only module that depends on the label set)
and evaluates every (IDM, gripper rule) pair in one process: each pair swaps the IDM or the rule into the same agent
(the hot-swap of PLAN §4), so a comma-separated --idm also evaluates other label sets' IDMs without reloading anything.
Gripper rules (D-GO-4): idm (the method), sign, k (K's gripper from --k_run's final.pkl; a diagnostic), and idm2
(12-09 arm/gripper swap diagnostic: the gripper dim from --grip_idm, one file per --idm entry or one for all).

Outputs in <save_dir>/<run_group>/<exp_name>/:
  flags.json      the arguments
  run_meta.json   backbone, F_e and IDM files with their selection records (written before any evaluation)
  eval.csv        one row per variant: success (overall and per task), closed-loop effect tracking (standardised MSE
                  of F_e's predicted vs realised e_{t+h} - e_t, all dims and per group; F_e's offline loss alongside),
                  action clipping, evaluation time
  cost.json       cost log: IDM and F_e fit seconds and sizes, labels used, evaluation seconds per episode, decode latency
                  of E vs K on the CPU, and K's training time when --k_run is given
"""
import argparse
import csv
import json
import os
import pickle
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import numpy as np

from agents import qsia_e
from utils.effects import backbone_config, example_batch, restore_backbone
from utils.parallel_eval import evaluate_parallel


def load_blob(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def n_params(tree):
    return int(sum(np.size(x) for x in jax.tree_util.tree_leaves(tree)))


def blob_record(path, blob):
    keep = ('kind', 'h', 'hidden_dims', 'selected_step', 'selected_loss', 'final_step', 'final_loss', 'n_train',
            'n_selection', 'seed', 'fit_seconds', 'space', 'subgoal_steps')
    rec = {k: (list(blob[k]) if isinstance(blob.get(k), tuple) else blob.get(k)) for k in keep if k in blob}
    rec.update(path=path, resolved=os.path.realpath(path), n_params=n_params(blob['params']), meta=blob.get('meta'))
    return rec


def latency_ms(fns, obs, goal, rounds=7, n=30):
    """Median ms per call of each function, measured in interleaved rounds (drift and warm-up hit all alike).
    A micro-benchmark in the parent process; the per-step time inside the pinned evaluation workers is time/act_ms."""
    key = jax.random.PRNGKey(0)
    for fn in fns.values():
        for _ in range(5):
            jax.block_until_ready(fn(obs, goals=goal, seed=key))
    times = {name: [] for name in fns}
    for r in range(rounds):
        for name, fn in fns.items():
            t0 = time.perf_counter()
            for i in range(n):
                jax.block_until_ready(fn(obs, goals=goal, seed=jax.random.fold_in(key, r * n + i)))
            times[name].append(1000 * (time.perf_counter() - t0) / n)
    return {name: float(np.median(v)) for name, v in times.items()}


def k_train_seconds(k_run):
    path = os.path.join(k_run, 'train.csv')
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    return float(rows[-1]['time/total_time']) if rows and 'time/total_time' in rows[-1] else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env_name', required=True)
    ap.add_argument('--restore_path', required=True, help='backbone directory (params_<epoch>.pkl, flags.json)')
    ap.add_argument('--restore_epoch', type=int, default=900000)
    ap.add_argument('--train_dataset', default=None, help='label file whose IDM is the default --idm')
    ap.add_argument('--seed', type=int, default=0, help='IDM seed (= backbone index) and evaluation seed')
    ap.add_argument('--h', type=int, default=1, help='effect horizon (E-h: F_e,h and IDM_h)')
    ap.add_argument('--fe', default=None)
    ap.add_argument('--idm_root', default='checkpoints/effects/idm_sel')
    ap.add_argument('--idm', default=None, help='comma-separated IDM files (hot-swap); default from --train_dataset')
    ap.add_argument('--gripper', default='idm', help='comma-separated gripper rules: idm, sign, k, idm2')
    ap.add_argument('--grip_idm', default=None, help="comma-separated IDM files for rule 'idm2' (gripper dim), one "
                    'per --idm entry or one for all')
    ap.add_argument('--k_run', default=None, help="K run directory (final.pkl): gripper 'k' and K's training time")
    ap.add_argument('--eval_episodes', type=int, default=50, help='episodes per task')
    ap.add_argument('--eval_workers', type=int, default=12)
    ap.add_argument('--save_dir', default='exp/offlinerl-finetune')
    ap.add_argument('--run_group', default='w2b')
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--require_gpu', default='False')
    ap.add_argument('--latency', default='True', help='time E and K decoding on the CPU (cost log)')
    args = ap.parse_args()
    t_start = time.time()
    if args.require_gpu == 'True' and jax.default_backend() == 'cpu':
        raise SystemExit('require_gpu: JAX has no GPU backend')

    run_dir = os.path.join(args.save_dir, args.run_group, args.exp_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'flags.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    bb_name = os.path.basename(os.path.normpath(args.restore_path))
    fe_path = args.fe or os.path.join('checkpoints', 'effects', 'fe', bb_name, f'fe_h{args.h}.pkl')
    if args.idm:
        idm_paths = [p for p in args.idm.split(',') if p]
    elif args.train_dataset:
        stem = os.path.splitext(args.train_dataset)[0]
        idm_paths = [os.path.join(args.idm_root, stem, f'idm_h{args.h}_s{args.seed}.pkl')]
    else:
        ap.error('give --idm or --train_dataset')
    grippers = [g for g in args.gripper.split(',') if g]
    grip_paths = [p for p in (args.grip_idm or '').split(',') if p]
    if len(grip_paths) == 1:
        grip_paths = grip_paths * len(idm_paths)
    if grip_paths and len(grip_paths) != len(idm_paths):
        ap.error('--grip_idm needs one file per --idm entry, or one for all')
    if ('idm2' in grippers) != bool(grip_paths):
        ap.error("gripper rule 'idm2' and --grip_idm go together")
    if args.env_name.startswith('kitchen-') and set(grippers) != {'idm'}:
        ap.error("Kitchen's gripper is two finger dims; the gripper rules act on one dim, so only 'idm' applies")
    for p in [fe_path, *idm_paths, *grip_paths]:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    fe_blob = load_blob(fe_path)
    idm_blobs = [load_blob(p) for p in idm_paths]
    grip_blobs = [load_blob(p) for p in grip_paths] or [None] * len(idm_paths)
    for b in idm_blobs:
        if b.get('space', 'robot') == 'psi' and \
                os.path.realpath(b['meta'].get('backbone') or '') != os.path.realpath(args.restore_path):
            raise ValueError(f"psi IDM trained on {b['meta'].get('backbone')}, not on {args.restore_path}")
    if os.path.realpath(fe_blob['meta']['backbone']) != os.path.realpath(args.restore_path) or \
            int(fe_blob['meta']['restore_epoch']) != args.restore_epoch:
        raise ValueError(f'F_e {fe_path} was trained on {fe_blob["meta"]["backbone"]} @ {fe_blob["meta"]["restore_epoch"]}')
    k_modules = None
    if args.k_run:
        k_modules = load_blob(os.path.join(args.k_run, 'final.pkl'))['modules']
    if 'k' in grippers and k_modules is None:
        ap.error("gripper 'k' needs --k_run")

    from envs.env_utils import make_env
    env = make_env(args.env_name)  # OGBench, or Kitchen for kitchen-* (W7 registry)
    ob, _ = env.reset(options=dict(task_id=1))
    action_dim = int(env.action_space.shape[-1])
    task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos
    task_ids = list(range(1, len(task_infos) + 1))
    ex_obs = np.asarray(ob, np.float32)[None]
    base = restore_backbone(args.restore_path, ex_obs, action_dim, args.restore_epoch, backbone_config(args.restore_path))

    meta = dict(
        method=f"{base.config['agent_name'].upper()}-E (PLAN_2026-12-07.md §4; W2b, W6a)", env_name=args.env_name, backbone=args.restore_path,
        restore_epoch=args.restore_epoch, seed=args.seed, h=args.h, train_dataset=args.train_dataset,
        fe=blob_record(fe_path, fe_blob), idm=[blob_record(p, b) for p, b in zip(idm_paths, idm_blobs)],
        grip_idm=[blob_record(p, b) for p, b in zip(grip_paths, grip_blobs)],
        gripper_rules=grippers, k_run=args.k_run, selection='IDM: held-out source labels (W1 hold-out of the label '
        'file); F_e: target val split, no actions. No checkpoint here is selected on closed-loop success.',
        env_val_split_actions_used=False, written_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(os.path.join(run_dir, 'run_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    agent = qsia_e.build(base, args.env_name, fe_blob, idm_blobs[0], gripper=grippers[0], k_modules=k_modules)
    if grip_blobs[0] is not None:
        agent = agent.with_grip_idm(grip_blobs[0])
    cost = dict(
        labels=dict(idm_train=[b['n_train'] for b in idm_blobs], idm_selection=[b['n_selection'] for b in idm_blobs],
                    note='labelled pairs (t, t+h) of the label file; the hold-out counts inside the budget'),
        idm=[dict(path=p, fit_seconds=b['fit_seconds'], n_params=n_params(b['params']), hidden=list(b['hidden_dims']),
                  selected_step=b['selected_step']) for p, b in zip(idm_paths, idm_blobs)],
        grip_idm=[dict(path=p, fit_seconds=b['fit_seconds'], n_params=n_params(b['params']))
                  for p, b in zip(grip_paths, grip_blobs)],
        fe=dict(path=fe_path, fit_seconds=fe_blob['fit_seconds'], n_params=n_params(fe_blob['params']),
                n_train=fe_blob['n_train'], amortised='one F_e head per backbone and h, shared by every label set'),
        k=dict(run=args.k_run, train_seconds=k_train_seconds(args.k_run) if args.k_run else None,
               trainable_params=n_params(k_modules) if k_modules else None),
        eval=[],
    )
    if args.latency == 'True':
        cpu = jax.devices('cpu')[0]
        o, g = jax.device_put(ex_obs[0], cpu), jax.device_put(ex_obs[0], cpu)
        k_label = 'K (QSIA low_actor_flow)' if base.config['agent_name'] == 'qsia' else 'K (HIQL low_actor)'
        fns = {k_label: jax.device_put(base, cpu).sample_actions}
        for rule in grippers:
            fns[f'E gripper={rule}'] = jax.device_put(agent.replace(config=agent.config.copy({'e_gripper': rule})),
                                                      cpu).sample_actions
        lat = latency_ms(fns, o, g)
        cost['decode_latency_ms_cpu'] = dict(lat, note='parent-process micro-benchmark, median of interleaved rounds; '
                                             'see eval rows time/act_ms for the pinned workers')
        print('decode latency (ms, CPU):', json.dumps({k: round(v, 2) for k, v in lat.items()}))

    rows = []
    for i, (idm_path, idm_blob) in enumerate(zip(idm_paths, idm_blobs)):
        for rule in grippers:
            variant = agent.with_idm(idm_blob)
            if grip_blobs[i] is not None:
                variant = variant.with_grip_idm(grip_blobs[i])
            variant = variant.replace(config=variant.config.copy({'e_gripper': rule}))
            t0 = time.time()
            per_task, info = evaluate_parallel(
                agent=variant, config=dict(variant.config), env_name=args.env_name, task_ids=task_ids,
                num_eval_episodes=args.eval_episodes, num_workers=args.eval_workers, seed=args.seed,
                eval_temperature=0, eval_gaussian=None, action_dim=action_dim,
                example_batch=example_batch(ex_obs, action_dim), payload_dir=run_dir)
            name = f'{os.path.basename(os.path.dirname(idm_path))}|{rule}'
            if rule == 'idm2':
                name += f':{os.path.basename(os.path.dirname(grip_paths[i]))}'
            row = dict(variant=name, idm=idm_path, gripper=rule, h=args.h, episodes_per_task=args.eval_episodes,
                       grip_idm=grip_paths[i] if rule == 'idm2' else '')
            row['overall_success'] = float(np.mean([per_task[t]['success'] for t in task_ids]))
            for t in task_ids:
                row[f'{task_infos[t - 1]["task_name"]}_success'] = per_task[t]['success']
            extra = sorted({k for t in task_ids for k in per_task[t] if k == 'score' or k.startswith('subtask_')})
            for k in extra:  # Kitchen (W7): 0-100 score and subtask flags; OGBench envs report neither
                row[f'overall_{k}'] = float(np.mean([per_task[t][k] for t in task_ids]))
                for t in task_ids:
                    row[f'{task_infos[t - 1]["task_name"]}_{k}'] = per_task[t][k]
            keys = sorted({k for t in task_ids for k in per_task[t] if k.startswith(('effect/', 'action/', 'time/'))})
            for k in keys:
                row[k] = float(np.mean([per_task[t][k] for t in task_ids if k in per_task[t]]))
            row['fe_offline_smse'] = fe_blob['selected_loss']
            row.update(eval_time=round(info['eval_time'], 1), seconds_per_episode=round(info['seconds_per_episode'], 3),
                       eval_workers=info['num_workers'])
            rows.append(row)
            cost['eval'].append(dict(variant=row['variant'], eval_time=row['eval_time'],
                                     seconds_per_episode=row['seconds_per_episode'], workers=info['num_workers'],
                                     act_ms=row.get('time/act_ms'), env_ms=row.get('time/env_ms')))
            print(f"{row['variant']}: success {row['overall_success']:.3f}  tracking sMSE "
                  f"{row.get('effect/track_smse', float('nan')):.3f} (F_e offline {fe_blob['selected_loss']:.3f})  "
                  f"{time.time() - t0:.0f}s", flush=True)
            cols = list(dict.fromkeys(k for r in rows for k in r))
            tmp = os.path.join(run_dir, 'eval.csv.tmp')
            with open(tmp, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
            os.replace(tmp, os.path.join(run_dir, 'eval.csv'))
    cost['wall_seconds'] = time.time() - t_start
    with open(os.path.join(run_dir, 'cost.json'), 'w') as f:
        json.dump(cost, f, indent=2)
    print('done', run_dir)


if __name__ == '__main__':
    main()
