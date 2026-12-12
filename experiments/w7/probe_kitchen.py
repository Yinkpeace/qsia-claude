"""Kitchen offline probes (dev diagnosis of E, experiments/w7/DEV_E.md): the W2a probes O1-O3 on Kitchen's val split.

Every decoder is scored against the true actions of the same rows of kitchen-partial-v2-val.npz (60 demos, all task
sets; actions are used only for scoring), as arm (dims 0-6) and gripper (7-8) R2.
z sources (the subgoal fed to intention_rep, as in experiments/w2a/offline_probes.py)
  hind  s_{t+k}: the hindsight goal of training
  plan  the backbone planner toward a trajectory goal s_{t+Delta}, Delta ~ Geometric(1 - discount)
  task  the planner toward the evaluation goal (the demo's first state with the 4 task objects at their goals,
        velocities 0; envs/kitchen.KitchenGoalEnv.make_goal): what the closed loop feeds
Decoders
  K        the dev K run of the label cell (final.pkl), mean of 16 flow samples; K1 one sample
  E        IDM(e_t, e_t + F_e(psi, e_t, z))
  IDMtrue  IDM(e_t, e_{t+1}) on the true next effect: E's ceiling, and the quality of PL's pseudo-labels
Also F_e R2 per effect group (hind and plan z). Rows: up to --n_test rows with t + k inside the demo.

  PYTHONNOUSERSITE= python experiments/w7/probe_kitchen.py --bbs 0,1 --masks 0,1 --out results/w7/probe_dev
  (conda env qsia-ext; options --space/--fe_root/--idm_root probe other effect readers)
"""
import argparse
import csv
import os
import sys

import jax
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from utils.effects import Backbone, EffectModel, effect_dims, effect_groups, goal_rows, pair_rows, r2  # noqa: E402

D = os.path.expanduser('~/.ogbench/data')
ENV = 'kitchen-partial-v2'
SL = {'arm': np.arange(7), 'gripper': np.arange(7, 9)}


def task_goals(obs, term, rows):
    from gymnasium_robotics.envs.franka_kitchen.kitchen_env import OBS_ELEMENT_GOALS
    from envs.kitchen import TASKS, obs_index
    starts = np.concatenate([[0], np.nonzero(term)[0][:-1] + 1])
    first = starts[np.searchsorted(starts, rows, side='right') - 1]
    g = obs[first].copy()
    g[:, 9:18] = 0.0
    g[:, 39:] = 0.0
    for task in TASKS:
        g[:, obs_index(task)] = OBS_ELEMENT_GOALS[task]
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bbs', default='0,1')
    ap.add_argument('--masks', default='0,1')
    ap.add_argument('--cells', default='id5,nokettle5')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--epoch', type=int, default=500000)
    ap.add_argument('--space', default='robot')
    ap.add_argument('--fe_root', default='checkpoints/effects/fe')
    ap.add_argument('--fe_suffix', default='', help="F_e variant directory suffix, e.g. __pos, __zplan, __pos__zplan")
    ap.add_argument('--idm_root', default='checkpoints/effects/idm_sel_kitchen')
    ap.add_argument('--idm_suffix', default='', help='IDM stem suffix of a non-default effect space, e.g. __pos')
    ap.add_argument('--k_group', default='w7_pilot,w7_dev', help='groups holding the dev K runs')
    ap.add_argument('--no_k', action='store_true')
    ap.add_argument('--n_test', type=int, default=8000)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    val = np.load(os.path.join(D, f'{ENV}-val.npz'))
    obs, act, term = val['observations'], val['actions'], val['terminals'].astype(bool)
    dims = effect_dims(ENV, obs.shape[1], args.space)
    e = obs[:, dims]
    out = []

    def emit(bb, mask, cell, z, dec, pred=None, value=None, metric=None):
        if pred is not None:
            v = obs[t][:, 9:18]  # current joint velocity: copying it already explains much of a_t (copycat check)
            for name, idx in SL.items():
                out.append(dict(bb=bb, mask=mask, cell=cell, z=z, decoder=dec, metric=name, value=r2(pred, act[t], idx)))
                out.append(dict(bb=bb, mask=mask, cell=cell, z=z, decoder=dec, metric=name + '_chg',
                                value=r2(pred - v, act[t] - v, idx)))
        else:
            out.append(dict(bb=bb, mask=mask, cell=cell, z=z, decoder=dec, metric=metric, value=value))

    for bb in [int(x) for x in args.bbs.split(',')]:
        name = f'{ENV}__qsia_k{args.k}__sd{bb}'
        bdir = os.path.join('checkpoints', name)
        base = Backbone(bdir, obs, act.shape[1], epoch=args.epoch)
        k = base.subgoal_steps
        cand = pair_rows(term, np.arange(len(obs)), k)
        t = np.sort(np.random.RandomState(0).choice(cand, min(args.n_test, len(cand)), replace=False))
        rng = np.random.RandomState(1)
        g = np.minimum(t + rng.geometric(1 - float(base.config['discount']), len(t)), goal_rows(term, t, 10 ** 9))
        sub = {'hind': obs[t + k], 'plan': base.plan(obs[t], obs[g], seed=1000 + bb),
               'task': base.plan(obs[t], task_goals(obs, term, t), seed=3000 + bb)}
        psi = base.psi(obs[t])
        zs = {zt: base.z(obs[t], s) for zt, s in sub.items()}
        fe = EffectModel.load(os.path.join(args.fe_root, name + args.fe_suffix, 'fe_h1.pkl'))
        f = jax.jit(fe.__call__)
        e_hat = {}
        for zt, z in zs.items():
            dhat = np.asarray(f(EffectModel.fe_input(psi, e[t], z)))
            e_hat[zt] = e[t] + dhat
            for grp, gi in effect_groups(ENV, len(dims), args.space).items():
                emit(bb, '-', '-', zt, 'F_e', value=r2(dhat, e[t + 1] - e[t], gi), metric=grp)
        for m in [int(x) for x in args.masks.split(',')]:
            for cell in args.cells.split(','):
                idm = EffectModel.load(os.path.join(args.idm_root, f'{ENV}-{cell}-m{m}{args.idm_suffix}', f'idm_h1_s{bb}.pkl'))
                fi = jax.jit(idm.__call__)
                emit(bb, m, cell, '-', 'IDMtrue', np.asarray(fi(EffectModel.idm_input(e[t], e[t + 1]))))
                for zt in zs:
                    emit(bb, m, cell, zt, 'E', np.asarray(fi(EffectModel.idm_input(e[t], e_hat[zt]))))
                if args.no_k:
                    continue
                kp = None
                for grp in args.k_group.split(','):
                    p = os.path.join('exp/offlinerl-finetune', grp, f'kitchen_K_k{args.k}_{cell}_m{m}_sd{bb}', 'final.pkl')
                    if os.path.exists(p):
                        kp = p
                        break
                if kp is None:
                    print(f'  no K run for {cell} m{m} sd{bb}', flush=True)
                    continue
                kb = Backbone(bdir, obs, act.shape[1], epoch=args.epoch, k_modules=kp)
                for zt, s in sub.items():
                    mean, one = kb.k_actions(obs[t], s, seed=2000 + bb)
                    emit(bb, m, cell, zt, 'K', mean)
                    emit(bb, m, cell, zt, 'K1', one)
                del kb
        print(f'bb{bb}: {len(t)} rows', flush=True)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out + '.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    # summary: mean over backbones and masks
    lines = [f'Kitchen offline probes ({args.space} reader, F_e {args.fe_suffix or "default"}), R2 vs true actions on val rows '
             f'(_chg: R2 of a_t - qvel_t, the part copying the velocity cannot explain); mean over bb x mask']
    keys = sorted({(r['decoder'], r['cell'], r['z'], r['metric']) for r in out})
    for dec, cell, z, met in keys:
        v = [r['value'] for r in out if (r['decoder'], r['cell'], r['z'], r['metric']) == (dec, cell, z, met)]
        lines.append(f'  {dec:8s} {cell:10s} z={z:5s} {met:9s} {np.mean(v):7.3f}  (n={len(v)})')
    with open(args.out + '.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
