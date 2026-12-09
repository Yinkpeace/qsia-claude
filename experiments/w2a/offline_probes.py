"""Offline probes O1-O4 and the G-O readout (PLAN_2026-12-07.md W2a, gate G-O), on the target's val split.

Every decoder is scored on the same target rows of <env>-val.npz (true actions are used only for scoring) and, per
backbone, on the same planner subgoals, so the comparisons are paired.

z sources
  hind  z = intention_rep(s_t, s_{min(t+k, end)}): the hindsight goal used in training (the crossbench setting).
  plan  the backbone's planner, as in QSIAAgent.sample_actions: goal g = s_{min(t+Delta, end)} with Delta ~
        Geometric(1 - discount), the actor's trajectory-goal distribution; 32 flow samples of high_actor_flow, the one
        high_critic rates best is the subgoal; z = intention_rep(s_t, subgoal). This is what the closed loop feeds.
Decoders (arm and gripper R2, the crossbench convention)
  K       the S0/k_rest fine-tuned QSIA low level of a label cell (final.pkl = protocol checkpoint; best.pkl = ES row),
          fed the same subgoal; 'K' is the mean of 16 flow samples (the conditional mean, comparable to the MSE
          models), 'K1' a single sample (what is executed).
  E       IDM_h,src(e_t, e_t + F_e,h(psi, e_t, z)), the composite; IDM seed = backbone seed.
  IDMtrue IDM_h,src(e_t, e_{t+h}) on the true next effect: the ceiling for E.
Probes
  O1  effect-IDM quality: IDMtrue arm R2 per source at h = 1. G-O: >= 0.90.
  O2  F_e quality: R2 of the predicted e_{t+h} - e_t (all effect dims, hind z); with plan z the same number measures
      how far the planner's z moves F_e from the data's future (no target exists for it).
  O3  gap closure, per z source: offline K gap = K_in - K_src; closure = (E_src - K_src) / (K_in - K_src);
      E_src vs IDMtrue_src. G-O (plan z): closure >= 0.5 and IDMtrue_src - E_src <= 0.08. Also D_off = K gap - E gap.
  O4  horizon dose-response (P2): IDMtrue gap and E gap (in - src) at h = 1, 2, 5, 10.
  cov_e  share of the target's (e_t, e_{t+1} - e_t) within the source kNN radius (95th percentile of held-out source
      nearest-neighbour distances to the source training labels), in the source IDM's input standardisation.
Outputs: <out>.csv (one row per number) and <out>.txt (the G-O summary, mean +- 95% t over backbones).

Usage: python experiments/w2a/offline_probes.py --env_name=cube-double-play-v0 --bbs=0,1,2,3,4 \
           --cells=id10k,noisy10k --horizons=1,2,5,10 --out=results/w2a/offline_cube
Each non-id cell is compared with its in-domain twin of the same budget (twin()), when that cell is listed.
"""
import argparse
import csv
import glob
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from utils.effects import (Backbone, EffectModel, action_slices, effect_dims, effect_groups, goal_rows,  # noqa: E402
                           pair_rows, r2)
from utils.protocol import holdout_by_trajectory  # noqa: E402

D = os.path.expanduser('~/.ogbench/data/')
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def label_file(env, cell):
    """Cell tag -> label file (as experiments/s0/make_jobs_k_rest.sh)."""
    noisy = env.replace('play', 'noisy')
    if cell.startswith(('gain', 'wp')):  # W5c sources: gain2p5_10k, gain5_10k, gain10_10k; R3 waypoint: wphigh_10k
        return f'{env.replace("-play-v0", "")}-{cell.split("_")[0]}-v0-100k-n10000-random-m0.npz'
    return {'id10k': f'{env}-100k-n10000-random-m0.npz', 'id100k': f'{env}-100k-n100000-random-m0.npz',
            'noisy10k': f'{noisy}-100k-n10000-random-m0.npz', 'noisy100k': f'{noisy}-100k-n100000-random-m0.npz',
            'sig10k': f'{env}-100k-anoise0p2-n10000-random-m0.npz',
            'explore10k': 'antmaze-large-explore-v0-100k-n10000-random-m0.npz',
            'explore100k': 'antmaze-large-explore-v0-100k-n100000-random-m0.npz'}[cell]


def twin(cell):
    """The in-domain cell with the same label budget: noisy100k -> id100k, sig10k -> id10k, explore10k -> id10k."""
    return 'id' + cell[len(cell.rstrip('0123456789k')):] if not cell.startswith('id') else cell


def k_run(root, env, cell, bb, ckpt):
    short = ''.join(env.split('-')[:2])
    hits = sorted(glob.glob(os.path.join(root, '*', f'{short}_K_{cell}_m0_sd{bb}', ckpt)))
    return hits[0] if hits else None


def mean_ci(xs):
    xs = [x for x in xs if np.isfinite(x)]
    n = len(xs)
    if n == 0:
        return float('nan'), float('nan'), 0
    m = float(np.mean(xs))
    if n < 2:
        return m, float('nan'), n
    return m, T95.get(n - 1, 2.0) * float(np.std(xs, ddof=1)) / np.sqrt(n), n


def cov_e(src_tr, src_sv, tgt, chunk=1024):
    """Share of tgt within the 95th percentile of src_sv -> src_tr nearest-neighbour distances (standardised inputs)."""
    S = jnp.asarray(src_tr)
    s2 = jnp.sum(S ** 2, 1)

    @jax.jit
    def nn(q):
        d2 = jnp.sum(q ** 2, 1)[:, None] - 2 * q @ S.T + s2[None, :]
        return jnp.sqrt(jnp.maximum(jnp.min(d2, 1), 0))

    dist = lambda Q: np.concatenate([np.asarray(nn(jnp.asarray(Q[i:i + chunk]))) for i in range(0, len(Q), chunk)])
    radius = np.percentile(dist(src_sv), 95)
    return float((dist(tgt) <= radius).mean()), float(radius)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env_name', required=True)
    ap.add_argument('--bbs', default='0,1,2,3,4')
    ap.add_argument('--cells', default='id10k,noisy10k')
    ap.add_argument('--horizons', default='1')
    ap.add_argument('--n_test', type=int, default=20000)
    ap.add_argument('--ckpt_root', default='checkpoints')
    ap.add_argument('--idm_dir', default='checkpoints/effects/idm')
    ap.add_argument('--fe_dir', default='checkpoints/effects/fe')
    ap.add_argument('--k_root', default='exp/offlinerl-finetune', help='K runs: <k_root>/<group>/<name>/final.pkl')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    env, bbs = args.env_name, [int(b) for b in args.bbs.split(',')]
    cells, hs = args.cells.split(','), [int(h) for h in args.horizons.split(',')]

    val = np.load(os.path.join(D, f'{env}-val.npz'))
    obs, act, term = val['observations'], val['actions'], val['terminals']
    dims = effect_dims(env, obs.shape[1])
    e = obs[:, dims]
    sl = action_slices(env, act.shape[1])
    rows_out = []

    def emit(bb, probe, cell, h, z, dec, pred=None, value=None, extra=''):
        vals = {name: r2(pred, act[t], idx) for name, idx in sl.items()} if pred is not None else {'value': value}
        for metric, v in vals.items():
            rows_out.append(dict(env=env, bb=bb, probe=probe, cell=cell, h=h, z=z, decoder=dec, metric=metric,
                                 value=v, note=extra))

    for bb in bbs:
        t0 = time.time()
        bdir = os.path.join(args.ckpt_root, f'{env}__clean__qsia__sd{bb}')
        base = Backbone(bdir, obs, act.shape[1])
        k = base.subgoal_steps
        cand = pair_rows(term, np.arange(len(obs)), max(max(hs), k))
        t = np.sort(np.random.RandomState(0).choice(cand, min(args.n_test, len(cand)), replace=False))
        rng = np.random.RandomState(1)
        end = goal_rows(term, t, 10 ** 9)                                # last row of t's trajectory
        g = np.minimum(t + rng.geometric(1 - float(base.config['discount']), len(t)), end)
        sub = {'hind': obs[t + k], 'plan': base.plan(obs[t], obs[g], seed=1000 + bb)}
        emit(bb, 'planner', '-', k, 'plan', 'subgoal_vs_s_t+k', value=r2(sub['plan'][:, dims], obs[t + k][:, dims]))
        psi = base.psi(obs[t])
        zs = {zt: base.z(obs[t], s) for zt, s in sub.items()}

        # F_e predictions (O2) and composites (O3, O4)
        e_hat = {}
        for h in hs:
            fe = EffectModel.load(os.path.join(args.fe_dir, f'{env}__clean__qsia__sd{bb}', f'fe_h{h}.pkl'))
            f = jax.jit(fe.__call__)
            for zt, z in zs.items():
                d = np.asarray(f(EffectModel.fe_input(psi, e[t], z)))
                e_hat[(h, zt)] = e[t] + d
                for grp, gi in effect_groups(env, len(dims)).items():
                    emit(bb, 'O2', '-', h, zt, 'F_e', value=r2(d, e[t + h] - e[t], gi), extra=grp)
                    rows_out[-1]['metric'] = grp
        for cell in cells:
            stem = os.path.splitext(label_file(env, cell))[0]
            for h in hs:
                path = os.path.join(args.idm_dir, stem, f'idm_h{h}_s{bb}.pkl')
                if not os.path.exists(path):
                    print(f'  missing {path}', flush=True)
                    continue
                idm = EffectModel.load(path)
                f = jax.jit(idm.__call__)
                emit(bb, 'O1' if h == 1 else 'O4', cell, h, '-', 'IDMtrue',
                     np.asarray(f(EffectModel.idm_input(e[t], e[t + h]))))
                for zt in zs:
                    emit(bb, 'O3' if h == 1 else 'O4', cell, h, zt, 'E',
                         np.asarray(f(EffectModel.idm_input(e[t], e_hat[(h, zt)]))))
                if h == 1:                                               # coverage of the target by the source labels
                    lab = np.load(os.path.join(D, label_file(env, cell)))
                    tv, vi, _ = holdout_by_trajectory(dict(lab), 0.1, 0)
                    le = lab['observations'][:, dims]
                    x = lambda E, r: (np.concatenate([E[r], E[r + 1] - E[r]], 1) - idm.blob['in_mean']) / idm.blob['in_std']
                    lt = lab['terminals']
                    c, rad = cov_e(x(le, pair_rows(lt, np.nonzero(tv > 0)[0], 1)), x(le, pair_rows(lt, vi, 1)), x(e, t))
                    emit(bb, 'cov_e', cell, 1, '-', 'kNN', value=c, extra=f'radius {rad:.3f}')
            for ckpt, dec in (('final.pkl', 'K'), ('best.pkl', 'K_es')):
                path = k_run(args.k_root, env, cell, bb, ckpt)
                if path is None:
                    continue
                kb = Backbone(bdir, obs, act.shape[1], k_modules=path)
                for zt, s in sub.items():
                    mean, one = kb.k_actions(obs[t], s, seed=2000 + bb)
                    emit(bb, 'O3', cell, k, zt, dec, mean)
                    if dec == 'K':
                        emit(bb, 'O3', cell, k, zt, 'K1', one)
                del kb
        print(f'{env} bb{bb}: {len(t)} target rows, {time.time() - t0:.0f}s', flush=True)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out + '.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    summarize(rows_out, env, cells, hs, bbs, args.out + '.txt')


def summarize(rows, env, cells, hs, bbs, path):
    get = {}
    for r in rows:
        get[(r['bb'], r['probe'], r['cell'], r['h'], r['z'], r['decoder'], r['metric'])] = r['value']

    def val(bb, probe, cell, h, z, dec, metric='arm'):
        return get.get((bb, probe, cell, h, z, dec, metric), float('nan'))

    def fmt(xs):
        m, hw, n = mean_ci(xs)
        return f'{m:7.3f} +- {hw:5.3f} (n={n})' if n > 1 else f'{m:7.3f} (n={n})'

    k_h = next((r['h'] for r in rows if r['probe'] == 'O3' and r['decoder'] == 'K'), None)
    L = [f'Offline probes, {env}, backbones {bbs}: arm R2 on the target val split, mean +- 95% t over backbones']
    L.append(f'\nPlanner subgoal vs the data\'s s_t+k (effect dims, R2): '
             f'{fmt([val(b, "planner", "-", k_h, "plan", "subgoal_vs_s_t+k", "value") for b in bbs])}')
    L.append('\nO1  effect IDM on the true next effect (h=1); G-O needs >= 0.90')
    for c in cells:
        L.append(f'  {c:11s} arm {fmt([val(b, "O1", c, 1, "-", "IDMtrue") for b in bbs])}   gripper '
                 f'{fmt([val(b, "O1", c, 1, "-", "IDMtrue", "gripper") for b in bbs])}')
    L.append('\nO2  F_e: R2 of e_{t+h} - e_t, position-like and velocity dims (plan z: distance from the data\'s '
             'future, not an error)')
    groups = sorted({r['metric'] for r in rows if r['probe'] == 'O2'})
    for h in hs:
        for grp in groups:
            L.append(f'  h={h:<2d} {grp:4s} hind {fmt([val(b, "O2", "-", h, "hind", "F_e", grp) for b in bbs])}   plan '
                     f'{fmt([val(b, "O2", "-", h, "plan", "F_e", grp) for b in bbs])}')
    L.append('\ncov_e  share of target (e_t, de) inside the source kNN radius')
    for c in cells:
        L.append(f'  {c:11s} {fmt([val(b, "cov_e", c, 1, "-", "kNN", "value") for b in bbs])}')
    for zt in ('plan', 'hind'):
        L.append(f'\nO3  decoders with {zt} z (h=1 for E; K at its k={k_h}); arm R2')
        for c in cells:
            parts = [f'{d} {fmt([val(b, "O3", c, k_h if d.startswith("K") else 1, zt, d) for b in bbs])}'
                     for d in ('K', 'K1', 'K_es', 'E')]
            parts.append(f'IDMtrue {fmt([val(b, "O1", c, 1, "-", "IDMtrue") for b in bbs])}')
            L.append(f'  {c:11s} ' + ' | '.join(parts))
        for c in cells:
            in_cell = twin(c)
            if c == in_cell or in_cell not in cells:
                continue
            kin = lambda b: val(b, 'O3', in_cell, k_h, zt, 'K')
            ksrc = lambda b: val(b, 'O3', c, k_h, zt, 'K')
            esrc = lambda b: val(b, 'O3', c, 1, zt, 'E')
            ein = lambda b: val(b, 'O3', in_cell, 1, zt, 'E')
            gap = [kin(b) - ksrc(b) for b in bbs]
            clo = [(esrc(b) - ksrc(b)) / (kin(b) - ksrc(b)) if kin(b) - ksrc(b) > 1e-6 else float('nan') for b in bbs]
            to_true = [val(b, 'O1', c, 1, '-', 'IDMtrue') - esrc(b) for b in bbs]
            d_off = [(kin(b) - ksrc(b)) - (ein(b) - esrc(b)) for b in bbs]
            L.append(f'  {in_cell} vs {c}: K gap {fmt(gap)} | closure {fmt(clo)} | IDMtrue - E {fmt(to_true)} | '
                     f'D_off {fmt(d_off)}')
            if zt == 'plan':
                m_c, m_t = mean_ci(clo)[0], mean_ci(to_true)[0]
                L.append(f'    G-O (plan z): closure >= 0.5 {"PASS" if m_c >= 0.5 else "FAIL"}; IDMtrue - E <= 0.08 '
                         f'{"PASS" if m_t <= 0.08 else "FAIL"}; IDM >= 0.90 '
                         f'{"PASS" if mean_ci([val(b, "O1", c, 1, "-", "IDMtrue") for b in bbs])[0] >= 0.90 else "FAIL"}')
    if len(hs) > 1:
        L.append('\nO4  horizon dose-response (in - src arm R2 gap; P2 predicts growth with h)')
        for c in cells:
            in_cell = twin(c)
            if c == in_cell or in_cell not in cells:
                continue
            for h in hs:
                gi = [val(b, 'O1' if h == 1 else 'O4', in_cell, h, '-', 'IDMtrue') -
                      val(b, 'O1' if h == 1 else 'O4', c, h, '-', 'IDMtrue') for b in bbs]
                ge = [val(b, 'O3' if h == 1 else 'O4', in_cell, h, 'hind', 'E') -
                      val(b, 'O3' if h == 1 else 'O4', c, h, 'hind', 'E') for b in bbs]
                L.append(f'  {c:11s} h={h:<2d} IDM_h on true e_t+h gap {fmt(gi)} | E-h (hind z) gap {fmt(ge)}')
    text = '\n'.join(L)
    print(text)
    with open(path, 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
