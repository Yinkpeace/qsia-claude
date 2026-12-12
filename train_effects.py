"""Train the effects-decoding modules (PLAN_2026-12-07.md W2a; selection rules from §3).

IDM_h on SOURCE labels:   a_t ~ IDM_h(e_t, e_{t+h} - e_t)
  - Labelled rows are the label file's valids > 0. The selection split is utils.protocol.holdout_by_trajectory with
    --val_frac 0.1 and --val_seed 0, so it is exactly the hold-out the K runs of the same label file use.
  - Model: MLP 64 x 64 (--hidden). Selection: lowest standardised MSE on the held-out source labels, checked every 250
    steps, up to 20k steps. W2a (12-08) chose the width and cap on dev data by that same held-out source loss: from
    512x3/8k (the §3 draft) to 64x64/20k it falls in every tested cell (cube, scene, antmaze; 10k and 100k), e.g.
    cube noisy10k 0.060 -> 0.031; target R2 was only read afterwards (cube noisy10k arm 0.78 -> 0.92).
  - Input statistics come from every row of the label file (states only, no labels).
  python train_effects.py idm --env_name=cube-double-play-v0 \
      --train_dataset=cube-double-noisy-v0-100k-n10000-random-m0.npz --h=1,2,5,10 --seed=0
  -> checkpoints/effects/idm/<label file stem>/idm_h<h>_s<seed>.pkl

F_e,h on TARGET action-free data, one head per backbone and horizon:   e_{t+h} - e_t ~ F_e,h(psi(s_t), e_t, z)
  - QSIA: psi = state_rep(s_t), z = intention_rep(s_t, s_{min(t+k, end)}), k = subgoal_steps; HIQL: psi = s_t,
    z = goal_rep([s_t; s_{min(t+k, end)}]), k = actor_subgoal_steps (utils.effects.load_backbone)
    (the low-actor goal of training). The actions of the target files are never read.
  - Data: <env>-900k.npz (the backbone's pretraining split). Selection: the same loss on <env>-val.npz (target states,
    no actions: legitimate under §3), every 1,000 steps.
  python train_effects.py fe --env_name=cube-double-play-v0 --backbone=checkpoints/cube-double-play-v0__clean__qsia__sd0 \
      --h=1,2,5,10
  -> checkpoints/effects/fe/<backbone name>/fe_h<h>.pkl

Each file holds the model, its statistics, the selection curve and a record of the inputs (EffectModel.load reads it).
"""
import argparse
import json
import os
import time

import numpy as np

D = os.path.expanduser('~/.ogbench/data/')


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)


def load_npz(name, keys):
    z = np.load(os.path.join(D, name))
    return {k: z[k] for k in keys if k in z.files}


def train_idm(args):
    from utils.effects import effect_dims, fit_mlp, pair_rows, save_blob, stats
    from utils.protocol import holdout_by_trajectory

    data = load_npz(args.train_dataset, ('observations', 'actions', 'terminals', 'valids'))
    obs, act, term = data['observations'], data['actions'], data['terminals']
    psi_backbone = None
    if args.space == 'psi':  # E-psi: the effect is psi = state_rep(s) of one backbone; the IDM serves that backbone only
        from utils.effects import load_backbone
        if not args.backbone or not os.path.normpath(args.backbone).endswith(f'sd{args.seed}'):
            raise SystemExit('--space=psi needs --backbone=<...__sd<seed>> (the IDM of seed b serves backbone b)')
        bbm = load_backbone(args.backbone, obs, act.shape[1], epoch=args.restore_epoch)
        e = bbm.psi(obs)
        dims = np.arange(e.shape[1])
        psi_backbone = args.backbone
    else:
        dims = effect_dims(args.env_name, obs.shape[1], args.space)
        e = obs[:, dims]
    train_valids, val_idxs, info = holdout_by_trajectory(data, args.val_frac, args.val_seed)
    train_rows = np.nonzero(train_valids > 0)[0]
    stem = os.path.splitext(args.train_dataset)[0]
    tag = '' if args.space == 'robot' else f'__{args.space}'
    variant = None
    if args.variant != 'none':  # A1 / A7 (PLAN §4 "True vs F-predicted next effect"), h = 1, one backbone's F_e
        if args.h != [1] or not args.fe_blob or args.space != 'robot':
            raise SystemExit('--variant needs --h=1, --fe_blob and the robot effect space')
        variant = fe_variant(args, obs, term, e, dims, act.shape[1])
        tag += variant['tag']
    out_dir = os.path.join(args.out_dir, stem + tag)
    for h in args.h:
        path = os.path.join(out_dir, f'idm_h{h}_s{args.seed}.pkl')
        if os.path.exists(path) and not args.overwrite:
            log(f'skip {path} (exists)')
            continue
        tr, sv = pair_rows(term, train_rows, h), pair_rows(term, val_idxs, h)
        allr = pair_rows(term, np.arange(len(obs)), h)
        if variant and variant['kind'] == 'a1':
            nxt = variant['fe_next']  # F_e's predicted e_{t+1} - e_t at every pair row of the label file
            x = lambda r: np.concatenate([e[r], nxt[r]], 1)
        else:
            x = lambda r: np.concatenate([e[r], e[r + h] - e[r]], 1)
        log(f'IDM h={h} {args.train_dataset}: {len(tr)} train / {len(sv)} held-out labelled pairs'
            + (f' ({variant["desc"]})' if variant else ''))
        noise, x_sv = None, x(sv)
        if variant and variant['kind'] == 'a7':
            pool = variant['pool']
            noise = dict(pool=pool, cols=(len(dims), 2 * len(dims)), scale=args.noise_scale)
            draw = np.random.default_rng(args.seed + 1000).integers(len(pool), size=len(sv))
            x_sv = x_sv.copy()
            x_sv[:, len(dims):] += args.noise_scale * pool[draw]  # one fixed draw for the held-out selection
        blob = fit_mlp(x(tr), act[tr], x_sv, act[sv], seed=args.seed, steps=args.steps, eval_every=args.eval_every,
                       hidden=args.hidden, in_norm=stats(x(allr)), log=log, noise=noise)
        blob.update(kind='idm', h=h, env_name=args.env_name, space=args.space, effect_dims=dims.tolist(),
                    inputs='concat(e_t, e_{t+h} - e_t)', target='a_t',
                    meta=dict(train_dataset=args.train_dataset, holdout=info, selection='held-out source labels, '
                              'standardised MSE', written_at=time.strftime('%Y-%m-%d %H:%M:%S'), backbone=psi_backbone,
                              variant=(dict(kind=variant['kind'], desc=variant['desc'], fe_blob=args.fe_blob,
                                            noise_scale=args.noise_scale) if variant else None)))
        save_blob(path, blob)
        log(f'  -> {path}')


def fe_variant(args, obs, term, e, dims, act_dim):
    """A1: F_e's predicted next effect for every pair row of the label file (hindsight z from the file's own trajectory,
    as F_e was trained). A7: the pool of F_e residuals (e_{t+1} - e_t) - F_e on the target val split (no actions)."""
    import pickle

    from utils.effects import EffectModel, batched, goal_rows, load_backbone, pair_rows

    with open(args.fe_blob, 'rb') as f:
        fb = pickle.load(f)
    if fb['kind'] != 'fe' or int(fb['h']) != 1 or list(fb['effect_dims']) != dims.tolist():
        raise SystemExit(f'{args.fe_blob}: need an h = 1 F_e on effect dims {dims.tolist()}')
    fe = EffectModel(fb)
    bb = load_backbone(fb['meta']['backbone'], obs, act_dim, epoch=int(fb['meta']['restore_epoch']))
    if bb.subgoal_steps != int(fb['subgoal_steps']):
        raise SystemExit('backbone subgoal_steps differ from the F_e file')

    def predict(o, t, ee):
        rows = pair_rows(t, np.arange(len(o)), 1)
        x = np.concatenate([bb.psi(o[rows]), ee[rows], bb.z(o[rows], o[goal_rows(t, rows, bb.subgoal_steps)])], 1)
        return rows, batched(fe, x)

    if args.variant == 'a1':
        rows, pred = predict(obs, term, e)
        nxt = np.full(e.shape, np.nan, np.float32)
        nxt[rows] = pred
        return dict(kind='a1', tag='__a1', fe_next=nxt,
                    desc=f'A1: IDM input e_t, F_e(psi, e_t, z_hindsight) from {args.fe_blob}')
    if args.variant == 'a7':
        v = load_npz(f'{args.env_name}-val.npz', ('observations', 'terminals'))
        ev = v['observations'][:, dims]
        rows, pred = predict(v['observations'], v['terminals'], ev)
        pool = ((ev[rows + 1] - ev[rows]) - pred).astype(np.float32)
        tag = f'__a7x{args.noise_scale:g}'.replace('.', 'p')
        return dict(kind='a7', tag=tag, pool=pool,
                    desc=f'A7: true next effect + {args.noise_scale:g} x bootstrap F_e residual ({len(pool)} target val '
                         f'residuals from {args.fe_blob})')
    raise SystemExit(f'unknown variant {args.variant}')


def train_fe(args):
    import jax.numpy as jnp

    from utils.effects import effect_dims, fit_mlp, goal_rows, load_backbone, pair_rows, save_blob

    env = args.env_name
    tr_d = load_npz(args.data or f'{env}-900k.npz', ('observations', 'terminals'))      # no actions loaded
    sv_d = load_npz(args.sel_data or f'{env}-val.npz', ('observations', 'terminals'))
    act_dim = np.load(os.path.join(D, f'{env}-val.npz'))['actions'].shape[1]
    bb = load_backbone(args.backbone, tr_d['observations'], act_dim, epoch=args.restore_epoch)
    k = bb.subgoal_steps
    if args.space == 'psi':
        if bb.config['agent_name'] != 'qsia':
            raise SystemExit('--space=psi is defined for QSIA backbones only')
        dims = np.arange(bb.psi_dim)
    else:
        dims = effect_dims(env, tr_d['observations'].shape[1], args.space)
    name = os.path.basename(os.path.normpath(args.backbone))
    out_dir = os.path.join(args.out_dir, name + ('' if args.space == 'robot' else f'__{args.space}')
                           + ('' if args.z_source == 'hind' else f'__z{args.z_source}'))
    if args.z_source == 'plan' and bb.config['agent_name'] != 'qsia':
        raise SystemExit('--z_source=plan is defined for QSIA backbones only')

    def features(d, seed):
        o, t = d['observations'], d['terminals']
        rows = np.arange(len(o))
        t0 = time.time()
        psi = bb.psi(o, host=False)
        e = psi if args.space == 'psi' else jnp.asarray(o[:, dims])
        if args.z_source == 'plan':
            rng = np.random.RandomState(seed)
            g = np.minimum(rows + rng.geometric(1 - float(bb.config['discount']), len(rows)), goal_rows(t, rows, 10 ** 9))
            sub = bb.plan(o, o[g], seed=seed)
        else:
            sub = o[goal_rows(t, rows, k)]
        x = jnp.concatenate([psi, e, bb.z(o, sub, host=False)], 1)  # on device
        log(f'  psi and z ({args.z_source}) for {len(o)} states (k={k}) in {time.time() - t0:.0f}s')
        return x, e, t

    x_tr, e_tr, t_tr = features(tr_d, 0)
    x_sv, e_sv, t_sv = features(sv_d, 1)
    for h in args.h:
        path = os.path.join(out_dir, f'fe_h{h}.pkl')
        if os.path.exists(path) and not args.overwrite:
            log(f'skip {path} (exists)')
            continue
        tr, sv = pair_rows(t_tr, np.arange(len(t_tr)), h), pair_rows(t_sv, np.arange(len(t_sv)), h)
        log(f'F_e h={h} {name}: {len(tr)} target pairs, {len(sv)} selection pairs')
        blob = fit_mlp(x_tr[tr], e_tr[tr + h] - e_tr[tr], x_sv[sv], e_sv[sv + h] - e_sv[sv], seed=args.seed,
                       steps=args.steps, eval_every=args.eval_every, hidden=args.hidden, log=log)
        blob.update(kind='fe', h=h, env_name=env, space=args.space, effect_dims=dims.tolist(),
                    inputs=bb.inputs, target='e_{t+h} - e_t', psi_dim=bb.psi_dim, z_dim=bb.z_dim, subgoal_steps=k,
                    host=bb.config['agent_name'], z_source=args.z_source,
                    meta=dict(backbone=args.backbone, restore_epoch=args.restore_epoch,
                              data=args.data or f'{env}-900k.npz', selection_data=args.sel_data or f'{env}-val.npz',
                              selection='target val, standardised MSE (no actions)',
                              written_at=time.strftime('%Y-%m-%d %H:%M:%S')))
        save_blob(path, blob)
        log(f'  -> {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kind', choices=['idm', 'fe'])
    ap.add_argument('--env_name', required=True, help='target environment (effect reader and, for fe, the data)')
    ap.add_argument('--h', default='1', help='comma-separated horizons')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--space', default='robot', choices=['robot', 'full', 'psi', 'pos', 'vel'],
                    help='psi: E-psi (effect = the backbone state_rep); idm then needs --backbone')
    ap.add_argument('--hidden', default=None, help='hidden widths, e.g. 64,64; default: 64,64 (idm), 512,512,512 (fe)')
    ap.add_argument('--steps', type=int, default=None, help='default: 20000 (both)')
    ap.add_argument('--eval_every', type=int, default=None, help='default: 250 (idm), 1000 (fe)')
    ap.add_argument('--out_dir', default=None, help='default: checkpoints/effects/<kind>')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--train_dataset', help='idm: label file')
    ap.add_argument('--val_frac', type=float, default=0.1)
    ap.add_argument('--val_seed', type=int, default=0)
    ap.add_argument('--variant', default='none', choices=['none', 'a1', 'a7'],
                    help='idm: A1 (input = F_e-predicted next effect) or A7 (true next effect + bootstrap F_e residual)')
    ap.add_argument('--fe_blob', default=None, help='idm --variant: the h = 1 F_e file of the backbone the IDM serves')
    ap.add_argument('--noise_scale', type=float, default=1.0, help='idm --variant=a7: residual scale (0.5 or 1)')
    ap.add_argument('--backbone', help='fe (and idm --space=psi): backbone directory (params_<epoch>.pkl, flags.json)')
    ap.add_argument('--restore_epoch', type=int, default=900000)
    ap.add_argument('--data', default=None, help='fe: target action-free file (default <env>-900k.npz)')
    ap.add_argument('--sel_data', default=None, help='fe: selection file (default <env>-val.npz; actions unused)')
    ap.add_argument('--z_source', default='hind', choices=['hind', 'plan'],
                    help="fe: z of the training and selection rows. hind (default): intention_rep(s_t, s_{min(t+k,end)}). "
                         "plan (QSIA, dev variant W7 DEV_E): intention_rep(s_t, planner subgoal toward the trajectory goal "
                         "s_{min(t+Delta,end)}, Delta ~ Geometric(1 - discount)), as the closed loop feeds it")
    args = ap.parse_args()
    args.h = [int(x) for x in args.h.split(',') if x.strip()]
    args.hidden = tuple(int(x) for x in (args.hidden or ('64,64' if args.kind == 'idm' else '512,512,512')).split(','))
    args.steps = args.steps or 20000
    args.eval_every = args.eval_every or (250 if args.kind == 'idm' else 1000)
    args.out_dir = args.out_dir or os.path.join('checkpoints', 'effects', args.kind)
    log(f'train_effects {json.dumps(vars(args))}')
    if args.kind == 'idm':
        if not args.train_dataset:
            ap.error('idm needs --train_dataset')
        train_idm(args)
    else:
        if not args.backbone:
            ap.error('fe needs --backbone')
        train_fe(args)


if __name__ == '__main__':
    main()
