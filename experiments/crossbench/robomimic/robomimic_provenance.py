"""Offline provenance test on RoboMimic v1.5 low-dim (Panda, OSC_POSE delta control, 20 Hz, same robot/controller in
every source). Question: does a one-step IDM a_t ~ f(s_t, s_{t+1}) transfer across label sources (other human operators,
operator quality, machine policy, other task) while the k-step conditional a_t ~ f(s_t, s_{t+k}) (QSIA-style intention
input) does not? k=0 (a_t ~ f(s_t), plain BC) is the no-future reference.

Target: 50 held-out proficient-human (PH) demos of the task, scored against their own labels.
Sources (matched to N_TR training pairs each, checkpoint chosen on held-out demos of the *source*):
  PH in-domain | MH better / okay / worse (2 other operators each) | MG early / late (SAC checkpoints with low / high
  success) | PH + synthetic N(0, 0.2) label noise, with and without source-side early stopping.
Cross-task (proprio-only state): sources = other tasks' PH/MH/MG, target = Can PH.
Usage: python robomimic_provenance.py <robomimic_root> <can|lift|square|cross> <out.csv>. Writes stdout + CSV."""
import csv
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn as nn

ROOT, WHICH, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
dev = 'cuda'
FULL = ['robot0_joint_pos', 'robot0_joint_vel', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos',
        'robot0_gripper_qvel', 'object']
PROP = FULL[:-1]
GROUPS = {'pos': slice(0, 3), 'rot': slice(3, 6), 'grip': slice(6, 7), 'arm': slice(0, 6)}
SEEDS = (0, 1, 2)
N_TE = 50
CFG = {'can': (10000, (0, 1, 10, 25)), 'square': (12000, (0, 1, 10, 25)), 'lift': (4000, (0, 1, 10)),
       'cross': (6000, (0, 1, 10))}  # (training pairs per source, horizons k); Lift demos are ~48 steps
N_TR, KS = CFG[WHICH]
FILES = {('can', 'ph'): 'can/ph/low_dim_v15.hdf5', ('can', 'mh'): 'can/mh/low_dim_v15.hdf5',
         ('can', 'mg'): 'can/mg/low_dim_sparse_v15.hdf5', ('lift', 'ph'): 'lift/ph/low_dim_v15.hdf5',
         ('lift', 'mh'): 'lift/mh/low_dim_v15.hdf5', ('lift', 'mg'): 'lift/mg/low_dim_sparse_v15.hdf5',
         ('square', 'ph'): 'square/ph/low_dim_v15.hdf5', ('square', 'mh'): 'square/mh/low_dim_v15.hdf5'}
_cache = {}


def load(task, kind, keys):
    key = (task, kind, tuple(keys))
    if key not in _cache:
        with h5py.File(f'{ROOT}/{FILES[(task, kind)]}', 'r') as h:
            names = sorted(h['data'].keys(), key=lambda s: int(s.split('_')[1]))
            demos = []
            for n in names:
                g = h['data'][n]
                o = np.concatenate([g['obs'][k][()] for k in keys], 1)
                o_end = np.concatenate([g['next_obs'][k][-1:] for k in keys], 1)
                demos.append((np.concatenate([o, o_end]).astype(np.float32),  # T+1 states
                              g['actions'][()].astype(np.float32),               # T actions
                              float(g['rewards'][()].max())))
            masks = {k: {x.decode() for x in h['mask'][k][()]} for k in h['mask']} if 'mask' in h else {}
        _cache[key] = dict(names=names, demos=demos, masks=masks, index={n: i for i, n in enumerate(names)})
    return _cache[key]


def build(demos, k):
    X, Y = [], []
    for S, A, _ in demos:
        t = np.arange(len(A) - k + 1) if k > 0 else np.arange(len(A))
        X.append(S[t] if k == 0 else np.concatenate([S[t], S[t + k] - S[t]], 1))
        Y.append(A[t])
    return np.concatenate(X), np.concatenate(Y)


def build_matched(demos, k, rng):
    """pairs from demos taken in the given order until >= N_TR, then subsampled to exactly N_TR."""
    out, n = [], 0
    for d in demos:
        out.append(d)
        n += len(d[1]) - (k - 1 if k > 0 else 0)
        if n >= N_TR:
            break
    X, Y = build(out, k)
    assert len(X) >= N_TR, (len(X), N_TR)
    sel = rng.choice(len(X), N_TR, replace=False)
    return X[sel], Y[sel], len(out)


class MLP(nn.Module):
    def __init__(self, i, o, h=512):
        super().__init__()
        L, d = [], i
        for _ in range(3):
            L += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]
            d = h
        self.net = nn.Sequential(*L, nn.Linear(d, o))

    def forward(self, x):
        return self.net(x)


def fit(xtr, ytr, xsv, ysv, xte, yte, seed, steps=6000, bs=512, every=200):
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0)
    sd[sd < 1e-6] = 1.0
    T = lambda a: torch.tensor(a, device=dev)
    xtr_t, ytr_t, xsv_t, ysv_t = T((xtr - mu) / sd), T(ytr), T((xsv - mu) / sd), T(ysv)
    xte_t, yte_t = T((xte - mu) / sd), T(yte)
    m = MLP(xtr.shape[1], ytr.shape[1]).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    g = torch.Generator(device=dev).manual_seed(seed)
    best, oracle, final = (np.inf, None, None), (np.inf, None), None
    for s in range(1, steps + 1):
        idx = torch.randint(0, len(xtr_t), (bs,), device=dev, generator=g)
        loss = ((m(xtr_t[idx]) - ytr_t[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % every == 0:
            with torch.no_grad():
                sv = ((m(xsv_t) - ysv_t) ** 2).mean().item()
                te = ((m(xte_t) - yte_t) ** 2).mean(0).cpu().numpy()
            final = te
            if sv < best[0]:
                best = (sv, s, te)
            if te[:6].mean() < oracle[0]:
                oracle = (te[:6].mean(), te)
    return best[1], best[2], oracle[1], final


ROWS = []
FIELDS = ['exp', 'task', 'source', 'k', 'seed', 'n_tr', 'n_src_demos', 'n_te', 'sel_step'] + \
         [f'r2_{g}' for g in GROUPS] + [f'r2_{g}_final' for g in GROUPS] + ['r2_arm_oracle']


def run(exp, task, source, k, seed, train, sv, te, var, rng, label_noise=None):
    """early-stopped (selected on held-out source demos) and final (6000 steps, no early stopping) scores."""
    xtr, ytr, n_demos = build_matched(train, k, rng)
    xsv, ysv = build(sv, k)
    if label_noise is not None:
        ytr = np.clip(ytr + rng.normal(0, label_noise, ytr.shape).astype(np.float32), -1, 1)
        ysv = np.clip(ysv + rng.normal(0, label_noise, ysv.shape).astype(np.float32), -1, 1)
    xte, yte = te
    t0 = time.time()
    step, mse, oracle, final = fit(xtr, ytr, xsv, ysv, xte, yte, seed)
    R = lambda m, sl: 1 - m[sl].mean() / var[sl].mean()
    row = dict(exp=exp, task=task, source=source, k=k, seed=seed, n_tr=len(xtr), n_src_demos=n_demos, n_te=len(xte),
               sel_step=step, r2_arm_oracle=R(oracle, GROUPS['arm']),
               **{f'r2_{g}': R(mse, sl) for g, sl in GROUPS.items()},
               **{f'r2_{g}_final': R(final, sl) for g, sl in GROUPS.items()})
    ROWS.append(row)
    print(f'{exp:5s} {task:6s} {source:26s} k={k:<2d} s{seed}  R2 pos {row["r2_pos"]:6.3f} rot {row["r2_rot"]:6.3f} '
          f'grip {row["r2_grip"]:6.3f} | arm sel {row["r2_arm"]:6.3f} final {row["r2_arm_final"]:6.3f} oracle '
          f'{row["r2_arm_oracle"]:6.3f} | grip final {row["r2_grip_final"]:6.3f} step {step:4d} ({time.time() - t0:.0f}s)',
          flush=True)
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(ROWS)


def mg_split(task, keys, rng, lo=0.05, hi=0.30):
    mg = load(task, 'mg', keys)
    succ = np.array([d[2] > 0 for d in mg['demos']])
    chunk = np.arange(len(succ)) // 300
    rate = np.array([succ[chunk == c].mean() for c in range(chunk.max() + 1)])
    early = [i for i in range(len(succ)) if rate[chunk[i]] <= lo]
    late = [i for i in range(len(succ)) if rate[chunk[i]] >= hi]
    return mg, rate, rng.permutation(early), rng.permutation(late)


def sources_for(task, keys, rng, ph_pool, ph_sv):
    """name -> (ordered train demos, selection demos)."""
    out = {'PH in-domain': (ph_pool, ph_sv)}
    mh = load(task, 'mh', keys)
    for q in ('better', 'okay', 'worse'):
        idx = rng.permutation([mh['index'][n] for n in sorted(mh['masks'][q])])
        out[f'MH {q}'] = ([mh['demos'][i] for i in idx[10:]], [mh['demos'][i] for i in idx[:10]])
    if (task, 'mg') in FILES:
        mg, rate, early, late = mg_split(task, keys, rng)
        print(f'# {task} MG success rate per 300-rollout chunk (numeric file order): {np.round(rate, 2).tolist()}; '
              f'early={len(early)} late={len(late)} rollouts', flush=True)
        out['MG early (low success)'] = ([mg['demos'][i] for i in early[10:]], [mg['demos'][i] for i in early[:10]])
        out['MG late (high success)'] = ([mg['demos'][i] for i in late[10:]], [mg['demos'][i] for i in late[:10]])
    return out


def exp_provenance(task):
    ph = load(task, 'ph', FULL)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(ph['demos']))
        te_demos = [ph['demos'][i] for i in perm[:N_TE]]
        ph_sv = [ph['demos'][i] for i in perm[N_TE:N_TE + 15]]
        ph_pool = [ph['demos'][i] for i in perm[N_TE + 15:]]
        srcs = sources_for(task, FULL, rng, ph_pool, ph_sv)
        for k in KS:
            te = build(te_demos, k)
            var = te[1].var(0)
            for name, (pool, sv) in srcs.items():
                run('prov', task, name, k, seed, pool, sv, te, var, np.random.default_rng(1000 + seed))
            if k in (1, 10):
                run('prov', task, 'PH + noise0.2', k, seed, ph_pool, ph_sv, te, var, np.random.default_rng(1000 + seed),
                    label_noise=0.2)


def exp_cross():
    """proprio-only state; target = Can PH held-out; sources from other tasks (same robot + controller)."""
    ph = load('can', 'ph', PROP)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(ph['demos']))
        te_demos = [ph['demos'][i] for i in perm[:N_TE]]
        srcs = {'Can PH in-domain (proprio)': ([ph['demos'][i] for i in perm[N_TE + 15:]],
                                               [ph['demos'][i] for i in perm[N_TE:N_TE + 15]])}
        for task in ('lift', 'square'):
            for kind in ('ph', 'mh'):
                d = load(task, kind, PROP)
                p = rng.permutation(len(d['demos']))
                srcs[f'{task} {kind.upper()} (proprio)'] = ([d['demos'][i] for i in p[15:]], [d['demos'][i] for i in p[:15]])
        mg, rate, early, late = mg_split('lift', PROP, rng)
        srcs['lift MG late (proprio)'] = ([mg['demos'][i] for i in late[15:]], [mg['demos'][i] for i in late[:15]])
        for k in KS:
            te = build(te_demos, k)
            var = te[1].var(0)
            for name, (pool, sv) in srcs.items():
                run('cross', 'can', name, k, seed, pool, sv, te, var, np.random.default_rng(1000 + seed))


if __name__ == '__main__':
    print(f'# N_TR={N_TR} training pairs per source, target = {N_TE} held-out PH demos, seeds {SEEDS}', flush=True)
    if WHICH == 'cross':
        exp_cross()
    else:
        exp_provenance(WHICH)
