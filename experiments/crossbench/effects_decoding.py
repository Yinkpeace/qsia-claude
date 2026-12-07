"""Offline test of 'decoding through effects' (Paper A) under label-provenance shift.
direct   : a_t ~ D(s_t, s_t+k), trained on SOURCE labels (QSIA-style k-step decoder).
composite: a_t ~ IDM(s_t, s_t + F(s_t, s_t+k)), where F predicts s_t+1 - s_t from (s_t, s_t+k - s_t) and is trained on
           TARGET-domain action-free states (no labels), and the one-step IDM is trained on SOURCE labels.
reference: D trained on in-domain target labels.
Kitchen: source = demos never completing X (other task), target = X-manipulation steps of held-out X demos; robot-only
         (18-d) and full-state inputs, all-state normalisation. RoboMimic: source = MH okay / MH worse / MG late,
         target = held-out PH demos, F trained on the PH pool's states.
Usage: python effects_decoding.py <kitchen_npz> <robomimic_root>. stdout only."""
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn as nn

dev = 'cuda'
KNPZ, RROOT = sys.argv[1], sys.argv[2]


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


def train(X, Y, Xsv, Ysv, seed, steps=8000, bs=1024, norm=None):
    """MSE regression with checkpoint selection on (Xsv, Ysv). Inputs and targets standardised. Returns predictor."""
    torch.manual_seed(seed)
    mx, sx = norm if norm is not None else (X.mean(0), np.maximum(X.std(0), 1e-6))
    my, sy = Y.mean(0), np.maximum(Y.std(0), 1e-6)
    T = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
    x, y, xs, ys = T((X - mx) / sx), T((Y - my) / sy), T((Xsv - mx) / sx), T((Ysv - my) / sy)
    m = MLP(X.shape[1], Y.shape[1]).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    g = torch.Generator(device=dev).manual_seed(seed)
    best, state = np.inf, None
    for s in range(1, steps + 1):
        i = torch.randint(0, len(x), (min(bs, len(x)),), device=dev, generator=g)
        loss = ((m(x[i]) - y[i]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % 250 == 0:
            with torch.no_grad():
                v = ((m(xs) - ys) ** 2).mean().item()
            if v < best:
                best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(state)
    m.eval()

    def predict(Xq):
        with torch.no_grad():
            return m(T((Xq - mx) / sx)).cpu().numpy() * sy + my
    return predict


def r2(P, Y, sl):
    return 1 - ((P - Y) ** 2)[:, sl].mean() / Y[:, sl].var(0).mean()


def compare(tag, S_lab, A_lab, S_lab_sv, A_lab_sv, S_af, S_af_sv, S_ref, A_ref, S_ref_sv, A_ref_sv, S_te, A_te, k, dims,
            arm, seed, all_states):
    """each S_* is a tuple (s_t, s_t+1, s_t+k) of arrays restricted to `dims`."""
    t0 = time.time()
    inp = lambda S, j: np.concatenate([S[0], S[j] - S[0]], 1)
    allx = np.concatenate([all_states[0], all_states[2] - all_states[0]], 1)
    nk = (allx.mean(0), np.maximum(allx.std(0), 1e-6))
    all1 = np.concatenate([all_states[0], all_states[1] - all_states[0]], 1)
    n1 = (all1.mean(0), np.maximum(all1.std(0), 1e-6))
    D_src = train(inp(S_lab, 2), A_lab, inp(S_lab_sv, 2), A_lab_sv, seed, norm=nk)
    D_ref = train(inp(S_ref, 2), A_ref, inp(S_ref_sv, 2), A_ref_sv, seed, norm=nk)
    IDM = train(inp(S_lab, 1), A_lab, inp(S_lab_sv, 1), A_lab_sv, seed, norm=n1)
    F = train(inp(S_af, 2), S_af[1] - S_af[0], inp(S_af_sv, 2), S_af_sv[1] - S_af_sv[0], seed, norm=nk)
    s1_hat = S_te[0] + F(inp(S_te, 2))
    comp = IDM(np.concatenate([S_te[0], s1_hat - S_te[0]], 1))
    oracle = IDM(inp(S_te, 1))
    res = dict(ref=r2(D_ref(inp(S_te, 2)), A_te, arm), direct=r2(D_src(inp(S_te, 2)), A_te, arm),
               composite=r2(comp, A_te, arm), idm_true_next=r2(oracle, A_te, arm))
    print(f'{tag:44s} k={k:<2d} s{seed}  arm R2: in-domain direct {res["ref"]:6.3f} | source direct {res["direct"]:6.3f} | '
          f'source IDM o F(target action-free) {res["composite"]:6.3f} | source IDM on true s_t+1 {res["idm_true_next"]:6.3f} '
          f'({time.time() - t0:.0f}s)', flush=True)
    return res


# ------------------------------------------------------------------ Franka Kitchen
def kitchen():
    import gymnasium_robotics.envs.franka_kitchen.kitchen_env as kenv
    Z = np.load(KNPZ)
    obs, act, ep, last, done, names = Z['obs59'], Z['actions'], Z['ep'], Z['is_last'], Z['tasks_done'], list(Z['task_names'])
    qpos30 = np.concatenate([obs[:, :9], obs[:, 18:39]], 1)
    n_ep = done.shape[0]

    def pairs(k, m):
        t = np.nonzero(~last)[0]
        t = t[m[ep[t]]]
        t = t[t + k < len(ep)]
        return t[ep[t + k] == ep[t]]

    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_ep)
        te_eps = np.zeros(n_ep, bool); te_eps[perm[:62]] = True
        sv_eps = np.zeros(n_ep, bool); sv_eps[perm[62:124]] = True
        tr_eps = ~(te_eps | sv_eps)
        for X in ('kettle', 'microwave'):
            xi, qi = names.index(X), kenv.OBS_ELEMENT_INDICES[X]
            src = ~done[:, xi]
            for variant, dims in (('robot-only', np.r_[0:18]), ('full state', np.r_[0:59])):
                for k in (10, 25):
                    St = lambda t: (obs[t][:, dims], obs[t + 1][:, dims], obs[t + k][:, dims])
                    te = pairs(k, done[:, xi] & te_eps)
                    te = te[np.abs(qpos30[te + 1][:, qi] - qpos30[te][:, qi]).max(1) > 1e-3]
                    lab, lab_sv = pairs(k, src & (tr_eps | te_eps)), pairs(k, src & sv_eps)
                    ref, ref_sv = pairs(k, done[:, xi] & tr_eps), pairs(k, done[:, xi] & sv_eps)
                    af, af_sv = pairs(k, tr_eps), pairs(k, sv_eps)          # action-free target-domain states
                    compare(f'kitchen {X:9s} {variant:10s} labels w/o {X}', St(lab), act[lab], St(lab_sv), act[lab_sv],
                            St(af), St(af_sv), St(ref), act[ref], St(ref_sv), act[ref_sv], St(te), act[te], k, dims,
                            slice(0, 7), seed, St(pairs(k, ~te_eps)))


# ------------------------------------------------------------------ RoboMimic
KEYS = ['robot0_joint_pos', 'robot0_joint_vel', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos',
        'robot0_gripper_qvel', 'object']


def rm_load(f, names_filter=None):
    with h5py.File(f'{RROOT}/{f}', 'r') as h:
        ks = sorted(h['data'].keys(), key=lambda s: int(s.split('_')[1]))
        masks = {k: {x.decode() for x in h['mask'][k][()]} for k in h['mask']} if 'mask' in h else {}
        out = {}
        for k in ks:
            if names_filter is not None and k not in names_filter:
                continue
            g = h['data'][k]
            o = np.concatenate([g['obs'][x][()] for x in KEYS], 1)
            e = np.concatenate([g['next_obs'][x][-1:] for x in KEYS], 1)
            out[k] = (np.concatenate([o, e]).astype(np.float32), g['actions'][()].astype(np.float32))
    return out, masks


def rm_pairs(demos, k):
    S0, S1, Sk, A = [], [], [], []
    for S, a in demos:
        t = np.arange(len(a) - k + 1)
        S0.append(S[t]); S1.append(S[t + 1]); Sk.append(S[t + k]); A.append(a[t])
    return (np.concatenate(S0), np.concatenate(S1), np.concatenate(Sk)), np.concatenate(A)


def robomimic():
    for task, n_tr in (('lift', 4000), ('square', 12000), ('can', 10000)):
        ph, _ = rm_load(f'{task}/ph/low_dim_v15.hdf5')
        mh, masks = rm_load(f'{task}/mh/low_dim_v15.hdf5')
        srcs = {q: [mh[n] for n in sorted(masks[q])] for q in ('okay', 'worse')}
        if task in ('lift', 'can'):
            with h5py.File(f'{RROOT}/{task}/mg/low_dim_sparse_v15.hdf5', 'r') as h:
                ks = sorted(h['data'].keys(), key=lambda s: int(s.split('_')[1]))
            late = set(ks[-300:])                                            # last SAC checkpoint
            mg, _ = rm_load(f'{task}/mg/low_dim_sparse_v15.hdf5', late)
            srcs['MG late'] = list(mg.values())
        phl = [ph[n] for n in sorted(ph, key=lambda s: int(s.split('_')[1]))]
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(phl))
            te_d, sv_d, pool = [phl[i] for i in perm[:50]], [phl[i] for i in perm[50:65]], [phl[i] for i in perm[65:]]
            for k in (10, 25) if task != 'lift' else (10,):
                S_te, A_te = rm_pairs(te_d, k)
                S_af, _ = rm_pairs(pool, k)                                     # PH pool as action-free target data
                S_af_sv, _ = rm_pairs(sv_d, k)
                S_ref, A_ref = rm_pairs(pool, k)
                S_ref_sv, A_ref_sv = rm_pairs(sv_d, k)
                for q, demos in srcs.items():
                    order = rng.permutation(len(demos))
                    sv_s = [demos[i] for i in order[:10]]
                    tr_s, n = [], 0
                    for i in order[10:]:
                        tr_s.append(demos[i]); n += len(demos[i][1]) - k + 1
                        if n >= n_tr:
                            break
                    S_lab, A_lab = rm_pairs(tr_s, k)
                    S_lab_sv, A_lab_sv = rm_pairs(sv_s, k)
                    allS = tuple(np.concatenate([a, b]) for a, b in zip(S_af, S_lab))
                    compare(f'robomimic {task:6s} labels from {q}', S_lab, A_lab, S_lab_sv, A_lab_sv, S_af, S_af_sv,
                            S_ref, A_ref, S_ref_sv, A_ref_sv, S_te, A_te, k, None, slice(0, 6), seed, allS)


if __name__ == '__main__':
    which = sys.argv[3] if len(sys.argv) > 3 else 'all'
    if which in ('all', 'kitchen'):
        kitchen()
    if which in ('all', 'robomimic'):
        robomimic()
