"""Offline identifiability test on visual/state Franka Kitchen (Minari D4RL/kitchen, 621 human demos).
Predict a_t from (x_t, x_{t+k}) for k in {0 (x_t only), 1 (one-step IDM), 10, 25 (QSIA-style k-step intention input)},
with x = 59-d state (MLP) or 64x64 RGB (CNN). Checkpoint chosen on held-out *source* episodes; scored on held-out target
episodes. Splits:
  in-domain : random 90/10 episodes.
  other-task: source = episodes that never complete subtask X; target = held-out episodes completing X, scored only on
              steps where X's object moves (|delta qpos| > 1e-3), i.e. while X is being manipulated.
Also: synthetic label noise (sigma 0.2) with and without source-side early stopping (state, in-domain).
Writes stdout only."""
import sys
import time

import numpy as np
import torch
import torch.nn as nn

torch.backends.cudnn.benchmark = True
dev = 'cuda'
Z = np.load('kitchen_pix64.npz')
obs59, pix, act, ep, last = Z['obs59'], Z['pix'], Z['actions'], Z['ep'], Z['is_last']
done, names = Z['tasks_done'], list(Z['task_names'])
import gymnasium_robotics.envs.franka_kitchen.kitchen_env as kenv  # noqa: E402

n_ep = done.shape[0]
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0  # episode split, label noise and init
rng = np.random.default_rng(SEED)
qpos30 = np.concatenate([obs59[:, :9], obs59[:, 18:39]], 1)
PIX_T = torch.tensor(pix, device=dev)  # uint8 on GPU, (N,64,64,3)
ARM, GRIP = slice(0, 7), slice(7, 9)


def pairs(k, ep_mask):
    """indices t with action and t+k in the same episode (k=0 -> t only)."""
    t = np.nonzero(~last)[0]
    t = t[ep_mask[ep[t]]]
    if k > 0:
        t = t[(t + k < len(ep))]
        t = t[ep[t + k] == ep[t]]
    return t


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


class CNN(nn.Module):
    def __init__(self, cin, o):
        super().__init__()
        g = lambda c: nn.GroupNorm(8, c)
        self.f = nn.Sequential(nn.Conv2d(cin, 32, 4, 2), g(32), nn.GELU(), nn.Conv2d(32, 64, 4, 2), g(64), nn.GELU(),
                               nn.Conv2d(64, 128, 3, 2), g(128), nn.GELU(), nn.Conv2d(128, 128, 3, 1), g(128), nn.GELU(),
                               nn.Flatten())
        self.h = nn.Sequential(nn.Linear(128 * 4 * 4, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, o))

    def forward(self, x):
        return self.h(self.f(x))


def make_x(kind, idx, k, mu=None, sd=None):
    idx_t = torch.tensor(idx, device=dev)
    if kind == 'state':
        x = torch.tensor(obs59[idx], device=dev)
        if k > 0:
            x = torch.cat([x, torch.tensor(obs59[idx + k] - obs59[idx], device=dev)], 1)
        return (x - mu) / sd
    im = PIX_T[idx_t].permute(0, 3, 1, 2).float() / 255.0
    if k > 0:
        im = torch.cat([im, PIX_T[idx_t + k].permute(0, 3, 1, 2).float() / 255.0], 1)
    return im


def fit(kind, k, tr, sv, te, y_override=None, steps=None, bs=None, early_stop=True, seed=None):
    seed = SEED if seed is None else seed
    torch.manual_seed(seed)
    steps = steps or (8000 if kind == 'state' else 6000)
    bs = bs or (1024 if kind == 'state' else 256)
    Y = torch.tensor(y_override if y_override is not None else act, device=dev)
    Yclean = torch.tensor(act, device=dev)
    mu = sd = None
    if kind == 'state':
        xs = obs59[tr]
        if k > 0:
            xs = np.concatenate([xs, obs59[tr + k] - obs59[tr]], 1)
        mu = torch.tensor(xs.mean(0), device=dev)
        sd = torch.tensor(np.maximum(xs.std(0), 1e-6), device=dev)
        model = MLP(xs.shape[1], 9).to(dev)
    else:
        model = CNN(6 if k > 0 else 3, 9).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    g = np.random.default_rng(seed)

    def evaluate(idx, y):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 4096):
                b = idx[i:i + 4096]
                out.append(((model(make_x(kind, b, k, mu, sd)) - y[torch.tensor(b, device=dev)]) ** 2))
        model.train()
        return torch.cat(out).mean(0).cpu().numpy()

    best, last_te = (np.inf, None, None), None
    for s in range(1, steps + 1):
        b = tr[g.integers(0, len(tr), bs)]
        loss = ((model(make_x(kind, b, k, mu, sd)) - Y[torch.tensor(b, device=dev)]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % 500 == 0 or s == steps:
            sv_loss = evaluate(sv, Y).mean()          # selection on held-out SOURCE labels (noisy if labels are noisy)
            te_mse = evaluate(te, Yclean)              # target scored against clean labels
            last_te = (s, te_mse)
            if sv_loss < best[0]:
                best = (sv_loss, s, te_mse)
    return (best[1], best[2]) if early_stop else last_te


def r2(mse, idx):
    v = act[idx].var(0)
    return 1 - mse[ARM].mean() / v[ARM].mean(), 1 - mse[GRIP].mean() / v[GRIP].mean()


def report(tag, kind, k, tr_m, sv_m, te_m, te_filter=None, **kw):
    tr, sv, te = pairs(k, tr_m), pairs(k, sv_m), pairs(k, te_m)
    if te_filter is not None:
        te = te[te_filter(te)]
    t0 = time.time()
    step, mse = fit(kind, k, tr, sv, te, **kw)
    ra, rg = r2(mse, te)
    print(f'{tag:34s} {kind:5s} k={k:<2d}  arm R2 {ra:6.3f}  gripper R2 {rg:6.3f}  (n_tr {len(tr)}, n_te {len(te)}, '
          f'step {step}, {time.time() - t0:.0f}s)', flush=True)
    return ra, rg


perm = rng.permutation(n_ep)
te_eps = np.zeros(n_ep, bool); te_eps[perm[:62]] = True
sv_eps = np.zeros(n_ep, bool); sv_eps[perm[62:124]] = True
tr_eps = ~(te_eps | sv_eps)
which = sys.argv[1] if len(sys.argv) > 1 else 'all'

if which in ('all', 'indomain'):
    print('=== in-domain (train 497 demos, select on 62, test on 62 held-out demos)')
    for kind in ('state', 'pixel'):
        for k in (0, 1, 10, 25):
            report('in-domain', kind, k, tr_eps, sv_eps, te_eps)

if which in ('all', 'othertask'):
    for X in ('kettle', 'microwave'):
        xi = names.index(X)
        idx_q = kenv.OBS_ELEMENT_INDICES[X]
        moving = lambda t, idx_q=idx_q: np.abs(qpos30[np.minimum(t + 1, len(ep) - 1)][:, idx_q] - qpos30[t][:, idx_q]).max(1) > 1e-3
        src = ~done[:, xi]
        src_tr, src_sv = src & tr_eps | (src & te_eps), src & sv_eps   # all non-X demos except the selection split
        tgt_te = done[:, xi] & te_eps
        # in-domain reference on the same target steps: train on demos that DO include X (excluding test/selection demos)
        ref_tr = done[:, xi] & tr_eps
        print(f'=== other-task: labels only from demos that never complete "{X}" ({src.sum()} demos); test on steps '
              f'manipulating {X} in held-out demos that complete it')
        for kind in ('state', 'pixel'):
            for k in (1, 10, 25):
                report(f'{X}: labels without {X}', kind, k, src_tr, src_sv, tgt_te, te_filter=moving)
                report(f'{X}: reference, labels with {X}', kind, k, ref_tr, sv_eps & done[:, xi], tgt_te, te_filter=moving)

if which in ('all', 'noise'):
    print('=== synthetic label noise sigma 0.2 (state, in-domain)')
    noisy = np.clip(act + rng.normal(0, 0.2, act.shape).astype(np.float32), -1, 1)
    for k in (1, 10):
        for es in (True, False):
            tr, sv, te = pairs(k, tr_eps), pairs(k, sv_eps), pairs(k, te_eps)
            step, mse = fit('state', k, tr, sv, te, y_override=noisy, early_stop=es, steps=15000)
            ra, rg = r2(mse, te)
            print(f'noisy labels, early stop={es!s:5s}       state k={k:<2d}  arm R2 {ra:6.3f}  gripper R2 {rg:6.3f}  (step {step})', flush=True)
