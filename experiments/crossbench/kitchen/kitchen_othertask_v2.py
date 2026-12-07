"""Franka Kitchen other-task transfer, state inputs, fixing the input-normalisation artifact of kitchen_identifiability.py
(source-only statistics put the kettle coordinates 20-30 sd out of range on kettle steps).
Variants: 'allnorm' = full 59-d state, normalisation statistics from ALL states (no labels; in QSIA the action-free
pretraining covers every state); 'robot' = robot qpos+qvel only (18-d), also all-state statistics.
Source = demos that never complete X, reference = demos that complete X (matched split logic as v1); target = steps of
held-out X demos where X's object moves. Seeds 0-2 (episode split + init). stdout only."""
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import gymnasium_robotics.envs.franka_kitchen.kitchen_env as kenv

dev = 'cuda'
Z = np.load('kitchen_pix64.npz')
obs59, act, ep, last, done, names = Z['obs59'], Z['actions'], Z['ep'], Z['is_last'], Z['tasks_done'], list(Z['task_names'])
qpos30 = np.concatenate([obs59[:, :9], obs59[:, 18:39]], 1)
ARM, GRIP = slice(0, 7), slice(7, 9)
ROBOT = np.r_[0:18]
n_ep = done.shape[0]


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


def pairs(k, ep_mask):
    t = np.nonzero(~last)[0]
    t = t[ep_mask[ep[t]]]
    t = t[(t + k < len(ep))]
    return t[ep[t + k] == ep[t]]


def feats(idx, k, dims):
    return np.concatenate([obs59[idx][:, dims], obs59[idx + k][:, dims] - obs59[idx][:, dims]], 1)


def fit(k, dims, tr, sv, te, seed, steps=8000, bs=1024):
    torch.manual_seed(seed)
    allx = feats(pairs(k, np.ones(n_ep, bool)), k, dims)          # statistics from all states, no labels
    mu, sd = allx.mean(0), np.maximum(allx.std(0), 1e-6)
    T = lambda a: torch.tensor(a, device=dev, dtype=torch.float32)
    xtr, ytr = T((feats(tr, k, dims) - mu) / sd), T(act[tr])
    xsv, ysv = T((feats(sv, k, dims) - mu) / sd), T(act[sv])
    xte, yte = T((feats(te, k, dims) - mu) / sd), T(act[te])
    m = MLP(xtr.shape[1], 9).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    g = torch.Generator(device=dev).manual_seed(seed)
    best = (np.inf, None, None)
    for s in range(1, steps + 1):
        i = torch.randint(0, len(xtr), (bs,), device=dev, generator=g)
        loss = ((m(xtr[i]) - ytr[i]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % 500 == 0:
            with torch.no_grad():
                sv_l = ((m(xsv) - ysv) ** 2).mean().item()
                te_m = ((m(xte) - yte) ** 2).mean(0).cpu().numpy()
            if sv_l < best[0]:
                best = (sv_l, s, te_m)
    v = act[te].var(0)
    return 1 - best[2][ARM].mean() / v[ARM].mean(), 1 - best[2][GRIP].mean() / v[GRIP].mean(), best[1]


for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_ep)
    te_eps = np.zeros(n_ep, bool); te_eps[perm[:62]] = True
    sv_eps = np.zeros(n_ep, bool); sv_eps[perm[62:124]] = True
    tr_eps = ~(te_eps | sv_eps)
    for X in ('kettle', 'microwave'):
        xi, qi = names.index(X), kenv.OBS_ELEMENT_INDICES[X]
        src = ~done[:, xi]
        arms = {'without': (src & (tr_eps | te_eps), src & sv_eps),
                'reference': (done[:, xi] & tr_eps, done[:, xi] & sv_eps)}
        for variant, dims in (('allnorm', np.r_[0:59]), ('robot', ROBOT)):
            for k in (1, 10, 25):
                te = pairs(k, done[:, xi] & te_eps)
                te = te[np.abs(qpos30[te + 1][:, qi] - qpos30[te][:, qi]).max(1) > 1e-3]
                for arm, (trm, svm) in arms.items():
                    t0 = time.time()
                    ra, rg, step = fit(k, dims, pairs(k, trm), pairs(k, svm), te, seed)
                    print(f'v2 seed={seed} {X:9s} {variant:7s} k={k:<2d} {arm:9s} arm R2 {ra:6.3f}  gripper R2 {rg:6.3f}  '
                          f'(n_te {len(te)}, step {step}, {time.time() - t0:.0f}s)', flush=True)
