"""Pixel twin of the 2026-12-05 OGBench state probe (idm_provenance.py), on OGBench visual-cube-double / visual-scene
(64x64 RGB, transparent arm). Predict a_t from (o_t, o_t+k) with a CNN, k in {1, 10}; sources = last 100 trajectories
of visual-<env>-play-v0 (in-domain) and of visual-<env>-noisy-v0; checkpoint chosen on 10 held-out source
trajectories; scored on clean visual-<env>-play-v0-val labels. Also k=0 (o_t only). Arm = dims 0-3, gripper = dim 4.
Usage: python visual_ogbench_probe.py <env> [seed]. stdout only."""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ENV = sys.argv[1]
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
KS = tuple(int(v) for v in sys.argv[4].split(',')) if len(sys.argv) > 4 else (0, 1, 10)
D = os.path.expanduser('~/.ogbench/data/')
dev = 'cuda'
torch.backends.cudnn.benchmark = True


def load(name, last_traj=None):
    z = np.load(D + name)
    term = z['terminals'].astype(bool)
    ends = np.nonzero(term)[0]
    start = 0 if last_traj is None else ends[-last_traj - 1] + 1
    out = z['observations'][start:].copy(), z['actions'][start:].astype(np.float32), term[start:].copy()  # copy: free the full array
    del z
    return out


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


def idx_pairs(term, k, keep=None):
    tid = np.concatenate([[0], np.cumsum(term[:-1])]).astype(int)
    t = np.arange(len(term) - k)
    t = t[tid[t] == tid[t + k]]
    if keep is not None:
        t = t[keep[tid[t]]]
    return t


def run(k, src, val, rng):
    torch.manual_seed(SEED)
    so, sa, st = src
    vo, va, vt = val
    ntraj = int(st.sum())
    hold = np.zeros(ntraj, bool)
    hold[rng.choice(ntraj, 10, replace=False)] = True
    tr, sv, te = idx_pairs(st, k, ~hold), idx_pairs(st, k, hold), idx_pairs(vt, k)
    sv = rng.choice(sv, min(len(sv), 4000), replace=False)
    te = rng.choice(te, min(len(te), 20000), replace=False)
    SO, SA = torch.tensor(so, device=dev), torch.tensor(sa, device=dev)
    VO, VA = torch.tensor(vo, device=dev), torch.tensor(va, device=dev)

    def x(O, i):
        i = torch.as_tensor(i, device=dev)
        im = O[i].permute(0, 3, 1, 2).float() / 255.0
        return im if k == 0 else torch.cat([im, O[i + k].permute(0, 3, 1, 2).float() / 255.0], 1)

    m = CNN(3 if k == 0 else 6, 5).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    g = np.random.default_rng(SEED)
    best = (np.inf, None, None)

    def ev(O, A, idx):
        m.eval()
        out = []
        with torch.no_grad():
            for j in range(0, len(idx), 2048):
                b = idx[j:j + 2048]
                out.append((m(x(O, b)) - A[torch.as_tensor(b, device=dev)]) ** 2)
        m.train()
        return torch.cat(out).mean(0).cpu().numpy()

    t0 = time.time()
    for s in range(1, STEPS + 1):
        b = tr[g.integers(0, len(tr), 256)]
        loss = ((m(x(SO, b)) - SA[torch.as_tensor(b, device=dev)]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % (STEPS // 12) == 0:
            svl = ev(SO, SA, sv).mean()
            tem = ev(VO, VA, te)
            if svl < best[0]:
                best = (svl, s, tem)
    var = va[te].var(0)
    mse = best[2]
    return 1 - mse[:4].mean() / var[:4].mean(), 1 - mse[4] / var[4], best[1], time.time() - t0


if __name__ == '__main__':
    rng = np.random.default_rng(SEED)
    val = load(f'visual-{ENV}-play-v0-val.npz')
    srcs = {'in-domain play': load(f'visual-{ENV}-play-v0.npz', last_traj=100),
            'noisy source': load(f'visual-{ENV}-noisy-v0.npz', last_traj=100)}
    print(f'# visual-{ENV}: val {val[0].shape}, sources ' + ', '.join(f'{n} {s[0].shape}' for n, s in srcs.items()), flush=True)
    for k in KS:
        for name, src in srcs.items():
            ra, rg, step, dt = run(k, src, val, rng)
            print(f'visual-{ENV:12s} pixel k={k:<2d} {name:15s} arm R2 {ra:6.3f}  gripper R2 {rg:6.3f}  (seed {SEED}, steps {STEPS}, best step {step}, {dt:.0f}s)', flush=True)
