"""Offline test: is the provenance gap a property of k-step intent decoding rather than of the labels?

For each env (cube-double, scene) and horizon k in {1, 10}, fit an MLP regressor a_t ~ f(s_t, s_{t+k} - s_t)
on a 100k-transition label source (in-domain play, noisy source, play with synthetic sigma=0.2 label noise),
select the checkpoint on held-out trajectories of the *source* (no target labels used for selection),
and report MSE against clean in-domain held-out actions (OGBench <env>-play-v0-val.npz).
k=1 is a one-step inverse dynamics model (IDM); k=10 matches QSIA's subgoal_steps on cube/scene.
Read-only on the datasets; writes only to stdout.
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn

D = '/home/admin1/.ogbench/data/'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(8)


def load(f):
    d = np.load(D + f)
    return d['observations'].astype(np.float32), d['actions'].astype(np.float32), d['terminals'].astype(bool)


def pairs(obs, act, term, k, keep_traj=None):
    tid = np.concatenate([[0], np.cumsum(term[:-1])]).astype(int)
    t = np.arange(len(obs) - k)
    t = t[tid[t] == tid[t + k]]
    if keep_traj is not None:
        t = t[keep_traj[tid[t]]]
    return np.concatenate([obs[t], obs[t + k] - obs[t]], 1), act[t]


class MLP(nn.Module):
    def __init__(self, i, o, h=512):
        super().__init__()
        layers, d = [], i
        for _ in range(3):
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]
            d = h
        layers.append(nn.Linear(d, o))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def fit(xtr, ytr, xsv, ysv, xte, yte, steps=15000, bs=1024, seed=0):
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0)
    sd[sd < 1e-6] = 1.0
    T = lambda a: torch.tensor(a, device=dev)
    xtr_t, ytr_t = T((xtr - mu) / sd), T(ytr)
    xsv_t, ysv_t = T((xsv - mu) / sd), T(ysv)
    xte_t, yte_t = T((xte - mu) / sd), T(yte)
    m = MLP(xtr.shape[1], ytr.shape[1]).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    g = torch.Generator(device='cpu').manual_seed(seed)
    best = (1e9, None, None)
    curve = []
    for s in range(1, steps + 1):
        idx = torch.randint(0, len(xtr_t), (bs,), generator=g).to(dev)
        loss = ((m(xtr_t[idx]) - ytr_t[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % 500 == 0:
            with torch.no_grad():
                sv = ((m(xsv_t) - ysv_t) ** 2).mean().item()
                te = ((m(xte_t) - yte_t) ** 2).mean(0).cpu().numpy()
            curve.append((s, sv, te))
            if sv < best[0]:
                best = (sv, s, te)
    return best, curve


def main():
    envs = sys.argv[1:] or ['cube-double', 'scene']
    rng = np.random.default_rng(0)
    print(f'device={dev}')
    for env in envs:
        play = load(f'{env}-play-v0-100k.npz')
        noisy = load(f'{env}-noisy-v0-100k.npz')
        val = load(f'{env}-play-v0-val.npz')
        o, a, tm = play
        a_syn = np.clip(a + rng.normal(0, 0.2, a.shape).astype(np.float32), -1, 1)
        sources = {'in-domain play': play, 'noisy source': noisy, 'play + synthetic s0.2': (o, a_syn, tm)}
        ntraj = int(play[2].sum())
        hold = np.zeros(ntraj, bool)
        hold[rng.choice(ntraj, ntraj // 10, replace=False)] = True  # 10 source trajectories for model selection
        var = val[1].var(0)
        print(f'\n=== {env}: target = clean in-domain held-out actions; per-dim variance arm {var[:4].mean():.3f} '
              f'gripper {var[4]:.3f} (MSE of predicting the mean)')
        print(f'{"k":>3} {"label source":24s} {"arm MSE":>8} {"grip MSE":>9} {"arm R2":>7} {"grip R2":>8} '
              f'{"sel.step":>8} {"final arm/grip":>15}')
        for k in (1, 10):
            xte, yte = pairs(*val, k)
            for name, (so, sa, st) in sources.items():
                xtr, ytr = pairs(so, sa, st, k, keep_traj=~hold)
                xsv, ysv = pairs(so, sa, st, k, keep_traj=hold)
                t0 = time.time()
                (sv, step, te), curve = fit(xtr, ytr, xsv, ysv, xte, yte)
                fin = curve[-1][2]
                print(f'{k:>3} {name:24s} {te[:4].mean():8.4f} {te[4]:9.4f} {1 - te[:4].mean() / var[:4].mean():7.3f} '
                      f'{1 - te[4] / var[4]:8.3f} {step:8d} {fin[:4].mean():7.4f}/{fin[4]:.4f}  ({time.time() - t0:.0f}s)',
                      flush=True)


if __name__ == '__main__':
    main()
