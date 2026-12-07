"""(1) Gripper semantics in play vs noisy data; (2) one-step IDM accuracy vs number of in-domain labelled trajectories.
Read-only on the datasets; stdout only."""
import numpy as np
import torch

from idm_provenance import load, pairs, fit

D_OPEN, D_CONTACT = 17, 18  # ManipSpace proprio layout: joint pos 6, joint vel 6, eff pos 3, yaw cos/sin 2, opening, contact


def gripper_table(env):
    print(f'\n=== {env}: gripper command a[4] vs observed gripper opening (obs dim {D_OPEN})')
    for name in ('play', 'noisy'):
        o, a, t = load(f'{env}-{name}-v0-100k.npz')
        tid = np.concatenate([[0], np.cumsum(t[:-1])]).astype(int)
        i = np.arange(len(o) - 3)
        i = i[tid[i] == tid[i + 3]]
        g, op, op3, ct = a[i, 4], o[i, D_OPEN], o[i + 3, D_OPEN], o[i, D_CONTACT]
        print(f'  {name:5s} opening range [{o[:, D_OPEN].min():.2f}, {o[:, D_OPEN].max():.2f}]  contact range '
              f'[{o[:, D_CONTACT].min():.2f}, {o[:, D_CONTACT].max():.2f}]  corr(a4, opening_t+3)={np.corrcoef(g, op3)[0, 1]:+.2f}')
        bins = [-1.01, -0.6, -0.2, 0.2, 0.6, 1.01]
        cells = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (g > lo) & (g <= hi)
            cells.append(f'a4 in ({lo:+.1f},{hi:+.1f}]: {m.mean():5.1%} open_t+3={op3[m].mean() if m.any() else np.nan:+.2f}')
        print('    ' + ' | '.join(cells))
        # aliasing: spread of a4 among transitions whose gripper opening does not change over 3 steps
        still = np.abs(op3 - op) < 0.01
        print(f'    opening unchanged over 3 steps in {still.mean():.1%} of transitions; a4 there: mean {g[still].mean():+.2f} '
              f'sd {g[still].std():.2f} | when opening changes: mean {g[~still].mean():+.2f} sd {g[~still].std():.2f}')


def idm_budget(env):
    print(f'\n=== {env}: one-step IDM trained on N in-domain labelled trajectories (1001 steps each), tested on clean val')
    o, a, t = load(f'{env}-play-v0-100k.npz')
    val = load(f'{env}-play-v0-val.npz')
    var = val[1].var(0)
    xte, yte = pairs(*val, 1)
    ntraj = int(t.sum())
    rng = np.random.default_rng(1)
    order = rng.permutation(ntraj)
    for n in (5, 10, 20, 50, 90):
        keep_tr = np.zeros(ntraj, bool); keep_tr[order[:n]] = True
        keep_sv = np.zeros(ntraj, bool); keep_sv[order[90:]] = True  # 10 held-out source trajectories for selection
        xtr, ytr = pairs(o, a, t, 1, keep_traj=keep_tr)
        xsv, ysv = pairs(o, a, t, 1, keep_traj=keep_sv)
        (sv, step, te), _ = fit(xtr, ytr, xsv, ysv, xte, yte, steps=10000)
        print(f'  {n:3d} traj (~{n}k labels): arm MSE {te[:4].mean():.4f} (R2 {1 - te[:4].mean() / var[:4].mean():.3f})  '
              f'gripper MSE {te[4]:.4f} (R2 {1 - te[4] / var[4]:.3f})  sel.step {step}', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(8)
    for env in ('cube-double', 'scene'):
        gripper_table(env)
    for env in ('cube-double', 'scene'):
        idm_budget(env)
