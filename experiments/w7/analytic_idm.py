"""Run from the repo root with the qsia-ext python: python experiments/w7/analytic_idm.py
Exploratory: an analytic inverse for joint-velocity control. a_t ~ qvel_{t+1} (raw), and a per-joint linear fit
a = alpha qvel_{t+1} + beta qvel_t fitted on a label file (id5 or nokettle5 m2), scored on val rows by phase."""
import os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from envs.kitchen import TASKS, obs_index
from utils.effects import pair_rows, r2
ENV = 'kitchen-partial-v2'
D = os.path.expanduser('~/.ogbench/data')
val = np.load(f'{D}/{ENV}-val.npz'); obs, act, term = val['observations'], val['actions'], val['terminals'].astype(bool)
t = pair_rows(term, np.arange(len(obs)), 1)
W = 5; phase = {}
anym = np.zeros(len(t), bool)
for task in TASKS:
    idx = obs_index(task); step = np.r_[np.linalg.norm(np.diff(obs[:, idx], axis=0), axis=1), 0.0]; step[np.nonzero(term)[0]] = 0
    mv = step > 1e-3; win = np.zeros(len(obs), bool)
    for d in range(W + 1): win[:len(obs) - d] |= mv[d:]
    phase[task] = win[t]; anym |= win[t]
phase['none'] = ~anym; phase['all rows'] = np.ones(len(t), bool)
ARM = np.arange(7); v0, v1, a = obs[t][:, 9:18], obs[t + 1][:, 9:18], act[t]
def fit(lab):
    d = np.load(f'{D}/{ENV}-{lab}.npz'); o, ac, te = d['observations'], d['actions'], d['terminals'].astype(bool)
    if 'valids' in d.files: keep = d['valids'] > 0
    else: keep = np.ones(len(o), bool)
    r = pair_rows(te, np.arange(len(o)), 1); r = r[keep[r]] if keep.shape[0] == len(o) else r
    W_ = []
    for j in range(9):
        X = np.c_[o[r + 1, 9 + j], o[r, 9 + j], np.ones(len(r))]
        W_.append(np.linalg.lstsq(X, ac[r, j], rcond=None)[0])
    return np.array(W_), len(r)
print(np.load(f'{D}/{ENV}-id5-m2.npz').files)
fits = {lab: fit(lab) for lab in (f'id5-m2', f'nokettle5-m2')}
for lab, (Wt, n) in fits.items(): print(lab, n, 'rows; arm alpha', np.round(Wt[:7, 0], 2), 'beta', np.round(Wt[:7, 1], 2))
print(f'arm R2 / change-R2 on val rows by phase (W={W})')
print(f'  {"phase":15s} {"raw qvel_t+1":>14s} ' + ' '.join(f'{l:>16s}' for l in fits))
for name, m in phase.items():
    cells = [f'{r2(v1[m], a[m], ARM):.3f}/{r2(v1[m] - v0[m], a[m] - v0[m], ARM):.3f}']
    for lab, (Wt, _) in fits.items():
        p = v1 * Wt[:, 0] + v0 * Wt[:, 1] + Wt[:, 2]
        cells.append(f'{r2(p[m], a[m], ARM):.3f}/{r2(p[m] - v0[m], a[m] - v0[m], ARM):.3f}')
    print(f'  {name:15s} ' + ' '.join(f'{c:>16s}' for c in cells))
