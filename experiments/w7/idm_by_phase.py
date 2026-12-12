"""Run from the repo root with the qsia-ext python: python experiments/w7/idm_by_phase.py
Exploratory (post-E3): does the nokettle5 IDM lose the kettle phase? IDM on the true next effect, R2 of the arm action
(and of a_t - qvel_t), on val rows split by which object moves in [t, t+W]. Confirmatory IDMs (seeds 2-6, masks m2, m3)
and dev IDMs (seeds 0-1, masks m0, m1)."""
import os
import sys

import jax
import numpy as np

sys.path.insert(0, os.getcwd())
from envs.kitchen import TASKS, obs_index  # noqa: E402
from utils.effects import EffectModel, effect_dims, pair_rows, r2  # noqa: E402

ENV = 'kitchen-partial-v2'
val = np.load(os.path.expanduser(f'~/.ogbench/data/{ENV}-val.npz'))
obs, act, term = val['observations'], val['actions'], val['terminals'].astype(bool)
dims = effect_dims(ENV, obs.shape[1], 'robot')
e = obs[:, dims]
t = pair_rows(term, np.arange(len(obs)), 1)
W = 5
moving = {}
for task in TASKS:
    idx = obs_index(task)
    step = np.r_[np.linalg.norm(np.diff(obs[:, idx], axis=0), axis=1), 0.0]
    step[np.nonzero(term)[0]] = 0.0
    mv = step > 1e-3
    win = np.zeros(len(obs), bool)
    for d in range(W + 1):
        win[:len(obs) - d] |= mv[d:]
    moving[task] = win
phase = {f'{task} moving': moving[task][t] for task in TASKS}
phase['no object moving'] = ~np.any([moving[x][t] for x in TASKS], axis=0)
for name, msk in phase.items():
    print(f'{name:22s} {msk.sum():6d} rows ({msk.mean():.1%})')
v = obs[t][:, 9:18]
ARM = np.arange(7)
res = {}
for label, seeds, masks in (('conf', [2, 3, 4, 5, 6], [2, 3]), ('dev', [0, 1], [0, 1])):
    for cell in ('id5', 'nokettle5'):
        for s in seeds:
            for m in masks:
                idm = EffectModel.load(f'checkpoints/effects/idm_sel_kitchen/{ENV}-{cell}-m{m}/idm_h1_s{s}.pkl')
                pred = np.asarray(jax.jit(idm.__call__)(EffectModel.idm_input(e[t], e[t + 1])))
                for name, msk in phase.items():
                    res.setdefault((label, cell, name), []).append(
                        (r2(pred[msk], act[t][msk], ARM), r2(pred[msk] - v[msk], act[t][msk] - v[msk], ARM)))
print(f'\nIDM on the true next effect (robot qpos+qvel reader), arm R2 / arm change-R2, val rows, window W={W}')
print(f'  {"phase":22s} ' + '  '.join(f'{lab}:{c:9s}' for lab in ('conf', 'dev') for c in ('id5', 'nokettle5')))
for name in phase:
    cells = []
    for lab in ('conf', 'dev'):
        for c in ('id5', 'nokettle5'):
            a = np.mean(res[lab, c, name], axis=0)
            cells.append(f'{a[0]:.3f}/{a[1]:.3f}  ')
    print(f'  {name:22s} ' + ' '.join(cells))
