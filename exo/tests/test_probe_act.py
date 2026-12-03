"""Controls for the action-corrected leakage probe on actdriven data."""
import os, sys
repo, D = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
import numpy as np
from utils.datasets import Dataset
from exo.probes import run_probes

K = 25
ds = Dataset.create(**dict(np.load(os.path.join(D, 'antmaze-large-navigate-v0-exo_actdriven-lab.npz'))))
acts_all = np.asarray(ds['actions'])
obs_all = np.asarray(ds['observations'])
row_of = {}  # map observation bytes -> row, to recover the action window inside the fake agent
term = ds.terminal_locs


class Net:
    def __init__(self, mode):
        self.mode = mode

    def select(self, name):
        if name == 'state_rep':
            return lambda s: s[:, :29]

        def f(s, g):
            # find rows by exact match on the first obs coordinates (dataset rows are unique)
            rows = np.array([lookup[o.tobytes()] for o in np.asarray(s, np.float32)])
            ends = term[np.searchsorted(term, rows)]
            subs = np.minimum(rows + K, ends)
            win = np.stack([np.where((rows + j) < subs, 1.0, 0.0)[:, None] * acts_all[np.minimum(rows + j, ends)] for j in range(K)], 1)
            base = [0.05 * (g[:, :29] - s[:, :29]), win.reshape(len(rows), -1)]  # own future actions: legitimate
            if self.mode == 'leak':
                base.append(g[:, 29:])  # leaks the subgoal noise
            return np.concatenate(base, 1)
        return f


lookup = {o.tobytes(): i for i, o in enumerate(obs_all.astype(np.float32))}


class Agent:
    def __init__(self, mode):
        self.network = Net(mode)


ok = True
for mode in ['actions_only', 'leak']:
    r = run_probes(Agent(mode), ds, subgoal_steps=K, obs_dim=29, num_samples=10000)
    print(mode, {k: round(v, 3) for k, v in r.items() if 'innov' in k or k in ('z_to_action',)})
    if mode == 'actions_only':
        ok &= r['z_to_exo_innov'] > 0.3 and r['z_to_exo_innov_exo'] < 0.05   # old metric fooled, new one not
    else:
        ok &= r['z_to_exo_innov_exo'] > 0.5
    ok &= r['inputs_to_exo_innov_exo'] > 0.2
print('ALL PASS' if ok else 'FAILED')
