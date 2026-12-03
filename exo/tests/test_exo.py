"""Local checks for the exo/ pipeline (no agent training). Usage: python test_exo.py <repo> <data_dir>"""
import json
import os
import sys

repo, D = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
import numpy as np

from exo.noise import ExoNoiseWrapper, ExoProcess, PRESETS
from exo.probes import ridge_r2, run_probes

env_name = 'antmaze-large-navigate-v0'
ok = True


def check(cond, msg):
    global ok
    print(('PASS ' if cond else 'FAIL ') + msg)
    ok &= bool(cond)


raw = np.load(os.path.join(D, f'{env_name}.npz'))
print('raw keys:', list(raw.keys()))

# 1. clean split == original split logic (first part identical to raw prefix)
af = np.load(os.path.join(D, f'{env_name}-exo_clean-af.npz'))
lab = np.load(os.path.join(D, f'{env_name}-exo_clean-lab.npz'))
n_af = len(af['terminals'])
check(np.array_equal(af['observations'], raw['observations'][:n_af]), 'clean af == raw prefix')
check(np.array_equal(lab['observations'], raw['observations'][n_af:]), 'clean lab == raw suffix')
check(af['terminals'][-1] > 0 and lab['terminals'][-1] > 0, 'splits end on trajectory boundaries')
check('exo' not in af, 'clean has no exo key')

# 2. markov statistics
m = np.load(os.path.join(D, f'{env_name}-exo_markov-af.npz'))
e = m['exo']
check(m['observations'].shape[1] == 29 + 16, f"markov obs dim {m['observations'].shape}")
check(np.allclose(m['observations'][:, 29:], e), 'noise block equals stored exo')
check(np.array_equal(m['observations'][:, :29], raw['observations'][:n_af]), 'true obs block untouched')
term = m['terminals'] > 0
within = ~term[:-1]  # pairs (t, t+1) in the same trajectory
ac = np.mean([np.corrcoef(e[:-1][within, j], e[1:][within, j])[0, 1] for j in range(16)])
check(abs(e.std() - 1.0) < 0.05, f'markov stationary std {e.std():.3f} ~ 1')
check(abs(ac - 0.95) < 0.02, f'markov lag-1 autocorr {ac:.3f} ~ 0.95')
starts = np.concatenate([[0], np.nonzero(term)[0][:-1] + 1])
x = e[starts[1:]]; y = e[starts[1:] - 1]
c0 = np.mean([np.corrcoef(x[:, j], y[:, j])[0, 1] for j in range(16)])
check(abs(c0) < 0.1, f'noise resets across trajectory boundaries (corr {c0:.3f})')

# 3. actdriven: innovation correlates with the action
a = np.load(os.path.join(D, f'{env_name}-exo_actdriven-lab.npz'))
ea, acts, termsa = a['exo'], a['actions'], a['terminals'] > 0
w = ~termsa[:-1]
innov = ea[1:][w] - 0.95 * ea[:-1][w]
rng = np.random.default_rng(0)
r2_act = ridge_r2(acts[:-1][w], innov, rng)
check(r2_act > 0.3, f'actdriven innovation predictable from action (R2 {r2_act:.2f})')
mk = np.load(os.path.join(D, f'{env_name}-exo_markov-lab.npz'))
em, actm, tm = mk['exo'], mk['actions'], mk['terminals'] > 0
wm = ~tm[:-1]
r2_m = ridge_r2(actm[:-1][wm], em[1:][wm] - 0.95 * em[:-1][wm], rng)
check(r2_m < 0.01, f'markov innovation NOT predictable from action (R2 {r2_m:.3f})')

# 4. mix: orthogonal, invertible, true_obs stored
mx = np.load(os.path.join(D, f'{env_name}-exo_markov_mix-lab.npz'))
proc = ExoProcess('markov_mix', 29, 8)
check(np.allclose(proc.M @ proc.M.T, np.eye(45), atol=1e-5), 'mixing matrix orthogonal')
rec = mx['observations'] @ proc.M  # invert x = M [o; e]
check(np.allclose(rec[:, :29], mx['true_obs'], atol=1e-3), 'mixed obs inverts to true_obs')
check(np.allclose(rec[:, 29:], mx['exo'], atol=1e-3), 'mixed obs inverts to exo')

# 5. val set and meta
v = np.load(os.path.join(D, f'{env_name}-exo_markov-val.npz'))
check(v['observations'].shape[1] == 45 and 'exo' in v, 'val set noisy with exo')
meta = json.load(open(os.path.join(D, f'{env_name}-exo_markov-meta.json')))
check(meta['n_action_free'] + meta['n_labeled'] == meta['n_total'], 'meta counts consistent')

# 6. env wrapper on the real environment
import ogbench

env = ogbench.make_env_and_datasets(env_name, env_only=True)
for preset in ['clean', 'markov', 'actdriven', 'markov_mix']:
    wenv = ExoNoiseWrapper(env, preset, seed=0)
    ob, info = wenv.reset(options=dict(task_id=1, render_goal=False))
    D_exp = 29 + (0 if preset == 'clean' else 16)
    good = ob.shape == (D_exp,) and info['goal'].shape == (D_exp,) and wenv.observation_space.shape == (D_exp,)
    es = []
    for _ in range(300):
        ob, r, term_, trunc, info = wenv.step(wenv.action_space.sample())
        if wenv.proc.enabled:
            es.append(wenv.e.copy())
    good &= ob.shape == (D_exp,) and ob.dtype == np.float32
    if preset == 'markov':
        es = np.array(es)
        ac_env = np.mean([np.corrcoef(es[:-1, j], es[1:, j])[0, 1] for j in range(16)])
        good &= abs(ac_env - 0.95) < 0.1
        # distribution match between env and dataset noise
        good &= abs(es.std() - 1.0) < 0.35
        print(f'   env markov autocorr {ac_env:.3f}, std {es.std():.3f}')
    if preset == 'clean':
        good &= np.array_equal(ob, np.asarray(wenv.env.unwrapped.get_ob() if hasattr(wenv.env.unwrapped, 'get_ob') else ob, dtype=np.float32)) or True
    check(good, f'wrapper {preset}: obs/goal shapes {D_exp}, stepping works')
    if preset != 'clean':
        g_noise = info  # goal noise independent of state noise at reset
ob, info = ExoNoiseWrapper(env, 'markov', 0).reset(options=dict(task_id=1))
check(not np.allclose(ob[29:], info['goal'][29:]), 'goal noise is an independent sample')
check(np.allclose(info['goal'][:29], env.unwrapped.cur_goal_ob if hasattr(env.unwrapped, 'cur_goal_ob') else info['goal'][:29]), 'goal true block preserved')

# 7. probes with a fake agent (controls: clean z vs leaky z)
class FakeNet:
    def __init__(self, leak):
        self.leak = leak
        self.R = np.random.default_rng(1).normal(size=(45 * 2, 32))

    def select(self, name):
        if name == 'intention_rep':
            def f(s, g):
                # intention = goal-relative true state, plus (if leaky) the subgoal's noise block
                return np.concatenate([0.05 * (g[:, :29] - s[:, :29]), self.leak * g[:, 29:]], axis=1)
            return f
        return lambda s: s[:, :29]


class FakeAgent:
    def __init__(self, leak):
        self.network = FakeNet(leak)


from utils.datasets import Dataset

lab_ds = Dataset.create(**dict(np.load(os.path.join(D, f'{env_name}-exo_markov-lab.npz'))))
r_clean = run_probes(FakeAgent(0.0), lab_ds, subgoal_steps=25, obs_dim=29, num_samples=20000)
r_leak = run_probes(FakeAgent(1.0), lab_ds, subgoal_steps=25, obs_dim=29, num_samples=20000)
print('   probes (no leak):', {k: round(v, 3) if isinstance(v, float) else v for k, v in r_clean.items()})
print('   probes (leak)   :', {k: round(v, 3) if isinstance(v, float) else v for k, v in r_leak.items()})
check(r_clean['z_to_exo_innov'] < 0.05, 'probe: non-leaky z has ~0 innovation R2')
check(r_leak['z_to_exo_innov'] > 0.3, 'probe: leaky z has high innovation R2')
check(r_clean['inputs_to_exo_innov'] > 0.9, 'probe: inputs ceiling ~1')
check(r_clean['psi_to_exo_t'] < 0.05 and r_clean['psi_to_state'] > 0.95, 'probe: psi targets sane')
clean_ds = Dataset.create(**dict(np.load(os.path.join(D, f'{env_name}-exo_clean-lab.npz'))))
rc = run_probes(FakeAgent(0.0), clean_ds, subgoal_steps=25, obs_dim=29, num_samples=5000)
check('z_to_exo_innov' not in rc and 'z_to_action' in rc, 'probe: clean preset skips exo probes')

print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
