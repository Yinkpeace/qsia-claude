"""Exogenous-noise processes for OGBench-Exo-State (stage 1 / experiment E0).

Each preset appends `dim` noise dimensions e_t to the state observation. The same process is used
(a) offline, to augment the OGBench datasets (see exo/make_datasets.py), and
(b) online, through ExoNoiseWrapper during evaluation,
so the agent sees the same observation distribution at train and test time.

Noise kinds:
  none       : no extra dimensions (the 'clean' control, run through the identical pipeline).
  iid        : e_t ~ N(0, scale^2 I), independent over time.
  markov     : e_{t+1} = rho e_t + sqrt(1 - rho^2) scale eps_t   (stationary variance scale^2,
               temporally correlated -- the regime where action-free learning is provably hard).
  actdriven  : e_{t+1} = rho e_t + sqrt(1 - rho^2) scale (c W a_t + sqrt(1 - c^2) eps_t).
               NOTE: this noise is *driven by the agent's action*, so strictly it is controllable but
               task-irrelevant (goals carry independent noise), not exogenous. It is the hard
               "distractor that tracks the agent" case where separation by controllability alone
               cannot work; it is included to probe failure, not as a target of the theory.
Optional `mix=True` multiplies the full [obs, e] vector by a fixed random orthogonal matrix, so the
noise cannot be removed by dropping coordinates.

Goals: the noise block of an evaluation goal is an independent stationary sample, so matching the
goal's noise coordinates is impossible and only the true state matters for success.
"""

import gymnasium
import numpy as np
from gymnasium.spaces import Box

PRESETS = {
    'clean': dict(kind='none'),
    'iid': dict(kind='iid', dim=16, scale=1.0),
    'markov': dict(kind='markov', dim=16, scale=1.0, rho=0.95),
    'markov_s0.3': dict(kind='markov', dim=16, scale=0.3, rho=0.95),
    'markov_s3': dict(kind='markov', dim=16, scale=3.0, rho=0.95),
    'actdriven': dict(kind='actdriven', dim=16, scale=1.0, rho=0.95, act_coupling=0.8),
    'markov_mix': dict(kind='markov', dim=16, scale=1.0, rho=0.95, mix=True),
}

# Fixed seed for the process parameters (W, M), so datasets and the eval wrapper always agree.
PARAM_SEED = 2026


def exo_dataset_name(env_name, preset, part):
    """File name of an Exo dataset. part is 'full', 'af' (action-free split), 'lab' (labeled split) or 'val'."""
    return f'{env_name}-exo_{preset}-{part}.npz'


class ExoProcess:
    """Exogenous noise process for one preset."""

    def __init__(self, preset, obs_dim, action_dim):
        if preset not in PRESETS:
            raise ValueError(f'Unknown exo preset {preset!r}; choose from {sorted(PRESETS)}')
        cfg = dict(PRESETS[preset])
        self.preset = preset
        self.cfg = cfg
        self.kind = cfg['kind']
        self.dim = cfg.get('dim', 0) if self.kind != 'none' else 0
        self.scale = cfg.get('scale', 1.0)
        self.rho = cfg.get('rho', 0.0)
        self.c = cfg.get('act_coupling', 0.0)
        self.mix = bool(cfg.get('mix', False))
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)

        rng = np.random.default_rng(PARAM_SEED)
        # W a has roughly unit variance per dimension when a ~ U[-1, 1]^action_dim.
        self.W = rng.normal(size=(max(self.dim, 1), self.action_dim)) * np.sqrt(3.0 / self.action_dim)
        self.M = None
        if self.mix:
            d = self.obs_dim + self.dim
            q, r = np.linalg.qr(rng.normal(size=(d, d)))
            self.M = (q * np.sign(np.diag(r))).astype(np.float32)

    @property
    def enabled(self):
        return self.kind != 'none'

    def sample_stationary(self, rng, n=None):
        shape = (self.dim,) if n is None else (n, self.dim)
        return self.scale * rng.normal(size=shape)

    def step(self, e, a, rng):
        """One transition e_t -> e_{t+1}. Works for single vectors or batches (leading axis)."""
        if self.kind == 'none':
            return e
        eps = rng.normal(size=e.shape)
        if self.kind == 'iid':
            return self.scale * eps
        if self.kind == 'markov':
            return self.rho * e + np.sqrt(1.0 - self.rho**2) * self.scale * eps
        if self.kind == 'actdriven':
            drive = self.c * (np.asarray(a, dtype=np.float64) @ self.W.T) + np.sqrt(1.0 - self.c**2) * eps
            return self.rho * e + np.sqrt(1.0 - self.rho**2) * self.scale * drive
        raise ValueError(self.kind)

    def observe(self, obs, e):
        """Build the noisy observation from the true observation and the noise state."""
        if not self.enabled:
            return np.asarray(obs, dtype=np.float32)
        x = np.concatenate([np.asarray(obs, dtype=np.float32), np.asarray(e, dtype=np.float32)], axis=-1)
        if self.M is not None:
            x = x @ self.M.T
        return x.astype(np.float32)

    def generate_for_dataset(self, actions, terminals, rng):
        """Generate e_t for every row of an OGBench dataset (trajectories delimited by terminals)."""
        n = len(terminals)
        e = np.zeros((n, self.dim), dtype=np.float64)
        (term_locs,) = np.nonzero(terminals > 0)
        assert len(term_locs) > 0 and term_locs[-1] == n - 1, 'Dataset must end with a terminal.'
        starts = np.concatenate([[0], term_locs[:-1] + 1])
        lengths = term_locs - starts + 1
        e[starts] = self.sample_stationary(rng, len(starts))
        for t in range(1, int(lengths.max())):
            active = lengths > t
            idx = starts[active] + t
            e[idx] = self.step(e[idx - 1], actions[idx - 1], rng)
        return e.astype(np.float32)


class ExoNoiseWrapper(gymnasium.Wrapper):
    """Appends the exogenous-noise block to observations and goals at evaluation time."""

    def __init__(self, env, preset, seed=0):
        super().__init__(env)
        obs_dim = env.observation_space.shape[-1]
        act_dim = env.action_space.shape[-1]
        self.proc = ExoProcess(preset, obs_dim, act_dim)
        self.rng = np.random.default_rng(10_000 + seed)
        d = obs_dim + self.proc.dim
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(d,), dtype=np.float32)
        self.e = None

    def reset(self, **kwargs):
        ob, info = self.env.reset(**kwargs)
        self.e = self.proc.sample_stationary(self.rng)
        if info.get('goal') is not None:
            info['goal'] = self.proc.observe(info['goal'], self.proc.sample_stationary(self.rng))
        return self.proc.observe(ob, self.e), info

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        self.e = self.proc.step(self.e, np.asarray(action, dtype=np.float64), self.rng)
        return self.proc.observe(ob, self.e), reward, terminated, truncated, info
