"""QSIA-E: QSIA's frozen planner with effects decoding (PLAN_2026-12-07.md, method E; W2b).

Per step, from the state s and the goal g:
  subgoal = QSIA planner (high_actor_flow samples, best by high_critic; identical to QSIAAgent.sample_actions)
  z       = intention_rep(s, subgoal)                    frozen backbone
  de      = F_e,h(psi(s), e(s), z),  psi = state_rep(s)    trained on TARGET action-free data (utils/effects.py)
  a       = IDM_h(e(s), de)                               trained on SOURCE labels; the only label-dependent part
The decoding modules live in `extra` (parameters and statistics of the two MLPs, plus optional K modules), so an IDM
can be swapped without touching anything else (QSIAEAgent.with_idm: the hot-swap of PLAN §4 and R5).

Gripper rule (D-GO-4, 12-08; cube/scene action dim 4, relative gripper control), config['e_gripper']:
  'idm'   plain IDM output (the main method, PLAN §4: no gating)
  'sign'  sign of the IDM output (full open/close command; label-free)
  'k'     the gripper dim of the fine-tuned K decoder of the same label cell (its modules in extra['k'], same
          subgoal, K's own z): a diagnostic variant, not the method (it needs K's training)
  'idm2'  the gripper dim of a second IDM (extra['idm2'], with_grip_idm) on the same e and F_e output: the arm/gripper
          swap diagnostic (12-09), e.g. a noisy-source arm with an in-domain gripper and the reverse; not the method

The class subclasses QSIAAgent so that QSIAAgent.create builds the backbone network (also in parallel-evaluation
workers); evaluation calls sample_actions_info, which also returns the predicted effect change for tracking.
"""
from typing import Any

import flax
import jax
import jax.numpy as jnp
import numpy as np

from agents.qsia import QSIAAgent
from utils.networks import MLP


class EffectsDecoding:
    """Mixin: effects decoding from a host's features (QSIAEAgent, agents/hiql_e.HIQLEAgent).

    The host supplies psi and z; this part applies F_e and the IDM (from `extra`), the gripper rules, the hot-swaps
    and the closed-loop effect tracking. The subclass defines the dataclass field `extra`.
    """

    def _mlp(self, which, x):
        p = self.extra[which]
        hidden = tuple(self.config[f'e_{which}_hidden'])
        y = MLP(hidden_dims=(*hidden, p['out_mean'].shape[-1]), layer_norm=True).apply(
            {'params': p['params']}, (x - p['in_mean']) / p['in_std'])
        return y * p['out_std'] + p['out_mean']

    def _effects_actions(self, observations, psi, z, k_action):
        """(actions, info) from F_e(psi, e, z) and the IDM; k_action() gives the host's K actions (gripper rule 'k')."""
        if self.config.get('e_space', 'robot') == 'psi':  # E-psi (PLAN §4): the effect is the backbone's psi itself
            e = psi
        else:
            dims = jnp.asarray(self.config['e_dims'])
            e = observations[..., dims]
        de = self._mlp('fe', jnp.concatenate([psi, e, z], -1))
        a = self._mlp('idm', jnp.concatenate([e, de], -1))
        info = dict(de_hat=de)
        g = int(self.config['e_gripper_dim'])
        rule = self.config['e_gripper']
        if g >= 0:
            info['grip_idm'] = a[..., g]
            if rule == 'sign':
                a = a.at[..., g].set(jnp.sign(a[..., g]))
            elif rule == 'k':
                a = a.at[..., g].set(k_action()[..., g])
            elif rule == 'idm2':
                a = a.at[..., g].set(self._mlp('idm2', jnp.concatenate([e, de], -1))[..., g])
            elif rule != 'idm':
                raise ValueError(f'e_gripper {rule!r}')
        elif rule != 'idm':
            raise ValueError(f'e_gripper {rule!r} needs a gripper dim (cube/scene)')
        return jnp.clip(a, -1, 1), info

    def with_idm(self, idm_blob):
        """Hot-swap: the same agent with another IDM file (same effect reader and horizon)."""
        config = self.config.copy({'e_idm_hidden': tuple(idm_blob['hidden_dims'])})
        check_compatible(config, idm_blob, 'idm')
        return self.replace(config=config, extra=dict(self.extra, idm=mlp_tree(idm_blob)))

    def with_grip_idm(self, idm_blob):
        """The same agent with a second IDM whose gripper dim rule 'idm2' uses (same effect reader and horizon)."""
        hidden = tuple(idm_blob['hidden_dims'])
        check_compatible(self.config.copy({'e_idm_hidden': hidden}), idm_blob, 'idm')
        return self.replace(config=self.config.copy({'e_idm2_hidden': hidden}),
                            extra=dict(self.extra, idm2=mlp_tree(idm_blob)))

    def effect_tracking(self, observations, de_hats, actions):
        """Closed-loop effect tracking of one episode (host side, NumPy).

        observations: (T + 1, obs_dim) including the last next_observation; de_hats: (T, n_effect) predicted
        e_{t+h} - e_t; actions: (T, action_dim) executed. Errors are standardised by F_e's output sd, so they compare
        with F_e's offline selection loss (standardised MSE on the target val split with hindsight z).
        """
        h = int(self.config['e_h'])
        if self.config.get('e_space', 'robot') == 'psi':
            e = np.asarray(self.psi_of(jnp.asarray(np.asarray(observations), jnp.float32)))
        else:
            dims = np.asarray(self.config['e_dims'])
            e = np.asarray(observations)[:, dims]
        de_hats = np.asarray(de_hats)
        n = min(len(de_hats), len(e) - h)
        out = {'effect/track_steps': float(n)}
        if n > 0:
            sd = np.asarray(self.extra['fe']['out_std'])
            err2 = ((de_hats[:n] - (e[h:h + n] - e[:n])) / sd) ** 2
            out['effect/track_smse'] = float(err2.mean())
            for name, idx in self.config['e_groups']:
                out[f'effect/track_smse_{name}'] = float(err2[:, list(idx)].mean())
        acts = np.asarray(actions)
        out['action/clip_frac'] = float((np.abs(acts) >= 1.0 - 1e-6).mean())
        g = int(self.config['e_gripper_dim'])
        if g >= 0:
            out['action/gripper_abs'] = float(np.abs(acts[:, g]).mean())
        return out


class QSIAEAgent(EffectsDecoding, QSIAAgent):
    extra: Any = None  # dict(fe=..., idm=..., [idm2=...], [k=...]); see effect_extra()

    def _plan(self, observations, goals, high_seed):
        """QSIAAgent.sample_actions' high level for one observation or a batch (same draws for one observation)."""
        ns, fs = self.config['num_samples'], self.config['flow_steps']
        n_subgoals = jax.random.normal(high_seed, (ns, *observations.shape[:-1], self.config['goal_dim']))
        n_observations = jnp.repeat(jnp.expand_dims(observations, 0), ns, axis=0)
        n_goals = jnp.repeat(jnp.expand_dims(goals, 0), ns, axis=0)
        for i in range(fs):
            t = jnp.full((ns, *observations.shape[:-1], 1), i / fs)
            vels = self.network.select('high_actor_flow')(n_observations, n_goals, n_subgoals, t)
            n_subgoals = n_subgoals + vels / fs
        q = self.network.select('high_critic')(n_observations, goals=n_goals, actions=n_subgoals).min(axis=0)
        best = jnp.argmax(q, axis=0)
        if observations.ndim == 1:
            return n_subgoals[best]
        return n_subgoals[best, jnp.arange(observations.shape[0])]

    def decode(self, observations, subgoals, low_seed):
        """Effects decoding for given subgoals: (actions, info). Shared by sample_actions_info and the tests."""
        z = self.network.select('intention_rep')(observations, subgoals)
        psi = self.network.select('state_rep')(observations)
        return self._effects_actions(observations, psi, z, lambda: self._k_actions(observations, subgoals, low_seed))

    def _k_actions(self, observations, subgoals, low_seed):
        """K's decoder (fine-tuned modules in extra['k']) on the same subgoal, one flow sample as in K's evaluation."""
        params = dict(self.network.params, **self.extra['k'])
        fs = self.config['flow_steps']
        zk = self.network.select('intention_rep')(observations, subgoals, params=params)
        a = jax.random.normal(low_seed, (*observations.shape[:-1], self.config['action_dim']))
        for i in range(fs):
            t = jnp.full((*observations.shape[:-1], 1), i / fs)
            a = a + self.network.select('low_actor_flow')(zk, None, a, t, params=params) / fs
        return jnp.clip(a, -1, 1)

    @jax.jit
    def psi_of(self, observations):
        """psi = state_rep(s) (E-psi effect tracking)."""
        return self.network.select('state_rep')(observations)

    @jax.jit
    def sample_actions_info(self, observations, goals=None, seed=None, temperature=1.0):
        high_seed, low_seed = jax.random.split(seed)
        subgoals = self._plan(observations, goals, high_seed)
        return self.decode(observations, subgoals, low_seed)

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        return self.sample_actions_info(observations, goals=goals, seed=seed, temperature=temperature)[0]


# ------------------------------------------------------------------------------------------------ building helpers
def mlp_tree(blob):
    """The pytree QSIAEAgent._mlp applies: params and the input/output statistics (float32)."""
    f = lambda a: jnp.asarray(np.asarray(a, np.float32))
    return dict(params=jax.tree_util.tree_map(f, blob['params']), in_mean=f(blob['in_mean']), in_std=f(blob['in_std']),
                out_mean=f(blob['out_mean']), out_std=f(blob['out_std']))


def check_compatible(config, blob, kind):
    if blob['kind'] != kind:
        raise ValueError(f'expected a {kind} file, got {blob["kind"]}')
    if tuple(blob['effect_dims']) != tuple(config['e_dims']):
        raise ValueError(f'{kind}: effect dims {blob["effect_dims"]} differ from {config["e_dims"]}')
    if int(blob['h']) != int(config['e_h']):
        raise ValueError(f'{kind}: horizon {blob["h"]} differs from e_h = {config["e_h"]}')
    if tuple(blob['hidden_dims']) != tuple(config[f'e_{kind}_hidden']):
        raise ValueError(f'{kind}: hidden {blob["hidden_dims"]} differs from {config[f"e_{kind}_hidden"]}')


def effect_config(config, env_name, fe_blob, idm_blob, gripper='idm'):
    """The QSIA backbone config plus the static E keys (tuples, so the frozen config stays hashable)."""
    from utils.effects import action_slices, effect_groups

    config = dict(config)
    dims = tuple(int(d) for d in fe_blob['effect_dims'])
    sl = action_slices(env_name, len(idm_blob['out_mean']))
    if len(sl.get('gripper', ())) > 1 and gripper != 'idm':  # Kitchen: two finger dims; the rules act on one dim
        raise ValueError(f"e_gripper {gripper!r}: {env_name} has a {len(sl['gripper'])}-dim gripper; only 'idm' applies")
    config.update(
        agent_name={'qsia': 'qsia_e', 'hiql': 'hiql_e'}[config['agent_name']], e_dims=dims, e_h=int(fe_blob['h']), e_space=fe_blob.get('space', 'robot'),
        e_fe_hidden=tuple(fe_blob['hidden_dims']), e_idm_hidden=tuple(idm_blob['hidden_dims']), e_gripper=gripper,
        e_gripper_dim=int(sl['gripper'][0]) if 'gripper' in sl else -1,
        e_groups=(tuple((k, tuple(int(i) for i in v)) for k, v in effect_groups(env_name, len(dims), fe_blob.get('space')).items())
                  if fe_blob.get('space', 'robot') != 'psi' else (('all', tuple(range(len(dims)))),)),
    )
    return config


def effect_extra(fe_blob, idm_blob, k_modules=None):
    extra = dict(fe=mlp_tree(fe_blob), idm=mlp_tree(idm_blob))
    if k_modules is not None:
        extra['k'] = {k: jax.tree_util.tree_map(jnp.asarray, v) for k, v in k_modules.items()}
    return extra


def build(backbone_agent, env_name, fe_blob, idm_blob, gripper='idm', k_modules=None):
    """QSIAEAgent (or HIQLEAgent, for a restored HIQLAgent) from a restored backbone and the two effect files. k_modules (a K run's final.pkl modules)
    are kept in extra['k'] whenever given, so any variant can switch to gripper 'k'."""
    if gripper == 'k' and k_modules is None:
        raise ValueError("gripper 'k' needs the K modules (final.pkl of the K run)")
    host = backbone_agent.config['agent_name']
    if fe_blob.get('host', 'qsia') != host:
        raise ValueError(f"F_e was trained on {fe_blob.get('host', 'qsia')} features; the backbone is {host}")
    if fe_blob.get('space', 'robot') == 'psi' and host != 'qsia':
        raise ValueError('E-psi is defined for the QSIA host only (HIQL-E already uses psi = s_t)')
    cfg = effect_config(backbone_agent.config, env_name, fe_blob, idm_blob, gripper)
    check_compatible(cfg, fe_blob, 'fe')
    check_compatible(cfg, idm_blob, 'idm')
    if host == 'hiql':
        from agents.hiql_e import HIQLEAgent as cls
    else:
        cls = QSIAEAgent
    return cls(backbone_agent.rng, network=backbone_agent.network, config=flax.core.FrozenDict(**cfg),
               extra=effect_extra(fe_blob, idm_blob, k_modules))
