"""HIQL-E: HIQL's frozen high level with effects decoding (PLAN_2026-12-07.md §4, the second host; W6a).

Per step, from the state s and the goal g:
  phi_w = HIQL high actor sample in goal-representation space, length-normalised (identical to HIQLAgent.sample_actions)
  de    = F_e,h(psi = s, e(s), z = phi_w)      trained on TARGET action-free data with hindsight phi_w = goal_rep([s; s_t+k])
  a     = IDM_h(e(s), de)                      the SAME IDM file as QSIA-E (the modularity claim)
Gripper rules as in agents/qsia_e.py; 'k' takes the gripper dim of the fine-tuned HIQL-K low actor (extra['k']) on
the same phi_w. The temperature is the evaluation's (eval_temperature 0 = the high actor's mode, as in HIQL-K).
"""
from typing import Any

import jax
import jax.numpy as jnp

from agents.hiql import HIQLAgent
from agents.qsia_e import EffectsDecoding


class HIQLEAgent(EffectsDecoding, HIQLAgent):
    extra: Any = None  # dict(fe=..., idm=..., [idm2=...], [k=...]); see agents/qsia_e.effect_extra()

    def _plan(self, observations, goals, high_seed, temperature):
        reps = self.network.select('high_actor')(observations, goals, temperature=temperature).sample(seed=high_seed)
        return reps / jnp.linalg.norm(reps, axis=-1, keepdims=True) * jnp.sqrt(reps.shape[-1])

    def decode(self, observations, reps, low_seed, temperature=0.0):
        """Effects decoding for given subgoal representations: (actions, info)."""
        return self._effects_actions(observations, observations, reps,
                                     lambda: self._k_actions(observations, reps, low_seed, temperature))

    def _k_actions(self, observations, reps, low_seed, temperature):
        """HIQL-K's low actor (fine-tuned modules in extra['k']) on the same phi_w, as HIQLAgent.sample_actions."""
        params = dict(self.network.params, **self.extra['k'])
        dist = self.network.select('low_actor')(observations, reps, goal_encoded=True, temperature=temperature,
                                                params=params)
        return jnp.clip(dist.sample(seed=low_seed), -1, 1)

    @jax.jit
    def sample_actions_info(self, observations, goals=None, seed=None, temperature=1.0):
        high_seed, low_seed = jax.random.split(seed)
        reps = self._plan(observations, goals, high_seed, temperature)
        return self.decode(observations, reps, low_seed, temperature)

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        return self.sample_actions_info(observations, goals=goals, seed=seed, temperature=temperature)[0]
