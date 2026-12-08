"""GCIVL-dagger: a flat goal-conditioned actor trained by AWR on HIQL's frozen IVL value (PLAN §4, W6a).

OGBench's GCIVL actor loss, -E[min(exp(alpha (V(s', g) - V(s, g))), 100) log pi(a | s, g)], with V the pretrained
HIQL value V(s, phi([s; g])) of the restored backbone (not retrained: the dagger). Goals for the actor are uniform
future states of the trajectory (HGCDataset's high_actor_goals: actor_p_trajgoal = 1, uniform, as GCIVL's actor goals). alpha = 10, GCIVL's default. Trainable: flat_actor
only (--trainable_modules=flat_actor). The network is HIQL's plus the flat actor (agents/hiql.py, config flat_actor).
heldout_loss (the selection signal) is the BC term, -log pi(a | s, g) unweighted, with the fixed goal
s_{min(t+k, end)}, k = actor_subgoal_steps.
"""
import jax
import jax.numpy as jnp

from agents.hiql import HIQLAgent
from agents.hiql import get_config as hiql_config


class GCIVLHAgent(HIQLAgent):

    def flat_actor_loss(self, batch, grad_params, goals_key='high_actor_goals'):
        g = batch[goals_key]
        v1, v2 = self.network.select('value')(batch['observations'], g)
        nv1, nv2 = self.network.select('value')(batch['next_observations'], g)
        adv = (nv1 + nv2) / 2 - (v1 + v2) / 2
        exp_a = jnp.minimum(jnp.exp(adv * self.config['flat_alpha']), 100.0)
        dist = self.network.select('flat_actor')(batch['observations'], g, params=grad_params)
        log_prob = dist.log_prob(batch['actions'])
        loss = -(exp_a * log_prob).mean()
        return loss, {'actor_loss': loss, 'adv': adv.mean(), 'bc_log_prob': log_prob.mean(),
                      'mse': jnp.mean((dist.mode() - batch['actions']) ** 2), 'std': jnp.mean(dist.scale_diag)}

    def heldout_loss(self, batch, params):
        """Selection signal (PLAN §3): the BC term, the unweighted NLL of the true source actions."""
        dist = self.network.select('flat_actor')(batch['observations'], batch['low_actor_goals'], params=params)
        return -dist.log_prob(batch['actions']).mean()

    @jax.jit
    def update_low_actor(self, batch):
        new_rng, _ = jax.random.split(self.rng)

        def loss_fn(grad_params):
            loss, info = self.flat_actor_loss(batch, grad_params)
            return loss, {f'flat_actor/{k}': v for k, v in info.items()}

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        dist = self.network.select('flat_actor')(observations, goals, temperature=temperature)
        return jnp.clip(dist.sample(seed=seed), -1, 1)


def get_config():
    config = hiql_config()
    config.agent_name = 'gcivl_h'
    config.flat_actor = True
    config.flat_alpha = 10.0
    return config
