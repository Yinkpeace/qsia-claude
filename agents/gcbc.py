"""GCBC: flat goal-conditioned behaviour cloning (OGBench's reference GCBC, adapted to this repo; PLAN §4, W6a).

pi(a | s, g) by maximum likelihood on the labelled rows (labels only, or + pseudo-labels with --pl_idm), goals drawn
uniformly from the same trajectory's future (GCDataset, actor_p_trajgoal = 1). Trained from scratch: no backbone.
`update_low_actor` = `update` (the whole policy is the trainable part), so --trainable_modules=actor gives the W1
protocol (held-out loss, best/final.pkl). heldout_loss uses the fixed goal s_{min(t+heldout_goal_steps, end)}.
"""
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor


class GCBCAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def actor_loss(self, batch, grad_params, goals_key='actor_goals'):
        dist = self.network.select('actor')(batch['observations'], batch[goals_key], params=grad_params)
        log_prob = dist.log_prob(batch['actions'])
        loss = -log_prob.mean()
        return loss, {'actor_loss': loss, 'bc_log_prob': log_prob.mean(),
                      'mse': jnp.mean((dist.mode() - batch['actions']) ** 2), 'std': jnp.mean(dist.scale_diag)}

    def total_loss(self, batch, grad_params=None, rng=None):
        loss, info = self.actor_loss(batch, grad_params)
        return loss, {f'actor/{k}': v for k, v in info.items()}

    def heldout_loss(self, batch, params):
        return self.actor_loss(batch, params, 'low_actor_goals')[0]

    @jax.jit
    def update(self, batch):
        new_rng, _ = jax.random.split(self.rng)

        def loss_fn(grad_params):
            loss, info = self.actor_loss(batch, grad_params)
            return loss, {f'actor/{k}': v for k, v in info.items()}

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        return self.replace(network=new_network, rng=new_rng), info

    def update_low_actor(self, batch):
        return self.update(batch)

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        dist = self.network.select('actor')(observations, goals, temperature=temperature)
        return jnp.clip(dist.sample(seed=seed), -1, 1)

    @classmethod
    def create(cls, seed, example_batch, config):
        rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
        ex_obs = example_batch['observations']
        actor_def = GCActor(hidden_dims=config['actor_hidden_dims'], action_dim=example_batch['actions'].shape[-1],
                            state_dependent_std=False, const_std=config['const_std'])
        network_def = ModuleDict(dict(actor=actor_def))
        params = network_def.init(init_rng, actor=(ex_obs, ex_obs))['params']
        network = TrainState.create(network_def, params, tx=optax.adam(learning_rate=config['lr']))
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    return ml_collections.ConfigDict(dict(
        agent_name='gcbc', lr=3e-4, batch_size=1024, actor_hidden_dims=(512, 512, 512), discount=0.99,
        const_std=True, discrete=False, encoder=ml_collections.config_dict.placeholder(str),
        heldout_goal_steps=25,  # goal of the held-out loss only (W1 protocol); training goals are uniform future states
        dataset_class='GCDataset', value_p_curgoal=0.0, value_p_trajgoal=1.0, value_p_randomgoal=0.0,
        value_geom_sample=False, actor_p_curgoal=0.0, actor_p_trajgoal=1.0, actor_p_randomgoal=0.0,
        actor_geom_sample=False, gc_negative=True, p_aug=0.0, frame_stack=ml_collections.config_dict.placeholder(int),
    ))
