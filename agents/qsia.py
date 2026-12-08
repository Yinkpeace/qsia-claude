import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, GCValue, RepresentationNet, GCDeterministicActor, ForwardDynamicsModel, Identity
from utils.encoders import GCEncoder
import functools


class QSIAAgent(flax.struct.PyTreeNode):
    """QSIA agent."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_weight(adv, expectile):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight

    @staticmethod
    def bce_loss(pred_logit, target):
        """Compute the BCE loss."""
        log_pred = jax.nn.log_sigmoid(pred_logit)
        log_not_pred = jax.nn.log_sigmoid(-pred_logit)
        loss = -(log_pred * target + log_not_pred * (1 - target))
        return loss

    def high_value_loss(self, batch, grad_params):
        """Compute the high-level SARSA value loss."""
        q1, q2 = self.network.select('target_high_critic')(
            batch['observations'], goals=batch['high_value_goals'], actions=batch['high_value_actions']
        )
        if self.config['value_loss_type'] == 'bce':
            q1, q2 = jax.nn.sigmoid(q1), jax.nn.sigmoid(q2)

        if self.config['q_agg'] == 'min':
            q = jnp.minimum(q1, q2)
        elif self.config['q_agg'] == 'mean':
            q = (q1 + q2) / 2

        v = self.network.select('high_value')(batch['observations'], batch['high_value_goals'], params=grad_params)
        if self.config['value_loss_type'] == 'bce':
            v_logit = v
            v = jax.nn.sigmoid(v_logit)

        if self.config['value_loss_type'] == 'squared':
            value_loss = ((v - q) ** 2)
        elif self.config['value_loss_type'] == 'bce':
            value_loss = (self.bce_loss(v_logit, q))

        if self.config['expectile'] is not None:
            expectile_weight = self.expectile_weight(q - v, self.config['expectile'])        
            value_loss = (expectile_weight * value_loss).mean()
        else:
            value_loss = value_loss.mean()

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
        }

    def high_critic_loss(self, batch, grad_params):
        """Compute the high-level SARSA critic loss."""
        next_v = self.network.select('high_value')(batch['high_value_next_observations'], batch['high_value_goals'])
        if self.config['value_loss_type'] == 'bce':
            next_v = jax.nn.sigmoid(next_v)
        q = (
            batch['high_value_rewards']
            + (self.config['discount'] ** batch['high_value_subgoal_steps']) * batch['high_value_masks'] * next_v
        )

        q1, q2 = self.network.select('high_critic')(
            batch['observations'], batch['high_value_goals'], batch['high_value_actions'], params=grad_params
        )

        if self.config['value_loss_type'] == 'squared':
            critic_loss = ((q1 - q) ** 2 + (q2 - q) ** 2).mean()
        elif self.config['value_loss_type'] == 'bce':
            q1_logit, q2_logit = q1, q2
            critic_loss = self.bce_loss(q1_logit, q).mean() + self.bce_loss(q2_logit, q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }
    
    def dynamics_loss(self, batch, grad_params):
        """Compute the dynamics loss"""
        # Compute target next observation representations
        target = self.network.select('target_state_rep')(batch['next_observations'])

        # Compute s' = d^m(psi(s), z)
        dynamics_observations = self.network.select('state_rep')(batch['observations'])        
        intention_reps = self.network.select('intention_rep')(batch['observations'], goals=batch['low_actor_goals'], params=grad_params)
        predictions = self.network.select('dynamics')(dynamics_observations, intention_reps, state_encoded=True, params=grad_params)

        dynamics_loss = jnp.mean(jnp.square(target - predictions))

        dynamics_info = {
            'dynamics_loss': dynamics_loss
        }
        return dynamics_loss, dynamics_info

    def high_actor_loss(self, batch, grad_params, rng=None):
        """Compute the high-level flow BC actor loss."""
        batch_size, action_dim = batch['high_actor_actions'].shape
        x_rng, t_rng = jax.random.split(rng, 2)

        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch['high_actor_actions']
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        y = x_1 - x_0

        pred = self.network.select('high_actor_flow')(
            batch['observations'], batch['high_actor_goals'], x_t, t, params=grad_params
        )

        actor_loss = jnp.mean((pred - y) ** 2)

        actor_info = {
            'actor_loss': actor_loss,
        }

        return actor_loss, actor_info

    def low_actor_loss(self, batch, grad_params, rng, stop_grad=False):
        """Compute the low-level flow BC actor loss."""
        batch_size, action_dim = batch['actions'].shape
        x_rng, t_rng = jax.random.split(rng, 2)

        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch['actions']
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        y = x_1 - x_0

        intention_reps = self.network.select('intention_rep')(batch['observations'], batch['low_actor_goals'], params=grad_params)
        if stop_grad:
            intention_reps = jax.lax.stop_gradient(intention_reps)

        pred = self.network.select('low_actor_flow')(
            intention_reps, self.low_state(batch['observations']), x_t, t, params=grad_params
        )

        alpha = float(self.config.get('low_awr_alpha', 0.0))
        if alpha > 0:
            # K-AWR (PLAN §4): weight by exp(alpha * A), A = progress towards s_{t+k} in steps under the frozen
            # high_value (V = sigmoid(logit) ~ gamma^distance, so A = (log V(s') - log V(s)) / -log(gamma)); the
            # units of HIQL's low-actor advantage, so alpha = 3 matches HIQL's low_alpha. Weights capped at 100.
            if self.config['value_loss_type'] != 'bce':
                raise ValueError('low_awr_alpha needs value_loss_type bce (log V in steps)')
            g = batch['low_actor_goals']
            lv = jax.nn.log_sigmoid(self.network.select('high_value')(batch['observations'], g))
            lnv = jax.nn.log_sigmoid(self.network.select('high_value')(batch['next_observations'], g))
            adv = (lnv - lv) / -jnp.log(self.config['discount'])
            weights = jnp.minimum(jnp.exp(alpha * adv), 100.0)
            actor_loss = jnp.mean(weights * jnp.mean((pred - y) ** 2, axis=-1))
            actor_info = {'actor_loss': actor_loss, 'awr_adv': adv.mean(), 'awr_weight': weights.mean(),
                          'bc_loss': jnp.mean((pred - y) ** 2)}
        else:
            actor_loss = jnp.mean((pred - y) ** 2)
            actor_info = {
                'actor_loss': actor_loss,
            }

        return actor_loss, actor_info

    def low_state(self, observations):
        """K-s (PLAN §4, H5): the first low_state_dims observation dims (the robot effect vector e_t) as an extra input
        of low_actor_flow, next to z; None (the original K) when low_state_dims is 0."""
        n = int(self.config.get('low_state_dims', 0))
        return observations[..., :n] if n > 0 else None

    def high_level_loss(self, batch, grad_params, rng):
        """High-level losses (value, critic, dynamics, subgoal policy).  Uses no actions: any action-free batch works."""
        info = {}

        high_value_loss, high_value_info = self.high_value_loss(batch, grad_params)
        for k, v in high_value_info.items():
            info[f'high_value/{k}'] = v

        high_critic_loss, high_critic_info = self.high_critic_loss(batch, grad_params)
        for k, v in high_critic_info.items():
            info[f'high_critic/{k}'] = v

        dynamics_loss, dynamics_info = self.dynamics_loss(batch, grad_params)
        for k, v in dynamics_info.items():
            info[f'dynamics/{k}'] = v

        high_actor_loss, high_actor_info = self.high_actor_loss(batch, grad_params, rng)
        for k, v in high_actor_info.items():
            info[f'high_actor/{k}'] = v

        loss = high_value_loss + dynamics_loss + high_critic_loss + high_actor_loss
        return loss, info

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss (all losses on one batch, the published joint finetune)."""
        rng = rng if rng is not None else self.rng

        rng, high_value_rng, high_critic_rng, high_actor_rng, low_actor_rng = jax.random.split(rng, 5)

        loss, info = self.high_level_loss(batch, grad_params, high_actor_rng)

        if not self.config['pretrain']:
            low_actor_loss, low_actor_info = self.low_actor_loss(batch, grad_params, low_actor_rng)
            for k, v in low_actor_info.items():
                info[f'low_actor/{k}'] = v
            loss = loss + low_actor_loss

        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'high_critic')
        self.target_update(new_network, 'state_rep')

        return self.replace(network=new_network, rng=new_rng), info
    
    @jax.jit
    def update_mixed(self, hl_batch, ll_batch):
        """Two-batch joint update: high-level losses on `hl_batch` (action-free data of the target environment),
        low-level flow-BC loss on `ll_batch` (the labelled data, possibly from another source).  As in `update`, the
        BC gradient reaches intention_rep and state_rep; which modules actually move is decided by the optimizer
        (see set_trainable_modules in main_finetune.py), so this also serves the attribution regimes."""
        new_rng, rng = jax.random.split(self.rng)
        high_actor_rng, low_actor_rng = jax.random.split(rng)

        def loss_fn(grad_params):
            loss, info = self.high_level_loss(hl_batch, grad_params, high_actor_rng)
            low_actor_loss, low_actor_info = self.low_actor_loss(ll_batch, grad_params, low_actor_rng, stop_grad=False)
            for k, v in low_actor_info.items():
                info[f'low_actor/{k}'] = v
            return loss + low_actor_loss, info

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'high_critic')
        self.target_update(new_network, 'state_rep')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update_low_actor(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            info = {}
            
            # stop_grad=True (default) trains the decoder only; False also lets the BC loss reach intention_rep
            # (used with --trainable_modules=low_actor_flow,intention_rep).  Which modules actually move is
            # decided by the optimizer mask set in main_finetune.py, not by this flag alone.
            low_actor_loss, low_actor_info = self.low_actor_loss(
                batch, grad_params, rng, stop_grad=self.config.get('low_actor_stop_grad', True)
            )
            for k, v in low_actor_info.items():
                info[f'low_actor/{k}'] = v

            return low_actor_loss, info

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor."""
        high_seed, low_seed = jax.random.split(seed)

        # High-level: rejection sampling.
        orig_observations = observations
        n_subgoals = jax.random.normal(
            high_seed,
            (
                self.config['num_samples'],
                *observations.shape[:-1],
                self.config['goal_dim'],
            ),
        )
        n_observations = jnp.repeat(jnp.expand_dims(observations, 0), self.config['num_samples'], axis=0)
        n_goals = jnp.repeat(jnp.expand_dims(goals, 0), self.config['num_samples'], axis=0)
        n_orig_observations = jnp.repeat(jnp.expand_dims(orig_observations, 0), self.config['num_samples'], axis=0)

        for i in range(self.config['flow_steps']):
            t = jnp.full((self.config['num_samples'], *observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select('high_actor_flow')(n_observations, n_goals, n_subgoals, t)
            n_subgoals = n_subgoals + vels / self.config['flow_steps']

        q = self.network.select('high_critic')(n_orig_observations, goals=n_goals, actions=n_subgoals).min(axis=0)
        
        subgoals = n_subgoals[jnp.argmax(q)]

        # Intermediate layer: encodes observations and subgoals into latent intentions 
        intention_reps = self.network.select('intention_rep')(observations, subgoals)

        # Low-level: behavioral cloning.
        # Evaluation-only switches (config keys, absent in training configs; the defaults keep the original graph):
        #   low_noise_scale  scales the flow's initial noise (0.0 = deterministic map of the origin)
        #   low_mean_samples K > 1 integrates K flows from independent noise and executes their mean action
        low_noise_scale = float(self.config.get('low_noise_scale', 1.0))
        low_mean_samples = int(self.config.get('low_mean_samples', 1))
        lead = (low_mean_samples,) if low_mean_samples > 1 else ()
        actions = jax.random.normal(low_seed, (*lead, *observations.shape[:-1], self.config['action_dim']))
        if low_noise_scale != 1.0:
            actions = actions * low_noise_scale
        low_state = self.low_state(observations)
        if low_mean_samples > 1:
            intention_reps = jnp.repeat(jnp.expand_dims(intention_reps, 0), low_mean_samples, axis=0)
            if low_state is not None:
                low_state = jnp.repeat(jnp.expand_dims(low_state, 0), low_mean_samples, axis=0)
        for i in range(self.config['flow_steps']):
            t = jnp.full((*lead, *observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select('low_actor_flow')(intention_reps, low_state, actions, t)
            actions = actions + vels / self.config['flow_steps']
        if low_mean_samples > 1:
            actions = actions.mean(axis=0)
        actions = jnp.clip(actions, -1, 1)

        return actions

    @classmethod
    def create(
        cls,
        seed,
        example_batch,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            example_batch: Example batch.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_intentions = jnp.zeros(shape=(1, config['intention_dim']))
        ex_state_reps = jnp.zeros(shape=(1, config['state_rep_dim']))
        ex_observations = example_batch['observations']
        if not config['pretrain']:
            ex_actions = example_batch['actions']
            action_dim = ex_actions.shape[-1]
        ex_goals = example_batch['high_actor_goals']
        ex_times = ex_observations[..., :1]
        goal_dim = ex_goals.shape[-1]

        state_rep_dim = config['state_rep_dim']
        state_rep_module = functools.partial(RepresentationNet,
                                            hidden_dims=(*config['value_hidden_dims'], config['state_rep_dim']), 
                                            layer_norm=config['layer_norm'])

        state_rep_def = state_rep_module() 
        target_state_rep_def = state_rep_module()

        # Mid-level actor: z=pi^m(psi(s)), phi([w]))
        goal_encoder = Identity()
        if config['intent_encoder_type'] == 'shared':
            goal_encoder = state_rep_def
        intention_rep_encoder_def = GCEncoder(state_encoder=state_rep_def, goal_encoder=goal_encoder)

        if config['intent_encoder_type'] == 'individual':
            intention_rep_encoder_def = GCEncoder(state_encoder=state_rep_def, concat_encoder=state_rep_module())
        
        intention_rep_def = GCDeterministicActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=config['intention_dim'],
            layer_norm=config['layer_norm'],
            gc_encoder=intention_rep_encoder_def,
        )
        dynamics_def = ForwardDynamicsModel(
            hidden_dims=(*config['value_hidden_dims'], state_rep_dim),
            layer_norm=config['layer_norm'],
            tanh_encoder=config['encoder']=='impala_small_tanh',
            impala_encoder=config['encoder']=='impala_small',
        )

        # Define networks.
        high_value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=1,
        )
        high_critic_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
        )

        high_actor_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=goal_dim,
            layer_norm=config['layer_norm'],
        )
        if not config['pretrain']:
            low_actor_flow_def = ActorVectorField(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                layer_norm=config['layer_norm'],
            )

        network_info = dict(
            high_value=(high_value_def, (ex_observations, ex_goals)),
            high_critic=(high_critic_def, (ex_observations, ex_goals, ex_goals)),
            target_high_critic=(copy.deepcopy(high_critic_def), (ex_observations, ex_goals, ex_goals)),
            high_actor_flow=(high_actor_flow_def, (ex_observations, ex_goals, ex_goals, ex_times)),
            # dynamics networks
            dynamics=(dynamics_def, (ex_state_reps, ex_intentions)),
            intention_rep=(intention_rep_def, (ex_observations, ex_goals)),
            state_rep=(state_rep_def, (ex_observations,)),
            target_state_rep=(target_state_rep_def, (ex_observations,)),
        )
        if not config['pretrain']:
            network_info.update(
                low_actor_flow=(low_actor_flow_def, (ex_intentions,
                                                     ex_observations[..., :config['low_state_dims']]
                                                     if config.get('low_state_dims', 0) else None,
                                                     ex_actions, ex_times)),
            )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_high_critic'] = params['modules_high_critic']
        params['modules_target_state_rep'] = params['modules_state_rep']
        if not config['pretrain']:
            config['action_dim'] = action_dim
        config['goal_dim'] = goal_dim
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters.
            agent_name='qsia',  # Agent name.
            lr=3e-4,  # Learning rate.
            pretrain=False, # Whether to train the low-level policy or not (True to skip low-level policy training)
            low_state_dims=0,  # K-s: > 0 feeds the first n observation dims (e_t; 19 on cube/scene) to low_actor_flow
            low_awr_alpha=0.0,  # K-AWR: > 0 weights K's loss by exp(alpha * progress in steps) under high_value
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            expectile=0.7,  # IQL expectile. ml_collections.config_dict.placeholder(float)
            q_agg='min',  # Aggregation function for Q values.
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension (set automatically).
            goal_dim=ml_collections.config_dict.placeholder(int),  # Goal dimension (set automatically).
            value_loss_type='bce',  # Value loss type ('squared' or 'bce').
            intent_encoder_type='individual', # Latent intention goal encoder type ('shared', 'identity', 'individual')
            # high_pe_type='frs', # Type of high-policy extraction ('frs', 'ddpg')
            flow_steps=10,  # Number of flow steps.
            num_samples=32,  # Number of samples for the actor.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
            intention_dim=128, # Intention dimension.
            low_actor_stop_grad=True,  # update_low_actor: stop gradients into intention_rep (set False with --trainable_modules=...,intention_rep).
            state_rep_dim=128, # State representation dimension.
            # Dataset hyperparameters.
            dataset_class='HGCDataset',  # Dataset class name.
            subgoal_steps=25,  # Subgoal steps.
            value_p_curgoal=0.2,  # Probability of using the current state as the value goal.
            value_p_trajgoal=0.8,  # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=0.0,  # Probability of using a random state as the value goal.
            value_geom_sample=True,  # Whether to use geometric sampling for future value goals.
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=0.5,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.5,  # Probability of using a random state as the actor goal.
            actor_geom_sample=True,  # Whether to use geometric sampling for future actor goals.
            gc_negative=False,  # Whether to use '0 if s == g else -1' (True) or '1 if s == g else 0' (False) as reward.
            p_aug=0.0,  # Probability of applying image augmentation.
        )
    )
    return config
