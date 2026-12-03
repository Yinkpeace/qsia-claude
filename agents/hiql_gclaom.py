import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor, GCDiscreteActor, GCValue, ForwardDynamicsModel, ICActor, GCDeterministicActor, Identity, RepresentationNet
import functools


class HIQL_GCLAOMAgent(flax.struct.PyTreeNode):
    """Goal-conditioned Hierarchical Implicit Q-Learning + Latent Action Observation Model (LAOM) agent.

    This is a goal-conditioned variant of LAOM.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()
    
    @staticmethod
    def expectile_loss(adv, diff, expectile):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)

    def value_loss(self, batch, grad_params):
        """Compute the IVL value loss.

        This value loss is similar to the original IQL value loss, but involves additional tricks to stabilize training.
        For example, when computing the expectile loss, we separate the advantage part (which is used to compute the
        weight) and the difference part (which is used to compute the loss), where we use the target value function to
        compute the former and the current value function to compute the latter. This is similar to how double DQN
        mitigates overestimation bias.
        """
        (next_v1_t, next_v2_t) = self.network.select('target_value')(batch['next_observations'], batch['high_value_goals'])
        next_v_t = jnp.minimum(next_v1_t, next_v2_t)
        q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v_t

        (v1_t, v2_t) = self.network.select('target_value')(batch['observations'], batch['high_value_goals'])
        v_t = (v1_t + v2_t) / 2
        adv = q - v_t

        q1 = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v1_t
        q2 = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v2_t
        (v1, v2) = self.network.select('value')(batch['observations'], batch['high_value_goals'], params=grad_params)
        v = (v1 + v2) / 2

        value_loss1 = self.expectile_loss(adv, q1 - v1, self.config['expectile']).mean()
        value_loss2 = self.expectile_loss(adv, q2 - v2, self.config['expectile']).mean()
        value_loss = value_loss1 + value_loss2

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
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
    
    def high_actor_loss(self, batch, grad_params):
        """Compute the high-level actor loss."""
        v1, v2 = self.network.select('value')(batch['observations'], batch['high_actor_goals'])
        nv1, nv2 = self.network.select('value')(batch['high_actor_next_observations'], batch['high_actor_goals'])
        v = (v1 + v2) / 2
        nv = (nv1 + nv2) / 2
        adv = nv - v

        exp_a = jnp.exp(adv * self.config['high_alpha'])
        exp_a = jnp.minimum(exp_a, 100.0)
        target = self.network.select('intention_rep')(batch['observations'], batch['high_actor_actions'])

        dist = self.network.select('high_actor')(batch['observations'], batch['high_actor_goals'], params=grad_params)
        log_prob = dist.log_prob(target)

        actor_loss = -(exp_a * log_prob).mean()

        return actor_loss, {
            'actor_loss': actor_loss,
            'adv': adv.mean(),
            'bc_log_prob': log_prob.mean(),
            'mse': jnp.mean((dist.mode() - target) ** 2),
            'std': jnp.mean(dist.scale_diag),
        }

    def low_actor_loss(self, batch, grad_params, rng=None, stop_grad=False):
        """Compute the behavioral cloning actor loss."""
        v1, v2 = self.network.select('value')(batch['observations'], batch['low_actor_goals'])
        nv1, nv2 = self.network.select('value')(batch['next_observations'], batch['low_actor_goals'])
        v = (v1 + v2) / 2
        nv = (nv1 + nv2) / 2
        adv = nv - v

        intention_reps = self.network.select('intention_rep')(batch['observations'], batch['low_actor_goals'], params=grad_params)
        if stop_grad:
            intention_reps = jax.lax.stop_gradient(intention_reps)

        exp_a = jnp.exp(adv * self.config['low_alpha'])
        exp_a = jnp.minimum(exp_a, 100.0)

        dist = self.network.select('low_actor')(intention_reps, params=grad_params)
        log_prob = dist.log_prob(batch['actions'])

        actor_loss = -(exp_a * log_prob).mean()

        actor_info = {
            'actor_loss': actor_loss,
            'adv': adv.mean(),
            'bc_log_prob': log_prob.mean(),
        }
        if not self.config['discrete']:
            actor_info.update(
                {
                    'mse': jnp.mean((dist.mode() - batch['actions']) ** 2),
                    'std': jnp.mean(dist.scale_diag),
                }
            )
        return actor_loss, actor_info

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v

        dynamics_loss, dynamics_info = self.dynamics_loss(batch, grad_params)
        for k, v in dynamics_info.items():
            info[f'dynamics/{k}'] = v

        high_actor_loss, high_actor_info = self.high_actor_loss(batch, grad_params)
        for k, v in high_actor_info.items():
            info[f'high_actor/{k}'] = v
        
        if not self.config['pretrain']:
            rng, actor_rng = jax.random.split(rng)
            low_actor_loss, low_actor_info = self.low_actor_loss(batch, grad_params, actor_rng)
            for k, v in low_actor_info.items():
                info[f'low_actor/{k}'] = v
        else:
            low_actor_loss = 0.0

        loss = value_loss + low_actor_loss + dynamics_loss + high_actor_loss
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
        
        self.target_update(new_network, 'value')
        self.target_update(new_network, 'state_rep')

        return self.replace(network=new_network, rng=new_rng), info
    
    @jax.jit
    def update_low_actor(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            info = {}
            
            low_actor_loss, low_actor_info = self.low_actor_loss(batch, grad_params, stop_grad=True)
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

        # Compute high-level actions
        high_dist = self.network.select('high_actor')(observations, goals, temperature=temperature)
        intention_reps = high_dist.sample(seed=high_seed)

        dist = self.network.select('low_actor')(intention_reps, temperature=temperature)
        actions = dist.sample(seed=low_seed)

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
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions. In discrete-action MDPs, this should contain the maximum action value.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_goals = example_batch['observations']
        ex_observations = example_batch['observations']
        ex_intentions = jnp.zeros(shape=(1, config['intention_dim']))
        if not config['pretrain']:
            ex_actions = example_batch['actions']
            if config['discrete']:
                action_dim = ex_actions.max() + 1
            else:
                action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]

            state_rep_dim = config['state_rep_dim']
            state_rep_def = encoder_module(mlp_hidden_dims=(state_rep_dim, ))
            target_state_rep_def = encoder_module(mlp_hidden_dims=(state_rep_dim, ))

            high_actor_encoder_def = GCEncoder(concat_encoder=encoder_module())
            
            # Mid-level actor: z=pi^m(psi(s)), phi([s; w]))
            intention_rep_encoder_def = GCEncoder(state_encoder=state_rep_def, concat_encoder=encoder_module(mlp_hidden_dims=(state_rep_dim, )))
            # Mid-level dynamics: d^m(psi(s), z)
            dynamics_encoder_def = GCEncoder(state_encoder=state_rep_def)
        else:
            # state_rep_dim = ex_observations.shape[-1]
            state_rep_dim = config['state_rep_dim']
            state_rep_module = functools.partial(RepresentationNet,
                                              hidden_dims=(*config['value_hidden_dims'], config['state_rep_dim']), 
                                              layer_norm=config['layer_norm'])

            high_actor_encoder_def = None

            state_rep_def = state_rep_module() 
            target_state_rep_def = state_rep_module()

            # Mid-level actor: z=pi^m(psi(s)), phi([s; w]))
            intention_rep_encoder_def = GCEncoder(state_encoder=state_rep_def, goal_encoder=state_rep_def)#concat_encoder=state_rep_module())
            # Mid-level dynamics: d^m(psi(s), z)
            dynamics_encoder_def = GCEncoder(state_encoder=state_rep_def)

        # Define value, dynamics and actor networks.
        value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            gc_encoder=encoders.get('value'),
        )

        intention_rep_def = GCDeterministicActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=config['intention_dim'],
            layer_norm=config['layer_norm'],
            gc_encoder=intention_rep_encoder_def,
        )

        if not config['pretrain']:
            low_actor_def = ICActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                layer_norm=config['layer_norm'],
                state_dependent_std=False,
                const_std=config['const_std'],
            )
        
        high_actor_def = GCActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=config['intention_dim'],
            layer_norm=config['layer_norm'],
            state_dependent_std=False,
            const_std=config['const_std'],
            gc_encoder=high_actor_encoder_def,
        )

        dynamics_def = ForwardDynamicsModel(
            hidden_dims=(*config['value_hidden_dims'], state_rep_dim),
            layer_norm=config['layer_norm'],
            tanh_encoder=config['encoder']=='impala_small_tanh',
            impala_encoder=config['encoder']=='impala_small',
            gc_encoder=dynamics_encoder_def,
        )

        network_info = dict(
            value=(value_def, (ex_observations, ex_goals)),
            target_value=(copy.deepcopy(value_def), (ex_observations, ex_goals)),
            high_actor=(high_actor_def, (ex_observations, ex_goals)),
            # Dynamics networks
            dynamics=(dynamics_def, (ex_observations, ex_intentions)),
            intention_rep=(intention_rep_def, (ex_observations, ex_goals)),
            state_rep=(state_rep_def, (ex_observations,)),
            target_state_rep=(target_state_rep_def, (ex_observations,)),
        )
        if not config['pretrain']:
            # Actor networks
            network_info.update(
                low_actor=(low_actor_def, (ex_intentions,)),
            )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network_params
        params['modules_target_value'] = params['modules_value']
        params['modules_target_state_rep'] = params['modules_state_rep']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters.
            agent_name='hiql_gclaom',  # Agent name.
            pretrain=False, # Whether to train the low-level policy or not (True to skip low-level policy training)
            lr=3e-4,  # Learning rate.
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            expectile=0.7,  # IQL expectile.
            low_alpha=3.0,  # Low-level AWR temperature.
            high_alpha=3.0,  # High-level AWR temperature.
            const_std=True,  # Whether to use constant standard deviation for the actor.
            discrete=False,  # Whether the action space is discrete.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
            intention_dim=128, # Intention dimension.
            state_rep_dim=128, # State representation dimension.
            # Dataset hyperparameters.
            dataset_class='HGCDataset',  # Dataset class name.
            value_p_curgoal=0.2,  # Probability of using the current state as the value goal.
            value_p_trajgoal=0.5,  # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=0.3,  # Probability of using a random state as the value goal.
            value_geom_sample=True,  # Whether to use geometric sampling for future value goals.
            subgoal_steps=25,  # Actor subgoal steps.
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=1.0,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.0,  # Probability of using a random state as the actor goal.
            actor_geom_sample=False,  # Whether to use geometric sampling for future actor goals.
            gc_negative=True,  # Whether to use '0 if s == g else -1' (True) or '1 if s == g else 0' (False) as reward.
            p_aug=0.0,  # Probability of applying image augmentation.
            frame_stack=ml_collections.config_dict.placeholder(int),  # Number of frames to stack.
        )
    )
    return config
