"""QSIA-C: QSIA with the high level planned in a controllable latent space.

Motivation (stage-1 / E0 finding): QSIA's latent intention z = intention(s_t, s_{t+k}) is trained only
to predict psi(s_{t+1}), so it can gain at most a fraction
    rho^(2(k-1)) (1 - rho^2) / (1 - rho^(2k))
of the one-step exogenous innovation by leaking the subgoal's noise -- and empirically it does not leak.
The damage from exogenous noise sits at the high level instead: the SARSA value/critic and the subgoal
flow all read raw observations and goals (noise coordinates included), the flow has to generate noise
coordinates for every subgoal, and the critic's argmax over sampled subgoals can select on them.

QSIA-C moves the whole high level into c = phi(s), a controllable-state encoder trained with a
multistep inverse model on the small action-labeled split,
    a_t ~ g(phi(s_t), phi(s_{t+j}), j),   j ~ U{1..J},
which (Efroni et al. 2021; Lamb et al. 2022, AC-State) is minimized by representations that keep the
controllable state and discard exogenous noise. The labels are thus used to identify *what the agent
controls*, and the planner only ever reasons about that.

  high value  V(c_s, c_g),  high critic Q(c_s, c_g, c_sub),  subgoal flow  p(c_sub | c_s, c_g)
  intention   z = intention_rep(s, c_sub)            (QSIA intention, goal given as latent subgoal)
  dynamics    psi(s_{t+1}) ~ F(psi(s_t), z)          (unchanged: action-free)
  low level   a ~ flow-BC(z)                         (unchanged: labeled split)

Training: main_ctrl.py fits phi (+ inverse head) on the labeled split and saves them; pretraining
(main_pretrain.py, action-free) loads phi via --agent.ctrl_rep_path and keeps it frozen; finetuning
(main_finetune.py, labeled) loads phi again and, with ctrl_finetune=True, keeps refining it with the
inverse loss only (no other loss reaches phi).
"""
import copy
import functools
import pickle
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import GCEncoder
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import MLP, ActorVectorField, ForwardDynamicsModel, GCDeterministicActor, GCValue, RepresentationNet


def _length_normalize(x):
    return x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-6) * jnp.sqrt(x.shape[-1])


class QSIACAgent(flax.struct.PyTreeNode):
    """QSIA-C agent."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_weight(adv, expectile):
        return jnp.where(adv >= 0, expectile, (1 - expectile))

    @staticmethod
    def bce_loss(pred_logit, target):
        log_pred = jax.nn.log_sigmoid(pred_logit)
        log_not_pred = jax.nn.log_sigmoid(-pred_logit)
        return -(log_pred * target + log_not_pred * (1 - target))

    # ------------------------------------------------------------------ encoders
    def ctrl(self, x, params=None):
        """Controllable latent c = phi(x)."""
        return self.network.select('ctrl_rep')(x, params=params)

    def ctrl_sg(self, x):
        """phi(x) with no gradient (all high-level losses see a fixed phi)."""
        return jax.lax.stop_gradient(self.ctrl(x))

    def high_state(self, x):
        """High-level state input: c_s (default) or the raw observation (ablation)."""
        return self.ctrl_sg(x) if self.config['high_state_input'] == 'ctrl' else x

    def intention(self, observations, goal_observations):
        """z for a raw goal observation (used by probes): intention_rep(s, phi(g))."""
        return self.network.select('intention_rep')(observations, self.ctrl(goal_observations))

    # ------------------------------------------------------------------ losses
    def high_value_loss(self, batch, grad_params):
        s = self.high_state(batch['observations'])
        c_g = self.ctrl_sg(batch['high_value_goals'])
        c_a = self.ctrl_sg(batch['high_value_actions'])
        q1, q2 = self.network.select('target_high_critic')(s, goals=c_g, actions=c_a)
        if self.config['value_loss_type'] == 'bce':
            q1, q2 = jax.nn.sigmoid(q1), jax.nn.sigmoid(q2)
        q = jnp.minimum(q1, q2) if self.config['q_agg'] == 'min' else (q1 + q2) / 2

        v = self.network.select('high_value')(s, c_g, params=grad_params)
        if self.config['value_loss_type'] == 'bce':
            v_logit = v
            v = jax.nn.sigmoid(v_logit)
            value_loss = self.bce_loss(v_logit, q)
        else:
            value_loss = (v - q) ** 2

        if self.config['expectile'] is not None:
            value_loss = (self.expectile_weight(q - v, self.config['expectile']) * value_loss).mean()
        else:
            value_loss = value_loss.mean()
        return value_loss, {'value_loss': value_loss, 'v_mean': v.mean(), 'v_max': v.max(), 'v_min': v.min()}

    def high_critic_loss(self, batch, grad_params):
        c_g = self.ctrl_sg(batch['high_value_goals'])
        next_v = self.network.select('high_value')(self.high_state(batch['high_value_next_observations']), c_g)
        if self.config['value_loss_type'] == 'bce':
            next_v = jax.nn.sigmoid(next_v)
        q = (
            batch['high_value_rewards']
            + (self.config['discount'] ** batch['high_value_subgoal_steps']) * batch['high_value_masks'] * next_v
        )
        q1, q2 = self.network.select('high_critic')(
            self.high_state(batch['observations']), c_g, self.ctrl_sg(batch['high_value_actions']), params=grad_params
        )
        if self.config['value_loss_type'] == 'bce':
            critic_loss = self.bce_loss(q1, q).mean() + self.bce_loss(q2, q).mean()
        else:
            critic_loss = ((q1 - q) ** 2 + (q2 - q) ** 2).mean()
        return critic_loss, {'critic_loss': critic_loss, 'q_mean': q.mean(), 'q_max': q.max(), 'q_min': q.min()}

    def dynamics_loss(self, batch, grad_params):
        target = self.network.select('target_state_rep')(batch['next_observations'])
        psi = self.network.select('state_rep')(batch['observations'])
        c_sub = self.ctrl_sg(batch['low_actor_goals'])
        z = self.network.select('intention_rep')(batch['observations'], goals=c_sub, params=grad_params)
        pred = self.network.select('dynamics')(psi, z, state_encoded=True, params=grad_params)
        loss = jnp.mean(jnp.square(target - pred))
        return loss, {'dynamics_loss': loss}

    def high_actor_loss(self, batch, grad_params, rng):
        """Flow BC over latent subgoals c_sub = phi(s_{t+k})."""
        x_1 = self.ctrl_sg(batch['high_actor_actions'])
        batch_size, dim = x_1.shape
        x_rng, t_rng = jax.random.split(rng)
        x_0 = jax.random.normal(x_rng, (batch_size, dim))
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        pred = self.network.select('high_actor_flow')(
            self.high_state(batch['observations']), self.ctrl_sg(batch['high_actor_goals']), x_t, t, params=grad_params
        )
        loss = jnp.mean((pred - (x_1 - x_0)) ** 2)
        return loss, {'actor_loss': loss}

    def low_actor_loss(self, batch, grad_params, rng, stop_grad=False):
        batch_size, action_dim = batch['actions'].shape
        x_rng, t_rng = jax.random.split(rng)
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch['actions']
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        z = self.network.select('intention_rep')(
            batch['observations'], self.ctrl_sg(batch['low_actor_goals']), params=grad_params
        )
        if stop_grad:
            z = jax.lax.stop_gradient(z)
        pred = self.network.select('low_actor_flow')(z, None, x_t, t, params=grad_params)
        loss = jnp.mean((pred - (x_1 - x_0)) ** 2)
        return loss, {'actor_loss': loss}

    def inverse_loss(self, observations, future_observations, steps, actions, grad_params, weights=None):
        """Multistep inverse model: a_t from (phi(s_t), phi(s_{t+j}), j). Only this loss trains phi."""
        c_t = self.ctrl(observations, params=grad_params)
        c_j = self.ctrl(future_observations, params=grad_params)
        j = jnp.asarray(steps, jnp.float32) / self.config['ctrl_inv_max_steps']
        j = jnp.broadcast_to(j.reshape(-1, 1), (c_t.shape[0], 1))
        pred = self.network.select('inverse')(jnp.concatenate([c_t, c_j, j], axis=-1), params=grad_params)
        err = jnp.mean((pred - actions) ** 2, axis=-1)
        if weights is None:
            return err.mean()
        return (err * weights).sum() / jnp.maximum(weights.sum(), 1.0)

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        info = {}
        rng = rng if rng is not None else self.rng
        rng, critic_rng, actor_rng, low_rng = jax.random.split(rng, 4)

        value_loss, i = self.high_value_loss(batch, grad_params)
        info.update({f'high_value/{k}': v for k, v in i.items()})
        critic_loss, i = self.high_critic_loss(batch, grad_params)
        info.update({f'high_critic/{k}': v for k, v in i.items()})
        dyn_loss, i = self.dynamics_loss(batch, grad_params)
        info.update({f'dynamics/{k}': v for k, v in i.items()})
        actor_loss, i = self.high_actor_loss(batch, grad_params, actor_rng)
        info.update({f'high_actor/{k}': v for k, v in i.items()})

        loss = value_loss + critic_loss + dyn_loss + actor_loss
        if not self.config['pretrain']:
            low_loss, i = self.low_actor_loss(batch, grad_params, low_rng)
            info.update({f'low_actor/{k}': v for k, v in i.items()})
            loss = loss + low_loss
            if self.config['ctrl_finetune']:
                # Pairs available in every HGC batch: j = 1 and j = actor subgoal steps.
                k = self.config['subgoal_steps']
                inv = 0.5 * (
                    self.inverse_loss(batch['observations'], batch['next_observations'], 1, batch['actions'], grad_params)
                    + self.inverse_loss(batch['observations'], batch['low_actor_goals'], k, batch['actions'], grad_params)
                )
                info['ctrl/inverse_loss'] = inv
                loss = loss + self.config['ctrl_inv_coef'] * inv
        return loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'high_critic')
        self.target_update(new_network, 'state_rep')
        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update_low_actor(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            loss, info = self.low_actor_loss(batch, grad_params, rng, stop_grad=True)
            return loss, {f'low_actor/{k}': v for k, v in info.items()}

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update_ctrl(self, batch):
        """Stage 0 (main_ctrl.py): fit phi + inverse head on (s_t, s_{t+j}, j, a_t)."""

        def loss_fn(grad_params):
            loss = self.inverse_loss(
                batch['observations'], batch['future_observations'], batch['steps'], batch['actions'],
                grad_params, weights=batch['weights'],
            )
            return loss, {'ctrl/inverse_loss': loss}

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        return self.replace(network=new_network), info

    @jax.jit
    def ctrl_eval_loss(self, batch):
        return self.inverse_loss(
            batch['observations'], batch['future_observations'], batch['steps'], batch['actions'],
            None, weights=batch['weights'],
        )

    # ------------------------------------------------------------------ acting
    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        high_seed, low_seed = jax.random.split(seed)
        n = self.config['num_samples']
        s = self.high_state(observations)
        c_g = self.ctrl(goals)

        c_sub = jax.random.normal(high_seed, (n, *observations.shape[:-1], self.config['ctrl_dim']))
        n_s = jnp.repeat(jnp.expand_dims(s, 0), n, axis=0)
        n_g = jnp.repeat(jnp.expand_dims(c_g, 0), n, axis=0)
        for i in range(self.config['flow_steps']):
            t = jnp.full((n, *observations.shape[:-1], 1), i / self.config['flow_steps'])
            c_sub = c_sub + self.network.select('high_actor_flow')(n_s, n_g, c_sub, t) / self.config['flow_steps']
        c_sub = _length_normalize(c_sub)  # phi's outputs lie on the sqrt(d) sphere

        q = self.network.select('high_critic')(n_s, goals=n_g, actions=c_sub).min(axis=0)
        sub = c_sub[jnp.argmax(q)]

        z = self.network.select('intention_rep')(observations, sub)
        actions = jax.random.normal(low_seed, (*observations.shape[:-1], self.config['action_dim']))
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            actions = actions + self.network.select('low_actor_flow')(z, None, actions, t) / self.config['flow_steps']
        return jnp.clip(actions, -1, 1)

    # ------------------------------------------------------------------ construction
    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)
        config = ml_collections.ConfigDict(dict(config))
        if config['ctrl_inv_max_steps'] is None:
            config['ctrl_inv_max_steps'] = 2 * config['subgoal_steps']

        d_c = config['ctrl_dim']
        ex_obs = example_batch['observations']
        ex_c = jnp.zeros((ex_obs.shape[0], d_c))
        ex_s = ex_c if config['high_state_input'] == 'ctrl' else ex_obs
        ex_times = ex_obs[..., :1]
        ex_intentions = jnp.zeros((1, config['intention_dim']))
        ex_state_reps = jnp.zeros((1, config['state_rep_dim']))
        has_actions = 'actions' in example_batch
        if has_actions:
            ex_actions = example_batch['actions']
            action_dim = ex_actions.shape[-1]
        elif config['action_dim'] is not None:
            action_dim = config['action_dim']
        else:
            action_dim = None

        rep = functools.partial(RepresentationNet, hidden_dims=(*config['value_hidden_dims'], config['state_rep_dim']),
                                layer_norm=config['layer_norm'])
        state_rep_def, target_state_rep_def = rep(), rep()
        ctrl_rep_def = RepresentationNet(hidden_dims=(*config['ctrl_hidden_dims'], d_c), layer_norm=config['layer_norm'])

        intention_rep_def = GCDeterministicActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=config['intention_dim'],
            layer_norm=config['layer_norm'],
            gc_encoder=GCEncoder(state_encoder=state_rep_def, concat_encoder=rep()),
        )
        dynamics_def = ForwardDynamicsModel(hidden_dims=(*config['value_hidden_dims'], config['state_rep_dim']),
                                            layer_norm=config['layer_norm'])
        high_value_def = GCValue(hidden_dims=config['value_hidden_dims'], layer_norm=config['layer_norm'], num_ensembles=1)
        high_critic_def = GCValue(hidden_dims=config['value_hidden_dims'], layer_norm=config['layer_norm'], num_ensembles=2)
        high_actor_flow_def = ActorVectorField(hidden_dims=config['actor_hidden_dims'], action_dim=d_c,
                                               layer_norm=config['layer_norm'])

        network_info = dict(
            ctrl_rep=(ctrl_rep_def, (ex_obs,)),
            high_value=(high_value_def, (ex_s, ex_c)),
            high_critic=(high_critic_def, (ex_s, ex_c, ex_c)),
            target_high_critic=(copy.deepcopy(high_critic_def), (ex_s, ex_c, ex_c)),
            high_actor_flow=(high_actor_flow_def, (ex_s, ex_c, ex_c, ex_times)),
            dynamics=(dynamics_def, (ex_state_reps, ex_intentions)),
            intention_rep=(intention_rep_def, (ex_obs, ex_c)),
            state_rep=(state_rep_def, (ex_obs,)),
            target_state_rep=(target_state_rep_def, (ex_obs,)),
        )
        if action_dim is not None:
            inverse_def = MLP(hidden_dims=(*config['ctrl_hidden_dims'], action_dim), layer_norm=config['layer_norm'])
            network_info['inverse'] = (inverse_def, (jnp.zeros((1, 2 * d_c + 1)),))
        if not config['pretrain']:
            low_actor_flow_def = ActorVectorField(hidden_dims=config['actor_hidden_dims'], action_dim=action_dim,
                                                  layer_norm=config['layer_norm'])
            network_info['low_actor_flow'] = (low_actor_flow_def, (ex_intentions, None, ex_actions, ex_times))

        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}
        network_def = ModuleDict(networks)
        network_params = network_def.init(init_rng, **network_args)['params']

        params = dict(network_params)
        params['modules_target_high_critic'] = params['modules_high_critic']
        params['modules_target_state_rep'] = params['modules_state_rep']
        if config['ctrl_rep_path']:
            with open(config['ctrl_rep_path'], 'rb') as f:
                saved = pickle.load(f)
            params['modules_ctrl_rep'] = saved['ctrl_rep']
            if 'modules_inverse' in params and 'inverse' in saved:
                params['modules_inverse'] = saved['inverse']
            print(f"Loaded controllable encoder from {config['ctrl_rep_path']}")
        network = TrainState.create(network_def, params, tx=optax.adam(learning_rate=config['lr']))

        config['action_dim'] = action_dim
        config['goal_dim'] = d_c
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='qsia_c',
            lr=3e-4,
            pretrain=False,
            batch_size=1024,
            actor_hidden_dims=(512, 512, 512),
            value_hidden_dims=(512, 512, 512),
            layer_norm=True,
            discount=0.99,
            tau=0.005,
            expectile=0.7,
            q_agg='min',
            action_dim=ml_collections.config_dict.placeholder(int),
            goal_dim=ml_collections.config_dict.placeholder(int),
            value_loss_type='bce',
            flow_steps=10,
            num_samples=32,
            encoder=ml_collections.config_dict.placeholder(str),
            intention_dim=128,
            state_rep_dim=128,
            # Controllable encoder phi (direction A).
            ctrl_dim=32,  # Dimension of the controllable latent c = phi(s).
            ctrl_hidden_dims=(512, 512),  # phi and inverse-head hidden dims.
            ctrl_rep_path=ml_collections.config_dict.placeholder(str),  # ctrl_rep.pkl written by main_ctrl.py.
            ctrl_inv_max_steps=ml_collections.config_dict.placeholder(int),  # J; default 2 * subgoal_steps.
            ctrl_finetune=True,  # Keep refining phi with the inverse loss during finetuning (labeled data).
            ctrl_inv_coef=1.0,
            high_state_input='ctrl',  # 'ctrl': V/Q/flow read c_s; 'raw': they read the raw current state.
            # Dataset hyperparameters (as QSIA).
            dataset_class='HGCDataset',
            subgoal_steps=25,
            value_p_curgoal=0.2,
            value_p_trajgoal=0.8,
            value_p_randomgoal=0.0,
            value_geom_sample=True,
            actor_p_curgoal=0.0,
            actor_p_trajgoal=0.5,
            actor_p_randomgoal=0.5,
            actor_geom_sample=True,
            gc_negative=False,
            p_aug=0.0,
        )
    )
    return config
