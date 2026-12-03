"""Where does exogenous noise hurt QSIA? Test-time interventions on the high level (no retraining).

For a finetuned QSIA checkpoint trained on a noisy preset, evaluate the policy under four variants that
overwrite the noise block of the high-level inputs with the current observation's noise e_t
(--fill=copy; or with the stationary mean 0, --fill=zero):

  base      unchanged policy
  goal      goal noise -> e_t               (the eval goal carries an independent noise sample)
  subgoal   noise of every sampled subgoal -> e_t, before the critic's argmax and the intention
  both      goal + subgoal

If success recovers under goal/subgoal/both, the damage is in the high level (critic / subgoal flow),
which is what QSIA-C (agents/qsia_c.py) targets. Also measures, on labeled-split states with dataset
goals:
  q_sens_{goal,subgoal}_{noise,state}   mean |dQ/dx_i| * std(x_i), noise vs true-state coordinates
  argmax_flip_rate                      how often the critic's choice among the num_samples subgoals
                                        changes when the candidates' noise block is replaced by e_t
For mixed presets the edit is done in unmixed coordinates (x M = [obs, e]), using the known matrix M.

  python -m exo.diagnose_high --env_name=cube-double-play-v0 --exo_preset=markov \
      --restore_path=exp/offlinerl-finetune/stage1_e0/cube-double-play-v0__markov__qsia__sd0 \
      --restore_epoch=10000 --agent.subgoal_steps=10 --out=exp/diagnose/stage1_e0/<name>.json
"""
import json
import os
import random
from collections import defaultdict

import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import get_dataset, make_env_and_datasets
from exo.noise import ExoNoiseWrapper, ExoProcess, exo_dataset_name
from utils.datasets import Dataset, HGCDataset
from utils.evaluation import evaluate
from utils.flax_utils import restore_agent

FLAGS = flags.FLAGS
flags.DEFINE_integer('seed', 0, 'Seed (training seed of the checkpoint; also seeds the eval noise).')
flags.DEFINE_string('env_name', None, 'OGBench env.')
flags.DEFINE_string('exo_preset', None, 'Noise preset of the checkpoint.')
flags.DEFINE_string('restore_path', None, 'Finetune run dir.')
flags.DEFINE_integer('restore_epoch', 10000, 'Checkpoint step.')
flags.DEFINE_integer('eval_episodes', 15, 'Episodes per task and variant.')
flags.DEFINE_string('variants', 'base,goal,subgoal,both', 'Comma-separated variants.')
flags.DEFINE_string('fill', 'copy', "Replacement for the noise block: 'copy' (current e_t) or 'zero'.")
flags.DEFINE_integer('n_states', 4096, 'States for the offline sensitivity / argmax analysis.')
flags.DEFINE_string('out', None, 'Output JSON.')
config_flags.DEFINE_config_file('agent', 'agents/qsia.py', lock_config=False)


class NoiseEditor:
    """Read / overwrite the exogenous block of (possibly mixed) observations."""

    def __init__(self, preset, obs_dim, action_dim):
        proc = ExoProcess(preset, obs_dim, action_dim)
        self.d, self.k = obs_dim, proc.dim
        self.M = None if proc.M is None else jnp.asarray(proc.M)

    def unmix(self, x):
        return x if self.M is None else x @ self.M

    def mix(self, u):
        return u if self.M is None else u @ self.M.T

    def noise(self, x):
        return self.unmix(x)[..., self.d:]

    def replace(self, x, e):
        u = self.unmix(x)
        u = jnp.concatenate([u[..., : self.d], jnp.broadcast_to(e, u[..., self.d:].shape)], axis=-1)
        return self.mix(u)


class InterventionPolicy:
    """QSIA sample_actions with optional noise edits of the goal and of the sampled subgoals."""

    def __init__(self, agent, editor, edit_goal, edit_subgoal, fill):
        self.agent, self.ed, self.eg, self.es, self.fill = agent, editor, edit_goal, edit_subgoal, fill
        self._fn = jax.jit(self._sample)

    def _fill(self, observations):
        e = self.ed.noise(observations)
        return jnp.zeros_like(e) if self.fill == 'zero' else e

    def _sample(self, observations, goals, seed):
        agent, cfg = self.agent, self.agent.config
        net = agent.network
        high_seed, low_seed = jax.random.split(seed)
        e_ref = self._fill(observations)
        if self.eg:
            goals = self.ed.replace(goals, e_ref)
        n = cfg['num_samples']
        subs = jax.random.normal(high_seed, (n, *observations.shape[:-1], cfg['goal_dim']))
        n_obs = jnp.repeat(observations[None], n, axis=0)
        n_goals = jnp.repeat(goals[None], n, axis=0)
        for i in range(cfg['flow_steps']):
            t = jnp.full((n, *observations.shape[:-1], 1), i / cfg['flow_steps'])
            subs = subs + net.select('high_actor_flow')(n_obs, n_goals, subs, t) / cfg['flow_steps']
        if self.es:
            subs = self.ed.replace(subs, e_ref)
        q = net.select('high_critic')(n_obs, goals=n_goals, actions=subs).min(axis=0)
        sub = subs[jnp.argmax(q)]
        z = net.select('intention_rep')(observations, sub)
        actions = jax.random.normal(low_seed, (*observations.shape[:-1], cfg['action_dim']))
        for i in range(cfg['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / cfg['flow_steps'])
            actions = actions + net.select('low_actor_flow')(z, None, actions, t) / cfg['flow_steps']
        return jnp.clip(actions, -1, 1)

    def sample_actions(self, observations, goals=None, seed=None, temperature=0.0):
        return self._fn(jnp.asarray(observations), jnp.asarray(goals), seed)


def offline_analysis(agent, editor, batch, rng, fill):
    """Critic sensitivity to noise vs state coordinates, and argmax flips under subgoal denoising."""
    net, cfg = agent.network, agent.config
    obs, goals = jnp.asarray(batch['observations']), jnp.asarray(batch['high_actor_goals'])
    n = cfg['num_samples']
    subs = jax.random.normal(rng, (n, *obs.shape[:-1], cfg['goal_dim']))
    n_obs, n_goals = jnp.repeat(obs[None], n, 0), jnp.repeat(goals[None], n, 0)
    for i in range(cfg['flow_steps']):
        t = jnp.full((n, obs.shape[0], 1), i / cfg['flow_steps'])
        subs = subs + net.select('high_actor_flow')(n_obs, n_goals, subs, t) / cfg['flow_steps']

    def qmin(o, g, a):
        return net.select('high_critic')(o, goals=g, actions=a).min(axis=0)

    e_ref = editor.noise(obs)
    if fill == 'zero':
        e_ref = jnp.zeros_like(e_ref)
    q = qmin(n_obs, n_goals, subs)
    q_dn = qmin(n_obs, n_goals, editor.replace(subs, e_ref[None]))
    flip = float(jnp.mean(jnp.argmax(q, 0) != jnp.argmax(q_dn, 0)))

    # Gradients in unmixed coordinates: dQ/du = dQ/dx M (x = u M^T).
    g_goal, g_sub = jax.grad(lambda g, a: qmin(n_obs[0], g, a).sum(), argnums=(0, 1))(goals, subs[0])
    res = dict(argmax_flip_rate=flip, q_spread=float(jnp.mean(q.max(0) - q.min(0))))
    for name, grad, x in (('goal', g_goal, goals), ('subgoal', g_sub, subs[0])):
        gu = np.asarray(editor.unmix(grad) if editor.M is None else grad @ editor.M)
        sd = np.asarray(editor.unmix(x)).std(0) + 1e-8
        s = np.abs(gu).mean(0) * sd
        res[f'q_sens_{name}_state'] = float(s[: editor.d].mean())
        res[f'q_sens_{name}_noise'] = float(s[editor.d:].mean())
        res[f'q_sens_{name}_noise_over_state'] = float(s[editor.d:].mean() / (s[: editor.d].mean() + 1e-12))
    return res


def main(_):
    config = FLAGS.agent
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    env, _, _ = make_env_and_datasets(FLAGS.env_name, frame_stack=config.get('frame_stack'))
    obs_dim, act_dim = env.observation_space.shape[-1], env.action_space.shape[-1]
    env = ExoNoiseWrapper(env, FLAGS.exo_preset, seed=1000 + FLAGS.seed)
    lab = get_dataset(exo_dataset_name(FLAGS.env_name, FLAGS.exo_preset, 'lab'))
    hgc = HGCDataset(Dataset.create(**lab), config)
    agent = agents[config['agent_name']].create(FLAGS.seed, hgc.sample(1), config)
    agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)
    editor = NoiseEditor(FLAGS.exo_preset, obs_dim, act_dim)

    out = dict(env_name=FLAGS.env_name, exo_preset=FLAGS.exo_preset, seed=FLAGS.seed, fill=FLAGS.fill,
               restore_path=FLAGS.restore_path, restore_epoch=FLAGS.restore_epoch, eval_episodes=FLAGS.eval_episodes)
    out.update(offline_analysis(agent, editor, hgc.sample(FLAGS.n_states), jax.random.PRNGKey(FLAGS.seed), FLAGS.fill))
    print('offline:', {k: v for k, v in out.items() if k.startswith(('q_', 'argmax'))})

    task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos
    flags_by_variant = dict(base=(False, False), goal=(True, False), subgoal=(False, True), both=(True, True))
    for variant in FLAGS.variants.split(','):
        policy = InterventionPolicy(agent, editor, *flags_by_variant[variant], FLAGS.fill)
        succ = defaultdict(list)
        for task_id in tqdm.trange(1, len(task_infos) + 1, desc=variant):
            info, _, _ = evaluate(agent=policy, env=env, env_name=FLAGS.env_name, goal_conditioned=True,
                                  task_id=task_id, config=config, num_eval_episodes=FLAGS.eval_episodes,
                                  num_video_episodes=0, eval_temperature=0, action_dim=act_dim)
            succ[task_infos[task_id - 1]['task_name']] = float(info['success'])
        out[f'success/{variant}'] = float(np.mean(list(succ.values())))
        out[f'success_by_task/{variant}'] = dict(succ)
        print(variant, out[f'success/{variant}'])

    os.makedirs(os.path.dirname(FLAGS.out), exist_ok=True)
    with open(FLAGS.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('Wrote', FLAGS.out)


if __name__ == '__main__':
    app.run(main)
