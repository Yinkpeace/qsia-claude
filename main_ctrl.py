"""Stage 0 of QSIA-C: fit the controllable encoder phi on the action-labeled split.

Multistep inverse model a_t ~ g(phi(s_t), phi(s_{t+j}), j) with j ~ U{1..J} inside a trajectory
(J = agent.ctrl_inv_max_steps, default 2 * subgoal_steps). Writes <save_dir>/ctrl_rep.pkl, which
main_pretrain.py / main_finetune.py load through --agent.ctrl_rep_path, plus ctrl_train.csv and
ctrl_probes.json (linear probes of phi: true state, current exogenous noise).

  python main_ctrl.py --agent=agents/qsia_c.py --train_dataset=<env>-exo_<preset>-lab.npz \
      --val_dataset=<env>-exo_<preset>-val.npz --save_dir=exp/ctrl/<group>/<name>
"""
import json
import os
import pickle
import random

import numpy as np
import tqdm
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import get_dataset
from exo.probes import ridge_r2
from utils.datasets import Dataset, HGCDataset
from utils.log_utils import CsvLogger

FLAGS = flags.FLAGS
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('train_dataset', None, 'Labeled split (npz in ~/.ogbench/data).')
flags.DEFINE_string('val_dataset', None, 'Validation split (npz in ~/.ogbench/data), optional.')
flags.DEFINE_string('save_dir', None, 'Output directory.')
flags.DEFINE_integer('steps', 20000, 'Training steps.')
flags.DEFINE_integer('log_interval', 1000, 'Logging interval.')
flags.DEFINE_integer('true_obs_dim', None, 'True-state dimension (for probes); default: obs dim minus exo dim.')
config_flags.DEFINE_config_file('agent', 'agents/qsia_c.py', lock_config=False)


class InverseSampler:
    """Samples (s_t, s_{t+j}, j, a_t) with j ~ U{1..J}, clipped at the trajectory end."""

    def __init__(self, dataset, max_steps, rng):
        self.obs = np.asarray(dataset['observations'])
        self.acts = np.asarray(dataset['actions'])
        self.term = np.nonzero(np.asarray(dataset['terminals']) > 0)[0]
        self.J = int(max_steps)
        self.rng = rng

    def sample(self, n):
        idx = self.rng.integers(0, len(self.obs), size=n)
        ends = self.term[np.searchsorted(self.term, idx)]
        j = self.rng.integers(1, self.J + 1, size=n)
        fut = np.minimum(idx + j, ends)
        steps = fut - idx
        return dict(
            observations=self.obs[idx], future_observations=self.obs[fut], actions=self.acts[idx],
            steps=np.maximum(steps, 1).astype(np.float32), weights=(steps > 0).astype(np.float32),
        )


def main(_):
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    config = FLAGS.agent
    config['pretrain'] = False
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    rng = np.random.default_rng(FLAGS.seed)

    train_raw = get_dataset(FLAGS.train_dataset)
    hgc = HGCDataset(Dataset.create(**train_raw), config)
    agent = agents[config['agent_name']].create(FLAGS.seed, hgc.sample(1), config)
    J = agent.config['ctrl_inv_max_steps']

    sampler = InverseSampler(train_raw, J, rng)
    val_sampler = InverseSampler(get_dataset(FLAGS.val_dataset), J, rng) if FLAGS.val_dataset else None
    logger = CsvLogger(os.path.join(FLAGS.save_dir, 'ctrl_train.csv'))
    # Early stopping on the validation inverse loss. With ~100 labeled trajectories, phi otherwise starts
    # memorizing trajectories through their exogenous noise (train loss keeps falling, val rises, and the
    # noise becomes decodable from phi), which is exactly what phi must not encode.
    best_val, best_step, best_params = np.inf, 0, agent.network.params
    val_fixed = [val_sampler.sample(4096) for _ in range(8)] if val_sampler is not None else None
    for i in tqdm.tqdm(range(1, FLAGS.steps + 1), smoothing=0.1, dynamic_ncols=True):
        agent, info = agent.update_ctrl(sampler.sample(config['batch_size']))
        if i % FLAGS.log_interval == 0 or i == FLAGS.steps:
            m = {'ctrl/train_inverse_loss': float(info['ctrl/inverse_loss'])}
            if val_fixed is not None:
                v = float(np.mean([agent.ctrl_eval_loss(b) for b in val_fixed]))
                m['ctrl/val_inverse_loss'] = v
                if v < best_val:
                    best_val, best_step, best_params = v, i, agent.network.params
            logger.log(m, step=i)
    logger.close()
    if val_fixed is None:
        best_step, best_params = FLAGS.steps, agent.network.params
    agent = agent.replace(network=agent.network.replace(params=best_params))
    print(f'phi: best val inverse loss {best_val:.5f} at step {best_step}')

    params = agent.network.params
    with open(os.path.join(FLAGS.save_dir, 'ctrl_rep.pkl'), 'wb') as f:
        pickle.dump(dict(ctrl_rep=params['modules_ctrl_rep'], inverse=params['modules_inverse'],
                         ctrl_dim=agent.config['ctrl_dim'], inv_max_steps=J), f)

    # Probes: how much of the true state / exogenous noise phi keeps (held-out ridge R^2).
    n = len(sampler.obs)
    idx = np.sort(rng.choice(n, size=min(50000, n), replace=False))
    c = np.concatenate([np.asarray(agent.ctrl(sampler.obs[idx[k:k + 8192]])) for k in range(0, len(idx), 8192)])
    res = dict(ctrl_dim=int(c.shape[-1]), inv_max_steps=int(J), best_step=int(best_step), best_val_inverse_loss=float(best_val))
    if 'true_obs' in train_raw:
        true_state = np.asarray(train_raw['true_obs'])[idx]
    else:
        d = FLAGS.true_obs_dim or (sampler.obs.shape[-1] - (np.asarray(train_raw['exo']).shape[-1] if 'exo' in train_raw else 0))
        true_state = sampler.obs[idx, :d]
    res['ctrl_to_state'] = ridge_r2(c, true_state, rng)
    if 'exo' in train_raw:
        res['ctrl_to_exo_t'] = ridge_r2(c, np.asarray(train_raw['exo'])[idx], rng)
    print('ctrl probes:', res)
    with open(os.path.join(FLAGS.save_dir, 'ctrl_probes.json'), 'w') as f:
        json.dump(res, f, indent=2)


if __name__ == '__main__':
    app.run(main)
