"""Measure parameter drift of 'frozen' modules during decoder-only finetuning.

Runs the same low-level-only updates twice from a restored checkpoint:
  legacy  : shared Adam with restored moments (what --freeze_at=0 did before)
  masked  : optax.multi_transform, zero updates outside --trainable_modules (what --trainable_modules does now)
and reports the max absolute parameter change per module.  No environment is created.

Example
  python check_frozen.py --restore_path checkpoints/antmaze-large-navigate-v0__clean__qsia__sd0 \
      --train_dataset antmaze-large-navigate-v0-100k.npz --steps 200
"""
import argparse
import json
import os

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import ml_collections
import numpy as np

from agents import agents
from envs.env_utils import get_dataset
from utils.datasets import Dataset, HGCDataset
from utils.flax_utils import param_drift, restore_agent, set_trainable_modules


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--restore_path', required=True)
    p.add_argument('--restore_epoch', type=int, default=900000)
    p.add_argument('--train_dataset', required=True)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--trainable_modules', default='low_actor_flow')
    p.add_argument('--out', default=None, help='Optional JSON output path')
    args = p.parse_args()

    with open(os.path.join(args.restore_path, 'flags.json')) as f:
        agent_cfg = json.load(f)['agent']
    config = ml_collections.ConfigDict(agent_cfg)
    config['pretrain'] = False  # instantiate the low-level decoder
    modules = [m.strip() for m in args.trainable_modules.split(',') if m.strip()]
    if 'intention_rep' in modules:
        config['low_actor_stop_grad'] = False

    dataset = HGCDataset(Dataset.create(**get_dataset(args.train_dataset)), config)
    np.random.seed(args.seed)
    example_batch = dataset.sample(1)
    agent = agents[config['agent_name']].create(args.seed, example_batch, config)
    agent = restore_agent(agent, args.restore_path, args.restore_epoch)
    start = jax.tree_util.tree_map(np.asarray, agent.network.params)

    np.random.seed(args.seed)
    batches = [dataset.sample(config['batch_size']) for _ in range(args.steps)]

    legacy = agent
    for b in batches:
        legacy, _ = legacy.update_low_actor(b)
    drift_legacy = param_drift(start, legacy.network.params)

    masked = agent.replace(network=set_trainable_modules(agent.network, modules, config['lr']))
    for b in batches:
        masked, _ = masked.update_low_actor(b)
    drift_masked = param_drift(start, masked.network.params)

    scale = {k: float(max(jax.tree_util.tree_leaves(jax.tree_util.tree_map(lambda a: float(np.max(np.abs(a))), v))))
             for k, v in start.items()}
    print(f'{args.steps} low-level updates from {args.restore_path} (trainable: {modules})')
    print(f'{"module":32s} {"max|param|":>11s} {"legacy max|d|":>14s} {"masked max|d|":>14s}')
    for k in sorted(drift_legacy):
        print(f'{k:32s} {scale[k]:11.4f} {drift_legacy[k]:14.3e} {drift_masked[k]:14.3e}')
    frozen = [k for k in drift_legacy if k not in {f"modules_{m}" for m in modules}]
    summary = dict(steps=args.steps, trainable_modules=modules,
                   legacy_frozen_max=max(drift_legacy[k] for k in frozen),
                   masked_frozen_max=max(drift_masked[k] for k in frozen),
                   masked_frozen_unchanged=all(drift_masked[k] == 0.0 for k in frozen),
                   legacy=drift_legacy, masked=drift_masked, max_abs_param=scale)
    print('legacy frozen max |d| =', f'{summary["legacy_frozen_max"]:.3e}',
          '| masked frozen max |d| =', f'{summary["masked_frozen_max"]:.3e}',
          '| masked frozen unchanged =', summary['masked_frozen_unchanged'])
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
