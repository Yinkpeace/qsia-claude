"""W6a regression check: the held-out selection loss (utils.protocol, generalised to HIQL on 12-09) still reproduces a
finished QSIA K run's recorded value.

  python experiments/w6a/check_heldout.py [--run exp/offlinerl-finetune/s0/cubedouble_K_noisy10k_m0_sd0]
Rebuilds the run's training data and held-out split as main_finetune does, loads its final.pkl modules into the
backbone, and compares HeldOutLoss with run_meta.json's final_heldout_loss (relative difference <= 1e-3; the run
computed it on the GPU at default precision, this check too).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import ml_collections
import numpy as np

from agents import agents
from envs.env_utils import get_dataset
from utils.datasets import Dataset, HGCDataset
from utils.flax_utils import restore_agent, set_trainable_modules
from utils.protocol import HeldOutLoss, holdout_by_trajectory, load_modules, low_actor_val_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='exp/offlinerl-finetune/s0/cubedouble_K_noisy10k_m0_sd0')
    args = ap.parse_args()
    flags = json.load(open(os.path.join(args.run, 'flags.json')))
    meta = json.load(open(os.path.join(args.run, 'run_meta.json')))
    config = ml_collections.ConfigDict(flags['agent'])
    for k, v in config.items():
        if isinstance(v, list):
            config[k] = tuple(v)
    fields = dict(get_dataset(flags['train_dataset']))
    fields['valids'], val_idxs, _ = holdout_by_trajectory(fields, flags['val_frac'], flags['val_seed'])
    ds = HGCDataset(Dataset.create(**fields), config)
    agent = agents[config['agent_name']].create(flags['seed'], ds.sample(1), config)
    agent = restore_agent(agent, flags['restore_path'], flags['restore_epoch'])
    mods = [m.strip() for m in flags['trainable_modules'].split(',')]
    agent = agent.replace(network=set_trainable_modules(agent.network, mods, config['lr']))
    if 'intention_rep' in mods and agent.config.get('low_actor_stop_grad', True):
        agent = agent.replace(config=agent.config.copy({'low_actor_stop_grad': False}))
    agent = load_modules(agent, os.path.join(args.run, 'final.pkl'))
    loss = HeldOutLoss(agent, low_actor_val_batch(ds, val_idxs, config), draws=flags['val_draws'],
                       seed=flags['val_seed'])(agent.network.params)
    ref = meta['final_heldout_loss']
    rel = abs(loss - ref) / abs(ref)
    print(f'{args.run}: held-out loss now {loss:.6f}, recorded {ref:.6f}, relative diff {rel:.2e}')
    print('OK' if rel <= 1e-3 else 'FAIL')
    sys.exit(0 if rel <= 1e-3 else 1)


if __name__ == '__main__':
    main()
