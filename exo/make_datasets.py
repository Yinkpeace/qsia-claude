"""Build OGBench-Exo-State datasets: add exogenous noise, then split into action-free / labeled parts.

For each preset this writes, into the OGBench data dir (~/.ogbench/data by default):
  {env}-exo_{preset}-af.npz   action-free split (used by main_pretrain.py)
  {env}-exo_{preset}-lab.npz  labeled split    (used by main_finetune.py --train_dataset)
  {env}-exo_{preset}-val.npz  noisy validation set (used by main_finetune.py --exo_preset)
  {env}-exo_{preset}-meta.json

Extra keys stored for probing: 'exo' (ground-truth noise e_t) and, for mixed presets, 'true_obs'.
The split rule is identical to split_dataset.py (the last `percentage`% of transitions, cut at a
trajectory boundary, are the labeled split), so the 'clean' preset reproduces the paper's splits.

Example:
  python -m exo.make_datasets --env_name=antmaze-large-navigate-v0 --presets clean iid markov actdriven
"""

import argparse
import json
import os

import numpy as np
import ogbench

from exo.noise import PRESETS, ExoProcess, exo_dataset_name


def split_index(terminals, percentage, length):
    """Same partition rule as split_dataset.py. Returns the last index of the action-free part."""
    total = len(terminals)
    af_size = ((100 - percentage) / 100) * total
    if percentage >= 10:
        af_size -= length // 10
    (term_locs,) = np.nonzero(terminals > 0)
    return int(term_locs[np.nonzero(term_locs > af_size)[0][0]])


def add_noise(data, preset, seed):
    obs = data['observations']
    assert 'next_observations' not in data, 'Expected a raw (non-compact) OGBench file without next_observations.'
    proc = ExoProcess(preset, obs.shape[-1], data['actions'].shape[-1])
    out = dict(data)
    if proc.enabled:
        e = proc.generate_for_dataset(data['actions'], data['terminals'], np.random.default_rng(seed))
        out['observations'] = proc.observe(obs, e)
        out['exo'] = e
        if proc.mix:
            out['true_obs'] = obs.astype(np.float32)
    return out, proc


def save(path, arrays):
    if os.path.exists(path):
        print(f'  exists, skipping: {path}')
        return
    np.savez_compressed(path, **arrays)
    print(f'  saved: {path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env_name', required=True)
    p.add_argument('--presets', nargs='+', default=['clean', 'iid', 'markov', 'actdriven'])
    p.add_argument('--percentage', type=float, default=10.0, help='Percent of transitions that keep action labels.')
    p.add_argument('--length', type=int, default=1000, help='Same meaning as split_dataset.py --length.')
    p.add_argument('--dataset_dir', default='~/.ogbench/data/')
    args = p.parse_args()

    d = os.path.expanduser(args.dataset_dir)
    ogbench.download_datasets([args.env_name], d)
    raw_train = dict(np.load(os.path.join(d, f'{args.env_name}.npz')))
    raw_val = dict(np.load(os.path.join(d, f'{args.env_name}-val.npz')))

    for preset in args.presets:
        assert preset in PRESETS, preset
        names = {k: os.path.join(d, exo_dataset_name(args.env_name, preset, k)) for k in ('af', 'lab', 'val')}
        meta_path = os.path.join(d, f'{args.env_name}-exo_{preset}-meta.json')
        if all(os.path.exists(v) for v in names.values()) and os.path.exists(meta_path):
            print(f'[{preset}] all files exist, skipping')
            continue
        print(f'[{preset}] building')

        train, proc = add_noise(raw_train, preset, seed=0)
        val, _ = add_noise(raw_val, preset, seed=1)

        cut = split_index(train['terminals'], args.percentage, args.length)
        save(names['af'], {k: v[: cut + 1] for k, v in train.items()})
        save(names['lab'], {k: v[cut + 1 :] for k, v in train.items()})
        save(names['val'], val)

        meta = dict(
            env_name=args.env_name,
            preset=preset,
            preset_cfg=PRESETS[preset],
            obs_dim=proc.obs_dim,
            exo_dim=proc.dim,
            action_dim=proc.action_dim,
            percentage=args.percentage,
            n_total=len(train['terminals']),
            n_action_free=cut + 1,
            n_labeled=len(train['terminals']) - cut - 1,
        )
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        print(f'  {meta}')


if __name__ == '__main__':
    main()
