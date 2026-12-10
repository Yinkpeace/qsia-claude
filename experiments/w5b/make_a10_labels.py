"""A10 label files (PLAN_2026-12-07 §2 C4 aliasing, §6 S3): arm-only and gripper-only sigma 0.2 action noise.

The sigma10k cell (<env>-100k-anoise0p2-n10000-random-m0.npz, experiments/ship/make_anoise_pools.py) adds
N(0, 0.2^2) to every action dim of the in-domain m0 labels. A10 splits that same noise draw into its two parts:
    anoise0p2arm   noise on the arm dims 0-3 (x, y, z, yaw) only; gripper (dim 4) clean
    anoise0p2grip  noise on the gripper dim 4 only; arm clean
The draw is rebuilt from make_anoise_pools' seed (round(sigma * 1000) + sum(map(ord, env))) and must reproduce the existing
anoise0p2 file exactly (asserted), so arm-only + gripper-only recombine to the sigma10k labels: the three cells and
id10k share states, mask and noise, and differ only in which action dims carry it.

    python experiments/w5b/make_a10_labels.py          # cube-double-play-v0, scene-play-v0; writes <env>-100k-anoise0p2{arm,grip}-n10000-random-m0
"""
import argparse
import json
import os

import numpy as np

SIGMA = 0.2
PARTS = {'arm': np.arange(4), 'grip': np.array([4])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_dir', default='~/.ogbench/data/')
    ap.add_argument('--envs', default='cube-double-play-v0 scene-play-v0')
    args = ap.parse_args()
    D = os.path.expanduser(args.dataset_dir)
    for env in args.envs.split():
        src = os.path.join(D, f'{env}-100k-n10000-random-m0.npz')
        ref = os.path.join(D, f'{env}-100k-anoise0p2-n10000-random-m0.npz')
        data = dict(np.load(src))
        a = data['actions']
        seed = int(round(SIGMA * 1000)) + sum(map(ord, env))
        noise = np.random.default_rng(seed).normal(0.0, 1.0, a.shape).astype(np.float32)
        full = np.clip(a + SIGMA * noise, -1.0, 1.0).astype(a.dtype)
        ref_a = np.load(ref)['actions']
        assert np.array_equal(full, ref_a), f'{env}: rebuilt sigma 0.2 noise does not reproduce {os.path.basename(ref)}'
        meta_src = json.load(open(src[:-4] + '.json'))
        valid = data['valids'] > 0
        for part, dims in PARTS.items():
            out = dict(data)
            act = a.copy()
            act[:, dims] = np.clip(a[:, dims] + SIGMA * noise[:, dims], -1.0, 1.0)
            out['actions'] = act.astype(a.dtype)
            # the noisy dims equal the sigma10k file's, the clean dims the id10k file's
            assert np.array_equal(out['actions'][:, dims], ref_a[:, dims])
            clean = np.setdiff1d(np.arange(a.shape[1]), dims)
            assert np.array_equal(out['actions'][:, clean], a[:, clean])
            dst = os.path.join(D, f'{env}-100k-anoise0p2{part}-n10000-random-m0.npz')
            np.savez(dst, **out)
            meta = dict(meta_src)
            meta.update(action_noise_sigma=SIGMA, action_noise_seed=seed, action_noise_dims=[int(d) for d in dims],
                        noise_parent=os.path.basename(src), noise_reference=os.path.basename(ref),
                        mean_abs_action_delta_valid=float(np.abs(out['actions'] - a)[valid].mean()),
                        mean_abs_action_delta_valid_per_dim=[float(x) for x in np.abs(out['actions'] - a)[valid].mean(0)])
            json.dump(meta, open(dst[:-4] + '.json', 'w'), indent=2)
            print('wrote', os.path.basename(dst), 'mean |a\'-a| per dim (valid rows):',
                  np.round(meta['mean_abs_action_delta_valid_per_dim'], 3))


if __name__ == '__main__':
    main()
