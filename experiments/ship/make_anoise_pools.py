#!/usr/bin/env python
"""Synthetic action-noise rungs for the provenance ladder (PLAN_2026-12-03 "alias_synthetic").

Takes the in-domain random label masks (<env>-100k-n<budget>-random-m<mask>.npz) and writes copies whose actions are
    clip(a + N(0, sigma^2), -1, 1)
as <env>-100k-anoise<sigma>-n<budget>-random-m<mask>.npz (sigma written with 'p' for the decimal point, e.g. anoise0p4),
plus the JSON sidecar.  States, masks and trajectory structure are untouched, so each rung is the same labelled set as the
in-domain arm with only the actions degraded; this separates "noisy actions" from "shifted states" in the noisy-source
result (cube-double-noisy / scene-noisy labels score 0.03-0.08 against 0.12-0.31 in-domain, results/LADDER_2026-12-04.md).

The noise realisation depends on (env, sigma) only, so the 10k arm's labels carry the same noise as in the 100k arm.
sigma 0.4 reproduces the step-to-step action roughness of the OGBench noisy datasets (mean |a_t+1 - a_t| 0.43 vs 0.40 on
cube-double, 0.43 vs 0.38 on scene; in-domain 0.11-0.12).  Idempotent: existing outputs are skipped.

    python experiments/ship/make_anoise_pools.py                       # cube-double-play, scene-play; sigma 0.1 0.2 0.4
    python experiments/ship/make_anoise_pools.py --sigmas "0.4" --envs cube-double-play-v0
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--dataset_dir', default='~/.ogbench/data/')
ap.add_argument('--envs', default='cube-double-play-v0 scene-play-v0')
ap.add_argument('--sigmas', default='0.1 0.2 0.4')
ap.add_argument('--budgets', default='10000 100000')
ap.add_argument('--masks', default='0')
ap.add_argument('--pool', default='100k', help='labelled pool suffix of the in-domain masks')
args = ap.parse_args()
D = os.path.expanduser(args.dataset_dir)


def tag(s):
    return 'anoise' + f'{float(s):g}'.replace('.', 'p')


for env in args.envs.split():
    for s in args.sigmas.split():
        sigma = float(s)
        seed = int(round(sigma * 1000)) + sum(map(ord, env))   # deterministic per (env, sigma)
        rng = np.random.default_rng(seed)
        noise = None
        for n in args.budgets.split():
            for m in args.masks.split():
                src = os.path.join(D, f'{env}-{args.pool}-n{n}-random-m{m}.npz')
                dst = os.path.join(D, f'{env}-{args.pool}-{tag(sigma)}-n{n}-random-m{m}.npz')
                if os.path.exists(dst) and os.path.exists(dst[:-4] + '.json'):
                    print('exists', os.path.basename(dst)); continue
                assert os.path.exists(src), f'missing in-domain mask {src}; run gate0.sh once or make_label_mask.py'
                data = dict(np.load(src))
                a = data['actions']
                if noise is None:
                    noise = rng.normal(0.0, 1.0, a.shape).astype(np.float32)   # one realisation per (env, sigma)
                assert noise.shape == a.shape
                data['actions'] = np.clip(a + sigma * noise, -1.0, 1.0).astype(a.dtype)
                np.savez(dst, **data)
                meta = json.load(open(src[:-4] + '.json'))
                meta.update(action_noise_sigma=sigma, action_noise_seed=seed, noise_parent=os.path.basename(src),
                            mean_abs_action_change=float(np.abs(np.diff(data['actions'], axis=0)).mean()),
                            mean_abs_action_delta=float(np.abs(data['actions'] - a).mean()))
                json.dump(meta, open(dst[:-4] + '.json', 'w'), indent=2)
                print('wrote', os.path.basename(dst), f"n_valid={meta['n_valid']} |Δa|={meta['mean_abs_action_change']:.3f} |a\'-a|={meta['mean_abs_action_delta']:.3f}")
