"""Region-hole label masks (PLAN_2026-12-07 §2 C4 coverage, W5b, §6 S2-rest): an e-space arm-workspace hole at doses
{0.25, 0.5, 0.75}. Design fixed 12-10 before any region-hole run.

Hole: a slab on the effector's lateral axis, positive side: e_t[13] (effector y; obs = (world y - 0) * 10) > t_d, where
t_d is the (1 - d) quantile of e_t[13] over the in-domain pool's candidate transitions. So the hole holds a fraction d of
the pool's transitions, and the doses are nested (hole25 inside hole50 inside hole75).
  - Axis: lateral (y). On the depth axis (x) the 0.5 boundary falls 2 mm from x = 0.425 m, where most cube-double task
    sites are; on y the boundaries sit between task sites.
  - Side: positive y. scene's drawer (y < -0.2 m) is used by all five scene tasks, so a negative-side hole would expose
    every task alike at low dose; the positive side (window, the cube's upper range, button 1) varies across tasks.
  - A transition is labelled only if its own e_t is outside the hole (e_{t+1} is not checked). Goals and subgoals are
    still indexed on the full trajectories (utils.datasets), so the action-free data keep the hole; only labels lose it.
Labels: the in-domain 100k pool (<env>-100k.npz, the id10k source), candidates as make_label_mask.py (every non-terminal
transition), 10k drawn uniformly from the candidates outside the hole with np.random.default_rng(mask_seed), the same
draw as make_label_mask.py --mode random. Output <env>-100k-hole{25,50,75}-n10000-random-m<seed>.npz (+ JSON sidecar).

Per-task hole exposure (for the per-task diff-in-diff, fixed with the design): the fraction of a task's manipulation
sites inside the hole (sites within 1 cm of the boundary count 0.5); sites = the xy of every object the task must operate
(rule in experiments/w5b/task_exposure.py, from the environment's own task_infos, lock rule and site positions).

    python experiments/w5b/make_hole_masks.py            # cube-double-play-v0, scene-play-v0; doses 0.25 0.5 0.75; mask 0
"""
import argparse
import json
import os
import time

import numpy as np

AXIS = 13          # effector y in the cube/scene observation (utils/effects.py: dims 12-14 effector pos, scaled x10)
SCALE = 10.0       # ogbench manipspace: (effector_pos - [0.425, 0, 0]) * 10


def tag(d):
    return f'hole{int(round(d * 100))}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_dir', default='~/.ogbench/data/')
    ap.add_argument('--envs', default='cube-double-play-v0 scene-play-v0')
    ap.add_argument('--doses', default='0.25 0.5 0.75')
    ap.add_argument('--budget_n', type=int, default=10000)
    ap.add_argument('--mask_seed', type=int, default=0)
    args = ap.parse_args()
    D = os.path.expanduser(args.dataset_dir)
    for env in args.envs.split():
        src = os.path.join(D, f'{env}-100k.npz')
        data = dict(np.load(src))
        n = len(data['terminals'])
        terminal_locs = np.flatnonzero(data['terminals'] > 0)
        candidates = np.ones(n, dtype=bool)
        candidates[terminal_locs] = False
        y = data['observations'][:, AXIS]
        prev = None
        for d in map(float, args.doses.split()):
            t0 = time.time()
            thr = float(np.quantile(y[candidates], 1.0 - d))
            hole = y > thr
            if prev is not None:
                assert np.all(hole[prev]), 'doses must nest'
            prev = hole
            outside = np.flatnonzero(candidates & ~hole)
            rng = np.random.default_rng(args.mask_seed)
            selected = np.sort(rng.choice(outside, size=args.budget_n, replace=False))
            valids = np.zeros(n, dtype=np.float32)
            valids[selected] = 1.0
            assert int(valids.sum()) == args.budget_n and not hole[selected].any() and candidates[selected].all()
            traj_id = np.searchsorted(terminal_locs, np.arange(n))
            out = dict(data)
            out['valids'] = valids
            dst = os.path.join(D, f'{env}-100k-{tag(d)}-n{args.budget_n}-random-m{args.mask_seed}.npz')
            np.savez(dst, **out)
            meta = dict(source=os.path.basename(src), mode='random_outside_hole', budget=args.budget_n,
                        mask_seed=args.mask_seed, n_transitions=int(n), n_trajectories=int(len(terminal_locs)),
                        n_candidates=int(candidates.sum()), n_outside_hole=int(len(outside)), n_valid=int(valids.sum()),
                        n_trajectories_touched=int(len(np.unique(traj_id[selected]))),
                        hole=dict(dose=d, axis_obs_dim=AXIS, axis='effector y', side='positive',
                                  threshold_obs=thr, threshold_world_m=thr / SCALE,
                                  pool_fraction_in_hole=float(hole[candidates].mean())),
                        seconds=round(time.time() - t0, 1))
            json.dump(meta, open(dst[:-4] + '.json', 'w'), indent=2)
            print(f'wrote {os.path.basename(dst)}: hole y > {thr / SCALE:+.3f} m (obs {thr:+.3f}), '
                  f'{meta["hole"]["pool_fraction_in_hole"]:.3f} of the pool in the hole, {len(outside)} candidates '
                  f'outside, {meta["n_trajectories_touched"]} trajectories touched')


if __name__ == '__main__':
    main()
