"""Build action-label masks over a labeled OGBench split while preserving full trajectories.

Output: <dataset>-n<budget>-<mode>-m<seed>.npz with every original array plus `valids` (float32, 0/1),
and a JSON sidecar with the mask metadata.  `utils.datasets.Dataset` samples anchor transitions only
where valids > 0, while goals and subgoals are still indexed on the full trajectories, so a mask never
creates fictitious temporal neighbours (the problem with concatenating selected rows).

Modes
  random           uniform transitions (null hypothesis for label placement)
  random_window    contiguous windows of --window steps (segment-level labels; re-enactment cost model)
  cluster_holdout  k-means on intentions z, hold out --holdout_frac of the clusters, sample the budget
                   from the remaining clusters (deliberately low intention coverage; Case B)
  kcenter_z        greedy farthest-point selection in z (coverage-maximising placement)
  all              every non-terminal transition; budget ignored (reference arm)

Intentions z = intention_rep(s_t, s_{t+k}) come from a pretrained backbone (--restore_path); k is the
agent's subgoal_steps, read from the checkpoint's flags.json unless --subgoal_steps is given.
The last state of each trajectory is never a candidate: its stored action is a placeholder.

Examples
  python make_label_mask.py -n antmaze-large-navigate-v0-100k.npz --budget_n 10000 --mode random --mask_seed 0
  python make_label_mask.py -n antmaze-large-navigate-v0-100k.npz --budget_n 10000 --mode kcenter_z --mask_seed 0 \
      --restore_path checkpoints/antmaze-large-navigate-v0__clean__qsia__sd0 --restore_epoch 900000
"""
import argparse
import json
import os
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np


def trajectory_bounds(terminals):
    (terminal_locs,) = np.nonzero(terminals > 0)
    initial_locs = np.concatenate([[0], terminal_locs[:-1] + 1])
    assert terminal_locs[-1] == len(terminals) - 1, 'dataset must end with a terminal'
    return initial_locs, terminal_locs


def final_state_of(idxs, terminal_locs):
    return terminal_locs[np.searchsorted(terminal_locs, idxs)]


def compute_intentions(data, candidate_idxs, restore_path, restore_epoch, subgoal_steps, batch_size=8192):
    """z = intention_rep(s_t, s_{min(t+k, end of trajectory)}) for each candidate transition."""
    import jax
    import ml_collections

    from agents import agents
    from utils.datasets import Dataset, HGCDataset
    from utils.flax_utils import restore_agent

    with open(os.path.join(restore_path, 'flags.json')) as f:
        agent_cfg = json.load(f)['agent']
    if subgoal_steps is None:
        subgoal_steps = int(agent_cfg['subgoal_steps'])
    config = ml_collections.ConfigDict(agent_cfg)
    config['subgoal_steps'] = subgoal_steps

    dataset = HGCDataset(Dataset.create(**{k: v for k, v in data.items()}), config)
    example_batch = dataset.sample(1)
    agent = agents[config['agent_name']].create(0, example_batch, config)
    agent = restore_agent(agent, restore_path, restore_epoch)

    _, terminal_locs = trajectory_bounds(data['terminals'])
    goal_idxs = np.minimum(candidate_idxs + subgoal_steps, final_state_of(candidate_idxs, terminal_locs))
    obs = data['observations']

    @jax.jit
    def encode(o, g):
        return agent.network.select('intention_rep')(o, g)

    zs = []
    for start in range(0, len(candidate_idxs), batch_size):
        sl = candidate_idxs[start:start + batch_size]
        gl = goal_idxs[start:start + batch_size]
        zs.append(np.asarray(encode(obs[sl], obs[gl])))
    z = np.concatenate(zs, axis=0).astype(np.float32)
    return z, subgoal_steps, os.path.basename(os.path.normpath(restore_path))


def standardize(z):
    mu = z.mean(axis=0, keepdims=True)
    sd = z.std(axis=0, keepdims=True) + 1e-6
    return (z - mu) / sd


def kmeans(z, k, rng, iters=30):
    """Plain k-means with k-means++ seeding. z: (n, d) float32."""
    n = len(z)
    centers = np.empty((k, z.shape[1]), dtype=np.float32)
    centers[0] = z[rng.integers(n)]
    d2 = ((z - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        probs = d2 / d2.sum()
        centers[j] = z[rng.choice(n, p=probs)]
        d2 = np.minimum(d2, ((z - centers[j]) ** 2).sum(axis=1))
    assign = None
    for _ in range(iters):
        dists = (z ** 2).sum(1)[:, None] - 2 * z @ centers.T + (centers ** 2).sum(1)[None, :]
        new_assign = dists.argmin(axis=1)
        if assign is not None and np.array_equal(new_assign, assign):
            break
        assign = new_assign
        for j in range(k):
            members = z[assign == j]
            if len(members):
                centers[j] = members.mean(axis=0)
    return assign, centers


def kcenter_greedy(z, budget, rng):
    """Greedy farthest-point selection; returns positions into z (in selection order).

    Runs on the default JAX device when JAX is importable (10k centres over 100k points take seconds on a GPU
    and minutes in NumPy), with a NumPy fallback.
    """
    n = len(z)
    if budget >= n:
        return np.arange(n)
    first = int(rng.integers(n))
    try:
        import jax
        import jax.numpy as jnp

        zj = jnp.asarray(z, dtype=jnp.float32)
        sq = (zj ** 2).sum(axis=1)

        def body(i, carry):
            min_d2, chosen = carry
            nxt = jnp.argmax(min_d2)
            d2 = sq + sq[nxt] - 2.0 * zj @ zj[nxt]
            min_d2 = jnp.minimum(min_d2, d2).at[nxt].set(-1.0)
            return min_d2, chosen.at[i].set(nxt)

        min_d2 = (sq + sq[first] - 2.0 * zj @ zj[first]).at[first].set(-1.0)
        chosen = jnp.zeros(budget, dtype=jnp.int32).at[0].set(first)
        _, chosen = jax.lax.fori_loop(1, budget, body, (min_d2, chosen))
        return np.asarray(chosen).astype(np.int64)
    except ImportError:
        pass
    sq = (z ** 2).sum(axis=1)
    chosen = np.empty(budget, dtype=np.int64)
    chosen[0] = first
    min_d2 = sq + sq[first] - 2 * z @ z[first]
    min_d2[first] = -1.0
    for i in range(1, budget):
        nxt = int(min_d2.argmax())
        chosen[i] = nxt
        min_d2 = np.minimum(min_d2, sq + sq[nxt] - 2 * z @ z[nxt])
        min_d2[nxt] = -1.0
    return chosen


def random_windows(candidate_idxs, budget, window, initial_locs, terminal_locs, rng):
    """Sample contiguous windows inside trajectories until `budget` distinct transitions are selected."""
    cand = set(candidate_idxs.tolist())
    selected = []
    seen = set()
    n_traj = len(initial_locs)
    n_windows = 0
    while len(selected) < budget:
        t = int(rng.integers(n_traj))
        lo, hi = int(initial_locs[t]), int(terminal_locs[t])  # hi is the terminal state (excluded)
        if hi - lo < 1:
            continue
        start = int(rng.integers(lo, hi))
        n_windows += 1
        for i in range(start, min(start + window, hi)):
            if i in cand and i not in seen:
                seen.add(i)
                selected.append(i)
                if len(selected) == budget:
                    break
    return np.array(sorted(selected), dtype=np.int64), n_windows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset_name', '-n', required=True, help='Labeled split, e.g. antmaze-large-navigate-v0-100k.npz')
    p.add_argument('--dataset_dir', '-d', default='~/.ogbench/data/')
    p.add_argument('--out_dir', default=None, help='Defaults to --dataset_dir so main_finetune.py --train_dataset finds it')
    p.add_argument('--mode', default='random', choices=['random', 'random_window', 'cluster_holdout', 'kcenter_z', 'all'])
    p.add_argument('--budget_n', type=int, default=None, help='Number of labeled transitions')
    p.add_argument('--budget_frac', type=float, default=None, help='Alternative to --budget_n: fraction of candidates')
    p.add_argument('--mask_seed', type=int, default=0)
    p.add_argument('--window', type=int, default=25, help='random_window: window length in steps')
    p.add_argument('--n_clusters', type=int, default=32)
    p.add_argument('--holdout_frac', type=float, default=0.5, help='cluster_holdout: fraction of clusters held out')
    p.add_argument('--restore_path', default=None, help='Backbone checkpoint dir (needed for z-based modes)')
    p.add_argument('--restore_epoch', type=int, default=900000)
    p.add_argument('--subgoal_steps', type=int, default=None, help='k for z; default: read from checkpoint flags.json')
    p.add_argument('--save_z', action='store_true', help='Also save intentions of all candidates (for coverage probes)')
    p.add_argument('--tag', default='', help='Suffix appended to the output name, e.g. b2 for z-based masks computed with backbone seed 2')
    p.add_argument('--clip_budget', action='store_true',
                   help='If the budget exceeds the candidate pool, label the whole pool but keep the requested budget in the file name '
                        '(sidecar records requested_budget and n_valid). Used by the provenance ladder on splits slightly under 100k.')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()

    t0 = time.time()
    dataset_dir = os.path.expanduser(args.dataset_dir)
    out_dir = os.path.expanduser(args.out_dir) if args.out_dir else dataset_dir
    os.makedirs(out_dir, exist_ok=True)
    data = dict(np.load(os.path.join(dataset_dir, args.dataset_name)))
    n = len(data['terminals'])
    initial_locs, terminal_locs = trajectory_bounds(data['terminals'])

    candidates = np.ones(n, dtype=bool)
    candidates[terminal_locs] = False  # placeholder actions at the last state of each trajectory
    if 'valids' in data:
        candidates &= data['valids'] > 0
    candidate_idxs = np.flatnonzero(candidates)

    if args.mode == 'all':
        budget = len(candidate_idxs)
    elif args.budget_n is not None:
        budget = args.budget_n
    elif args.budget_frac is not None:
        budget = int(round(args.budget_frac * len(candidate_idxs)))
    else:
        p.error('--budget_n or --budget_frac is required unless --mode all')
    requested_budget = budget
    if budget > len(candidate_idxs):
        if not args.clip_budget:
            p.error(f'budget {budget} exceeds {len(candidate_idxs)} candidate transitions (pass --clip_budget to label the whole pool)')
        print(f'budget {budget} exceeds {len(candidate_idxs)} candidates; labelling the whole pool, file named by the requested budget')
        budget = len(candidate_idxs)

    rng = np.random.default_rng(args.mask_seed)
    meta = dict(
        source=args.dataset_name, mode=args.mode, budget=int(budget), mask_seed=args.mask_seed,
        n_transitions=int(n), n_trajectories=int(len(terminal_locs)), n_candidates=int(len(candidate_idxs)),
    )

    z = None
    if args.mode in ('cluster_holdout', 'kcenter_z') or args.save_z:
        if args.restore_path is None:
            p.error(f'--restore_path is required for mode {args.mode} / --save_z')
        z, k, ckpt = compute_intentions(data, candidate_idxs, args.restore_path, args.restore_epoch, args.subgoal_steps)
        zn = standardize(z)
        meta.update(backbone=ckpt, restore_epoch=args.restore_epoch, subgoal_steps=int(k), intention_dim=int(z.shape[1]))

    if args.mode == 'all':
        selected = candidate_idxs
    elif args.mode == 'random':
        selected = np.sort(rng.choice(candidate_idxs, size=budget, replace=False))
    elif args.mode == 'random_window':
        selected, n_windows = random_windows(candidate_idxs, budget, args.window, initial_locs, terminal_locs, rng)
        meta.update(window=args.window, n_windows=int(n_windows))
    elif args.mode == 'cluster_holdout':
        assign, _ = kmeans(zn, args.n_clusters, rng)
        order = rng.permutation(args.n_clusters)
        n_hold = int(np.ceil(args.holdout_frac * args.n_clusters))
        held = order[:n_hold]
        pool = np.flatnonzero(~np.isin(assign, held))
        if len(pool) < budget:
            raise SystemExit(f'cluster_holdout: only {len(pool)} transitions outside held-out clusters < budget {budget}; '
                             f'lower --holdout_frac')
        pos = np.sort(rng.choice(pool, size=budget, replace=False))
        selected = candidate_idxs[pos]
        sizes = np.bincount(assign, minlength=args.n_clusters)
        meta.update(n_clusters=args.n_clusters, held_out_clusters=held.tolist(),
                    held_out_fraction_of_transitions=float(sizes[held].sum() / len(assign)),
                    cluster_sizes=sizes.tolist())
    elif args.mode == 'kcenter_z':
        pos = kcenter_greedy(zn, budget, rng)
        selected = candidate_idxs[np.sort(pos)]
        meta.update(n_clusters=None)

    valids = np.zeros(n, dtype=np.float32)
    valids[selected] = 1.0
    assert int(valids.sum()) == budget == len(np.unique(selected))
    traj_touched = len(np.unique(np.searchsorted(terminal_locs, selected)))
    meta.update(n_valid=int(valids.sum()), n_trajectories_touched=int(traj_touched))

    base = args.dataset_name.replace('.npz', '')
    tag = 'all' if args.mode == 'all' else f'n{requested_budget}-{args.mode}-m{args.mask_seed}'
    meta['requested_budget'] = int(requested_budget)
    if args.tag:
        tag = f'{tag}-{args.tag}'
        meta['tag'] = args.tag
    out_name = f'{base}-{tag}.npz'
    out_path = os.path.join(out_dir, out_name)
    if os.path.exists(out_path) and not args.overwrite:
        raise SystemExit(f'{out_path} exists; pass --overwrite')
    data['valids'] = valids
    np.savez_compressed(out_path, **data)
    meta['seconds'] = round(time.time() - t0, 1)
    with open(out_path.replace('.npz', '.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    if args.save_z:
        zpath = os.path.join(out_dir, f'{base}-z-{meta["backbone"]}.npz')
        if not os.path.exists(zpath) or args.overwrite:
            np.savez_compressed(zpath, z=z, candidate_idxs=candidate_idxs, subgoal_steps=meta['subgoal_steps'])
    print(f'Saved {out_path}  ({budget} labels in {traj_touched} trajectories, {meta["seconds"]}s)')
    print(json.dumps({k: v for k, v in meta.items() if k != 'cluster_sizes'}))


if __name__ == '__main__':
    main()
