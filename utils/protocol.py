"""Training and selection protocol W1 (PLAN_2026-12-07.md §3), used by main_finetune.py --val_frac > 0.

- Validation split: a fraction of the labelled transitions of the label file, chosen by whole trajectories, is held out
  as the selection set. It counts inside the label budget. The env's val split is never used for selection: it holds
  target labels.
- Dense validation: the low-level flow loss on the held-out source labels, in-process on the GPU, with the flow noise
  fixed across checkpoints (common random numbers), every 50 steps to 1k, 250 to 5k, 500 to 20k and 2,500 after.
- Checkpoints: a rolling best.pkl (lowest held-out loss) and final.pkl, each with the trainable modules only.
- The selected step goes into run_meta.json before the selected checkpoint is evaluated in closed loop.
"""
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np


def is_val_step(i, final_step):
    """Dense validation schedule: every 50 steps to 1k, 250 to 5k, 500 to 20k, 2,500 after, and the final step.

    The plan's grid starts at 250. The 50-step points were added on 12-07: in the smoke runs (batch 1024, so 250 steps
    are ~28 passes over 9k labels) the held-out minimum was already at the first point, step 250.
    """
    if i == final_step:
        return True
    if i <= 1000:
        return i % 50 == 0
    if i <= 5000:
        return i % 250 == 0
    if i <= 20000:
        return i % 500 == 0
    return i % 2500 == 0


def holdout_by_trajectory(data, frac, seed):
    """Split the labelled transitions of `data` into train and held-out sets by whole trajectories.

    Labelled rows are those with valids > 0 (label masks from make_label_mask.py), or every row when the file has no
    `valids` (the sampler then draws every row). The trajectories that hold labels are shuffled with `seed` and taken
    in that order until the held-out labels are as close as possible to `frac` of all labels (at least one trajectory
    on each side). The split depends only on the label file and `seed`, not on the backbone, so every method and
    backbone sees the same split of a given label set.

    Returns (train_valids float32 array, held-out row indices, info dict).
    """
    terminals = np.asarray(data['terminals'])
    n = len(terminals)
    (terminal_locs,) = np.nonzero(terminals > 0)
    assert len(terminal_locs) and terminal_locs[-1] == n - 1, 'dataset must end with a terminal'
    labelled = (np.asarray(data['valids']) > 0) if 'valids' in data else np.ones(n, dtype=bool)
    lab_idxs = np.nonzero(labelled)[0]
    traj_of = np.searchsorted(terminal_locs, np.arange(n))
    trajs, counts = np.unique(traj_of[lab_idxs], return_counts=True)
    if len(trajs) < 2:
        raise ValueError(f'labels lie in {len(trajs)} trajectory; a trajectory hold-out needs at least two')
    order = np.random.default_rng(seed).permutation(len(trajs))
    cum = np.cumsum(counts[order])
    k = int(np.argmin(np.abs(cum - frac * len(lab_idxs)))) + 1
    k = min(max(k, 1), len(trajs) - 1)
    held_traj = np.zeros(len(terminal_locs), dtype=bool)
    held_traj[trajs[order[:k]]] = True
    val_mask = labelled & held_traj[traj_of]
    train_valids = (labelled & ~val_mask).astype(np.float32)
    val_idxs = np.nonzero(val_mask)[0]
    info = dict(frac=float(frac), seed=int(seed), n_labelled=int(len(lab_idxs)), n_train=int(train_valids.sum()),
                n_val=int(len(val_idxs)), n_traj_labelled=int(len(trajs)), n_traj_val=int(k),
                val_trajectories=sorted(int(t) for t in trajs[order[:k]]))
    return train_valids, val_idxs, info


def low_actor_val_batch(gc_dataset, idxs, config):
    """Held-out batch for the low-level actor loss, built exactly as HGCDataset.sample builds it (no augmentation)."""
    k = config.get('heldout_goal_steps') or (config['subgoal_steps'] if config.get('actor_subgoal_steps') is None
                                             else config['actor_subgoal_steps'])
    final_state_idxs = gc_dataset.terminal_locs[np.searchsorted(gc_dataset.terminal_locs, idxs)]
    goal_idxs = np.minimum(idxs + k, final_state_idxs)
    return dict(observations=np.asarray(gc_dataset.get_observations(idxs)),
                next_observations=np.asarray(gc_dataset.get_observations(np.minimum(idxs + 1, final_state_idxs))),
                actions=np.asarray(gc_dataset.dataset['actions'][idxs]),
                low_actor_goals=np.asarray(gc_dataset.get_high_actions(goal_idxs, idxs) if hasattr(gc_dataset, 'get_high_actions')
                                           else gc_dataset.get_observations(goal_idxs)))


def low_level_loss(agent):
    """The agent's low-level training loss as fn(params, batch, rng) -> scalar, for the held-out selection loss.
    QSIA: the flow-matching loss (fixed noise from rng). HIQL: its AWR-weighted low-actor NLL (value and goal_rep
    frozen; needs next_observations, which low_actor_val_batch provides)."""
    name = agent.config['agent_name']
    if hasattr(agent, 'heldout_loss'):  # flat baselines (agents/gcbc.py, agents/gcivl_h.py)
        return lambda params, batch, rng: agent.heldout_loss(batch, params)
    if name in ('qsia', 'qsia_c'):
        return lambda params, batch, rng: agent.low_actor_loss(batch, params, rng)[0]
    if name == 'hiql':
        return lambda params, batch, rng: agent.low_actor_loss(batch, params)[0]
    raise NotImplementedError(f'held-out low-level loss for agent {name!r}')


class HeldOutLoss:
    """Low-level flow loss on a fixed held-out batch, with the flow noise fixed across calls.

    Every held-out transition appears `draws` times with independent (x_0, t) draws; the rows are cut into equal
    chunks of at most `max_rows` (the last few rows wrap around to the first transitions, which changes the mean by a
    negligible amount and keeps a single compiled shape). The same chunks and keys are used at every call, so two
    checkpoints are compared on identical noise.
    """

    def __init__(self, agent, val_batch, draws=4, seed=0, max_rows=32768):
        n = len(val_batch['actions'])
        rows = n * max(int(draws), 1)
        n_chunks = -(-rows // max_rows)
        chunk = -(-rows // n_chunks)
        sample_of_row = np.arange(chunk * n_chunks) % n
        self.chunks = [jax.tree_util.tree_map(lambda a: jnp.asarray(a[sample_of_row[c * chunk:(c + 1) * chunk]]),
                                              val_batch) for c in range(n_chunks)]
        self.keys = list(jax.random.split(jax.random.PRNGKey(10_000 + int(seed)), n_chunks))
        self.n, self.rows, self.chunk = n, rows, chunk
        self._fn = jax.jit(low_level_loss(agent))

    def __call__(self, params):
        return float(np.mean([float(self._fn(params, b, k)) for b, k in zip(self.chunks, self.keys)]))


def module_keys(params, trainable_modules):
    """Top-level parameter keys to checkpoint: the trainable modules (and their targets, if any), or all of them."""
    if not trainable_modules:
        return sorted(params.keys())
    keys = []
    for m in trainable_modules:
        for key in (f'modules_{m}', f'modules_target_{m}'):
            if key in params:
                keys.append(key)
    return keys


def host_modules(agent, keys):
    """Host (NumPy) copy of the given top-level parameter subtrees."""
    return {k: jax.device_get(agent.network.params[k]) for k in keys}


def save_modules(modules, path, step, extra=None):
    """Write {step, modules, extra} atomically (temporary file, then rename)."""
    blob = dict(step=int(step), modules=modules, extra=extra or {})
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(blob, f)
    os.replace(tmp, path)


def load_modules(agent, modules):
    """Return `agent` with the given top-level parameter subtrees replaced (modules: dict or a path to a .pkl)."""
    if isinstance(modules, str):
        with open(modules, 'rb') as f:
            modules = pickle.load(f)['modules']
    params = dict(agent.network.params)
    for k, v in modules.items():
        if k not in params:
            raise KeyError(f'{k} is not a module of this agent')
        params[k] = jax.tree_util.tree_map(jnp.asarray, v)
    return agent.replace(network=agent.network.replace(params=params))
