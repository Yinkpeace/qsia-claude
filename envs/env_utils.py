import numpy as np
import ogbench
import collections
import gymnasium
from gymnasium.spaces import Box
import os 
import json

from utils.datasets import Dataset


class FrameStackWrapper(gymnasium.Wrapper):
    """Environment wrapper to stack observations."""

    def __init__(self, env, num_stack):
        super().__init__(env)

        self.num_stack = num_stack
        self.frames = collections.deque(maxlen=num_stack)

        low = np.concatenate([self.observation_space.low] * num_stack, axis=-1)
        high = np.concatenate([self.observation_space.high] * num_stack, axis=-1)
        self.observation_space = Box(low=low, high=high, dtype=self.observation_space.dtype)

    def get_observation(self):
        assert len(self.frames) == self.num_stack
        return np.concatenate(list(self.frames), axis=-1)

    def reset(self, **kwargs):
        ob, info = self.env.reset(**kwargs)
        for _ in range(self.num_stack):
            self.frames.append(ob)
        if 'goal' in info:
            info['goal'] = np.concatenate([info['goal']] * self.num_stack, axis=-1)
        return self.get_observation(), info

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(ob)
        return self.get_observation(), reward, terminated, truncated, info


def npy_dir(dataset_name):
    """Uncompressed copy of <name>.npz for memory mapping (W9): ~/.ogbench/data/npy/<name>/<key>.npy plus a DONE marker,
    written by experiments/w9/to_npy.py."""
    stem = dataset_name[:-4] if dataset_name.endswith('.npz') else dataset_name
    return os.path.join(os.path.expanduser("~/.ogbench/data/"), 'npy', stem)


def get_dataset(dataset_name):
    """Load a dataset file. If an uncompressed .npy copy exists (npy_dir, complete), its arrays are memory-mapped
    read-only instead: same values, no decompression, and the page cache is shared between runs (pixel splits, W9)."""
    d = npy_dir(dataset_name)
    path = os.path.join(os.path.expanduser("~/.ogbench/data/"), dataset_name)
    fresh = False
    if os.path.exists(os.path.join(d, 'DONE')):
        with open(os.path.join(d, 'DONE')) as f:
            meta = json.load(f)
        st = os.stat(path) if os.path.exists(path) else None
        fresh = st is not None and meta.get('size') == st.st_size and meta.get('mtime') == st.st_mtime
        if not fresh:
            print(f'get_dataset: {d} does not match {dataset_name} (size/mtime); reading the .npz')
    if fresh:
        keys = [f[:-4] for f in sorted(os.listdir(d)) if f.endswith('.npy')]
        dataset = {k: np.load(os.path.join(d, f'{k}.npy'), mmap_mode='r') for k in keys}
    else:
        dataset = dict(np.load(path))
    train_dataset = Dataset.create(**dataset)
    return train_dataset


def make_env(dataset_name):
    """The evaluation environment for a dataset name (env registry, W7): Franka Kitchen (envs/kitchen.py; conda env
    qsia-ext) for kitchen-*, otherwise OGBench's (make_env_and_datasets(..., env_only=True))."""
    if dataset_name.startswith('kitchen-'):
        from envs.kitchen import make_env as make_kitchen_env
        return make_kitchen_env(dataset_name)
    return ogbench.make_env_and_datasets(dataset_name, env_only=True)


def make_env_and_datasets(dataset_name, frame_stack=None):
    """Make OGBench environment and datasets.

    Args:
        dataset_name: Name of the dataset.
        frame_stack: Number of frames to stack.

    Returns:
        A tuple of the environment, training dataset, and validation dataset.
    """
    if dataset_name.startswith('kitchen-'):  # W7: <name>.npz and <name>-val.npz, loaded as OGBench loads its files
        env, val_dataset = make_env_and_val(dataset_name, frame_stack=frame_stack)
        path = os.path.join(os.path.expanduser('~/.ogbench/data/'), f'{dataset_name}.npz')
        train_dataset = Dataset.create(**ogbench.utils.load_dataset(path, compact_dataset=True))
        return env, train_dataset, val_dataset
    # Use compact dataset to save memory.
    env, train_dataset, val_dataset = ogbench.make_env_and_datasets(dataset_name, compact_dataset=True)
    train_dataset = Dataset.create(**train_dataset)
    val_dataset = Dataset.create(**val_dataset)

    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)

    env.reset()

    return env, train_dataset, val_dataset


def make_env_and_val(dataset_name, frame_stack=None):
    """The environment and the validation split only, for runs whose training data comes from --train_dataset (W9).

    Same objects as make_env_and_datasets without reading the full training file: the val split is loaded exactly as
    ogbench.make_env_and_datasets loads it (compact, no info keys). For visual datasets this avoids holding ~12 GB of
    frames that the run then discards (PLAN_2026-12-07 W9, R7).
    """
    splits = dataset_name.split('-')
    if 'singletask' in splits or 'oraclerep' in splits:  # these relabel the datasets; keep the full path
        env, _, val_dataset = make_env_and_datasets(dataset_name, frame_stack=frame_stack)
        return env, val_dataset
    env = make_env(dataset_name)
    env_name = '-'.join(splits[:-2] + splits[-1:])
    ob_dtype = np.uint8 if ('visual' in env_name or 'powderworld' in env_name) else np.float32
    action_dtype = np.int32 if 'powderworld' in env_name else np.float32
    val_path = os.path.join(os.path.expanduser('~/.ogbench/data/'), f'{dataset_name}-val.npz')
    val_dataset = ogbench.utils.load_dataset(val_path, ob_dtype=ob_dtype, action_dtype=action_dtype, compact_dataset=True)
    val_dataset = Dataset.create(**val_dataset)
    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)
    env.reset()
    return env, val_dataset


def make_env_and_datasets_from_path(dataset_name, dataset_path, dataset_only=False, cur_env=None):
    """Make OGBench environment and datasets.

    Args:
        dataset_name: Name of the environment (dataset).
        dataset_path: Path to the dataset file.
        dataset_only: Whether to return only the datasets.
        cur_env: Current environment (only used when `dataset_only` is True).

    Returns:
        A tuple of the environment (if `dataset_only` is False), training dataset, and validation dataset.
    """
    if dataset_only:
        train_dataset, val_dataset = ogbench.make_env_and_datasets(
            dataset_name, dataset_path=dataset_path, compact_dataset=True, dataset_only=dataset_only, cur_env=cur_env
        )
    else:
        env, train_dataset, val_dataset = ogbench.make_env_and_datasets(
            dataset_name, dataset_path=dataset_path, compact_dataset=True, dataset_only=dataset_only, cur_env=cur_env
        )
    train_dataset = Dataset.create(**train_dataset)
    val_dataset = Dataset.create(**val_dataset)

    # Clip dataset actions.
    eps = 1e-5
    train_dataset = train_dataset.copy(
        add_or_replace=dict(actions=np.clip(train_dataset['actions'], -1 + eps, 1 - eps))
    )
    val_dataset = val_dataset.copy(add_or_replace=dict(actions=np.clip(val_dataset['actions'], -1 + eps, 1 - eps)))

    if dataset_only:
        return train_dataset, val_dataset
    else:
        env.reset()
        return env, train_dataset, val_dataset
