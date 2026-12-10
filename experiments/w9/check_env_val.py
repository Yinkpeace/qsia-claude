"""W9 check: make_env_and_val returns the same val split and environment as make_env_and_datasets (the old path of
main_finetune with --train_dataset), without loading the training file.

  python experiments/w9/check_env_val.py cube-double-play-v0 scene-play-v0 visual-cube-double-play-v0
"""
import os
import resource
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from envs.env_utils import make_env_and_datasets, make_env_and_val  # noqa: E402


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


ok = True
for name in sys.argv[1:]:
    r0 = rss_gb()
    env_n, val_n = make_env_and_val(name)
    r1 = rss_gb()
    env_o, _, val_o = make_env_and_datasets(name)
    keys_o, keys_n = sorted(val_o.keys()), sorted(val_n.keys())
    same = keys_o == keys_n and all(val_o[k].dtype == val_n[k].dtype and np.array_equal(val_o[k], val_n[k]) for k in keys_o)
    # task fixed: without task_id, ogbench draws the task from an RNG that reset(seed=) does not seed
    ob_o, _ = env_o.reset(seed=123, options=dict(task_id=1))
    ob_n, _ = env_n.reset(seed=123, options=dict(task_id=1))
    same_env = np.array_equal(ob_o, ob_n) and env_o.observation_space == env_n.observation_space
    ok &= same and same_env
    print(f'{name}: val keys {keys_n} equal {same}; env reset(seed) equal {same_env}; '
          f'peak RSS after new path {r1:.1f} GB (+{r1 - r0:.1f}), after old path {rss_gb():.1f} GB')
print('ALL OK' if ok else 'MISMATCH', flush=True)
os._exit(0 if ok else 1)  # skip MuJoCo EGL teardown (it raises at exit)
