"""W9: write an uncompressed, memory-mappable copy of OGBench .npz files (PLAN_2026-12-07 W9, R7).

  python experiments/w9/to_npy.py visual-cube-double-play-v0-900k.npz [...]

Writes ~/.ogbench/data/npy/<name>/<key>.npy for every key, then a DONE marker with the source size and mtime, through a
temporary directory renamed into place, so envs.env_utils.get_dataset never sees a partial copy. Each array is
checked against the .npz after writing. Skips files whose copy exists and matches the source size and mtime.
"""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from envs.env_utils import npy_dir  # noqa: E402

D = os.path.expanduser('~/.ogbench/data/')

for name in sys.argv[1:]:
    src = os.path.join(D, name)
    st = os.stat(src)
    meta = dict(source=name, size=st.st_size, mtime=st.st_mtime)
    out = npy_dir(name)
    done = os.path.join(out, 'DONE')
    if os.path.exists(done) and json.load(open(done)) == meta:
        print(f'{name}: copy exists', flush=True)
        continue
    tmp = out + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with np.load(src) as z:
        for k in z.files:
            a = z[k]
            np.save(os.path.join(tmp, f'{k}.npy'), a)
            m = np.load(os.path.join(tmp, f'{k}.npy'), mmap_mode='r')
            assert m.dtype == a.dtype and m.shape == a.shape and np.array_equal(m, a), (name, k)
            print(f'{name}: {k} {a.dtype} {a.shape} ok', flush=True)
            del a, m
    with open(os.path.join(tmp, 'DONE'), 'w') as f:
        json.dump(meta, f)
    shutil.rmtree(out, ignore_errors=True)
    os.rename(tmp, out)
    print(f'{name}: written to {out}', flush=True)
