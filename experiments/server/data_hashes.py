"""Content hashes of .npz datasets, independent of how the file was compressed.

A split written by split_dataset.py on another machine can differ byte for byte from this machine's copy (a different
zlib build compresses differently) while holding identical arrays, so file md5s are not a valid check for regenerated
splits. This hashes the arrays instead: sha256 over (name, dtype, shape, bytes) of every array, in sorted name order.
Downloaded files are byte-identical everywhere, so `--md5` (plain file md5) is right for those.

Usage:
  python experiments/server/data_hashes.py --content cube-double-play-v0-900k.npz ...   (names relative to --dir)
  python experiments/server/data_hashes.py --check experiments/server/data_hashes.txt   (exit 1 on any mismatch)
Lines of the check file: <content|md5> <hash> <file name>.
"""
import argparse
import hashlib
import os
import sys

import numpy as np


def content_hash(path):
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as data:
        for k in sorted(data.files):
            a = np.ascontiguousarray(data[k])
            h.update(f'{k}|{a.dtype.str}|{a.shape}|'.encode())
            h.update(a.data)
    return h.hexdigest()


def file_md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='~/.ogbench/data')
    ap.add_argument('--content', nargs='*', default=[])
    ap.add_argument('--md5', nargs='*', default=[])
    ap.add_argument('--check', default=None)
    args = ap.parse_args()
    d = os.path.expanduser(args.dir)
    for name in args.content:
        print('content', content_hash(os.path.join(d, name)), name, flush=True)
    for name in args.md5:
        print('md5', file_md5(os.path.join(d, name)), name, flush=True)
    if args.check:
        bad = 0
        for line in open(args.check):
            if not line.strip() or line.startswith('#'):
                continue
            kind, want, name = line.split()
            path = os.path.join(d, name)
            if not os.path.exists(path):
                print(f'MISSING  {name}', flush=True)
                bad += 1
                continue
            got = content_hash(path) if kind == 'content' else file_md5(path)
            ok = got == want
            bad += not ok
            print(f'{"OK      " if ok else "MISMATCH"} {kind:7s} {name}', flush=True)
        sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
