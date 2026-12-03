#!/usr/bin/env python
"""Download the provenance-ladder sources, cut each one's labelled split (last ~10 %, same recipe as the same-source arm),
and build the random label masks the ladder uses.  Idempotent: anything already on disk is skipped.

Writes experiments/ship/sources.txt with one line per source:  <source> <target_env> <regime> <labelled_split.npz>
which experiments/ship/run_ship.sh reads.

    python experiments/ship/prepare_sources.py            # everything
    python experiments/ship/prepare_sources.py --dry_run  # only print what would be done
"""
import argparse, os, subprocess, sys, re
import numpy as np

# source dataset -> (target environment whose backbone is finetuned, adaptation regime)
SOURCES = {
    'antmaze-large-stitch-v0':    ('antmaze-large-navigate-v0', 'joint'),
    'antmaze-large-explore-v0':   ('antmaze-large-navigate-v0', 'joint'),
    'antmaze-medium-navigate-v0': ('antmaze-large-navigate-v0', 'joint'),
    'antmaze-giant-navigate-v0':  ('antmaze-large-navigate-v0', 'joint'),
    'cube-double-noisy-v0':       ('cube-double-play-v0', 'lowlevel'),
    'scene-noisy-v0':             ('scene-play-v0', 'lowlevel'),
}
TARGETS = ['antmaze-large-navigate-v0', 'cube-double-play-v0', 'scene-play-v0']

ap = argparse.ArgumentParser()
ap.add_argument('--dataset_dir', default='~/.ogbench/data/')
ap.add_argument('--budgets', default='10000 100000')
ap.add_argument('--masks', default='0 1')
ap.add_argument('--sources', default=' '.join(SOURCES), help='subset of the sources, space separated')
ap.add_argument('--pool_k', type=int, default=100, help='labelled pool size in thousands of transitions (default 100k, as the same-source arm)')
ap.add_argument('--dry_run', action='store_true')
args = ap.parse_args()
D = os.path.expanduser(args.dataset_dir); os.makedirs(D, exist_ok=True)
POOL_K = args.pool_k
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable

def run(cmd):
    print('+', ' '.join(cmd), flush=True)
    if args.dry_run: return ''
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout

def download(name):
    if os.path.exists(os.path.join(D, f'{name}.npz')) and os.path.exists(os.path.join(D, f'{name}-val.npz')):
        print(f'  {name}: already downloaded'); return
    print(f'  {name}: downloading', flush=True)
    if not args.dry_run:
        import ogbench
        ogbench.download_datasets([name], D)

def traj_len(name):
    t = np.load(os.path.join(D, f'{name}.npz'), mmap_mode='r')['terminals']
    first = int(np.flatnonzero(t)[0]) + 1
    return first

def labelled_split(name):
    """Return the file name of the labelled (smaller) split, cutting it if needed."""
    # The labelled pool is the last ~100k transitions of the source (the same-source arm used a 100k pool), so sources of
    # different total size (1M navigate/play/noisy, 5M explore) get the same pool size and budgets stay comparable.
    existing = sorted(f for f in os.listdir(D) if re.fullmatch(rf'{re.escape(name)}-\d+k\.npz', f))
    sizes = {f: int(re.search(r'-(\d+)k\.npz$', f).group(1)) for f in existing}
    ok = [f for f, k in sizes.items() if abs(k - POOL_K) <= 0.05 * POOL_K]
    if ok:
        return ok[0]
    if args.dry_run:
        return f'{name}-<{POOL_K}>k.npz'
    total = np.load(os.path.join(D, f'{name}.npz'), mmap_mode='r')['terminals'].shape[0]
    pct = max(1, int(round(100 * POOL_K * 1000 / total)))   # 10 for 1M datasets, 2 for 5M
    L = traj_len(name)
    out = run([PY, 'split_dataset.py', '-n', f'{name}.npz', '-p', str(pct), '-l', str(L)])
    saved = re.findall(r'Saved as: (\S+)', out)
    assert len(saved) == 2, out
    return saved[1]  # second file is the labelled tail

print('== target environments (needed by the evaluation env and the validation set)')
for t in TARGETS: download(t)
lines = []
for src in args.sources.split():
    target, regime = SOURCES[src]
    print(f'== {src} -> {target} ({regime})')
    download(src)
    lab = labelled_split(src)
    print(f'  labelled split: {lab}')
    base = lab[:-4]
    for n in args.budgets.split():
        for m in args.masks.split():
            f = f'{base}-n{n}-random-m{m}.npz'
            if os.path.exists(os.path.join(D, f)):
                print(f'  mask exists: {f}'); continue
            run([PY, 'make_label_mask.py', '-n', lab, '--budget_n', n, '--mode', 'random', '--mask_seed', m, '--clip_budget'])
    lines.append(f'{src} {target} {regime} {lab}')
if not args.dry_run:
    with open(os.path.join(ROOT, 'experiments', 'ship', 'sources.txt'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('wrote experiments/ship/sources.txt')
print('\n'.join(lines))
