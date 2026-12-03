"""Collect finetune results of a run group into one CSV.

  python experiments/collect_results.py gate0            -> results/gate0.csv
Columns: exp_name, env, train_dataset, trainable_modules, seed, final step, overall success, per-task success,
mask metadata (budget, mode, mask_seed) when the dataset has a JSON sidecar, and the frozen check.
"""
import csv
import glob
import json
import os
import sys


def last_row(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else 'gate0'
    root = sys.argv[2] if len(sys.argv) > 2 else 'exp/offlinerl-finetune'
    data_dir = os.path.expanduser('~/.ogbench/data')
    out_rows = []
    for run_dir in sorted(glob.glob(os.path.join(root, group, '*'))):
        flags_path, eval_path = os.path.join(run_dir, 'flags.json'), os.path.join(run_dir, 'eval.csv')
        if not (os.path.exists(flags_path) and os.path.exists(eval_path)):
            continue
        flags = json.load(open(flags_path))
        ev = last_row(eval_path)
        if ev is None:
            continue
        row = dict(exp_name=os.path.basename(run_dir), env=flags.get('env_name'), train_dataset=flags.get('train_dataset'),
                   trainable_modules=flags.get('trainable_modules'), freeze_at=flags.get('freeze_at'), seed=flags.get('seed'),
                   step=ev.get('step'), overall_success=ev.get('evaluation/overall_success'))
        for k, v in ev.items():
            if k.startswith('evaluation/') and k.endswith('_success') and 'overall' not in k:
                row[k.replace('evaluation/', '')] = v
        meta_path = os.path.join(data_dir, str(flags.get('train_dataset', '')).replace('.npz', '.json'))
        if os.path.exists(meta_path):
            meta = json.load(open(meta_path))
            row.update(budget=meta.get('budget'), mode=meta.get('mode'), mask_seed=meta.get('mask_seed'),
                       n_traj_touched=meta.get('n_trajectories_touched'))
        fc = os.path.join(run_dir, 'frozen_check.json')
        if os.path.exists(fc):
            f = json.load(open(fc))
            row.update(frozen_unchanged=f.get('frozen_modules_unchanged'), frozen_max_change=f.get('frozen_max_abs_change'))
        out_rows.append(row)
    if not out_rows:
        print('no finished runs found under', os.path.join(root, group))
        return
    keys = []
    for r in out_rows:
        keys += [k for k in r if k not in keys]
    os.makedirs('results', exist_ok=True)
    out = os.path.join('results', f'{group}.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)
    print(f'{len(out_rows)} runs -> {out}')
    for r in out_rows:
        print(f'{r["exp_name"]:48s} success={r["overall_success"]}  frozen_ok={r.get("frozen_unchanged")}')


if __name__ == '__main__':
    main()
