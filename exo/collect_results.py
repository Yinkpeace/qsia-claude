"""Collect stage results into a small, downloadable folder (no checkpoints).

  python -m exo.collect_results --group stage1_e0

Writes results/<group>/summary.csv (one row per run: task, preset, agent, seed, final success,
probe R^2 values, status) plus per-run eval/train CSVs, probes.json, flags.json and logs.
"""

import argparse
import csv
import glob
import json
import os
import shutil


def last_row(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [r for r in csv.DictReader(f)]
    return rows[-1] if rows else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--group', required=True)
    p.add_argument('--exp_dir', default='exp')
    p.add_argument('--log_dir', default='logs')
    p.add_argument('--out_dir', default='results')
    args = p.parse_args()

    pre_root = os.path.join(args.exp_dir, 'action-free-pretraining', args.group)
    ft_root = os.path.join(args.exp_dir, 'offlinerl-finetune', args.group)
    out = os.path.join(args.out_dir, args.group)
    os.makedirs(os.path.join(out, 'runs'), exist_ok=True)

    names = sorted(
        {os.path.basename(x) for x in glob.glob(os.path.join(pre_root, '*'))}
        | {os.path.basename(x) for x in glob.glob(os.path.join(ft_root, '*'))}
        | {os.path.basename(x)[:-4] for x in glob.glob(os.path.join(args.log_dir, args.group, '*.log'))}
    )

    rows = []
    for name in names:
        parts = name.split('__')
        task, preset, agent, seed = (parts + [''] * 4)[:4]
        ft = os.path.join(ft_root, name)
        pre = os.path.join(pre_root, name)
        row = dict(run=name, task=task, preset=preset, agent=agent, seed=seed.replace('sd', ''))

        ev = last_row(os.path.join(ft, 'eval.csv'))
        if ev is not None:
            row['final_step'] = ev.get('step')
            row['success'] = ev.get('evaluation/overall_success')
            for k, v in ev.items():
                if k.startswith('evaluation/') and k.endswith('_success') and 'overall' not in k:
                    row[k.replace('evaluation/', 'succ/')] = v
        probes_path = os.path.join(ft, 'probes.json')
        if os.path.exists(probes_path):
            with open(probes_path) as f:
                for k, v in json.load(f).items():
                    row[f'probe/{k}'] = v
        if os.path.exists(probes_path):
            row['status'] = 'done'
        elif ev is not None:
            row['status'] = 'finetune_incomplete'
        elif glob.glob(os.path.join(pre, 'params_*.pkl')):
            row['status'] = 'pretrained_only'
        else:
            row['status'] = 'failed_or_pending'
        rows.append(row)

        dst = os.path.join(out, 'runs', name)
        os.makedirs(dst, exist_ok=True)
        for src_dir, prefix in ((pre, 'pretrain_'), (ft, 'finetune_')):
            for fn in ('train.csv', 'eval.csv', 'flags.json', 'probes.json'):
                src = os.path.join(src_dir, fn)
                if os.path.exists(src):
                    shutil.copy(src, os.path.join(dst, prefix + fn))
        log = os.path.join(args.log_dir, args.group, name + '.log')
        if os.path.exists(log):
            shutil.copy(log, os.path.join(dst, 'run.log'))

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    from collections import Counter

    print(f'{len(rows)} runs -> {out}/summary.csv', dict(Counter(r["status"] for r in rows)))


if __name__ == '__main__':
    main()
