"""Smoke-run every job type of the server queue with its real dataset (smoke.sh T4).

Usage (repo root, env active): python experiments/server/smoke_jobs.py --gpu 0 [--steps 300] JOBS.tsv [JOBS.tsv ...]

For each (run_group, dataset) pair in the job files, the first such job runs for --steps steps in the queue's job
environment (JAX_PLATFORMS=cuda,cpu: no silent CPU fallback), with its outputs under <out>/exp and its log in
<out>/job_<name>.log. Fine-tune jobs (main_finetune.py, v3) also evaluate at that step with --eval_episodes episodes per
task and --eval_workers workers, and must write eval.csv; their dataset is --train_dataset. Each run's peak RAM (max RSS of the job and its children) goes to <out>/peak_rss.tsv
(job file, job name, GB); run_all.sh sizes the queue's RAM reservations from it. Exits 1 if any run fails.
"""
import argparse
import os
import re
import subprocess
import sys
import time

WRAP = ("import resource, subprocess, sys; rc = subprocess.call(['bash', '-c', sys.argv[1]]); "
        "print('PEAK_RSS_KB', resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, flush=True); sys.exit(rc)")


def set_flag(cmd, name, value):
    pat = r'--' + re.escape(name) + r'=\S+'
    new = f'--{name}={value}'
    return re.sub(pat, new, cmd) if re.search(pat, cmd) else f'{cmd} {new}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', nargs='+')
    ap.add_argument('--gpu', required=True)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--out', default='logs/smoke')
    ap.add_argument('--timeout_s', type=int, default=1800)
    ap.add_argument('--eval_episodes', type=int, default=2, help='fine-tune jobs: episodes per task in the smoke eval')
    ap.add_argument('--eval_workers', type=int, default=2, help='fine-tune jobs: eval workers in the smoke eval')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    picked, seen = [], set()
    for path in args.jobs:
        for line in open(path):
            if not line.strip() or line.startswith('#'):
                continue
            name, _mem, cmd = line.rstrip('\n').split('\t', 2)
            g = re.search(r'--run_group=(\S+)', cmd)
            d = re.search(r'--(?:dataset_name|train_dataset)=(\S+)', cmd)
            key = (g.group(1) if g else '', d.group(1) if d else '')
            if key not in seen:
                seen.add(key)
                picked.append((os.path.basename(path), name, cmd))

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               JAX_PLATFORMS='cuda,cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false', WANDB_MODE='disabled')
    fails = 0
    rows = []
    for job_file, name, cmd in picked:
        c = cmd
        for flag_name, value in [('offline_steps', args.steps), ('save_interval', 10 ** 9), ('log_interval', 100),
                                 ('exp_name', f'smoke_{name}'), ('save_dir', os.path.join(args.out, 'exp'))]:
            c = set_flag(c, flag_name, value)
        finetune = 'main_finetune.py' in c
        if finetune:
            for flag_name, value in [('eval_steps', args.steps), ('eval_episodes', args.eval_episodes),
                                     ('eval_workers', args.eval_workers), ('video_episodes', 0)]:
                c = set_flag(c, flag_name, value)
        g = re.search(r'--run_group=(\S+)', c)
        c = set_flag(c, 'run_group', f'smoke_{g.group(1) if g else "x"}')
        logpath = os.path.join(args.out, f'job_{name}.log')
        t0 = time.time()
        with open(logpath, 'w') as logf:
            logf.write(f'# {c}\n')
            logf.flush()
            try:
                rc = subprocess.run([sys.executable, '-c', WRAP, c], env=env, stdout=logf, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, timeout=args.timeout_s).returncode
            except subprocess.TimeoutExpired:
                rc = 'timeout'
        dt = time.time() - t0
        peak = None
        for line in open(logpath, errors='replace'):
            if line.startswith('PEAK_RSS_KB '):
                peak = int(line.split()[1]) / 1e6  # KB -> GB
        ok = rc == 0
        if ok and finetune:  # the evaluation must have run and been written
            ev = [p for p in __import__('glob').glob(os.path.join(args.out, 'exp', '*', f'smoke_{g.group(1) if g else "x"}',
                                                                   f'smoke_{name}', 'eval.csv'))]
            if not ev:
                ok, rc = False, 'no eval.csv'
        fails += not ok
        rows.append((job_file, name, peak))
        print(f'{"ok  " if ok else "FAIL"} {name}: {args.steps} steps in {dt:.0f} s, peak RAM '
              f'{peak if peak is None else round(peak, 1)} GB' + ('' if ok else f' (exit {rc}; see {logpath})'),
              flush=True)
    with open(os.path.join(args.out, 'peak_rss.tsv'), 'w') as f:
        for job_file, name, peak in rows:
            if peak is not None:
                f.write(f'{job_file}\t{name}\t{peak:.2f}\n')
    print(f'{len(picked) - fails} of {len(picked)} job types ran')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
