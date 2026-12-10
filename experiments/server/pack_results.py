#!/usr/bin/env python3
"""Pack the server run's results and logs into one zip file to bring back to the RTX 5090 machine.

Usage (repo root, on the server; run_all.sh calls it at the end, and with --logs_only when it stops before the queue):
    python experiments/server/pack_results.py                # weights, curves, flags and all logs
    python experiments/server/pack_results.py --logs_only    # logs only
Options: --jobs FILE ... (default experiments/server/jobs/jobs_*.tsv), --queue_logdir (default logs/queue),
    --out DIR (default results_pack), --also_steps 300000,400000 (extra checkpoints kept when present: the pixel
    backbones' 300k and 400k), --all_params (every params_*.pkl), --no_verify.

The zip holds
    runs/<run_group>/<exp_name>/flags.json, train.csv, params_<final step>.pkl [, params_<also_steps>.pkl]
        (fine-tune / effects runs, v3: every .json and .csv of the run plus best.pkl / final.pkl; "done" means the
        queue finished it and eval.csv has its last eval step; MANIFEST marks them kind=finetune with their project)
    server_logs/<path>: logs/server (STATUS, history, step logs, provenance), logs/queue (per-job logs, DONE markers,
        QUEUE_STATUS), logs/smoke (logs and curves, no weights), logs/server_run_all.log, the job lists
    MANIFEST.json: host, time, git commit, GPUs; per run its status (done / failed / incomplete / missing), the last
        step in train.csv, and whether every float in the final params is finite; the md5 and size of every member.
Weights are stored as they are (float arrays barely compress); text is deflated. The zip goes to
<out>/qsia_server_<host>_<YYYYmmdd-HHMMSS>[_logs].zip (written as .part until complete) with an md5sum file next to it. The
last two lines printed are "SUMMARY <counts>" and "ZIP <path> <size> md5 <md5>".
Only the standard library is needed. The finiteness check runs this python on the weights (needs numpy and jax, on
the CPU) and is reported as not run if that fails.
Unpack on the RTX 5090 machine with: python experiments/server/unpack_results.py <zip>
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import zipfile

LOG_SOURCES = ['logs/server', 'logs/queue', 'logs/smoke', 'logs/server_run_all.log', 'experiments/server/jobs']

VERIFY = r'''
import json, pickle, sys
import numpy as np
out = {}
for p in sys.argv[1:]:
    try:
        with open(p, 'rb') as f:
            d = pickle.load(f)
        n = bad = 0
        stack = [d]
        while stack:
            x = stack.pop()
            if isinstance(x, dict):
                stack.extend(x.values())
            elif isinstance(x, (list, tuple)):
                stack.extend(x)
            else:
                a = np.asarray(x)
                if a.dtype.kind == 'f':
                    n += a.size
                    bad += int(a.size - np.isfinite(a).sum())
        out[p] = dict(finite=bad == 0, n_float=n, nonfinite=bad)
    except Exception as e:
        out[p] = dict(error=f'{type(e).__name__}: {e}'[:300])
print('VERIFY_JSON ' + json.dumps(out))
'''


def flag(cmd, name, default=None):
    m = re.search(r'--' + re.escape(name) + r'=(\S+)', cmd)
    return m.group(1) if m else default


def read_jobs(paths):
    jobs = []
    for p in paths:
        with open(p) as f:
            for line in f:
                if not line.strip() or line.startswith('#'):
                    continue
                name, _mem, cmd = line.rstrip('\n').split('\t', 2)
                jobs.append(dict(name=name, cmd=cmd, job_list=os.path.basename(p)))
    return jobs


def last_step(train_csv):
    try:
        with open(train_csv, newline='') as f:
            rows = list(csv.DictReader(f))
        return int(float(rows[-1]['step'])) if rows else None
    except (OSError, KeyError, ValueError, IndexError):
        return None


def queue_state(logdir, name):
    if os.path.exists(os.path.join(logdir, name + '.DONE')):
        return 'done'
    if os.path.exists(os.path.join(logdir, name + '.log')):
        return 'started'
    return 'not started'


def run_cmd(args, timeout=60):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def safe_component(s):
    return re.fullmatch(r'[A-Za-z0-9_.+-]+', s or '') is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', nargs='*', default=None)
    ap.add_argument('--queue_logdir', default='logs/queue')
    ap.add_argument('--out', default='results_pack')
    ap.add_argument('--logs_only', action='store_true')
    ap.add_argument('--all_params', action='store_true')
    ap.add_argument('--also_steps', default='300000,400000')
    ap.add_argument('--no_verify', action='store_true')
    ap.add_argument('--log_sources', nargs='*', default=None,
                    help=f'logs to include (default {LOG_SOURCES}; batch 1 passes its own logs/*_b1)')
    ap.add_argument('--status_file', default='logs/server/STATUS')
    args = ap.parse_args()

    job_files = args.jobs if args.jobs is not None else sorted(glob.glob('experiments/server/jobs/jobs_*.tsv'))
    jobs = read_jobs(job_files) if (job_files and not args.logs_only) else []  # logs only: no per-run listing
    also = {int(s) for s in args.also_steps.split(',') if s.strip()}

    # ---- runs ----
    runs, members = [], []  # members: (source path, name in the zip)
    for job in jobs:
        cmd = job['cmd']
        group, name = flag(cmd, 'run_group', 'Debug'), flag(cmd, 'exp_name') or job['name']
        final = int(flag(cmd, 'offline_steps', '0'))
        hits = sorted(glob.glob(os.path.join(flag(cmd, 'save_dir', 'exp/'), '*', group, name)))
        r = dict(name=job['name'], run_group=group, exp_name=name, job_list=job['job_list'], final_step=final,
                 queue=queue_state(args.queue_logdir, job['name']), dir=hits[0] if len(hits) == 1 else None,
                 files=[])
        if len(hits) > 1:
            r['note'] = f'{len(hits)} output directories match: {hits}'
        if r['dir'] and ('main_finetune.py' in cmd or 'main_effects.py' in cmd):  # v3: fine-tune / effects runs
            # outputs are small: flags, run metadata, curves, evaluations and the trainable subtree (best/final.pkl)
            r['kind'] = 'finetune'
            r['project'] = os.path.basename(os.path.dirname(os.path.dirname(r['dir'])))
            steps = [int(x) for x in (flag(cmd, 'eval_steps') or str(final)).split(',') if x.strip()]
            r['final_step'] = final = max(steps) if steps else final
            r['train_last_step'] = last_step(os.path.join(r['dir'], 'eval.csv'))
            r['final_params'] = r['train_last_step'] == final  # here: the last evaluation was written
            if not args.logs_only and safe_component(group) and safe_component(name) and safe_component(r['project']):
                for fn in sorted(os.listdir(r['dir'])):
                    src = os.path.join(r['dir'], fn)
                    if os.path.isfile(src) and (fn.endswith(('.json', '.csv')) or fn in ('best.pkl', 'final.pkl')):
                        members.append((src, f'runs/{group}/{name}/{fn}'))
                        r['files'].append(fn)
        elif r['dir']:
            r['train_last_step'] = last_step(os.path.join(r['dir'], 'train.csv'))
            final_pkl = os.path.join(r['dir'], f'params_{final}.pkl')
            r['final_params'] = os.path.exists(final_pkl)
            if not args.logs_only and safe_component(group) and safe_component(name):
                keep = ['flags.json', 'train.csv']
                for p in sorted(glob.glob(os.path.join(r['dir'], 'params_*.pkl'))):
                    m = re.fullmatch(r'params_(\d+)\.pkl', os.path.basename(p))
                    if m and (args.all_params or int(m.group(1)) == final or int(m.group(1)) in also):
                        keep.append(os.path.basename(p))
                for fn in keep:
                    src = os.path.join(r['dir'], fn)
                    if os.path.isfile(src):
                        members.append((src, f'runs/{group}/{name}/{fn}'))
                        r['files'].append(fn)
        if r['queue'] == 'done' and r['dir'] and r.get('final_params') and r.get('train_last_step') == final:
            r['status'] = 'done'
        elif r['queue'] == 'done':
            r['status'] = 'done but output incomplete'
        elif r['dir'] is None:
            r['status'] = 'missing' if r['queue'] == 'not started' else 'failed (no output)'
        else:
            r['status'] = 'failed or unfinished'
        runs.append(r)

    # ---- finiteness of the final weights ----
    verify_note = 'not run (--no_verify)' if args.no_verify else ('not run (--logs_only)' if args.logs_only else '')
    targets = [os.path.join(r['dir'], f'params_{r["final_step"]}.pkl') for r in runs
               if r.get('final_params') and r.get('kind') != 'finetune']
    if targets and not verify_note:
        env = dict(os.environ, JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='')
        try:
            res = subprocess.run([sys.executable, '-c', VERIFY] + targets, env=env, capture_output=True, text=True,
                                 timeout=3600)
            line = next((ln for ln in res.stdout.splitlines() if ln.startswith('VERIFY_JSON ')), None)
            if line is None:
                verify_note = 'not run: ' + (res.stderr.strip().splitlines() or ['no output'])[-1][:200]
            else:
                got = json.loads(line[len('VERIFY_JSON '):])
                for r in runs:
                    if r.get('final_params'):
                        v = got.get(os.path.join(r['dir'], f'params_{r["final_step"]}.pkl'), {})
                        r['finite'] = v.get('finite')
                        if 'error' in v:
                            r['verify_error'] = v['error']
                        if v.get('finite') is False:
                            r['status'] = 'not finite'
                            r['nonfinite'] = f'{v["nonfinite"]} of {v["n_float"]} floats'
                verify_note = 'done'
        except (OSError, subprocess.SubprocessError) as e:
            verify_note = f'not run: {type(e).__name__}'

    # ---- logs ----
    for src in (args.log_sources if args.log_sources is not None else LOG_SOURCES):
        if os.path.isfile(src):
            members.append((src, 'server_logs/' + src))
            continue
        for root, _dirs, files in os.walk(src):
            for fn in sorted(files):
                p = os.path.join(root, fn)
                if fn.endswith('.pkl') or fn.startswith('.') or not os.path.isfile(p):
                    continue  # smoke weights, lock and temp files
                rel = os.path.relpath(p)
                if not all(safe_component(c) for c in rel.split(os.sep)):
                    print(f'skipped a log with an unusual name: {rel!r}', file=sys.stderr)
                    continue
                members.append((p, 'server_logs/' + rel))

    # ---- write ----
    host = re.sub(r'[^A-Za-z0-9_.-]', '_', socket.gethostname()) or 'server'
    stamp = time.strftime('%Y%m%d-%H%M%S')
    os.makedirs(args.out, exist_ok=True)
    zpath = os.path.join(args.out, f'qsia_server_{host}_{stamp}{"_logs" if args.logs_only else ""}.zip')
    need = sum(os.path.getsize(s) for s, _ in members if os.path.exists(s))
    free = shutil.disk_usage(args.out).free
    if need > 0.95 * free:
        print(f'not enough disk for the zip: {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free', file=sys.stderr)
        sys.exit(1)
    counts = {}
    for r in runs:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    manifest = dict(
        created=time.strftime('%Y-%m-%d %H:%M:%S %z'), host=socket.gethostname(), logs_only=args.logs_only,
        git_commit=run_cmd(['git', 'rev-parse', 'HEAD']), git_status=run_cmd(['git', 'status', '--porcelain']),
        gpus=run_cmd(['nvidia-smi', '-L']), run_all_status=(open(args.status_file).read().strip() if os.path.exists(args.status_file) else None), job_files=job_files, verify=verify_note,
        counts=counts, runs=runs, members={})
    part = zpath + '.part'
    with zipfile.ZipFile(part, 'w', allowZip64=True) as zf:
        for src, arc in members:
            if not os.path.isfile(src):
                continue
            zi = zipfile.ZipInfo.from_file(src, arc)
            zi.compress_type = zipfile.ZIP_STORED if src.endswith('.pkl') else zipfile.ZIP_DEFLATED
            h, size = hashlib.md5(), 0
            with open(src, 'rb') as fsrc, zf.open(zi, 'w', force_zip64=True) as fdst:
                for chunk in iter(lambda: fsrc.read(1 << 22), b''):
                    fdst.write(chunk)
                    h.update(chunk)
                    size += len(chunk)
            manifest['members'][arc] = dict(md5=h.hexdigest(), size=size)
        zf.writestr('MANIFEST.json', json.dumps(manifest, indent=1), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(part) as zf:  # readable, and the central directory is complete
        assert zf.testzip() is None, 'zip check failed'
    os.replace(part, zpath)
    h = hashlib.md5()
    with open(zpath, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    zmd5 = h.hexdigest()
    with open(zpath + '.md5', 'w') as f:
        f.write(f'{zmd5}  {os.path.basename(zpath)}\n')
    for r in runs:
        print(f'{r["name"]:<48} {r["status"]:<34} last step {r.get("train_last_step")}  files {",".join(r["files"])}')
    size = os.path.getsize(zpath)
    print(f'verify: {verify_note}')
    if args.logs_only:
        print('SUMMARY logs only')
    else:
        print('SUMMARY ' + (', '.join(f'{v} {k}' for k, v in sorted(counts.items())) + f' (of {len(runs)} runs)'
                            if runs else 'no runs listed'))
    print(f'ZIP {zpath} {size / 1e9:.2f}GB md5 {zmd5}')


if __name__ == '__main__':
    main()
