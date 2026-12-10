#!/usr/bin/env python3
"""Unpack a server results zip (written by pack_results.py) on the RTX 5090 machine.

Usage (repo root):
    python experiments/server/unpack_results.py results_pack/qsia_server_<host>_<stamp>.zip [--dry_run]

1. Checks the zip: the md5 in its .md5 file (if present), every member name (only MANIFEST.json, runs/<group>/<name>/
   <file> and server_logs/<relative path>; no absolute paths, no '..'), and every member's md5 against MANIFEST.json.
   Any failure stops before anything is written.
2. Installs each run whose status is 'done' and whose final weights are finite into checkpoints/<exp_name>/ (the layout
   the launchers and restore_agent use: params_<step>.pkl, flags.json, train.csv). Fine-tune / effects runs (v3,
   kind=finetune) go to exp/<project>/<run_group>/<exp_name>/ instead, where the local readouts look for them. A file that exists with the same
   content is left alone. If any file of a run exists with different content, nothing of that run is installed and
   the run is reported as a conflict (exit code 1); local files are never overwritten. Other runs are listed only.
3. Extracts the logs into logs/server_remote/<zip name>/.
4. Prints a table (run, status, last step, finite, what was installed, md5 of the final weights for SETUP.md §3) and
   writes it to logs/server_remote/<zip name>/unpack_report.txt.
The zip is data from another machine: nothing in it is executed.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile

PART = re.compile(r'[A-Za-z0-9_.+-]+')


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def check_name(name):
    """Return the validated path parts of a member name, or raise ValueError."""
    if name.startswith('/') or '\\' in name or name.endswith('/'):
        raise ValueError(f'unsafe member name {name!r}')
    parts = name.split('/')
    if any(p in ('', '.', '..') or not PART.fullmatch(p) for p in parts):
        raise ValueError(f'unsafe member name {name!r}')
    if parts == ['MANIFEST.json']:
        return parts
    if parts[0] == 'runs' and len(parts) == 4:
        return parts
    if parts[0] == 'server_logs' and len(parts) >= 2:
        return parts
    raise ValueError(f'unexpected member {name!r}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('zip')
    ap.add_argument('--dry_run', action='store_true', help='check and report, write nothing')
    ap.add_argument('--checkpoints', default='checkpoints')
    ap.add_argument('--exp', default='exp', help='root for fine-tune runs (v3): <exp>/<project>/<group>/<name>/')
    ap.add_argument('--logs', default='logs/server_remote')
    args = ap.parse_args()

    zname = os.path.basename(args.zip)
    if zname.endswith('.zip'):
        zname = zname[:-4]
    if not PART.fullmatch(zname):
        sys.exit(f'unexpected zip file name {zname!r}')
    if os.path.exists(args.zip + '.md5'):
        want = open(args.zip + '.md5').read().split()[0]
        got = md5_file(args.zip)
        if got != want:
            sys.exit(f'zip md5 {got} does not match {args.zip}.md5 ({want}): the transfer is incomplete or corrupt')
        print(f'zip md5 ok ({got})')
    else:
        print('no .md5 file next to the zip: checking the members only')

    with zipfile.ZipFile(args.zip) as zf:
        infos = zf.infolist()
        for zi in infos:
            check_name(zi.filename)
        manifest = json.loads(zf.read('MANIFEST.json'))
        listed = manifest.get('members', {})
        for zi in infos:
            if zi.filename == 'MANIFEST.json':
                continue
            if zi.filename not in listed:
                sys.exit(f'{zi.filename} is not in MANIFEST.json')
            h = hashlib.md5()
            with zf.open(zi) as f:
                for chunk in iter(lambda: f.read(1 << 22), b''):
                    h.update(chunk)
            if h.hexdigest() != listed[zi.filename]['md5']:
                sys.exit(f'md5 mismatch for {zi.filename}')
        missing = sorted(set(listed) - {zi.filename for zi in infos})
        if missing:
            sys.exit(f'members listed in MANIFEST.json but absent: {missing[:5]}')
        print(f'{len(infos) - 1} members match MANIFEST.json '
              f'(packed {manifest.get("created")} on {manifest.get("host")}, commit {manifest.get("git_commit", "")[:10]})')

        # ---- runs ----
        by_run = {}
        for zi in infos:
            p = zi.filename.split('/')
            if p[0] == 'runs':
                by_run.setdefault((p[1], p[2]), []).append(zi)
        lines, conflicts = [], 0
        for r in manifest.get('runs', []):
            key = (r.get('run_group'), r.get('exp_name'))
            members = by_run.get(key, [])
            installed = []
            ok = bool(r.get('status') == 'done' and r.get('finite') is not False and members)
            finetune = r.get('kind') == 'finetune'  # v3: fine-tune / effects runs go to exp/<project>/<group>/<name>/
            if ok and not PART.fullmatch(r['exp_name']):
                ok = False
            if ok and finetune and not (PART.fullmatch(r.get('project') or '') and PART.fullmatch(r.get('run_group') or '')):
                ok = False
            final_md5 = ''
            if ok:
                dest = (os.path.join(args.exp, r['project'], r['run_group'], r['exp_name']) if finetune
                        else os.path.join(args.checkpoints, r['exp_name']))
                plan = []  # (member, target, state)
                for zi in members:
                    fn = zi.filename.split('/')[-1]
                    target = os.path.join(dest, fn)
                    want = listed[zi.filename]['md5']
                    if fn == f'params_{r["final_step"]}.pkl':
                        final_md5 = want
                    state = 'new'
                    if os.path.exists(target):
                        state = 'same' if md5_file(target) == want else 'conflict'
                    plan.append((zi, target, state))
                clash = [os.path.basename(t) for _, t, st in plan if st == 'conflict']
                if clash:  # all or nothing per run: never mix server files with different local ones
                    conflicts += 1
                    installed.append(f'NOT INSTALLED: local {",".join(clash)} differ{"s" if len(clash) == 1 else ""}')
                else:
                    for zi, target, state in plan:
                        if state == 'same':
                            installed.append(f'{os.path.basename(target)}=same')
                            continue
                        if not args.dry_run:
                            os.makedirs(dest, exist_ok=True)
                            tmp = target + '.part'
                            with zf.open(zi) as fsrc, open(tmp, 'wb') as fdst:
                                shutil.copyfileobj(fsrc, fdst, 1 << 22)
                            os.replace(tmp, target)
                        installed.append(os.path.basename(target))
            fin = {True: 'yes', False: 'NO', None: '?'}[r.get('finite')]
            lines.append(f'{r.get("name", "?"):<48} {r.get("status", "?"):<30} last {str(r.get("train_last_step")):>7} '
                         f'finite {fin:<3} '
                         + ((f'-> {dest}/ ' + ' '.join(installed)) if ok else 'not installed')
                         + (f'  md5 {final_md5}' if final_md5 else ''))

        # ---- logs ----
        logdir = os.path.join(args.logs, zname)
        n_logs = 0
        for zi in infos:
            p = zi.filename.split('/')
            if p[0] != 'server_logs':
                continue
            target = os.path.join(logdir, *p[1:])
            n_logs += 1
            if args.dry_run:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(zi) as fsrc, open(target, 'wb') as fdst:
                shutil.copyfileobj(fsrc, fdst, 1 << 22)

    report = [f'zip: {args.zip}', f'packed: {manifest.get("created")} on {manifest.get("host")}',
              f'commit: {manifest.get("git_commit")}', f'server status: {manifest.get("run_all_status")}',
              f'weights check: {manifest.get("verify")}', f'gpus: {manifest.get("gpus")}', ''] + lines + [
              '', f'counts: {manifest.get("counts")}', f'runs not installed because local files differ: {conflicts}',
              f'logs: {n_logs} files -> {logdir}' + (' (dry run: nothing written)' if args.dry_run else '')]
    print('\n'.join(report))
    if not args.dry_run:
        os.makedirs(logdir, exist_ok=True)
        with open(os.path.join(logdir, 'unpack_report.txt'), 'w') as f:
            f.write('\n'.join(report) + '\n')
    sys.exit(1 if conflicts else 0)


if __name__ == '__main__':
    main()
