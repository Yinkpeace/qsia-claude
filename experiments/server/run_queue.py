"""Resumable GPU job queue, for unattended runs (used on the server and on the RTX 5090 machine).

Usage:
    python experiments/server/run_queue.py JOBS.tsv[:UNITS] [MORE.tsv[:UNITS] ...] [--gpus 0,1] [--per_gpu 2]
        [--logdir logs/queue] [--cpus 0-39,64-103] [--retries 1]

Job files: one job per line, tab-separated: <name> <min_free_ram_gb> <shell command>; '#' lines are skipped. Files are
queued in the order given, jobs in file order. Each GPU has --per_gpu units and every job of a file takes UNITS of them
(default 1): with --per_gpu 2, `jobs_pixel.tsv:2 jobs_state.tsv:1` gives each pixel job a GPU to itself and lets two
state jobs share one, in a single queue (no barrier between the files).

- Resumable: a job whose DONE marker (<logdir>/<name>.DONE) holds the same command hash is skipped, so the queue can be
  restarted at any time; a marker for a different command is re-run. An unfinished job restarts from its beginning.
- Each job runs in its own session with CUDA_VISIBLE_DEVICES=<gpu> (nvidia-smi numbering: CUDA_DEVICE_ORDER=PCI_BUS_ID),
  MUJOCO_EGL_DEVICE_ID=<gpu>, JAX_PLATFORMS=cuda,cpu (a job that cannot use its GPU fails instead of training on the
  CPU), XLA_PYTHON_CLIENT_PREALLOCATE=false, and EVAL_CORES: the CPUs of its units, on which utils/parallel_eval.py
  pins its evaluation workers. --cpus confines the queue and all its jobs to a CPU set.
- GPU health: before a launch JAX must be able to use the GPU (checked in a subprocess, at most every 2 min per GPU).
  A GPU that fails the check, or on which two jobs in a row fail within 10 min while another GPU works, is suspended
  for 30 min and then checked again; one that fails jobs that way a second time is retired for the rest of the run.
  The other GPUs keep working.
- Failures: a failed job is queued again at the end, --retries times. A job whose log has not grown for --stall_min
  minutes is killed and counts as failed.
- RAM: a job starts only if MemAvailable (or the cgroup's free memory), minus the RAM declared by jobs started in the
  last --mem_hold_min minutes, covers its min_free_ram_gb. A job that needs more than the machine has fails at once.
  A later job may start ahead of one that waits for RAM or a free GPU, until that one has waited --max_skip_min
  (then nothing passes it until running jobs free what it needs). A job that lacks RAM for --starve_min while none of
  the queue's jobs runs (other processes hold the RAM) fails, and the queue goes on.
- Progress: <logdir>/QUEUE_STATUS is rewritten every poll; the log gets a summary line every 30 min.
  `touch <logdir>/DRAIN` stops new launches; the queue exits once the running jobs end.
- Exit codes: 0 all jobs done; 1 some jobs failed; 3 nothing could start for --give_up_h hours (no usable GPU or not
  enough RAM); 4 internal error; 5 another queue uses this log directory; 6 bad job file or setup; 143 SIGTERM.
  On 4 and 143 the running jobs are terminated (on 3 none is running).
- The job files and this file are read once at start: editing them while the queue runs is safe.
"""
import argparse
import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import time
import traceback

CHECK_GPU = "import jax; assert jax.default_backend() == 'gpu', jax.default_backend()"
CHECK_EVERY_S = 120        # a GPU that passed the check this recently is not checked again
SUSPEND_S = float(os.environ.get("QUEUE_SUSPEND_S", 30 * 60))  # how long a failing GPU sits out (env: tests)
FAST_FAIL_S = 10 * 60      # a job that fails sooner than this counts against its GPU
HEALTHY_AFTER_S = 2 * 60   # a job alive this long shows that its GPU works (data loaded, CUDA initialised)
SUMMARY_EVERY_S = 30 * 60
KILL_GRACE_S = 60


def log(msg):
    print(time.strftime('%m-%d %H:%M:%S'), msg, flush=True)


def parse_cpus(text):
    cpus = set()
    for part in text.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            cpus.update(range(int(a), int(b) + 1))
        elif part:
            cpus.add(int(part))
    return cpus


def mem_available_gb():
    """MemAvailable, or the free memory of this process's cgroup (v2) if that is smaller."""
    info = {}
    with open('/proc/meminfo') as f:
        for line in f:
            k, v = line.split(':', 1)
            info[k] = int(v.split()[0]) / 1e6
    avail, total = info.get('MemAvailable', 0.0), info.get('MemTotal', 0.0)
    try:
        with open('/proc/self/cgroup') as f:
            rel = next(line.strip().split('::', 1)[1] for line in f if line.startswith('0::'))
        d = '/sys/fs/cgroup' + rel
        lim = open(os.path.join(d, 'memory.max')).read().strip()
        if lim != 'max':
            used = int(open(os.path.join(d, 'memory.current')).read()) / 1e9
            total = min(total, int(lim) / 1e9)
            avail = min(avail, int(lim) / 1e9 - used)
    except (OSError, StopIteration, ValueError):
        pass
    return avail, total


def read_jobs(specs):
    jobs = []
    for spec in specs:
        path, units = spec, 1
        head, _, tail = spec.rpartition(':')
        if head and tail.isdigit():
            path, units = head, int(tail)
        for line in open(path):
            if not line.strip() or line.startswith('#'):
                continue
            name, mem, cmd = line.rstrip('\n').split('\t', 2)
            jobs.append(dict(name=name, mem=float(mem), units=units, cmd=cmd,
                             sha=hashlib.sha1(cmd.encode()).hexdigest()[:16], attempts=0))
    return jobs


def done_state(logdir, job):
    """'done', 'stale' (marker for another command) or None."""
    path = os.path.join(logdir, job['name'] + '.DONE')
    if not os.path.exists(path):
        return None
    for line in open(path):
        if line.startswith('cmd_sha1 '):
            return 'done' if line.split()[1] == job['sha'] else 'stale'
    return 'done'  # marker written by the earlier runner (no hash)


def rotate(path):
    if os.path.exists(path):
        k = 1
        while os.path.exists(f'{path}.{k}'):
            k += 1
        os.replace(path, f'{path}.{k}')


class Queue:
    def __init__(self, args):
        self.args = args
        self.logdir = args.logdir
        if args.gpus is None:
            out = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                                 capture_output=True, text=True)
            gpus = [g.strip() for g in out.stdout.split() if g.strip()]
        else:
            gpus = [g.strip() for g in args.gpus.split(',') if g.strip() != '']
        assert gpus, 'no GPUs found'
        self.gpus = [dict(id=g, free=set(range(args.per_gpu)), suspended_until=0.0, checked_at=-1e18, fast_fails=0,
                          ok_runs=0, job_suspensions=0) for g in gpus]
        self.allowed = sorted(parse_cpus(args.cpus) if args.cpus else os.sched_getaffinity(0))
        if args.cpus:
            os.sched_setaffinity(0, set(self.allowed))  # jobs inherit the set
        self.n_slots = len(gpus) * args.per_gpu
        self.check_cmd = os.environ.get('QUEUE_GPU_CHECK')  # tests only: a shell command replacing the JAX check
        self.running = []  # dicts: job, gpu, units, p, start, logpath
        self.failed, self.done = [], []
        self.last_summary = time.time()
        self.idle_since = time.time()
        self.wait_reason = ''

    # ---- CPUs and GPUs ----
    def slot_cores(self, slot):
        a, n = self.allowed, self.n_slots
        return a[slot::n] if n <= len(a) else [a[slot % len(a)]]

    def gpu_check(self, gpu, now):
        if now - gpu['checked_at'] < CHECK_EVERY_S:
            return True
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['id'], CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   XLA_PYTHON_CLIENT_PREALLOCATE='false', JAX_PLATFORMS='cuda')
        cmd = ['bash', '-c', self.check_cmd] if self.check_cmd else [sys.executable, '-c', CHECK_GPU]
        try:
            chk = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
            ok, err = chk.returncode == 0, chk.stderr.strip()[-300:]
        except subprocess.TimeoutExpired:
            ok, err = False, 'the check timed out after 600 s'
        if ok:
            gpu['checked_at'] = time.time()
            return True
        self.suspend(gpu, f'JAX cannot use it ({err})')
        return False

    def suspend(self, gpu, why, for_jobs=False):
        gpu['checked_at'] = -1e18
        gpu['fast_fails'] = 0
        if for_jobs:
            gpu['job_suspensions'] += 1
        if gpu['job_suspensions'] >= 2:  # it failed jobs again after a suspension: stop using it
            gpu['suspended_until'] = float('inf')
            log(f'GPU {gpu["id"]} retired for the rest of the run: {why} (second time)')
        else:
            gpu['suspended_until'] = time.time() + SUSPEND_S
            log(f'GPU {gpu["id"]} suspended for {SUSPEND_S / 60:g} min: {why}')

    def pick_gpu(self, units, now):
        """Best fit: the usable GPU with the fewest free units that still fit (keeps whole GPUs for big jobs)."""
        cands = [g for g in self.gpus if g['suspended_until'] <= now and len(g['free']) >= units]
        for g in sorted(cands, key=lambda g: (len(g['free']), self.gpus.index(g))):
            if self.gpu_check(g, now):
                return g
        return None

    # ---- jobs ----
    def launch(self, job, gpu):
        units = sorted(gpu['free'])[:job['units']]
        gpu['free'] -= set(units)
        gi = self.gpus.index(gpu)
        cores = sorted({c for u in units for c in self.slot_cores(gi * self.args.per_gpu + u)})
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['id'], MUJOCO_EGL_DEVICE_ID=gpu['id'],
                   CUDA_DEVICE_ORDER='PCI_BUS_ID', XLA_PYTHON_CLIENT_PREALLOCATE='false', JAX_PLATFORMS='cuda,cpu',
                   WANDB_MODE=os.environ.get('WANDB_MODE', 'disabled'), EVAL_CORES=','.join(map(str, cores)))
        logpath = os.path.join(self.logdir, job['name'] + '.log')
        rotate(logpath)
        job['attempts'] += 1
        with open(logpath, 'w') as logf:
            logf.write(f'# gpu {gpu["id"]} units {units} attempt {job["attempts"]} | {time.ctime()}\n# {job["cmd"]}\n')
            logf.flush()
            p = subprocess.Popen(['bash', '-c', job['cmd']], env=env, stdout=logf, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        self.running.append(dict(job=job, gpu=gpu, units=units, p=p, start=time.time(), logpath=logpath))
        log(f'start  {job["name"]} on GPU {gpu["id"]} (attempt {job["attempts"]}, units {units})')

    def kill(self, r, sig=signal.SIGTERM):
        try:
            os.killpg(r['p'].pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def terminate_all(self):
        for r in self.running:
            self.kill(r)
        deadline = time.time() + KILL_GRACE_S
        for r in self.running:
            try:
                r['p'].wait(timeout=max(1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                self.kill(r, signal.SIGKILL)
        if self.running:
            log(f'terminated {len(self.running)} running job(s): {[r["job"]["name"] for r in self.running]}')

    def finish(self, r, rc, now, todo, why=''):
        self.running.remove(r)
        job, gpu = r['job'], r['gpu']
        gpu['free'] |= set(r['units'])
        ran = now - r['start']
        if rc == 0:
            with open(os.path.join(self.logdir, job['name'] + '.DONE'), 'w') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S\n') + f'cmd_sha1 {job["sha"]}\n')
            gpu['fast_fails'] = 0
            gpu['ok_runs'] += 1
            self.done.append(job['name'])
            log(f'done   {job["name"]} ({ran / 60:.0f} min)')
            return
        if ran < FAST_FAIL_S:
            gpu['fast_fails'] += 1
            gpu['checked_at'] = -1e18  # check it again before the next launch
        else:
            gpu['fast_fails'] = 0
        retry = job['attempts'] <= self.args.retries
        log(f'FAILED {job["name"]} on GPU {gpu["id"]} after {ran / 60:.1f} min ({why or f"exit {rc}"}); '
            f'{"queued again" if retry else "giving up"}; see {r["logpath"]}')
        if retry:
            todo.append(job)
        else:
            self.failed.append(job['name'])
        # Two quick failures in a row on this GPU while another GPU works: suspect this GPU, not the jobs.
        healthy_elsewhere = any(g is not gpu and g['fast_fails'] == 0 and g['suspended_until'] <= now and
                                (g['ok_runs'] > 0 or any(x['gpu'] is g and now - x['start'] >= HEALTHY_AFTER_S
                                                         for x in self.running)) for g in self.gpus)
        if gpu['fast_fails'] >= 2 and healthy_elsewhere:
            self.suspend(gpu, f'{gpu["fast_fails"]} jobs in a row failed within {FAST_FAIL_S // 60} min', for_jobs=True)

    def reap(self, now, todo):
        for r in list(self.running):
            rc = r['p'].poll()
            if rc is not None:
                self.finish(r, rc, now, todo)
                continue
            try:
                quiet = now - os.path.getmtime(r['logpath'])
            except OSError:
                quiet = 0
            if quiet > self.args.stall_min * 60:
                log(f'STALLED {r["job"]["name"]}: no output for {quiet / 60:.0f} min; killing it')
                self.kill(r)
                try:
                    r['p'].wait(timeout=KILL_GRACE_S)
                except subprocess.TimeoutExpired:
                    self.kill(r, signal.SIGKILL)
                    r['p'].wait()
                self.finish(r, -1, time.time(), todo, why=f'stalled for {quiet / 60:.0f} min')

    def held_gb(self, now):
        return sum(r['job']['mem'] for r in self.running if now - r['start'] < self.args.mem_hold_min * 60)

    def start_jobs(self, now, todo):
        if os.path.exists(os.path.join(self.logdir, 'DRAIN')):
            self.wait_reason = 'DRAIN file present: no new launches'
            return
        avail = mem_available_gb()[0] - self.held_gb(now)
        reasons = []
        i = 0
        while i < len(todo):
            job = todo[i]
            gpu = None
            if job['mem'] > avail:
                reason = f'RAM ({job["mem"]:.0f} GB needed, {avail:.0f} GB free after holds)'
            else:
                gpu = self.pick_gpu(job['units'], time.time())
                usable = [g for g in self.gpus if g['suspended_until'] <= time.time()]
                reason = None if gpu else ('a free GPU' if usable else 'a usable GPU (all suspended)')
            if gpu is None:
                if i == 0:
                    job.setdefault('blocked_since', now)
                    if reason.startswith('RAM') and not self.running:
                        # None of this queue's jobs runs, so waiting frees nothing: other processes hold the RAM.
                        job.setdefault('starved_since', now)
                        if now - job['starved_since'] > self.args.starve_min * 60:
                            todo.pop(0)
                            self.failed.append(job['name'])
                            log(f'FAILED {job["name"]}: not enough free RAM for {self.args.starve_min:g} min with '
                                f'none of this queue\'s jobs running ({reason}); continuing without it')
                            continue
                    else:
                        job.pop('starved_since', None)
                    if self.running and now - job['blocked_since'] > self.args.max_skip_min * 60:
                        reasons.append(f'{job["name"]} waits for {reason}; nothing may pass it')
                        break  # it has waited long enough: let running jobs free what it needs
                reasons.append(f'{job["name"]} waits for {reason}')
                i += 1
                if len(reasons) > 50:
                    break
                continue
            todo.pop(i)
            job.pop('blocked_since', None)
            self.launch(job, gpu)
            self.idle_since = time.time()
            avail -= job['mem']
            time.sleep(self.args.stagger)
        self.wait_reason = reasons[0] if reasons else ''

    def write_status(self, now, todo, force_log=False):
        run = ', '.join(f'{r["job"]["name"]}@{r["gpu"]["id"]} {(now - r["start"]) / 60:.0f}m' for r in self.running)
        susp = [f'{g["id"]} ' + ('retired' if g['suspended_until'] == float('inf') else
                                 f'until {time.strftime("%H:%M", time.localtime(g["suspended_until"]))}')
                for g in self.gpus if g['suspended_until'] > now]
        line = (f'{time.strftime("%Y-%m-%d %H:%M:%S")} running {len(self.running)} | queued {len(todo)} | '
                f'done {len(self.done)} | failed {len(self.failed)}'
                + (f' | waiting: {self.wait_reason}' if self.wait_reason and todo else '')
                + (f' | suspended GPUs: {", ".join(susp)}' if susp else ''))
        tmp = os.path.join(self.logdir, '.QUEUE_STATUS.tmp')
        with open(tmp, 'w') as f:
            f.write(line + '\n' + (f'running: {run}\n' if run else '') +
                    (f'failed: {self.failed}\n' if self.failed else ''))
        os.replace(tmp, os.path.join(self.logdir, 'QUEUE_STATUS'))
        if force_log or now - self.last_summary >= SUMMARY_EVERY_S:
            log('status: ' + line.split(' ', 2)[2])
            self.last_summary = now

    def run(self, todo):
        while todo or self.running:
            now = time.time()
            self.reap(now, todo)
            if todo:
                self.start_jobs(time.time(), todo)
            now = time.time()
            if self.running or not todo:
                self.idle_since = now
            elif now - self.idle_since > self.args.give_up_h * 3600:
                self.write_status(now, todo, force_log=True)
                log(f'nothing could start for {self.args.give_up_h:g} h ({self.wait_reason}); stopping with '
                    f'{len(todo)} job(s) not run: {[j["name"] for j in todo]}')
                return 3
            if not self.running and todo and os.path.exists(os.path.join(self.logdir, 'DRAIN')):
                log(f'DRAIN: stopping with {len(todo)} job(s) not run')
                break
            self.write_status(now, todo)
            if todo or self.running:
                time.sleep(self.args.poll)
        self.write_status(time.time(), todo, force_log=True)
        not_run = [j['name'] for j in todo]
        log(f'queue finished; {len(self.done)} done, {len(self.failed)} failed: {self.failed}'
            + (f'; not run: {not_run}' if not_run else ''))
        return 1 if (self.failed or not_run) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', nargs='+', help='job files, each optionally with :UNITS')
    ap.add_argument('--gpus', default=None, help='comma-separated GPU ids, nvidia-smi numbering (default: all)')
    ap.add_argument('--per_gpu', type=int, default=1, help='units per GPU (concurrent 1-unit jobs per GPU)')
    ap.add_argument('--logdir', default='logs/queue')
    ap.add_argument('--cpus', default=None, help='CPU set for the queue and its jobs, e.g. 0-39,64-103')
    ap.add_argument('--retries', type=int, default=1, help='times a failed job is queued again')
    ap.add_argument('--stall_min', type=float, default=45.0, help='kill a job whose log is silent this long')
    ap.add_argument('--mem_hold_min', type=float, default=10.0, help='RAM of a new job stays reserved this long')
    ap.add_argument('--max_skip_min', type=float, default=30.0, help='how long later jobs may pass a waiting one')
    ap.add_argument('--starve_min', type=float, default=30.0,
                    help='fail a job that lacks RAM this long while none of the queue\'s jobs runs')
    ap.add_argument('--give_up_h', type=float, default=3.0, help='exit 3 if nothing can start for this long')
    ap.add_argument('--poll', type=float, default=20.0)
    ap.add_argument('--stagger', type=float, default=5.0, help='seconds between launches (dataset loading)')
    args = ap.parse_args()
    assert args.per_gpu >= 1, '--per_gpu must be >= 1'
    os.makedirs(args.logdir, exist_ok=True)

    lockf = open(os.path.join(args.logdir, '.queue.lock'), 'w')
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f'another queue is running with --logdir {args.logdir}; exiting')
        sys.exit(5)

    try:
        jobs = read_jobs(args.jobs)
        names = [j['name'] for j in jobs]
        assert len(set(names)) == len(names), 'duplicate job names'
        q = Queue(args)
    except Exception as e:  # unreadable job file, no GPUs, bad --cpus ...
        log(f'cannot start the queue: {type(e).__name__}: {e}')
        sys.exit(6)
    total_gb = mem_available_gb()[1]
    todo = []
    for j in jobs:
        state = done_state(args.logdir, j)
        if state == 'done':
            continue
        if state == 'stale':
            log(f'{j["name"]}: its DONE marker is for a different command; running it again')
        if j['units'] > args.per_gpu or j['mem'] > 0.95 * total_gb:
            log(f'FAILED {j["name"]}: it can never start (needs {j["units"]} GPU units of {args.per_gpu} and '
                f'{j["mem"]:.0f} GB RAM; the machine has {total_gb:.0f} GB)')
            q.failed.append(j['name'])
            continue
        todo.append(j)
    log(f'{len(jobs)} jobs, {len(jobs) - len(todo) - len(q.failed)} already done, {len(todo)} to run; GPUs '
        f'{[g["id"] for g in q.gpus]} x {args.per_gpu} units; CPUs {len(q.allowed)}; RAM {total_gb:.0f} GB')

    def on_term(signum, frame):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, on_term)
    rc = 4
    try:
        rc = q.run(todo)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 143
        log('received SIGTERM; stopping')
    except Exception:
        log('internal error:\n' + traceback.format_exc())
        rc = 4
    finally:
        if q.running:
            q.terminate_all()
    sys.exit(rc)


if __name__ == '__main__':
    main()
