"""Re-pin the processes of a running queue. Scheduling only: results are unaffected.

utils/parallel_eval.py used to pin each run's evaluation workers to a block of cores that starts at a pseudo-random
offset, so with several concurrent runs the blocks collided (2026-12-07: S0's 8 runs x 12 workers sat on 54 of 128
logical CPUs, 36 of them shared by 2-3 workers, while the machine was 58% idle). Two modes:

- --cpus LIST (e.g. 0-39,64-103): confine the whole queue to these CPUs: the queue process (so jobs it starts later
  inherit the set), every main_finetune.py run of the group, and all their children (evaluation workers, resource
  trackers), every thread. The kernel balances them within the set. Use this to respect a CPU budget: the user allows
  up to 80 logical CPUs on the RTX 5090 machine, and 0-39,64-103 is 40 whole physical cores, which leaves the other
  24 cores (40-63,104-127) entirely free instead of sharing them through their SMT siblings.
- without --cpus: give every run a slot k and pin its worker j to CPU (j * slots + k) mod n_cpu, which spreads the
  workers over separate physical cores (logical CPUs i and i + 64 are SMT siblings on this machine).

New runs and new worker pools (one per evaluation) are handled within one poll. Exits when no run of the group is alive
and the queue process is gone.

Usage (repo root):
  setsid nohup python experiments/repin_eval_workers.py --group s0 --queue experiments/s0/jobs_s0.tsv \
      --cpus 0-39,64-103 > logs/s0_repin.log 2>&1 < /dev/null &
Stop it with pgrep/kill by pid; a pkill -f pattern in the same shell command line as a launch kills that shell too.
Queues started with the current run_queue.py get per-slot CPUs (EVAL_CORES, --cpus) and do not need this.
"""
import argparse
import os
import time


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


def cmdline(pid):
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return f.read().replace(b'\0', b' ').decode(errors='replace')
    except OSError:
        return ''


def parent(pid):
    try:
        with open(f'/proc/{pid}/stat') as f:
            s = f.read()
        return int(s[s.rindex(')') + 2:].split()[1])
    except (OSError, ValueError, IndexError):
        return -1


def scan(group, queue):
    mains, children, queues = [], {}, []
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        pid = int(d)
        c = cmdline(pid)
        if c.startswith('python main_finetune.py') and f'--run_group={group} ' in c + ' ':
            mains.append(pid)
        elif 'run_queue.py' in c and queue in c and c.split(' ', 1)[0].rsplit('/', 1)[-1].startswith('python'):
            queues.append(pid)  # the queue itself, not a shell that happens to mention it
        elif c:
            children.setdefault(parent(pid), []).append((pid, c))
    return sorted(mains), children, queues


def pin(pid, cpus):
    """Set the affinity of every thread of `pid` to `cpus`; returns the number of threads changed."""
    try:
        tids = os.listdir(f'/proc/{pid}/task')
    except OSError:
        return 0
    moved = 0
    for t in tids:
        try:
            if os.sched_getaffinity(int(t)) != cpus:
                os.sched_setaffinity(int(t), cpus)
                moved += 1
        except OSError:
            pass
    return moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', required=True, help='run group of the main_finetune.py processes, e.g. s0')
    ap.add_argument('--queue', required=True, help='job file of the queue, e.g. experiments/s0/jobs_s0.tsv')
    ap.add_argument('--cpus', default=None, help='confine everything to these CPUs, e.g. 0-79')
    ap.add_argument('--slots', type=int, default=8, help='without --cpus: concurrent runs (queue --per_gpu x GPUs)')
    ap.add_argument('--poll', type=float, default=3.0)
    args = ap.parse_args()
    n_cpu = os.cpu_count() or 1
    allowed = parse_cpus(args.cpus) if args.cpus else None
    if allowed is not None:
        assert allowed and max(allowed) < n_cpu, f'bad --cpus {args.cpus}'
        os.sched_setaffinity(0, allowed)
    slot_of = {}
    print(time.strftime('%m-%d %H:%M:%S'), f'repin: group={args.group} cpus={args.cpus or "per-slot"} '
          f'slots={args.slots} n_cpu={n_cpu}', flush=True)
    while True:
        mains, children, queues = scan(args.group, args.queue)
        moved, n_proc = 0, 0
        if allowed is not None:
            for p in queues + mains:
                moved += pin(p, allowed)
                n_proc += 1
                for c, _ in children.get(p, []):
                    if p in mains:  # workers and resource trackers of a run
                        moved += pin(c, allowed)
                        n_proc += 1
        else:
            for m in list(slot_of):
                if m not in mains:
                    del slot_of[m]
            for m in mains:
                if m not in slot_of:
                    free = sorted(set(range(args.slots)) - set(slot_of.values()))
                    slot_of[m] = free[0] if free else len(slot_of) % args.slots
            for m, k in slot_of.items():
                workers = sorted(c for c, cmd in children.get(m, []) if 'multiprocessing.spawn import spawn_main' in cmd)
                for j, w in enumerate(workers):
                    moved += pin(w, {(j * args.slots + k) % n_cpu})
                    n_proc += 1
        if moved:
            print(time.strftime('%m-%d %H:%M:%S'), f'moved {moved} threads; {n_proc} processes of {len(mains)} runs pinned',
                  flush=True)
        if not mains and not queues:
            print(time.strftime('%m-%d %H:%M:%S'), 'queue finished; exiting', flush=True)
            return
        time.sleep(args.poll)


if __name__ == '__main__':
    main()
