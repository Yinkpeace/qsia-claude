"""Re-pin the evaluation workers of a running queue to disjoint CPU cores. Scheduling only: results are unaffected.

utils/parallel_eval.py pins each run's workers to a block of cores that starts at a pseudo-random offset, so with
several concurrent runs the blocks collide. On 2026-12-07 S0 had 8 runs x 12 workers on 54 of 128 logical CPUs, with 36
CPUs shared by 2-3 workers and the machine 58% idle. This watcher gives every running main_finetune.py process of the
given run group a slot k and pins its worker j to logical CPU (j * slots + k) mod n_cpu. With 8 slots the first 64
workers land on separate physical cores (logical CPUs i and i + 64 are SMT siblings on this machine). New runs get the
lowest free slot, and new worker pools (one per evaluation) are re-pinned within one poll. Exits when no run of the
group is alive and the queue process is gone.

Usage (repo root):
  setsid nohup python experiments/repin_eval_workers.py --group s0 --queue experiments/s0/jobs_s0.tsv \
      > logs/s0_repin.log 2>&1 < /dev/null &
Queues started after 12-07 get disjoint cores from run_queue.py (EVAL_CORES) and do not need this.
"""
import argparse
import os
import time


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
    mains, workers, queue_alive = [], {}, False
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        pid = int(d)
        c = cmdline(pid)
        if c.startswith('python main_finetune.py') and f'--run_group={group} ' in c + ' ':
            mains.append(pid)
        elif 'multiprocessing.spawn import spawn_main' in c:
            workers.setdefault(parent(pid), []).append(pid)
        elif 'run_queue.py' in c and queue in c:
            queue_alive = True
    return sorted(mains), workers, queue_alive


def pin(pid, cpu):
    """Pin every thread of `pid` to `cpu`; returns the number of threads moved."""
    try:
        tids = os.listdir(f'/proc/{pid}/task')
    except OSError:
        return 0
    moved = 0
    for t in tids:
        try:
            if os.sched_getaffinity(int(t)) != {cpu}:
                os.sched_setaffinity(int(t), {cpu})
                moved += 1
        except OSError:
            pass
    return moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', required=True, help='run group of the main_finetune.py processes, e.g. s0')
    ap.add_argument('--queue', required=True, help='job file of the queue, e.g. experiments/s0/jobs_s0.tsv')
    ap.add_argument('--slots', type=int, default=8, help='concurrent runs (queue --per_gpu x GPUs)')
    ap.add_argument('--poll', type=float, default=3.0)
    args = ap.parse_args()
    n_cpu = os.cpu_count() or 1
    slot_of = {}
    print(time.strftime('%m-%d %H:%M:%S'), f'repin: group={args.group} slots={args.slots} cpus={n_cpu}', flush=True)
    while True:
        mains, workers, queue_alive = scan(args.group, args.queue)
        for m in list(slot_of):
            if m not in mains:
                del slot_of[m]
        for m in mains:
            if m not in slot_of:
                free = sorted(set(range(args.slots)) - set(slot_of.values()))
                slot_of[m] = free[0] if free else len(slot_of) % args.slots
        moved, pinned = 0, 0
        for m, k in slot_of.items():
            for j, w in enumerate(sorted(workers.get(m, []))):
                moved += pin(w, (j * args.slots + k) % n_cpu)
                pinned += 1
        if moved:
            print(time.strftime('%m-%d %H:%M:%S'), f'moved {moved} threads; {pinned} workers of {len(mains)} runs pinned',
                  flush=True)
        if not mains and not queue_alive:
            print(time.strftime('%m-%d %H:%M:%S'), 'queue finished; exiting', flush=True)
            return
        time.sleep(args.poll)


if __name__ == '__main__':
    main()
