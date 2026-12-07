"""Resumable GPU-slot job queue (machine-agnostic; used on the server and here).

Usage:
    python experiments/server/run_queue.py JOBS.tsv [--gpus 0,1,2,3] [--per_gpu 1] [--logdir logs/queue]

JOBS.tsv: one job per line, tab-separated: <name> <min_free_ram_gb> <shell command>. Lines starting with # are skipped.
- A job whose DONE marker (<logdir>/<name>.DONE) exists is skipped, so the queue can be restarted at any time.
- Each job gets CUDA_VISIBLE_DEVICES=<gpu> and MUJOCO_EGL_DEVICE_ID=<gpu>; one JAX process per GPU slot.
- Each slot also gets its own CPUs in EVAL_CORES (slot k: CPUs k, k + slots, k + 2 slots, ...), where
  utils/parallel_eval.py pins that job's evaluation workers, so concurrent runs never share a CPU.
- Before launching, the slot's GPU is checked with JAX (fails fast instead of silently running on the CPU), and the
  job waits until MemAvailable >= min_free_ram_gb.
- The job list is read once at start: editing JOBS.tsv or this file while the queue runs is safe.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

CHECK_GPU = "import jax; assert jax.default_backend() == 'gpu', jax.default_backend()"


def mem_available_gb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1e6
    return 0.0


def slot_cores(si, n_slots, n_cpu):
    """Disjoint CPU list for slot `si`: si, si + n_slots, si + 2 n_slots, ... Interleaving puts the first workers of
    every slot on separate physical cores when CPUs i and i + n_cpu / 2 are SMT siblings (as on the 5090 machine)."""
    if n_slots >= n_cpu:
        return str(si % n_cpu)
    return ','.join(str(c) for c in range(si, n_cpu, n_slots))


def log(msg):
    print(time.strftime('%m-%d %H:%M:%S'), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs')
    ap.add_argument('--gpus', default=None, help='comma-separated GPU ids (default: all from nvidia-smi)')
    ap.add_argument('--per_gpu', type=int, default=1, help='concurrent jobs per GPU')
    ap.add_argument('--logdir', default='logs/queue')
    ap.add_argument('--poll', type=float, default=20.0)
    args = ap.parse_args()

    if args.gpus is None:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], capture_output=True, text=True)
        gpus = [g.strip() for g in out.stdout.split() if g.strip()]
    else:
        gpus = [g for g in args.gpus.split(',') if g != '']
    assert gpus, 'no GPUs found'
    slots = [g for g in gpus for _ in range(args.per_gpu)]
    os.makedirs(args.logdir, exist_ok=True)

    jobs = []
    for line in open(args.jobs):
        if not line.strip() or line.startswith('#'):
            continue
        name, mem, cmd = line.rstrip('\n').split('\t', 2)
        jobs.append((name, float(mem), cmd))
    names = [j[0] for j in jobs]
    assert len(set(names)) == len(names), 'duplicate job names'
    todo = [j for j in jobs if not os.path.exists(os.path.join(args.logdir, j[0] + '.DONE'))]
    log(f'{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run on slots {slots}')

    running = {}  # slot index -> (name, Popen)
    failed = []
    gpu_error = False
    while todo or running:
        for si, (name, p) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[si]
            if rc == 0:
                open(os.path.join(args.logdir, name + '.DONE'), 'w').write(time.strftime('%Y-%m-%d %H:%M:%S\n'))
                log(f'done   {name}')
            else:
                failed.append(name)
                log(f'FAILED {name} (exit {rc}); see {args.logdir}/{name}.log')
        free = [si for si in range(len(slots)) if si not in running]
        while free and todo:
            name, mem, cmd = todo[0]
            if mem_available_gb() < mem:
                break
            si = free.pop(0)
            gpu = slots[si]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu,
                       CUDA_DEVICE_ORDER='PCI_BUS_ID', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                       WANDB_MODE=os.environ.get('WANDB_MODE', 'disabled'),
                       EVAL_CORES=slot_cores(si, len(slots), os.cpu_count() or 1))
            chk = subprocess.run([sys.executable, '-c', CHECK_GPU], env=env, capture_output=True, text=True)
            if chk.returncode != 0:
                log(f'GPU {gpu} not usable by JAX; stopping the queue. {chk.stderr.strip()[-300:]}')
                todo = []
                gpu_error = True
                break
            todo.pop(0)
            logf = open(os.path.join(args.logdir, name + '.log'), 'w')
            logf.write(f'# gpu {gpu} | {time.ctime()}\n# {cmd}\n')
            logf.flush()
            p = subprocess.Popen(['bash', '-c', cmd], env=env, stdout=logf, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
            running[si] = (name, p)
            log(f'start  {name} on GPU {gpu}')
            time.sleep(5)  # stagger dataset loading
        time.sleep(args.poll)
    log(f'queue finished; {len(failed)} failed: {failed}')
    sys.exit(2 if gpu_error else (1 if failed else 0))


if __name__ == '__main__':
    main()
