"""Process-parallel evaluation.

Same per-episode logic as `utils.evaluation.evaluate`, split across worker processes: each worker builds its own
environment (`envs.env_utils.make_env`: OGBench's, or Kitchen's) and a CPU-only copy of the agent from a payload
file, then runs `evaluate()` on (task_id, chunk-of-episodes) jobs.  Per-task statistics are the episode-weighted
mean over chunks, so the result matches a sequential evaluation with the same number of episodes up to sampling
randomness.  Workers are CPU-only (JAX_PLATFORMS=cpu, one BLAS thread each); the parent keeps the GPU.
"""
import contextlib
import math
import multiprocessing as mp
import os
import pickle
import sys
import time

import jax
import numpy as np

_WORKER = {}


def parse_cores(spec):
    """CPU ids from '0,1,2' or '0-3,64-67' (a malformed list used to raise inside the pool initializer, and Pool
    respawns failed workers forever, so the evaluation hung instead of failing)."""
    cores = []
    for part in spec.split(','):
        part = part.strip()
        if part:
            lo, _, hi = part.partition('-')
            cores.extend(range(int(lo), int(hi) + 1) if hi else [int(lo)])
    return cores


def _pick_core(identity, core_offset, num_workers, n_cpu):
    """CPU for the pool worker with multiprocessing identity `identity` (1-based; it keeps counting across the pools
    a process creates, one pool per evaluation).

    With EVAL_CORES (comma-separated CPU ids or ranges; run_queue.py sets a disjoint list per queue slot) worker i of a pool gets
    EVAL_CORES[i mod len], so concurrent runs never share a CPU. Without it the old rule applies: a block starting at
    `core_offset`, which is pseudo-random per process, so the blocks of concurrent runs can collide (on 2026-12-07 eight
    S0 runs shared 54 of 128 CPUs).
    """
    cores = parse_cores(os.environ.get('EVAL_CORES', ''))
    if cores:
        i = (identity - 1) % num_workers if num_workers else identity - 1
        return cores[i % len(cores)]
    return (core_offset + identity - 1) % n_cpu


def _worker_init(payload_path, core_offset, num_workers=None):
    # Pin this worker to one core *before* importing JAX: XLA sizes its CPU thread pools from the schedulable
    # CPUs, so a pinned worker gets a handful of threads instead of several hundred (measured: 431 -> 6 threads,
    # 4.9 s -> 3.3 s per antmaze episode, and no contention between workers).
    t_init = time.time()
    n_cpu = os.cpu_count() or 1
    identity = mp.current_process()._identity[0] if mp.current_process()._identity else 1
    core = _pick_core(identity, core_offset, num_workers, n_cpu)
    try:
        os.sched_setaffinity(0, {core})
    except (AttributeError, OSError):
        pass
    os.environ['JAX_PLATFORMS'] = 'cpu'
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[var] = '1'
    import ml_collections

    from agents import agents
    from utils.evaluation import evaluate

    with open(payload_path, 'rb') as f:
        payload = pickle.load(f)
    config = ml_collections.ConfigDict(payload['config'])
    import jax
    agent = agents[config['agent_name']].create(payload['seed'], payload['example_batch'], config)
    # Put the parameters on the (CPU) device once.  Leaving them as NumPy arrays would re-transfer all ~80 MB on
    # every jitted policy call, which made episodes 5x slower.
    params = jax.device_put(payload['params'])
    payload['params'] = None  # drop the host copy
    # No optimizer is needed for evaluation; dropping its state saves two parameter-sized buffers per worker.
    agent = agent.replace(network=agent.network.replace(params=params, tx=None, opt_state=None))
    if payload.get('extra') is not None:  # QSIA-E: the effect models (and K's modules), outside network.params
        agent = agent.replace(extra=jax.device_put(payload['extra']))
        payload['extra'] = None
    from envs.env_utils import make_env
    env = make_env(payload['env_name'])  # OGBench, or Kitchen for kitchen-* (W7 registry)
    if payload.get('frame_stack'):
        from envs.env_utils import FrameStackWrapper
        env = FrameStackWrapper(env, payload['frame_stack'])
    if payload.get('exo_preset'):
        from exo.noise import ExoNoiseWrapper
        env = ExoNoiseWrapper(env, payload['exo_preset'], seed=payload['seed'])
    env.reset()
    _WORKER.update(agent=agent, env=env, evaluate=evaluate, payload=payload, init_seconds=time.time() - t_init,
                   jax_platform=jax.default_backend())


def worker_diagnostics(_=None):
    """Return where/how this worker runs (affinity, threads, heavy modules, init time); for debugging."""
    return dict(pid=os.getpid(), affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                threads=len(os.listdir('/proc/self/task')) if os.path.exists('/proc/self/task') else None,
                main_imported=any(m in sys.modules for m in ('main_finetune', 'wandb')),
                init_seconds=_WORKER.get('init_seconds'), jax_platform=_WORKER.get('jax_platform'))


def _run_job(job):
    task_id, n_episodes, job_seed = job
    np.random.seed(job_seed)  # evaluate() draws its PRNGKey (and eval_gaussian noise) from np.random
    p = _WORKER['payload']
    t0 = time.time()
    stats, _, _ = _WORKER['evaluate'](
        agent=_WORKER['agent'], env=_WORKER['env'], env_name=p['env_name'], goal_conditioned=True, task_id=task_id,
        config=None, num_eval_episodes=n_episodes, num_video_episodes=0,
        eval_temperature=p['eval_temperature'], eval_gaussian=p['eval_gaussian'], action_dim=p['action_dim'],
    )
    stats = {k: float(v) for k, v in stats.items()}
    stats['_seconds'] = time.time() - t0
    return task_id, n_episodes, stats


def make_jobs(task_ids, num_eval_episodes, num_workers, seed, episodes_per_job=None):
    """Split each task's episodes into small chunks; the pool hands them out one at a time.

    Chunks of about `episodes_per_job` episodes (EVAL_EPISODES_PER_JOB, default 2), and at least as many jobs as workers.
    Before 2026-12-07 a task had only ceil(workers / tasks) chunks: 15 jobs of ~17 episodes for 12 workers, so the
    second wave kept 3 workers busy and 9 idle (about 62% efficiency).
    """
    per_job = max(1, int(episodes_per_job or os.environ.get('EVAL_EPISODES_PER_JOB', 2)))
    chunks_per_task = max(1, math.ceil(num_workers / len(task_ids)), math.ceil(num_eval_episodes / per_job))
    chunks_per_task = min(chunks_per_task, num_eval_episodes)
    jobs = []
    for task_id in task_ids:
        sizes = [len(x) for x in np.array_split(np.arange(num_eval_episodes), chunks_per_task)]
        for c, n in enumerate(sizes):
            if n > 0:
                jobs.append((int(task_id), int(n), int(seed) * 100003 + int(task_id) * 1000 + c))
    return jobs


@contextlib.contextmanager
def _lean_spawn():
    """Keep spawned children from re-importing the parent's main script.

    With the 'spawn' start method a child imports the parent's ``__main__`` file during bootstrap (here
    main_finetune.py: wandb, the GPU JAX backend, ...).  multiprocessing only does that when ``__main__`` has a
    ``__file__`` and no ``__spec__``; hiding ``__file__`` while the pool is created gives children a bare
    ``__main__``, so ``_worker_init`` can pin the core before JAX is imported.  ``sys.path`` is still inherited.
    """
    main_mod = sys.modules.get('__main__')
    saved = getattr(main_mod, '__file__', None) if main_mod is not None else None
    hide = saved is not None and getattr(main_mod, '__spec__', None) is None
    if hide:
        del main_mod.__file__
    try:
        yield
    finally:
        if hide:
            main_mod.__file__ = saved


def evaluate_parallel(agent, config, env_name, task_ids, num_eval_episodes, num_workers, seed, eval_temperature,
                      eval_gaussian, action_dim, example_batch, exo_preset=None, frame_stack=None, payload_dir='.',
                      core_offset=None):
    """Evaluate `agent` on `task_ids` with `num_workers` CPU processes.

    Returns (per_task, info): per_task maps task_id to a dict of episode-mean statistics (same keys as
    `evaluate()`), info has timing.  `config` is the agent ConfigDict (FLAGS.agent) or a plain dict.
    Each worker is pinned to one CPU: EVAL_CORES[i] when that list is set (run_queue.py gives every queue slot its own
    CPUs), otherwise core_offset + i (mod cpu count) with a pseudo-random default offset or EVAL_CORE_OFFSET.
    """
    t0 = time.time()
    params = jax.tree_util.tree_map(np.asarray, agent.network.params)
    payload = dict(
        config=config.to_dict() if hasattr(config, 'to_dict') else dict(config), params=params,
        example_batch=jax.tree_util.tree_map(np.asarray, example_batch), env_name=env_name, seed=int(seed),
        eval_temperature=eval_temperature, eval_gaussian=eval_gaussian, action_dim=int(action_dim),
        exo_preset=exo_preset, frame_stack=frame_stack,
        extra=jax.tree_util.tree_map(np.asarray, agent.extra) if getattr(agent, 'extra', None) is not None else None,
    )
    os.makedirs(payload_dir, exist_ok=True)
    payload_path = os.path.join(payload_dir, f'eval_payload_{os.getpid()}.pkl')
    with open(payload_path, 'wb') as f:
        pickle.dump(payload, f)

    jobs = make_jobs(task_ids, num_eval_episodes, num_workers, seed)
    num_workers = min(num_workers, len(jobs))
    if core_offset is None:
        core_offset = int(os.environ.get('EVAL_CORE_OFFSET', (os.getpid() * 7919 + int(time.time())) % (os.cpu_count() or 1)))
    # Children inherit the environment: keep them off the GPU and single-threaded.  The parent already imported
    # JAX, so changing these variables does not affect it.
    saved = {k: os.environ.get(k) for k in ('JAX_PLATFORMS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                             'XLA_PYTHON_CLIENT_PREALLOCATE')}
    os.environ.update(JAX_PLATFORMS='cpu', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      XLA_PYTHON_CLIENT_PREALLOCATE='false')
    try:
        ctx = mp.get_context('spawn')
        with _lean_spawn():
            pool = ctx.Pool(num_workers, initializer=_worker_init, initargs=(payload_path, int(core_offset), int(num_workers)))
        with pool:
            if os.environ.get('EVAL_DEBUG'):
                t_diag = time.time()
                for d in pool.map(worker_diagnostics, range(num_workers), chunksize=1):
                    print('eval worker:', d)
                print(f'eval workers ready after {time.time() - t0:.1f}s (diagnostics {time.time() - t_diag:.1f}s)')
            results = pool.map(_run_job, jobs, chunksize=1)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if os.path.exists(payload_path):
            os.remove(payload_path)

    sums, counts, job_seconds, episodes = {}, {}, [], 0
    for task_id, n, stats in results:
        job_seconds.append(stats.pop('_seconds', 0.0))
        episodes += n
        counts[task_id] = counts.get(task_id, 0) + n
        acc = sums.setdefault(task_id, {})
        for k, v in stats.items():
            acc[k] = acc.get(k, 0.0) + v * n
    per_task = {t: {k: v / counts[t] for k, v in acc.items()} for t, acc in sums.items()}
    info = dict(eval_time=time.time() - t0, num_workers=num_workers, num_jobs=len(jobs), core_offset=int(core_offset),
                episodes_per_task={t: counts[t] for t in counts},
                seconds_per_episode=sum(job_seconds) / max(episodes, 1), max_job_seconds=max(job_seconds, default=0.0))
    return per_task, info
