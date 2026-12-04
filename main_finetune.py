import glob
import json
import os
import random
import time
from collections import defaultdict

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets, get_dataset
from exo.noise import ExoNoiseWrapper, exo_dataset_name
from exo.probes import run_probes
from utils.datasets import Dataset, GCDataset, HGCDataset
from utils.evaluation import evaluate
from utils.flax_utils import param_drift, restore_agent, save_agent, set_trainable_modules
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb
from utils.parallel_eval import evaluate_parallel

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'antsoccer-arena-navigate-v0', 'Environment (dataset) name.')
flags.DEFINE_string('train_dataset', None, 'Train dataset name (e.g. antsoccer-arena-navigate-v0-100k.npz).')

flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')

flags.DEFINE_integer('offline_steps', 10000, 'Number of offline steps.')
flags.DEFINE_integer('freeze_at', None, 'Number of steps before freezing the pretrained models.')
flags.DEFINE_integer('log_interval', 1000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 2000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 10000, 'Saving interval.')

flags.DEFINE_integer('eval_episodes', 15, 'Number of episodes for each task.')
flags.DEFINE_float('eval_temperature', 0, 'Actor temperature for evaluation.')
flags.DEFINE_float('eval_gaussian', None, 'Action Gaussian noise for evaluation.')
flags.DEFINE_integer('video_episodes', 1, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')

flags.DEFINE_string('exp_name', None, 'Fixed experiment name (default: seed + timestamp).')
flags.DEFINE_string('trainable_modules', None,
                    'Comma-separated module names, e.g. "low_actor_flow" (decoder-only) or '
                    '"low_actor_flow,intention_rep" (low-level only). When set, the optimizer is rebuilt after restoring '
                    'so that every other module receives exactly zero updates, training uses update_low_actor from step 1 '
                    '(freeze_at is forced to 0), and frozen_check.json records the max parameter change per module.')
flags.DEFINE_string('hl_dataset', None,
                    'Action-free dataset for the high-level losses, e.g. antmaze-large-navigate-v0-900k.npz (the '
                    'backbone\'s pretraining split). When set, every step calls update_mixed: value, critic, dynamics and '
                    'subgoal-policy losses on a batch from this dataset, the low-level BC loss on a batch from '
                    '--train_dataset. This is the joint regime for labels from another source; combine with '
                    '--trainable_modules for the attribution regimes (high-level modules train only if listed).')
flags.DEFINE_bool('require_gpu', False, 'Exit immediately if JAX has no GPU backend instead of silently training on the CPU '
                  '(a driver/library mismatch after an unattended NVIDIA upgrade made JAX fall back to the CPU on 2026-12-04).')
flags.DEFINE_bool('eval_at_start', True, 'Evaluate the restored agent at step 1 before any update (legacy behaviour).')
flags.DEFINE_bool('save_agent', True, 'Save params_<step>.pkl at save_interval and at the end (about 80 MB per file).')
flags.DEFINE_integer('eval_workers', 0, 'Number of CPU worker processes for evaluation (0 = sequential in-process evaluation). '
                     'Requires video_episodes=0; each worker owns an environment and a CPU copy of the agent.')
flags.DEFINE_string('exo_preset', None, 'OGBench-Exo noise preset (see exo/noise.py). Wraps the eval env and '
                    'loads the matching noisy validation set.')
flags.DEFINE_bool('probe', False, 'Run linear leakage probes on the labeled split after training (probes.json).')
flags.DEFINE_integer('probe_samples', 50000, 'Number of transitions used by the probes.')

config_flags.DEFINE_config_file('agent', 'agents/qsia.py', lock_config=False)


def main(_):
    if FLAGS.require_gpu and jax.default_backend() == 'cpu':
        raise SystemExit('require_gpu: JAX has no GPU backend (driver/library mismatch?); refusing to train on the CPU')
    # Set up logger.
    exp_name = FLAGS.exp_name or get_exp_name(FLAGS.seed)
    setup_wandb(project='offlinerl-finetune', group=FLAGS.run_group, name=exp_name)

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    print("Log files saved in: ", FLAGS.save_dir)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Set up environment and datasets.
    config = FLAGS.agent

    env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, frame_stack=config.get('frame_stack'))
    if FLAGS.train_dataset is not None:
        train_dataset = get_dataset(FLAGS.train_dataset)
        print(f"{FLAGS.train_dataset} loaded!")
    true_obs_dim = env.observation_space.shape[-1]
    if FLAGS.exo_preset is not None:
        env = ExoNoiseWrapper(env, FLAGS.exo_preset, seed=FLAGS.seed)
        val_dataset = get_dataset(exo_dataset_name(FLAGS.env_name, FLAGS.exo_preset, 'val'))
        print(f"Exo preset '{FLAGS.exo_preset}': obs dim {true_obs_dim} -> {env.observation_space.shape[-1]}")
    raw_train_dataset = train_dataset
    hl_dataset = None
    if FLAGS.hl_dataset is not None:
        if FLAGS.freeze_at not in (None, 0):
            raise ValueError('--hl_dataset runs update_mixed from step 1; do not combine it with freeze_at > 0')
        hl_dataset = get_dataset(FLAGS.hl_dataset)
        print(f'{FLAGS.hl_dataset} loaded for the high-level losses (update_mixed)!')
    trainable_modules = None
    if FLAGS.trainable_modules is not None:
        trainable_modules = [m.strip() for m in FLAGS.trainable_modules.split(',') if m.strip()]
        if FLAGS.freeze_at not in (None, 0):
            raise ValueError('--trainable_modules runs update_low_actor from step 1; do not combine it with freeze_at > 0')
        FLAGS.freeze_at = 0
    if FLAGS.freeze_at is None:
        FLAGS.freeze_at = FLAGS.offline_steps

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    dataset_class_dict = {
        'GCDataset': GCDataset,
        'HGCDataset': HGCDataset,
    }
    dataset_class = dataset_class_dict[config['dataset_class']]
    train_dataset = dataset_class(Dataset.create(**train_dataset), config)
    val_dataset = dataset_class(Dataset.create(**val_dataset), config)
    if hl_dataset is not None:
        hl_dataset = dataset_class(Dataset.create(**hl_dataset), config)

    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch,
        config,
    )

    # Restore agent.
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    params_at_start = None
    if trainable_modules is not None:
        agent = agent.replace(network=set_trainable_modules(agent.network, trainable_modules, config['lr']))
        if 'intention_rep' in trainable_modules and agent.config.get('low_actor_stop_grad', True):
            agent = agent.replace(config=agent.config.copy({'low_actor_stop_grad': False}))
        params_at_start = jax.tree_util.tree_map(np.asarray, agent.network.params)
        print(f'Trainable modules: {trainable_modules}; all other modules receive zero updates '
              f'(low_actor_stop_grad={agent.config.get("low_actor_stop_grad", True)})')

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()

    for i in tqdm.tqdm(range(1, FLAGS.offline_steps + 1), smoothing=0.1, dynamic_ncols=True):
        batch = train_dataset.sample(config['batch_size'])

        if hl_dataset is not None:
            hl_batch = hl_dataset.sample(config['batch_size'])
            agent, update_info = agent.update_mixed(hl_batch, batch)
        elif i < FLAGS.freeze_at + 1:
            agent, update_info = agent.update(batch)
        else:
            agent, update_info = agent.update_low_actor(batch)

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}

            if not config.get('pretrain'):
                val_batch = val_dataset.sample(config['batch_size'])
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})

            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if (FLAGS.eval_interval != 0 and ((i == 1 and FLAGS.eval_at_start) or i % FLAGS.eval_interval == 0)
                and not config.get('pretrain')):
            eval_start = time.time()
            renders = []
            eval_metrics = {}
            overall_metrics = defaultdict(list)
            task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos
            num_tasks = len(task_infos)
            task_results = []  # (task_name, eval_info, renders)
            if FLAGS.eval_workers > 0 and FLAGS.video_episodes == 0:
                per_task, par_info = evaluate_parallel(
                    agent=agent, config=config, env_name=FLAGS.env_name, task_ids=list(range(1, num_tasks + 1)),
                    num_eval_episodes=FLAGS.eval_episodes, num_workers=FLAGS.eval_workers, seed=FLAGS.seed,
                    eval_temperature=FLAGS.eval_temperature, eval_gaussian=FLAGS.eval_gaussian,
                    action_dim=example_batch['actions'].shape[-1], example_batch=example_batch,
                    exo_preset=FLAGS.exo_preset, frame_stack=config.get('frame_stack'), payload_dir=FLAGS.save_dir,
                )
                for task_id in range(1, num_tasks + 1):
                    task_results.append((task_infos[task_id - 1]['task_name'], per_task[task_id], []))
                eval_metrics['time/eval_workers'] = par_info['num_workers']
            else:
                if FLAGS.eval_workers > 0:
                    print('eval_workers > 0 with video_episodes > 0: falling back to sequential evaluation')
                eval_agent = jax.device_put(agent, device=jax.devices('cpu')[0])
                for task_id in tqdm.trange(1, num_tasks + 1):
                    task_name = task_infos[task_id - 1]['task_name']
                    eval_info, trajs, cur_renders = evaluate(
                        agent=eval_agent,
                        env=env,
                        env_name=FLAGS.env_name,
                        goal_conditioned=True,
                        task_id=task_id,
                        config=config,
                        num_eval_episodes=FLAGS.eval_episodes,
                        num_video_episodes=FLAGS.video_episodes,
                        video_frame_skip=FLAGS.video_frame_skip,
                        eval_temperature=FLAGS.eval_temperature,
                        eval_gaussian=FLAGS.eval_gaussian,
                        action_dim=example_batch['actions'].shape[-1],
                    )
                    task_results.append((task_name, eval_info, cur_renders))
            for task_name, eval_info, cur_renders in task_results:
                renders.extend(cur_renders)
                metric_names = ['success']
                eval_metrics.update(
                    {f'evaluation/{task_name}_{k}': v for k, v in eval_info.items() if k in metric_names}
                )
                for k, v in eval_info.items():
                    if k in metric_names:
                        overall_metrics[k].append(v)
            for k, v in overall_metrics.items():
                eval_metrics[f'evaluation/overall_{k}'] = np.mean(v)
            eval_metrics['time/eval_time'] = time.time() - eval_start
            eval_metrics['evaluation/episodes_per_task'] = FLAGS.eval_episodes

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders, n_cols=5)
                eval_metrics['video'] = video

            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if FLAGS.save_agent and (i % FLAGS.save_interval == 0 or i % FLAGS.offline_steps == 0):
            save_agent(agent, FLAGS.save_dir, i)


    train_logger.close()
    eval_logger.close()

    if params_at_start is not None:
        drift = param_drift(params_at_start, agent.network.params)
        # target_<m> is written by target_update (not by the optimizer) and tracks m; it moves exactly when m does.
        moving = {f'modules_{m}' for m in trainable_modules} | {f'modules_target_{m}' for m in trainable_modules}
        frozen = {k: v for k, v in drift.items() if k not in moving}
        report = dict(trainable_modules=trainable_modules, hl_dataset=FLAGS.hl_dataset, max_abs_change=drift,
                      frozen_max_abs_change=max(frozen.values()) if frozen else 0.0,
                      frozen_modules_unchanged=bool(all(v == 0.0 for v in frozen.values())))
        with open(os.path.join(FLAGS.save_dir, 'frozen_check.json'), 'w') as f:
            json.dump(report, f, indent=2)
        print('Frozen check:', json.dumps({k: report[k] for k in ('frozen_max_abs_change', 'frozen_modules_unchanged')}))

    if FLAGS.probe:
        probe_results = run_probes(
            agent,
            raw_train_dataset,
            subgoal_steps=config['subgoal_steps'],
            obs_dim=true_obs_dim,
            num_samples=FLAGS.probe_samples,
            seed=FLAGS.seed,
        )
        probe_results['exo_preset'] = FLAGS.exo_preset
        print('Probes:', probe_results)
        with open(os.path.join(FLAGS.save_dir, 'probes.json'), 'w') as f:
            json.dump(probe_results, f, indent=2)


if __name__ == '__main__':
    app.run(main)
