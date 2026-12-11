"""Re-evaluate a saved (finetuned) agent with parallel evaluation, without training.

  python eval_checkpoint.py --run_dir exp/offlinerl-finetune/gate0_timing/<exp> --epoch 10000 --eval_episodes 50 --eval_workers 25
Reads flags.json of the run for env_name, train_dataset, and agent config; prints per-task and overall success and
writes eval_parallel_<episodes>.json into the run directory (eval_<tag>.json with --tag; skipped if it exists).
Low-level sampling switches (evaluation only, see QSIAAgent.sample_actions):
  --low_noise_scale 0.0   deterministic flow from the origin      --low_mean_samples 16   mean of 16 flow samples
"""
import argparse
import json
import os
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import ml_collections
import numpy as np

from agents import agents
from envs.env_utils import get_dataset
from utils.datasets import Dataset, HGCDataset
from utils.flax_utils import restore_agent
from utils.parallel_eval import evaluate_parallel


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--epoch', type=int, default=10000)
    p.add_argument('--eval_episodes', type=int, default=50)
    p.add_argument('--eval_workers', type=int, default=25)
    p.add_argument('--seed', type=int, default=None, help='Evaluation seed (default: the run seed + 1)')
    p.add_argument('--low_noise_scale', type=float, default=None, help='scale of the low-level flow noise (default: 1)')
    p.add_argument('--low_mean_samples', type=int, default=None, help='execute the mean of K low-level samples')
    p.add_argument('--tag', default=None, help='write eval_<tag>.json and skip the run if it exists')
    args = p.parse_args()
    out_path = os.path.join(args.run_dir, f'eval_{args.tag}.json' if args.tag else f'eval_parallel_{args.eval_episodes}.json')
    if args.tag and os.path.exists(out_path):
        print('exists', out_path); return

    flags = json.load(open(os.path.join(args.run_dir, 'flags.json')))
    config = ml_collections.ConfigDict(flags['agent'])
    if args.low_noise_scale is not None:
        config['low_noise_scale'] = args.low_noise_scale
    if args.low_mean_samples is not None:
        config['low_mean_samples'] = args.low_mean_samples
    seed = flags.get('seed', 0) + 1 if args.seed is None else args.seed
    dataset = HGCDataset(Dataset.create(**get_dataset(flags['train_dataset'])), config)
    np.random.seed(0)
    example_batch = dataset.sample(1)
    agent = agents[config['agent_name']].create(seed, example_batch, config)
    agent = restore_agent(agent, args.run_dir, args.epoch, params_only=True)

    from envs.env_utils import make_env
    env = make_env(flags['env_name'])
    task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos
    task_ids = list(range(1, len(task_infos) + 1))

    t0 = time.time()
    per_task, info = evaluate_parallel(
        agent=agent, config=config, env_name=flags['env_name'], task_ids=task_ids, num_eval_episodes=args.eval_episodes,
        num_workers=args.eval_workers, seed=seed, eval_temperature=flags.get('eval_temperature', 0),
        eval_gaussian=flags.get('eval_gaussian'), action_dim=example_batch['actions'].shape[-1],
        example_batch=example_batch, exo_preset=flags.get('exo_preset'), frame_stack=config.get('frame_stack'),
        payload_dir=args.run_dir,
    )
    out = {f'{task_infos[t - 1]["task_name"]}_success': per_task[t]['success'] for t in task_ids}
    out['overall_success'] = float(np.mean([per_task[t]['success'] for t in task_ids]))
    if all('score' in per_task[t] for t in task_ids):  # Kitchen (W7)
        out['overall_score'] = float(np.mean([per_task[t]['score'] for t in task_ids]))
    out.update(eval_episodes=args.eval_episodes, eval_workers=info['num_workers'], eval_time=round(info['eval_time'], 1),
               wall_time=round(time.time() - t0, 1), seed=seed, epoch=args.epoch, tag=args.tag,
               low_noise_scale=args.low_noise_scale, low_mean_samples=args.low_mean_samples)
    print(json.dumps(out, indent=2))
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)


if __name__ == '__main__':
    main()
