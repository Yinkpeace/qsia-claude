"""Re-evaluate a saved (finetuned) agent with parallel evaluation, without training.

  python eval_checkpoint.py --run_dir exp/offlinerl-finetune/gate0_timing/<exp> --epoch 10000 --eval_episodes 50 --eval_workers 25
Reads flags.json of the run for env_name, train_dataset, and agent config; prints per-task and overall success and
writes eval_parallel_<episodes>.json into the run directory.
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
    args = p.parse_args()

    flags = json.load(open(os.path.join(args.run_dir, 'flags.json')))
    config = ml_collections.ConfigDict(flags['agent'])
    seed = flags.get('seed', 0) + 1 if args.seed is None else args.seed
    dataset = HGCDataset(Dataset.create(**get_dataset(flags['train_dataset'])), config)
    np.random.seed(0)
    example_batch = dataset.sample(1)
    agent = agents[config['agent_name']].create(seed, example_batch, config)
    agent = restore_agent(agent, args.run_dir, args.epoch, params_only=True)

    import ogbench
    env = ogbench.make_env_and_datasets(flags['env_name'], env_only=True)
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
    out.update(eval_episodes=args.eval_episodes, eval_workers=info['num_workers'], eval_time=round(info['eval_time'], 1),
               wall_time=round(time.time() - t0, 1), seed=seed)
    print(json.dumps(out, indent=2))
    with open(os.path.join(args.run_dir, f'eval_parallel_{args.eval_episodes}.json'), 'w') as f:
        json.dump(out, f, indent=2)


if __name__ == '__main__':
    main()
