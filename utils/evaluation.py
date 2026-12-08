import time
from collections import defaultdict

import jax
import numpy as np
from tqdm import trange


def supply_rng(f, rng=jax.random.PRNGKey(0)):
    """Helper function to split the random number generator key before each call to the function."""

    def wrapped(*args, **kwargs):
        nonlocal rng
        rng, key = jax.random.split(rng)
        return f(*args, seed=key, **kwargs)

    return wrapped


def flatten(d, parent_key='', sep='.'):
    """Flatten a dictionary."""
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if hasattr(v, 'items'):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def add_to(dict_of_lists, single_dict):
    """Append values to the corresponding lists in the dictionary."""
    for k, v in single_dict.items():
        dict_of_lists[k].append(v)


def evaluate(
    agent,
    env,
    env_name=None,
    goal_conditioned=True,
    task_id=None,
    config=None,
    num_eval_episodes=50,
    num_video_episodes=0,
    video_frame_skip=3,
    eval_temperature=0,
    eval_gaussian=None,
    action_dim=None,
):
    """Evaluate the agent in the environment.

    Args:
        agent: Agent.
        env: Environment.
        env_name: Environment name.
        goal_conditioned: Whether to do goal-conditioned evaluation.
        task_id: Task ID to be passed to the environment (only used when goal_conditioned is True).
        config: Configuration dictionary.
        num_eval_episodes: Number of episodes to evaluate the agent.
        num_video_episodes: Number of episodes to render. These episodes are not included in the statistics.
        video_frame_skip: Number of frames to skip between renders.
        eval_temperature: Action sampling temperature.
        eval_gaussian: Standard deviation of the Gaussian noise to add to the actions.

    Returns:
        A tuple containing the statistics, trajectories, and rendered videos.
    """
    # Agents with sample_actions_info (QSIA-E) also return per-step info; their effect_tracking() turns it into
    # episode metrics (effect/*, action/*) that are averaged like the env's info. Other agents are unchanged.
    info_fn = getattr(agent, 'sample_actions_info', None)
    actor_fn = supply_rng(info_fn if info_fn is not None else agent.sample_actions,
                          rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
    trajs = []
    stats = defaultdict(list)

    renders = []
    for i in trange(num_eval_episodes + num_video_episodes):
        traj = defaultdict(list)
        should_render = i >= num_eval_episodes

        if goal_conditioned:
            observation, info = env.reset(options=dict(task_id=task_id, render_goal=should_render))
            goal = info.get('goal')
            goal_frame = info.get('goal_rendered')
        else:
            observation, info = env.reset()
            goal = None
            goal_frame = None
        done = False
        step = 0
        render = []
        action_queue = []
        de_hats = []
        act_seconds = env_seconds = 0.0  # per-step decision and simulation time (cost log; the worker is pinned)
        while not done:
            t_act = time.perf_counter()
            action = actor_fn(observations=observation, goals=goal, temperature=eval_temperature)
            if info_fn is not None:
                action, action_info = action
                de_hats.append(np.asarray(action_info['de_hat']))
            
            if len(action_queue) == 0:
                action = np.array(action)
                action_chunk = action.reshape(-1, action_dim)
                for a in action_chunk:
                    action_queue.append(a)
            
            action = action_queue.pop(0)
            act_seconds += time.perf_counter() - t_act

            if eval_gaussian is not None:
                action = np.random.normal(action, eval_gaussian)
            action = np.clip(action, -1, 1)

            t_env = time.perf_counter()
            next_observation, reward, terminated, truncated, info = env.step(action)
            env_seconds += time.perf_counter() - t_env
            done = terminated or truncated
            step += 1

            if should_render and (step % video_frame_skip == 0 or done):
                frame = env.render().copy()
                if goal_frame is not None:
                    render.append(np.concatenate([goal_frame, frame], axis=0))
                else:
                    render.append(frame)

            transition = dict(
                observation=observation,
                next_observation=next_observation,
                action=action,
                reward=reward,
                done=done,
                info=info,
            )
            add_to(traj, transition)
            observation = next_observation
        if i < num_eval_episodes:
            episode_info = flatten(info)
            episode_info.update({'time/act_ms': 1000 * act_seconds / max(step, 1),
                                 'time/env_ms': 1000 * env_seconds / max(step, 1), 'time/steps': step})
            if info_fn is not None:
                episode_info.update(agent.effect_tracking(
                    np.concatenate([np.asarray(traj['observation']), np.asarray(traj['next_observation'][-1:])]),
                    np.asarray(de_hats), np.asarray(traj['action'])))
            add_to(stats, episode_info)
            trajs.append(traj)
        else:
            renders.append(np.array(render))

    for k, v in stats.items():
        stats[k] = np.mean(v)

    return stats, trajs, renders
