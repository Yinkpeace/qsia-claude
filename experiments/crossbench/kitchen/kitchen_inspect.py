import minari, numpy as np, gymnasium as gym, gymnasium_robotics
gym.register_envs(gymnasium_robotics)
for name in ('complete', 'partial', 'mixed'):
    ds = minari.load_dataset(f'D4RL/kitchen/{name}-v2')
    eps = list(ds.iterate_episodes())
    lens = [len(e.actions) for e in eps]
    e0 = eps[0]
    obs = e0.observations
    print(f'{name}: episodes {len(eps)}, transitions {sum(lens)}, len min/med/max {min(lens)}/{int(np.median(lens))}/{max(lens)}')
    if name == 'complete':
        print('  obs keys:', list(obs.keys()))
        for k, v in obs.items():
            print('   ', k, v.shape if hasattr(v, 'shape') else {kk: vv.shape for kk, vv in v.items()})
        print('  action shape', e0.actions.shape, 'range', e0.actions.min().round(2), e0.actions.max().round(2))
        print('  env spec:', ds.spec.env_spec.id if ds.spec.env_spec else None, ds.spec.env_spec.kwargs if ds.spec.env_spec else None)
        print('  info keys:', list(e0.infos.keys())[:20])
    rew = [float(np.sum(e.rewards)) for e in eps]
    print(f'  episode reward sum mean {np.mean(rew):.2f} max {np.max(rew):.0f}')
env = gym.make('FrankaKitchen-v1')
u = env.unwrapped
print('model nq', u.model.nq, 'nv', u.model.nv, 'nu', u.model.nu, 'frame_skip', getattr(u, 'frame_skip', None), 'dt', u.dt)
print('obs space', env.observation_space)
