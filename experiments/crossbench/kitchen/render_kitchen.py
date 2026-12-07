"""Render D4RL/kitchen (Minari v2, all 621 human demos) to 64x64 RGB from a fixed free camera.
Writes kitchen_pix64.npz with: obs59 (N,59) float32, pix (N,64,64,3) uint8, actions (N,9) float32 (last step of each
episode padded with zeros), ep (N,) int32 episode id, t (N,) int32 step, is_last (N,) bool (no action/next obs).
Also tasks_done (n_eps, 7) bool: which kitchen subtasks are completed at the end of each episode (env thresholds)."""
import sys
import numpy as np
import gymnasium as gym
import gymnasium_robotics
import minari
import mujoco

gym.register_envs(gymnasium_robotics)
import gymnasium_robotics.envs.franka_kitchen.kitchen_env as kenv  # noqa: E402
import gymnasium_robotics.envs.franka_kitchen.franka_env  # noqa: E402,F401
import kitchen_compat  # noqa: E402

kitchen_compat.apply()

RES = int(sys.argv[1]) if len(sys.argv) > 1 else 64
env = gym.make('FrankaKitchen-v1', robot_noise_ratio=0.0, object_noise_ratio=0.0)
env.reset(seed=0)
r = env.unwrapped.robot_env
m, d = r.model, r.data
ren = mujoco.Renderer(m, RES, RES)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [-0.2, 0.5, 2.0]
cam.distance = 2.2
cam.azimuth = 70
cam.elevation = -35

ds = minari.load_dataset('D4RL/kitchen/partial-v2')
OBS, PIX, ACT, EP, T, LAST, DONE = [], [], [], [], [], [], []
tasks = list(kenv.OBS_ELEMENT_INDICES.keys())
for ei, e in enumerate(ds.iterate_episodes()):
    o = e.observations['observation'].astype(np.float32)
    a = e.actions.astype(np.float32)
    n = len(o)
    for t in range(n):
        x = o[t]
        d.qpos[:9] = x[:9]; d.qpos[9:30] = x[18:39]; d.qvel[:9] = x[9:18]; d.qvel[9:29] = x[39:59]
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera=cam)
        PIX.append(ren.render().copy())
    OBS.append(o)
    ACT.append(np.concatenate([a, np.zeros((n - len(a), a.shape[1]), np.float32)]))
    EP.append(np.full(n, ei, np.int32)); T.append(np.arange(n, dtype=np.int32))
    LAST.append(np.arange(n) >= len(a))
    # completed subtasks at episode end: object qpos (obs[18:39] maps to qpos[9:30]; OBS_ELEMENT_INDICES index qpos)
    qpos_end = np.concatenate([o[-1, :9], o[-1, 18:39]])
    DONE.append([np.linalg.norm(qpos_end[kenv.OBS_ELEMENT_INDICES[k]] - kenv.OBS_ELEMENT_GOALS[k]) < kenv.BONUS_THRESH for k in tasks])
out = dict(obs59=np.concatenate(OBS), pix=np.stack(PIX), actions=np.concatenate(ACT), ep=np.concatenate(EP),
           t=np.concatenate(T), is_last=np.concatenate(LAST), tasks_done=np.array(DONE), task_names=np.array(tasks))
np.savez(f'kitchen_pix{RES}.npz', **out)
print('saved', {k: v.shape for k, v in out.items()})
print('episodes completing each subtask:', dict(zip(tasks, out['tasks_done'].sum(0).tolist())))
