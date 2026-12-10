"""W9 proprio rebuild (PLAN_2026-12-07 W9): the state env's robot-effect dims (obs 0-18: joint pos/vel, effector
pos, yaw cos/sin, gripper opening, gripper contact) rebuilt from a dataset's qpos/qvel by setting the simulator state.

  python experiments/w9/proprio.py check cube-double-play-v0-val.npz [--n 20000]   # vs the stored state obs
  python experiments/w9/proprio.py write visual-cube-double-play-v0-100k.npz         # -> proprio/<name>.npy

check: on a state file, where both the stored observations and qpos/qvel exist, rebuild a random sample of rows and
compare dims 0-17 with observations[:, :18] (dim 18, gripper contact, is not
rebuildable; see rebuild). write: rebuild every row of a visual file (same scene; its observations are frames)
into ~/.ogbench/data/proprio/<name>.npy (float32, N x 19, dim 18 NaN), the privileged proprio channel for pixel runs.
"""
import argparse
import os
import sys
import time

import numpy as np

D = os.path.expanduser('~/.ogbench/data/')
N_PROPRIO = 19
# Whether the stored effector pos/yaw lag qpos by one physics substep (measured with `check` on the state val files,
# 12-10): cube steps without a final mj_forward, so site kinematics are those of the substep's start; scene refreshes
# them after the step (button logic), so they match the stored qpos.
SUBSTEP_LAG = {'cube': True, 'scene': False}


def state_env_name(name):
    base = os.path.basename(name).replace('visual-', '')
    for tag in ('-play-v0', '-noisy-v0'):
        if tag in base:
            return base.split(tag)[0] + tag
    raise ValueError(name)


def rebuild(env_name, qpos, qvel, button_states=None, log_every=0):
    """(N, 19) float32. Dims 0-11 (joint pos/vel) and 17 (gripper opening) come from the stored qpos/qvel. Dims 12-16
    (effector pos, yaw cos/sin) are site kinematics. Where the env does not refresh them after the step (SUBSTEP_LAG),
    they are those of the last physics substep's start and are rebuilt from qpos - timestep * qvel on hinge/slide joints
    (exact for the semi-implicit position update; free joints untouched); otherwise from qpos. Dim 18 (gripper contact = |cfrc_ext| of the right pad / 50) depends on contact forces,
    hence on the controls, which the datasets do not store: it is NaN."""
    import mujoco
    import ogbench
    env = ogbench.make_env_and_datasets(env_name, env_only=True)
    u = env.unwrapped
    env.reset()
    m = u._model
    hs = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    lag = [(int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])) for j in range(m.njnt) if int(m.jnt_type[j]) in hs]
    qa, da = np.array([a for a, _ in lag]), np.array([b for _, b in lag])
    family = env_name.split('-')[0]
    dt = float(m.opt.timestep) if SUBSTEP_LAG[family] else 0.0
    out = np.empty((len(qpos), N_PROPRIO), np.float32)
    t0 = time.time()
    for i in range(len(qpos)):
        extra = () if button_states is None else (button_states[i],)
        u.set_state(qpos[i], qvel[i], *extra)
        ob_now = u.compute_observation()
        q = np.array(qpos[i], np.float64)
        q[qa] -= dt * np.asarray(qvel[i])[da]
        u.set_state(q, qvel[i], *extra)
        ob_lag = u.compute_observation()
        out[i, :12] = ob_now[:12]
        out[i, 12:17] = ob_lag[12:17]
        out[i, 17] = ob_now[17]
        out[i, 18] = np.nan
        if log_every and (i + 1) % log_every == 0:
            print(f'  {i + 1}/{len(qpos)} rows, {time.time() - t0:.0f}s', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['check', 'write'])
    ap.add_argument('name')
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    env_name = state_env_name(args.name)
    z = np.load(os.path.join(D, args.name), mmap_mode='r')
    if args.mode == 'check':
        n = len(z['terminals'])
        rows = np.sort(np.random.default_rng(args.seed).choice(n, min(args.n, n), replace=False))
        t0 = time.time()
        bs = np.asarray(z['button_states'])[rows] if 'button_states' in z.files else None
        got = rebuild(env_name, np.asarray(z['qpos'])[rows], np.asarray(z['qvel'])[rows], bs)
        ref = np.asarray(z['observations'])[rows, :N_PROPRIO]
        err = np.abs(got[:, :18] - ref[:, :18])
        print(f'{args.name} ({env_name}): {len(rows)} rows in {time.time() - t0:.0f}s; dims 0-17 max |diff| '
              f'{err.max():.2e}; per dim max {np.array2string(err.max(0), precision=1, max_line_width=200)}')
        print(f'dim 18 (gripper contact) not rebuilt: stored value > 0 in {np.mean(ref[:, 18] > 0):.1%} of rows')
        print('OK' if err.max() <= 1e-4 else 'MISMATCH')
    else:
        out = os.path.join(D, 'proprio')  # not in npy_dir: get_dataset maps every .npy there into the dataset
        os.makedirs(out, exist_ok=True)
        stem = args.name[:-4]
        bs = np.asarray(z['button_states']) if 'button_states' in z.files else None
        p = rebuild(env_name, np.asarray(z['qpos']), np.asarray(z['qvel']), bs, log_every=100000)
        np.save(os.path.join(out, f'{stem}.tmp.npy'), p)
        os.replace(os.path.join(out, f'{stem}.tmp.npy'), os.path.join(out, f'{stem}.npy'))
        print(f'wrote {out}/{stem}.npy {p.shape} (dim 18 NaN)')


if __name__ == '__main__':
    main()
