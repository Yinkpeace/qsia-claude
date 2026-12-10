"""Per-task hole exposure for the region-hole cells (rule fixed 12-10 with experiments/w5b/make_hole_masks.py, before any
region-hole run).

exposure(task, dose) = mean over the task's manipulation sites of in_hole(site), where
  sites   = the xy of every object the task must operate, read from task_infos and the scene's lock rule:
            cube-double: each cube whose init and goal differ (init xyz, goal xyz);
            scene: the block if it moves (init, goal); the drawer handle at the init and goal slide positions if
            drawer_pos changes, or at closed (0) and open (-0.16) if the block goes into or out of the drawer with
            drawer_pos unchanged; the window handle if window_pos changes; button i (0 locks the drawer, 1 the window,
            state 0 = locked) if its state changes or if its object is operated while locked at init (its top site)
  in_hole = 1 if site y > t_d + 0.01 m, 0 if site y < t_d - 0.01 m, else 0.5 (within 1 cm of the boundary)
  t_d     = the hole threshold (world m) from the mask's JSON sidecar
Site positions come from the simulator (mj_forward after setting the slide joints); nothing is read from any run.

    python experiments/w5b/task_exposure.py > results/w5b/task_exposure.txt   (also writes results/w5b/task_exposure.json)
"""
import json
import os

import mujoco
import numpy as np
import ogbench

DATA = os.path.expanduser('~/.ogbench/data')
DOSES = (25, 50, 75)
MARGIN = 0.01


def thresholds(env_name):
    return {d: json.load(open(f'{DATA}/{env_name}-100k-hole{d}-n10000-random-m0.json'))['hole']['threshold_world_m']
            for d in DOSES}


def scene_sites(u, info):
    model, data = u._model, u._data
    sites, operated = [], {}
    bi, bg = info['init']['block_xyzs'][0], info['goal']['block_xyzs'][0]
    moved = not np.allclose(bi, bg)
    if moved:
        sites += [('block init', bi), ('block goal', bg)]
    in_drawer = moved and min(bi[1], bg[1]) < -0.3  # the drawer's interior (task goal y = -0.356)
    for obj, joint, site in (('drawer', 'drawer_slide', 'drawer_handle_center'),
                             ('window', 'window_slide', 'window_handle_center')):
        pi, pg = info['init'][f'{obj}_pos'], info['goal'][f'{obj}_pos']
        if pi != pg:
            positions = (('init', pi), ('goal', pg))
        elif obj == 'drawer' and in_drawer:
            positions = (('closed', 0.0), ('open', -0.16))
        else:
            continue
        operated[obj] = True
        for tag, p in positions:
            data.joint(joint).qpos[0] = p
            mujoco.mj_forward(model, data)
            sites.append((f'{obj} handle {tag}', data.site(site).xpos.copy()))
    for i, (obj, si, sg) in enumerate(zip(('drawer', 'window'), info['init']['button_states'],
                                          info['goal']['button_states'])):
        if si != sg or (operated.get(obj) and si == 0):
            mujoco.mj_forward(model, data)
            sites.append((f'button {i}', data.site(f'btntop_{i}').xpos.copy()))
    return sites


def cube_sites(info):
    sites = []
    for j, (a, b) in enumerate(zip(info['init_xyzs'], info['goal_xyzs'])):
        if not np.allclose(a, b):
            sites += [(f'cube {j} init', a), (f'cube {j} goal', b)]
    return sites


def in_hole(y, t):
    return 1.0 if y > t + MARGIN else 0.0 if y < t - MARGIN else 0.5


def main():
    out = {}
    for env_name in ('cube-double-play-v0', 'scene-play-v0'):
        env = ogbench.make_env_and_datasets(env_name, env_only=True)
        env.reset(seed=0)
        u = env.unwrapped
        thr = thresholds(env_name)
        print(f'{env_name}: hole thresholds (world y, m): ' + ', '.join(f'hole{d} > {thr[d]:+.3f}' for d in DOSES))
        out[env_name] = {}
        for info in u.task_infos:
            sites = scene_sites(u, info) if env_name.startswith('scene') else cube_sites(info)
            exp = {d: float(np.mean([in_hole(float(p[1]), thr[d]) for _, p in sites])) for d in DOSES}
            out[env_name][info['task_name']] = dict(exposure=exp, sites=[(n, [round(float(x), 4) for x in p[:2]])
                                                                          for n, p in sites])
            print(f'  {info["task_name"]:24s} exposure ' + '  '.join(f'hole{d} {exp[d]:.2f}' for d in DOSES))
            for n, p in sites:
                print(f'      {n:20s} x {p[0]:+.3f}  y {p[1]:+.3f}')
        env.close()
    os.makedirs('results/w5b', exist_ok=True)
    json.dump(out, open('results/w5b/task_exposure.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
