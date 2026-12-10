"""cov_e on the 12-07 cross-benchmark cells (COVERAGE_DESIGN.md, test E1 = PLAN C4 "cov_e ranks the known failures below
the passes"). Run in the qsia-ext env (h5py, minari, gymnasium_robotics):

    python experiments/w5b/cov_e_crossbench.py /home/admin1/datasets/robomimic > results/w5b/cov_e_crossbench.txt

Features are each 12-07 IDM's own input, concat(s_t, s_{t+1} - s_t):
- RoboMimic provenance (Can, Lift, Square): full low-dim state.
- RoboMimic cross-task: proprio only.
- Kitchen: full 59-d state, or robot-only 18-d.

Splits replay the 12-07 scripts exactly:
- RoboMimic: `robomimic_provenance.py` is imported, and its rng sequence is replayed seed by seed.
- Kitchen: the splits of `kitchen_othertask_v2.py`.

Outcomes (k = 1 IDM arm-R2 gaps) are read from results/crossbench_2026-12-07/, not recomputed."""
import csv
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from coverage_lib import coverage, spearman, target_standardiser  # noqa: E402

RM_ROOT = sys.argv[1]
CB = os.path.join(REPO, 'results', 'crossbench_2026-12-07')
SEEDS = (0, 1, 2)
FAIL, PASS = 0.5, 0.10  # cell-mean k=1 arm-R2 gap: >= FAIL known failure, <= PASS pass, else intermediate

# --- RoboMimic: import the 12-07 script with its argv contract (ROOT, WHICH, OUT); N_TR is set per task below.
sys.path.insert(0, os.path.join(REPO, 'experiments', 'crossbench', 'robomimic'))
_argv = sys.argv
sys.argv = ['robomimic_provenance.py', RM_ROOT, 'can', os.devnull]
import robomimic_provenance as rp  # noqa: E402
sys.argv = _argv


def rm_outcomes(fname, ref):
    gaps = {}
    rows = [r for r in csv.DictReader(open(os.path.join(CB, fname))) if r['k'] == '1']
    by = {(r['source'], int(r['seed'])): float(r['r2_arm']) for r in rows}
    for (src, seed), v in by.items():
        if src != ref:
            gaps.setdefault(src, {})[seed] = by[(ref, seed)] - v
    return gaps


def rm_provenance(task):
    rp.N_TR = rp.CFG[task][0]
    ph = rp.load(task, 'ph', rp.FULL)
    out = {}
    for seed in SEEDS:  # replays exp_provenance(task) up to the k = 1 training sets
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(ph['demos']))
        te_demos = [ph['demos'][i] for i in perm[:rp.N_TE]]
        ph_sv = [ph['demos'][i] for i in perm[rp.N_TE:rp.N_TE + 15]]
        ph_pool = [ph['demos'][i] for i in perm[rp.N_TE + 15:]]
        srcs = rp.sources_for(task, rp.FULL, rng, ph_pool, ph_sv)
        t = rp.build(te_demos, 1)[0]
        x = {name: rp.build_matched(pool, 1, np.random.default_rng(1000 + seed))[0] for name, (pool, sv) in srcs.items()}
        out[seed] = (t, x)
    return out, 'PH in-domain'


def rm_cross():
    rp.N_TR = rp.CFG['cross'][0]
    ph = rp.load('can', 'ph', rp.PROP)
    out = {}
    for seed in SEEDS:  # replays exp_cross() up to the k = 1 training sets
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(ph['demos']))
        te_demos = [ph['demos'][i] for i in perm[:rp.N_TE]]
        srcs = {'Can PH in-domain (proprio)': ([ph['demos'][i] for i in perm[rp.N_TE + 15:]],
                                               [ph['demos'][i] for i in perm[rp.N_TE:rp.N_TE + 15]])}
        for task in ('lift', 'square'):
            for kind in ('ph', 'mh'):
                d = rp.load(task, kind, rp.PROP)
                p = rng.permutation(len(d['demos']))
                srcs[f'{task} {kind.upper()} (proprio)'] = ([d['demos'][i] for i in p[15:]], [d['demos'][i] for i in p[:15]])
        mg, rate, early, late = rp.mg_split('lift', rp.PROP, rng)
        srcs['lift MG late (proprio)'] = ([mg['demos'][i] for i in late[15:]], [mg['demos'][i] for i in late[:15]])
        t = rp.build(te_demos, 1)[0]
        x = {name: rp.build_matched(pool, 1, np.random.default_rng(1000 + seed))[0] for name, (pool, sv) in srcs.items()}
        out[seed] = (t, x)
    return out, 'Can PH in-domain (proprio)'


# --- Kitchen: obs59 / ep / is_last / tasks_done rebuilt as render_kitchen.py did (minari D4RL/kitchen/partial-v2).
def kitchen_arrays():
    import minari
    import gymnasium_robotics.envs.franka_kitchen.kitchen_env as kenv
    ds = minari.load_dataset('D4RL/kitchen/partial-v2')
    tasks = list(kenv.OBS_ELEMENT_INDICES.keys())
    OBS, EP, LAST, DONE = [], [], [], []
    for ei, e in enumerate(ds.iterate_episodes()):
        o = e.observations['observation'].astype(np.float32)
        n, na = len(o), len(e.actions)
        OBS.append(o)
        EP.append(np.full(n, ei, np.int32))
        LAST.append(np.arange(n) >= na)
        qpos_end = np.concatenate([o[-1, :9], o[-1, 18:39]])
        DONE.append([np.linalg.norm(qpos_end[kenv.OBS_ELEMENT_INDICES[k]] - kenv.OBS_ELEMENT_GOALS[k]) < kenv.BONUS_THRESH
                     for k in tasks])
    return np.concatenate(OBS), np.concatenate(EP), np.concatenate(LAST), np.array(DONE), tasks, kenv.OBS_ELEMENT_INDICES


def kitchen():
    obs59, ep, last, done, names, idx = kitchen_arrays()
    qpos30 = np.concatenate([obs59[:, :9], obs59[:, 18:39]], 1)
    n_ep = done.shape[0]

    def pairs(ep_mask):
        t = np.nonzero(~last)[0]
        t = t[ep_mask[ep[t]]]
        t = t[t + 1 < len(ep)]
        return t[ep[t + 1] == ep[t]]

    def feats(t, dims):
        return np.concatenate([obs59[t][:, dims], obs59[t + 1][:, dims] - obs59[t][:, dims]], 1)

    out = {}
    for seed in SEEDS:
        perm = np.random.default_rng(seed).permutation(n_ep)
        te_eps = np.zeros(n_ep, bool); te_eps[perm[:62]] = True
        sv_eps = np.zeros(n_ep, bool); sv_eps[perm[62:124]] = True
        tr_eps = ~(te_eps | sv_eps)
        for X in ('kettle', 'microwave'):
            xi, qi = names.index(X), idx[X]
            src = ~done[:, xi]
            te = pairs(done[:, xi] & te_eps)
            te = te[np.abs(qpos30[te + 1][:, qi] - qpos30[te][:, qi]).max(1) > 1e-3]
            for variant, dims in (('full state', np.r_[0:59]), ('robot-only', np.r_[0:18])):
                cell = f'Kitchen {X}, {variant}'
                out.setdefault(cell, {})[seed] = (feats(te, dims), feats(pairs(src & (tr_eps | te_eps)), dims),
                                                  feats(pairs(done[:, xi] & tr_eps), dims))
    return out


def kitchen_outcomes():
    gaps = {}
    pat = re.compile(r'v2 seed=(\d) (\w+)\s+(\w+)\s+k=1\s+(\w+)\s+arm R2\s+(-?[\d.]+)')
    vals = {}
    for line in open(os.path.join(CB, 'kitchen_othertask_v2.log')):
        m = pat.search(line)
        if m:
            seed, X, var, arm, v = int(m[1]), m[2], m[3], m[4], float(m[5])
            vals[(X, var, arm, seed)] = v
    for (X, var, arm, seed), v in vals.items():
        if arm == 'without':
            cell = f'Kitchen {X}, {"full state" if var == "allnorm" else "robot-only"}'
            gaps.setdefault(cell, {})[seed] = vals[(X, var, 'reference', seed)] - v
    return gaps


def score(t, s, i, seed):
    std = target_standardiser(t, i)
    return coverage(std(t), std(s), std(i), seed=seed), std.n_dropped


def main():
    rows = []

    def add(bench, cell, seed, res, dropped, gap):
        rows.append(dict(bench=bench, cell=cell, seed=seed, cov_e=res['cov'], ratio=res['ratio'], n=res['n'],
                         n_t=res['n_t'], dims_dropped=dropped, gap=gap))

    for task, fname in (('can', 'rm_can.csv'), ('lift', 'rm_lift.csv'), ('square', 'rm_square.csv')):
        data, ref = rm_provenance(task)
        gaps = rm_outcomes(fname, ref)
        for seed, (t, x) in data.items():
            for name, s in x.items():
                if name == ref:
                    continue
                res, dr = score(t, s, x[ref], seed)
                add('RoboMimic', f'{task.capitalize()} {name}', seed, res, dr, gaps[name][seed])
    data, ref = rm_cross()
    gaps = rm_outcomes('rm_cross.csv', ref)
    for seed, (t, x) in data.items():
        for name, s in x.items():
            if name != ref:
                res, dr = score(t, s, x[ref], seed)
                add('RoboMimic cross-task', f'Can PH <- {name}', seed, res, dr, gaps[name][seed])
    kgaps = kitchen_outcomes()
    for cell, per_seed in kitchen().items():
        for seed, (t, s, i) in per_seed.items():
            res, dr = score(t, s, i, seed)
            add('Kitchen', cell, seed, res, dr, kgaps[cell][seed])

    os.makedirs(os.path.join(REPO, 'results', 'w5b'), exist_ok=True)
    with open(os.path.join(REPO, 'results', 'w5b', 'cov_e_crossbench.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cells = {}
    for r in rows:
        cells.setdefault((r['bench'], r['cell']), []).append(r)
    summ = []
    for (bench, cell), rs in cells.items():
        g = float(np.mean([r['gap'] for r in rs]))
        cls = 'FAILURE' if g >= FAIL else 'pass' if g <= PASS else 'intermediate'
        summ.append(dict(bench=bench, cell=cell, cov=float(np.mean([r['cov_e'] for r in rs])),
                         cov_sd=float(np.std([r['cov_e'] for r in rs], ddof=1)),
                         ratio=float(np.mean([r['ratio'] for r in rs])), gap=g, cls=cls, n=rs[0]['n'], n_t=rs[0]['n_t'],
                         dropped=rs[0]['dims_dropped']))
    summ.sort(key=lambda d: d['cov'])
    print('cov_e on the 12-07 cross-benchmark cells (COVERAGE_DESIGN.md). Means over seeds 0-2; cov(I) = 0.95 by '
          'construction.\ngap = k=1 IDM arm-R2 gap (in-domain minus source) from the 12-07 logs; class: FAILURE if gap >= '
          f'{FAIL}, pass if gap <= {PASS}, else intermediate.\nSorted by cov_e.\n')
    print(f'  {"bench":21s} {"cell":36s} {"n":>6s} {"n_T":>6s} {"cov_e":>13s} {"ratio":>6s} {"gap":>7s}  class')
    for d in summ:
        print(f'  {d["bench"]:21s} {d["cell"]:36s} {d["n"]:6d} {d["n_t"]:6d} {d["cov"]:6.3f} +- {d["cov_sd"]:.3f} '
              f'{d["ratio"]:6.2f} {d["gap"]:7.3f}  {d["cls"]}' + (f'  ({d["dropped"]} const dims dropped)' if d['dropped'] else ''))
    fails = [d['cov'] for d in summ if d['cls'] == 'FAILURE']
    passes = [d['cov'] for d in summ if d['cls'] == 'pass']
    print(f'\nE1: largest failure cov_e {max(fails):.3f} vs smallest pass cov_e {min(passes):.3f} -> '
          + ('holds (every known failure ranks below every pass)' if max(fails) < min(passes) else 'FAILS'))
    if max(fails) < min(passes):
        print(f'    E4 threshold (midpoint) = {(max(fails) + min(passes)) / 2:.3f}')
    rho = spearman([d['cov'] for d in summ], [d['gap'] for d in summ])
    print(f'    Spearman rho(cov_e, gap) over all {len(summ)} cells: {rho:+.2f} (expected negative)')
    rr = spearman([d['ratio'] for d in summ], [d['gap'] for d in summ])
    print(f'    secondary: rho(median-distance ratio, gap): {rr:+.2f} (expected positive)')


if __name__ == '__main__':
    main()
