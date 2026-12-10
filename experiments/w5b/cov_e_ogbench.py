"""cov_e on the OGBench cells, and the deployed IDMs' arm R2 on the target sample (COVERAGE_DESIGN.md).

    python experiments/w5b/cov_e_ogbench.py > results/w5b/cov_e_ogbench.txt   (also writes results/w5b/cov_e_ogbench.csv)

T = 20,000 pair rows (seed 0) of <env>-val.npz; S = labelled pair rows of the cell's label file; I = id10k (id100k for
100k cells). Features: concat(e_t, e_{t+1} - e_t), robot effect dims, standardised on T u I.
IDM: checkpoints/effects/idm_sel/<label>/idm_h1_s<b>.pkl, b = 0-4, scored on T against T's own actions."""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from coverage_lib import coverage, spearman, target_standardiser  # noqa: E402
from utils.effects import EffectModel, action_slices, effect_dims, pair_rows, r2  # noqa: E402

DATA = os.path.expanduser('~/.ogbench/data')
N_T, SEEDS = 20000, range(5)
ENVS = {  # env -> (play stem, source stems by cell); label stems are <stem>-100k-...
    'cube-double': ('cube-double-play-v0', 'cube-double-noisy-v0'),
    'scene': ('scene-play-v0', 'scene-noisy-v0'),
    'antmaze-large': ('antmaze-large-navigate-v0', 'antmaze-large-explore-v0'),
}
# E success (points, rule idm, protocol checkpoint 50k, mean over dev backbones 0-4), for information only:
# results/e_readout.txt and results/a10_hole_readout.txt
E_SUCC = {
    'cube-double': dict(id10k=18.6, noisy10k=15.0, noisy100k=18.4, id100k=17.7, hole25=18.5, hole50=16.6, hole75=5.8,
                        sig10k=13.4, a10arm=13.8, a10grip=16.6),
    'scene': dict(id10k=28.2, noisy10k=3.3, noisy100k=14.3, id100k=28.3, hole25=25.8, hole50=21.3, hole75=12.9,
                  sig10k=16.8, a10arm=18.4, a10grip=22.7),
    'antmaze-large': dict(id10k=37.0, explore10k=39.5, id100k=39.4, explore100k=39.3),
}


def cells(env):
    play, src = ENVS[env]
    c = {'id10k': (f'{play}-100k-n10000-random-m0', 'id10k', 'coverage'),
         'id100k': (f'{play}-100k-n100000-random-m0', 'id100k', 'coverage')}
    name = 'explore' if env.startswith('antmaze') else 'noisy'
    c[f'{name}10k'] = (f'{src}-100k-n10000-random-m0', 'id10k', 'coverage')
    c[f'{name}100k'] = (f'{src}-100k-n100000-random-m0', 'id100k', 'coverage')
    if not env.startswith('antmaze'):
        for d in (25, 50, 75):
            c[f'hole{d}'] = (f'{play}-100k-hole{d}-n10000-random-m0', 'id10k', 'coverage')
        c['sig10k'] = (f'{play}-100k-anoise0p2-n10000-random-m0', 'id10k', 'label-noise control')
        c['a10arm'] = (f'{play}-100k-anoise0p2arm-n10000-random-m0', 'id10k', 'label-noise control')
        c['a10grip'] = (f'{play}-100k-anoise0p2grip-n10000-random-m0', 'id10k', 'label-noise control')
    return c


def feats(obs, rows, dims):
    e = obs[:, dims]
    return np.concatenate([e[rows], e[rows + 1] - e[rows]], 1)


def labelled_rows(stem):
    z = np.load(os.path.join(DATA, stem + '.npz'))
    rows = pair_rows(z['terminals'], np.nonzero(z['valids'] > 0)[0], 1)
    return z, rows


def main():
    out_rows = []
    print('cov_e on OGBench (COVERAGE_DESIGN.md). cov = fraction of T within r = p95 of d(T, I); cov(I) = 0.95 by '
          'construction.\nratio = median d(T, S) / median d(T, I). IDM arm R2 on T: mean +- sd over IDM seeds 0-4; '
          'gap = R2(I IDM) - R2(S IDM), paired by seed.\n')
    for env in ENVS:
        play = ENVS[env][0]
        val = np.load(os.path.join(DATA, f'{play}-val.npz'))
        dims = effect_dims(play, val['observations'].shape[1], 'robot')
        t_rows = pair_rows(val['terminals'], np.arange(len(val['terminals'])), 1)
        t_rows = np.sort(np.random.default_rng(0).choice(t_rows, N_T, replace=False))
        t_raw, t_act = feats(val['observations'], t_rows, dims), val['actions'][t_rows]
        arm = action_slices(play, t_act.shape[1])['arm']
        C = cells(env)
        raw, r2s = {}, {}
        for cell, (stem, ref, kind) in C.items():
            z, rows = labelled_rows(stem)
            raw[cell] = (feats(z['observations'], rows, dims), z['observations'][rows])
            r2s[cell] = []
            for b in SEEDS:
                p = f'checkpoints/effects/idm_sel/{stem}/idm_h1_s{b}.pkl'
                if os.path.exists(p):
                    m = EffectModel.load(p)
                    pred = np.asarray(m(EffectModel.idm_input(t_raw[:, :len(dims)], t_raw[:, :len(dims)] + t_raw[:, len(dims):])))
                    r2s[cell].append(r2(pred, t_act, arm))
                else:
                    r2s[cell].append(np.nan)
        print(f'== {env}  (T = {N_T} pair rows of {play}-val; e dims {dims[0]}-{dims[-1]})')
        print(f'  {"cell":10s} {"kind":20s} {"n":>6s} {"cov_e":>6s} {"ratio":>6s}   {"IDM arm R2 on T":>16s}   '
              f'{"gap vs ref":>16s}  E succ (E_ref - E)')
        for cell, (stem, ref, kind) in C.items():
            std = target_standardiser(t_raw, raw[ref][0])
            res = coverage(std(t_raw), std(raw[cell][0]), std(raw[ref][0]), seed=0)
            same_states = (cell != ref and raw[cell][1].shape == raw[ref][1].shape
                           and np.array_equal(raw[cell][1], raw[ref][1]))
            a, b_ = np.array(r2s[cell]), np.array(r2s[ref])
            gap = b_ - a
            es = E_SUCC[env].get(cell)
            ed = (E_SUCC[env][ref] - es) if es is not None else None
            print(f'  {cell:10s} {kind:20s} {res["n"]:6d} {res["cov"]:6.3f} {res["ratio"]:6.2f}   '
                  f'{np.nanmean(a):6.3f} +- {np.nanstd(a, ddof=1):5.3f}   {np.nanmean(gap):6.3f} +- {np.nanstd(gap, ddof=1):5.3f}  '
                  + (f'{es:5.1f} ({ed:+5.1f})' if es is not None else '')
                  + ('   [states identical to ' + ref + ']' if same_states else ''))
            out_rows.append(dict(env=env, cell=cell, kind=kind, label=stem, ref=ref, n=res['n'], cov_e=res['cov'],
                                 ratio=res['ratio'], r=res['r'], r2_mean=float(np.nanmean(a)), gap_mean=float(np.nanmean(gap)),
                                 gap_sd=float(np.nanstd(gap, ddof=1)), e_succ=es, e_drop=ed, same_states_as_ref=same_states,
                                 dims_dropped=std.n_dropped))
        print()
    os.makedirs('results/w5b', exist_ok=True)
    with open('results/w5b/cov_e_ogbench.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    print('Tests')
    for env in ('cube-double', 'scene'):
        h = {r['cell']: r['cov_e'] for r in out_rows if r['env'] == env}
        ok = h['hole25'] > h['hole50'] > h['hole75']
        print(f'  E2 {env:12s} hole25 > hole50 > hole75: {h["hole25"]:.3f} > {h["hole50"]:.3f} > {h["hole75"]:.3f}  '
              f'-> {"holds" if ok else "FAILS"}')
    cov = [r for r in out_rows if r['kind'] == 'coverage' and r['cell'] not in ('id10k', 'id100k')]
    rho = spearman([r['cov_e'] for r in cov], [r['gap_mean'] for r in cov])
    print(f'  E3 Spearman rho(cov_e, IDM R2 gap) over {len(cov)} coverage cells: {rho:+.2f} (expected negative)')
    rho_e = spearman([r['cov_e'] for r in cov], [r['e_drop'] for r in cov])
    print(f'     for information: rho(cov_e, E success drop) over the same cells: {rho_e:+.2f}')
    print('  E4 (planned cells; threshold from the cross-benchmark E1): see results/w5b/cov_e_crossbench.txt')
    for env, cell in (('cube-double', 'noisy10k'), ('scene', 'noisy10k'), ('antmaze-large', 'explore10k')):
        r = next(x for x in out_rows if x['env'] == env and x['cell'] == cell)
        print(f'     {env:14s} {cell:11s} cov_e {r["cov_e"]:.3f}')


if __name__ == '__main__':
    main()
