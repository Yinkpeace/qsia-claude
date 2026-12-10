"""cov_z on the 332 non-ceiling Gate 0 runs (COVERAGE_DESIGN.md, tests Z1/Z2). qsia env.

    python experiments/w5b/cov_z.py [--finetuned] > results/w5b/cov_z.txt     (writes results/w5b/cov_z[_ft].csv)

z = intention_rep(s_t, s_{min(t+k, end)}).
- T = 20,000 pair rows (seed 0) of <env>-val.npz.
- Labelled z = the run's mask rows of the 100k candidate pool.
- Standardised by T's mean and sd.

Radius r = p95 of d(T, random n10000 m0) per env x backbone. With --finetuned:
- Each lowlevel or joint run is encoded with its own final params.
- r is per run, in that run's space.
- Decoder-regime runs keep the pretrained z, since intention_rep is frozen there."""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
from coverage_lib import Q, nn_dist, spearman  # noqa: E402

DATA = os.path.expanduser('~/.ogbench/data')
EXP = os.path.join(REPO, 'exp', 'offlinerl-finetune')
GROUPS = {'gate0': 'decoder', 'gate0_lowlevel': 'lowlevel', 'gate0_joint': 'joint'}
N_T, N_CL = 20000, 32
STATS = ['cov_z', 'd50', 'd90', 'd99', 'dmax', 'cl_min', 'cl_below']
SIGN = {'cov_z': +1, 'cl_min': +1, 'd50': -1, 'd90': -1, 'd99': -1, 'dmax': -1, 'cl_below': -1}  # expected sign vs success


def runs():
    out = []
    for g, regime in GROUPS.items():
        for r in csv.DictReader(open(os.path.join(REPO, 'results', f'{g}.csv'))):
            if not r['mode']:
                continue  # full-label ceiling
            fl = json.load(open(os.path.join(EXP, g, r['exp_name'], 'flags.json')))
            assert fl['train_dataset'] == r['train_dataset'], r['exp_name']
            out.append(dict(group=g, regime=regime, exp_name=r['exp_name'], env=r['env'], mask=r['train_dataset'],
                            mode=r['mode'], budget=int(r['budget']), mask_seed=int(r['mask_seed']),
                            backbone=os.path.basename(os.path.normpath(fl['restore_path'])), step=int(r['step']),
                            success=float(r['overall_success']), run_dir=os.path.join(EXP, g, r['exp_name'])))
    return out


class Encoder:
    """intention_rep of a QSIA agent; params swappable (pretrained backbone or a fine-tuned run)."""

    def __init__(self, cfg_path, example_data):
        import jax
        import ml_collections
        from agents import agents
        from utils.datasets import Dataset, HGCDataset
        cfg = json.load(open(cfg_path))['agent']
        self.k = int(cfg['subgoal_steps'])
        config = ml_collections.ConfigDict(cfg)
        ds = HGCDataset(Dataset.create(**example_data), config)
        self.template = agents[config['agent_name']].create(0, ds.sample(1), config)
        self._enc = jax.jit(lambda ag, o, g: ag.network.select('intention_rep')(o, g))

    def load(self, path, epoch):
        """Params from <path>/params_<epoch>.pkl into a copy of the template (same architecture)."""
        from utils.flax_utils import restore_agent
        self.agent = restore_agent(self.template, path, epoch)
        return self

    def __call__(self, obs, rows, goals, bs=8192):
        return np.concatenate([np.asarray(self._enc(self.agent, obs[rows[i:i + bs]], obs[goals[i:i + bs]]))
                               for i in range(0, len(rows), bs)]).astype(np.float32)


def goal_of(terminals, rows, k):
    term = np.nonzero(np.asarray(terminals) > 0)[0]
    return np.minimum(rows + k, term[np.searchsorted(term, rows)])


def stats_for(t, s, r, assign):
    d = nn_dist(t, s)
    cl = np.array([(d[assign == j] <= r).mean() for j in range(N_CL) if (assign == j).any()])
    return dict(cov_z=float((d <= r).mean()), d50=float(np.median(d)), d90=float(np.quantile(d, 0.9)),
                d99=float(np.quantile(d, 0.99)), dmax=float(d.max()), cl_min=float(cl.min()), cl_below=int((cl < 0.5).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--finetuned', action='store_true')
    args = ap.parse_args()
    from make_label_mask import kmeans
    R = runs()
    print(f'cov_z on the Gate 0 runs (COVERAGE_DESIGN.md): {len(R)} non-ceiling runs; '
          f'space: {"fine-tuned z (lowlevel/joint runs; decoder runs keep pretrained z)" if args.finetuned else "pretrained backbone z"}')
    envs = sorted({r['env'] for r in R})
    for env in envs:
        val = dict(np.load(os.path.join(DATA, env + '-val.npz')))
        pool = np.load(os.path.join(DATA, env + '-100k.npz'))
        ex = dict(np.load(os.path.join(DATA, env + '-100k-n10000-random-m0.npz')))
        t_rows = np.nonzero(val['terminals'] == 0)[0]  # every non-terminal row, as the label candidates
        t_rows = np.sort(np.random.default_rng(0).choice(t_rows, N_T, replace=False))
        ref_rows = np.nonzero(ex['valids'] > 0)[0]
        for bb in sorted({r['backbone'] for r in R if r['env'] == env}):
            ckpt = os.path.join(REPO, 'checkpoints', bb)
            enc = Encoder(os.path.join(ckpt, 'flags.json'), ex).load(ckpt, 900000)
            zc = np.load(os.path.join(DATA, f'{env}-100k-z-{bb}.npz'))
            cand, zc = zc['candidate_idxs'], zc['z']
            assert int(np.load(os.path.join(DATA, f'{env}-100k-z-{bb}.npz'))['subgoal_steps']) == enc.k
            pos = np.full(len(pool['terminals']), -1)
            pos[cand] = np.arange(len(cand))
            zt = enc(val['observations'], t_rows, goal_of(val['terminals'], t_rows, enc.k))
            mu, sd = zt.mean(0), zt.std(0) + 1e-6
            std = lambda z: (z - mu) / sd
            T = std(zt)
            assign, _ = kmeans(T, N_CL, np.random.default_rng(0))
            r_pre = float(np.quantile(nn_dist(T, std(zc[pos[ref_rows]])), Q))
            cache = {}
            for run in [r for r in R if r['env'] == env and r['backbone'] == bb]:
                rows = np.nonzero(np.load(os.path.join(DATA, run['mask']))['valids'] > 0)[0]
                assert (pos[rows] >= 0).all(), run['mask']
                if not args.finetuned or run['regime'] == 'decoder':
                    if run['mask'] not in cache:
                        cache[run['mask']] = stats_for(T, std(zc[pos[rows]]), r_pre, assign)
                    run.update(cache[run['mask']], r=r_pre)
                else:
                    assert int(json.load(open(os.path.join(run['run_dir'], 'flags.json')))['agent']['subgoal_steps']) == enc.k
                    e2 = enc.load(run['run_dir'], run['step'])  # the backbone's architecture, the run's final params
                    zt2 = e2(val['observations'], t_rows, goal_of(val['terminals'], t_rows, e2.k))
                    mu2, sd2 = zt2.mean(0), zt2.std(0) + 1e-6
                    zc2 = (e2(pool['observations'], cand, goal_of(pool['terminals'], cand, e2.k)) - mu2) / sd2
                    T2 = (zt2 - mu2) / sd2
                    a2, _ = kmeans(T2, N_CL, np.random.default_rng(0))
                    r2_ = float(np.quantile(nn_dist(T2, zc2[pos[ref_rows]]), Q))
                    run.update(stats_for(T2, zc2[pos[rows]], r2_, a2), r=r2_)
            print(f'  {env} {bb}: r = {r_pre:.3f} (pretrained z, dim {zc.shape[1]}, k = {enc.k})', flush=True)

    name = 'cov_z_ft' if args.finetuned else 'cov_z'
    keys = ['group', 'regime', 'exp_name', 'env', 'backbone', 'mask', 'mode', 'budget', 'mask_seed', 'step', 'success', 'r'] + STATS
    with open(os.path.join(REPO, 'results', 'w5b', f'{name}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(R)
    report(R)


def short(r):
    return f'{r["mode"][:7]}{r["budget"] // 1000}k-m{r["mask_seed"]}'


def report(R):
    blocks = {}
    for r in R:
        blocks.setdefault((r['env'], r['regime'], r['backbone']), []).append(r)
    print('\nMeans over backbones, per env x regime x mask (success in points; cov_z; d50; dmax; cl_min):')
    for env in sorted({r['env'] for r in R}):
        for regime in ('decoder', 'lowlevel', 'joint'):
            rs = [r for r in R if r['env'] == env and r['regime'] == regime]
            if not rs:
                continue
            print(f'  {env} / {regime} ({len({r["backbone"] for r in rs})} backbones)')
            by = {}
            for r in rs:
                by.setdefault((r['mode'], r['budget'], r['mask_seed']), []).append(r)
            for key in sorted(by, key=lambda k: (k[0] != 'random', k[1], k[0], k[2])):
                g = by[key]
                m = lambda s: np.mean([x[s] for x in g])
                print(f'    {short(g[0]):18s} succ {100 * m("success"):5.1f}  cov_z {m("cov_z"):.3f}  d50 {m("d50"):6.2f}  '
                      f'd99 {m("d99"):6.2f}  dmax {m("dmax"):6.2f}  cl_min {m("cl_min"):.3f}  cl<0.5 {m("cl_below"):4.1f}')

    print('\nZ1: within-block Spearman rho(statistic, success) across masks; block = env x regime x backbone.')
    print('    mean rho over blocks, and blocks with the expected sign (cov_z, cl_min: +; distances, cl_below: -)')
    for regime in ('all', 'decoder', 'lowlevel', 'joint'):
        bl = [v for k, v in blocks.items() if regime == 'all' or k[1] == regime]
        line = []
        for s in STATS:
            rhos = [spearman([x[s] for x in b], [x['success'] for x in b]) for b in bl]
            rhos = [x for x in rhos if x == x]
            ok = sum(np.sign(x) == SIGN[s] for x in rhos)
            line.append(f'{s} {np.mean(rhos):+.2f} ({ok}/{len(rhos)})')
        print(f'  {regime:8s} ' + '  '.join(line))

    print('\nZ2: 10k contrasts per block; does sign(delta statistic) match sign(delta success) (expected direction)?')
    for other in ('kcenter_z', 'cluster_holdout'):
        line, n_b = [], 0
        for s in STATS:
            ok = n = 0
            for b in blocks.values():
                ra = [x for x in b if x['mode'] == 'random' and x['budget'] == 10000 and x['mask_seed'] == 0]
                ro = [x for x in b if x['mode'] == other and x['budget'] == 10000]
                if not ra or not ro:
                    continue
                ds = ra[0]['success'] - ro[0]['success']
                dz = ra[0][s] - ro[0][s]
                if ds == 0 or dz == 0:
                    continue
                n += 1
                ok += np.sign(dz) * SIGN[s] == np.sign(ds)
            line.append(f'{s} {ok}/{n}')
        print(f'  random m0 vs {other:15s} ' + '  '.join(line))
    print('\n  delta success (random m0 - other) by block, for reference:')
    for other in ('kcenter_z', 'cluster_holdout'):
        ds = []
        for k, b in sorted(blocks.items()):
            ra = [x for x in b if x['mode'] == 'random' and x['budget'] == 10000 and x['mask_seed'] == 0]
            ro = [x for x in b if x['mode'] == other and x['budget'] == 10000]
            if ra and ro:
                ds.append(f'{k[0].split("-")[0]}/{k[1][:3]}/{k[2][-3:]} {100 * (ra[0]["success"] - ro[0]["success"]):+.0f}')
        print(f'    vs {other}: ' + ', '.join(ds))


if __name__ == '__main__':
    main()
