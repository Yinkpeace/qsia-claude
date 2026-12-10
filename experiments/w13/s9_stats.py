"""W13: the analysis of S9 (PLAN_2026-12-07.md §3; cells and endpoints as decided Fri 12-11). Written and committed before
any S9 run; the pre-registration names this file and its commit.

  python experiments/w13/s9_stats.py [--out results/s9/stats.txt --md results/s9/tables.md --json results/s9/stats.json]
  python experiments/w13/s9_stats.py --dev          # the same analysis on dev data: backbones 0-4, the masks they have
                                                    # (m0/m1 on cube/scene, m0 on antmaze, m0 for K-AWR)

Data. Success in points at the protocol checkpoint (50k; main_effects for E), from <ROOT>/<group>/<short>_<arm>_<cell>_m<m>_sd<b>
(group s9; S9 = experiments/s9/make_jobs_s9.py). K's ES checkpoint comes from its eval_selected.csv.

Unit: the backbone. Each arm x cell value of a backbone is the mean over the masks it has (S9: m2 and m3). A backbone
missing every mask of an arm x cell that an endpoint needs is left out of that endpoint, and the report lists it.

Primary family, Holm over 3 at alpha = 0.05:
  E1  antmaze-large   in = id10k (navigate)   src = explore10k        (T; moved from B10k on 12-11, R3 option 1)
  E2  cube-double     in = id10k (play)       src = noisy10k          (BN; per-env, cube, chosen 12-11 after dev D)
  E3  Kitchen         nokettle                (W7: --kitchen CSV with columns arm, cell, seed, score; arm K or E, cell
                                               in or src, seeds 2-6). Until E3 is read its p is set to 1, which can only
                                               make E1 and E2 harder to pass.
  D_b = (K_in - K_src) - (E_in - E_src) for backbone b.
  Test: one-sided paired t of mean D > 0, df n - 1; Holm step-down adjusted p.
  An endpoint passes when all three hold: mean D >= 5 points; Holm-adjusted p < 0.05; mean(E_in - K_in) >= -3.
Reported with each endpoint, deciding nothing:
  exact sign-flip p (its minimum is 1/2^n: 1/32 at n = 5, above the first Holm level 0.0167, so it cannot pass at n = 5);
  one-sided t p of mean D > 5; g = mean D / mean K gap (the share of K's gap that E closes) with a Fieller 95% CI;
  a hierarchical bootstrap 95% interval of mean D (backbones, then masks within each backbone; 10,000 draws, seed 0);
  backbones with D > 0.
Secondary, every env (scene noisy10k is the C4 boundary case): D against K-best (--kbest; K-AWR in every env, PREREG_S9.md
  D4), D_PL (PL in E's place),
  TOST of E vs PL at +-5 points on src and on in (90% CI inside +-5 and p_TOST < 0.05), K gap at the final and the ES
  checkpoint (C2, C5).
"""
import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w5c'))
from readout_bias import ROOT, one, success  # noqa: E402

ALPHA, THRESH, GUARD, TOST_MARGIN = 0.05, 5.0, -3.0, 5.0
BOOT, BOOT_SEED = 10000, 0
ENVS = {  # env key: (run-name prefix, in cell, src cell)
    'antmaze': ('antmazelarge', 'id10k', 'explore10k'),
    'cube': ('cubedouble', 'id10k', 'noisy10k'),
    'scene': ('sceneplay', 'id10k', 'noisy10k'),
}
PRIMARY = (('E1', 'antmaze'), ('E2', 'cube'), ('E3', 'kitchen'))
ARMS = ('K', 'Kawr', 'E', 'PL')


# ---------------------------------------------------------------- data
class Data:
    """values[env, arm, cell, mask, b] -> success points; es[env, cell, mask, b] -> K at its ES checkpoint."""

    def __init__(self, backbones, masks, finder):
        self.backbones, self.masks, self.values, self.es = list(backbones), masks, {}, {}
        for env, (short, cin, csrc) in ENVS.items():
            for arm, cell, b in itertools.product(ARMS, (cin, csrc), self.backbones):
                for m in masks[env, arm]:
                    r = finder(short, arm, cell, m, b)
                    x = success(r)
                    if x is not None:
                        self.values[env, arm, cell, m, b] = x
                    if arm == 'K':
                        y = success(r, selected=True)
                        if y is not None:
                            self.es[env, cell, m, b] = y

    def per_mask(self, env, arm, cell, b, es=False):
        src = self.es if es else self.values
        key = (lambda m: (env, cell, m, b)) if es else (lambda m: (env, arm, cell, m, b))
        return {m: src[key(m)] for m in self.masks[env, 'K' if es else arm] if key(m) in src}

    def mean(self, env, arm, cell, b, es=False):
        v = self.per_mask(env, arm, cell, b, es)
        return float(np.mean(list(v.values()))) if v else None

    def expected(self):
        return [(env, arm, cell, m, b) for env, (s, cin, csrc) in ENVS.items() for arm in ARMS
                for cell in (cin, csrc) for b in self.backbones for m in self.masks[env, arm]]


def s9_finder(group):
    return lambda short, arm, cell, m, b: one(f'{ROOT}/{group}/{short}_{arm}_{cell}_m{m}_sd{b}')


def dev_finder(short, arm, cell, m, b):
    if arm == 'Kawr':
        groups = ('s3_kvar',)
    elif m == 1:
        groups = ('s2_maskb',)
    elif short == 'antmazelarge':
        groups = {'K': ('s0', 'k_rest'), 'E': ('s4_e',), 'PL': ('s4_pl',)}[arm]
    else:
        groups = {'K': ('s0', 'k_rest'), 'E': ('s2_e',), 'PL': ('s2_pl',)}[arm]
    for g in groups:
        r = one(f'{ROOT}/{g}/{short}_{arm}_{cell}_m{m}_sd{b}')
        if r:
            return r
    return None


# ---------------------------------------------------------------- statistics
def t_one_sided(d, null=0.0):
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return float('nan')
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if d.mean() > null else 1.0
    return float(stats.t.sf((d.mean() - null) / se, n - 1))


def ci95(d):
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return (float('nan'), float('nan'))
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return (float(d.mean() - h), float(d.mean() + h))


def signflip(d):
    """Exact one-sided sign-flip p of mean d > 0 (all 2^n sign patterns)."""
    d = np.asarray(d, float)
    obs, a = d.mean(), np.abs(d)
    flips = np.array(list(itertools.product((1, -1), repeat=len(d))))
    return float(np.mean((flips * a).mean(1) >= obs - 1e-12))


def holm(ps):
    """Holm step-down adjusted p-values, in the input order."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps, kind='stable')
    m, adj, run = len(ps), np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        adj[j] = run
    return adj.tolist()


def fieller(num, den, level=0.95):
    """CI of mean(num) / mean(den) for paired samples (Fieller). Returns (lo, hi) or None when unbounded."""
    x, y = np.asarray(num, float), np.asarray(den, float)
    n = len(x)
    if n < 2:
        return None
    a, b = x.mean(), y.mean()
    c = np.cov(x, y, ddof=1) / n
    t2 = stats.t.ppf(0.5 + level / 2, n - 1) ** 2
    qa = b * b - t2 * c[1, 1]
    if qa <= 0:
        return None  # the denominator is not distinguishable from 0: the interval is unbounded
    qb = a * b - t2 * c[0, 1]
    qc = a * a - t2 * c[0, 0]
    disc = qb * qb - qa * qc
    if disc < 0:
        return None
    r = np.sqrt(disc)
    return (float((qb - r) / qa), float((qb + r) / qa))


def tost(d, margin=TOST_MARGIN):
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return float('nan'), (float('nan'), float('nan'))
    se = d.std(ddof=1) / np.sqrt(n)
    p_lo = stats.t.sf((d.mean() + margin) / se, n - 1)   # H0: mean <= -margin
    p_hi = stats.t.cdf((d.mean() - margin) / se, n - 1)  # H0: mean >= +margin
    h = stats.t.ppf(0.95, n - 1) * se
    return float(max(p_lo, p_hi)), (float(d.mean() - h), float(d.mean() + h))


def hier_boot(per_b, rng):
    """per_b: list (one per backbone) of lists of per-mask D. Mean D over resampled backbones, then masks within each."""
    per_b = [np.asarray(x, float) for x in per_b if len(x)]
    if not per_b:
        return (float('nan'), float('nan'))
    n, out = len(per_b), np.empty(BOOT)
    for i in range(BOOT):
        bs = rng.integers(0, n, n)
        out[i] = np.mean([per_b[j][rng.integers(0, len(per_b[j]), len(per_b[j]))].mean() for j in bs])
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


# ---------------------------------------------------------------- endpoints
def interaction(data, env, ctrl, treat, es=False):
    """Per-backbone (b, D, ctrl gap, treat_in - ctrl_in, per-mask D list) for D = (ctrl_in - ctrl_src) - (treat_in - treat_src)."""
    short, cin, csrc = ENVS[env]
    rows = []
    for b in data.backbones:
        v = [data.mean(env, ctrl, cin, b, es), data.mean(env, ctrl, csrc, b, es),
             data.mean(env, treat, cin, b), data.mean(env, treat, csrc, b)]
        if None in v:
            continue
        pm = []
        for m in data.masks[env, treat]:
            w = [data.per_mask(env, ctrl, cin, b, es).get(m), data.per_mask(env, ctrl, csrc, b, es).get(m),
                 data.per_mask(env, treat, cin, b).get(m), data.per_mask(env, treat, csrc, b).get(m)]
            if None not in w:
                pm.append((w[0] - w[1]) - (w[2] - w[3]))
        rows.append(dict(b=b, D=(v[0] - v[1]) - (v[2] - v[3]), gap=v[0] - v[1], guard=v[2] - v[0], per_mask=pm,
                         ctrl_in=v[0], ctrl_src=v[1], treat_in=v[2], treat_src=v[3]))
    return rows


def summarise(rows, rng):
    if not rows:
        return dict(n=0)
    d = np.array([r['D'] for r in rows])
    gap = np.array([r['gap'] for r in rows])
    g = fieller(d, gap)
    return dict(n=len(rows), backbones=[r['b'] for r in rows], D=d.tolist(), mean_D=float(d.mean()),
                sd_D=float(d.std(ddof=1)) if len(d) > 1 else float('nan'), ci_D=ci95(d), p_t=t_one_sided(d),
                p_t_vs5=t_one_sided(d, THRESH), p_signflip=signflip(d), pos=int((d > 0).sum()),
                boot_D=hier_boot([r['per_mask'] for r in rows], rng),
                mean_gap=float(gap.mean()), ci_gap=ci95(gap), g=float(d.mean() / gap.mean()) if gap.mean() else None,
                g_fieller=g, mean_guard=float(np.mean([r['guard'] for r in rows])),
                ci_guard=ci95([r['guard'] for r in rows]),
                arms=dict(ctrl_in=float(np.mean([r['ctrl_in'] for r in rows])),
                          ctrl_src=float(np.mean([r['ctrl_src'] for r in rows])),
                          treat_in=float(np.mean([r['treat_in'] for r in rows])),
                          treat_src=float(np.mean([r['treat_src'] for r in rows]))))


def kitchen(path, rng):
    """E3 from W7's CSV (arm in {K, E}, cell in {in, src}, seed, score); seeds are the units."""
    rows = list(csv.DictReader(open(path)))
    val = {(r['arm'], r['cell'], int(r['seed'])): float(r['score']) for r in rows}
    out = []
    for s in sorted({k[2] for k in val}):
        v = [val.get(('K', 'in', s)), val.get(('K', 'src', s)), val.get(('E', 'in', s)), val.get(('E', 'src', s))]
        if None not in v:
            out.append(dict(b=s, D=(v[0] - v[1]) - (v[2] - v[3]), gap=v[0] - v[1], guard=v[2] - v[0],
                            per_mask=[(v[0] - v[1]) - (v[2] - v[3])], ctrl_in=v[0], ctrl_src=v[1], treat_in=v[2],
                            treat_src=v[3]))
    return summarise(out, rng)


def analyse(data, kbest, kitchen_csv):
    rng = np.random.default_rng(BOOT_SEED)
    res = {'primary': {}, 'secondary': {}}
    for tag, env in PRIMARY:
        if env == 'kitchen':
            res['primary'][tag] = kitchen(kitchen_csv, rng) if kitchen_csv else dict(n=0)
        else:
            res['primary'][tag] = summarise(interaction(data, env, 'K', 'E'), rng)
    ps = [r['p_t'] if r.get('n', 0) >= 2 else 1.0 for r in res['primary'].values()]
    for (tag, _), pa, p in zip(PRIMARY, holm(ps), ps):
        r = res['primary'][tag]
        r['p_used'], r['p_holm'] = p, pa
        r['pass'] = bool(r.get('n', 0) >= 2 and r['mean_D'] >= THRESH and pa < ALPHA and r['mean_guard'] >= GUARD)
    for env, (short, cin, csrc) in ENVS.items():
        sec = {'D_K': summarise(interaction(data, env, 'K', 'E'), rng)}
        if kbest.get(env):
            sec['D_Kbest'] = summarise(interaction(data, env, kbest[env], 'E'), rng)
            sec['Kbest'] = kbest[env]
        sec['D_PL'] = summarise(interaction(data, env, 'K', 'PL'), rng)
        sec['D_ES'] = summarise(interaction(data, env, 'K', 'E', es=True), rng)
        for cell in (csrc, cin):
            e = [data.mean(env, 'E', cell, b) for b in data.backbones]
            p = [data.mean(env, 'PL', cell, b) for b in data.backbones]
            d = [x - y for x, y in zip(e, p) if x is not None and y is not None]
            pt, c90 = tost(d)
            sec[f'E_minus_PL_{cell}'] = dict(n=len(d), mean=float(np.mean(d)) if d else None, ci90=c90, p_tost=pt,
                                             equivalent=bool(len(d) >= 2 and pt < ALPHA))
        res['secondary'][env] = sec
    missing = [k for k in data.expected() if k not in data.values]
    res['missing'] = [list(map(str, k)) for k in missing]
    return res


# ---------------------------------------------------------------- report
def f(x, w=6, p=1):
    return f'{x:{w}.{p}f}' if isinstance(x, (int, float)) and x == x else ' ' * (w - 3) + 'n/a'


def fci(c):
    return f'[{f(c[0], 5)}, {f(c[1], 5)}]' if c else '[unbounded]'


def report(res, title):
    L = [title, '', 'Primary family (Holm over 3, alpha 0.05). Pass = mean D >= 5, Holm p < 0.05, mean(E_in - K_in) >= -3.']
    for tag, env in PRIMARY:
        r = res['primary'][tag]
        if r.get('n', 0) == 0:
            L.append(f'  {tag} {env:8s} not available (p = 1 in the Holm family)')
            continue
        a = r['arms']
        L += [f'  {tag} {env:8s} n={r["n"]}  K in/src {f(a["ctrl_in"])} / {f(a["ctrl_src"])}  E in/src {f(a["treat_in"])} / '
              f'{f(a["treat_src"])}',
              f'      D {f(r["mean_D"])} 95% CI {fci(r["ci_D"])}  boot {fci(r["boot_D"])}  sd {f(r["sd_D"])}  '
              f'pos {r["pos"]}/{r["n"]}  per backbone {np.round(r["D"], 1).tolist()}',
              f'      p(D>0) t {r["p_t"]:.4f}  Holm {r["p_holm"]:.4f}  sign-flip {r["p_signflip"]:.4f}  '
              f'p(D>5) t {r["p_t_vs5"]:.3f}',
              f'      K gap {f(r["mean_gap"])} {fci(r["ci_gap"])}  g {f(r["g"], 5, 2)} Fieller {fci(r["g_fieller"])}  '
              f'E_in - K_in {f(r["mean_guard"])} {fci(r["ci_guard"])}',
              f'      -> {"PASS" if r["pass"] else "fail"}']
    L += ['', 'Secondary (every env; deciding nothing)']
    for env, sec in res['secondary'].items():
        L.append(f'  {env}')
        for key in ('D_K', 'D_Kbest', 'D_PL', 'D_ES'):
            r = sec.get(key)
            if not r:
                continue
            if r.get('n', 0) == 0:
                L.append(f'    {key:8s} n/a')
                continue
            lab = f'{key} ({sec["Kbest"]})' if key == 'D_Kbest' else key
            L.append(f'    {lab:16s} n={r["n"]} D {f(r["mean_D"])} {fci(r["ci_D"])} pos {r["pos"]}/{r["n"]} '
                     f'p(D>0) {r["p_t"]:.4f}  gap {f(r["mean_gap"])}  g {f(r["g"], 5, 2)}  '
                     f'treat_in - ctrl_in {f(r["mean_guard"])}')
        for k, r in sec.items():
            if k.startswith('E_minus_PL'):
                L.append(f'    {k:16s} n={r["n"]} mean {f(r["mean"])} 90% CI {fci(r["ci90"])} p_TOST {r["p_tost"]:.3f} '
                         f'{"equivalent" if r["equivalent"] else "not shown equivalent"} (+-{TOST_MARGIN:g})')
    L += ['', f'missing runs: {len(res["missing"])}' + (f' {res["missing"][:12]}' if res['missing'] else '')]
    return '\n'.join(L) + '\n'


def tables(res):
    T = ['| endpoint | env | n | K in / src (gap) | E in / src | D [95% CI] | pos | p (t) | Holm p | g [Fieller] | '
         'E_in − K_in | pass |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for tag, env in PRIMARY:
        r = res['primary'][tag]
        if r.get('n', 0) == 0:
            T.append(f'| {tag} | {env} | 0 | | | not available | | | | | | |')
            continue
        a = r['arms']
        T.append(f'| {tag} | {env} | {r["n"]} | {a["ctrl_in"]:.1f} / {a["ctrl_src"]:.1f} ({r["mean_gap"]:.1f}) | '
                 f'{a["treat_in"]:.1f} / {a["treat_src"]:.1f} | **{r["mean_D"]:+.1f}** [{r["ci_D"][0]:.1f}, '
                 f'{r["ci_D"][1]:.1f}] | {r["pos"]}/{r["n"]} | {r["p_t"]:.4f} | {r["p_holm"]:.4f} | '
                 f'{r["g"]:.2f} {fci(r["g_fieller"]).replace(" ", "")} | {r["mean_guard"]:+.1f} | '
                 f'{"yes" if r["pass"] else "no"} |')
    T += ['', '| env | vs | n | D [95% CI] | pos | p (t) | gap | E − PL src [90% CI], TOST ±5 | E − PL in |',
          '|---|---|---|---|---|---|---|---|---|']
    for env, sec in res['secondary'].items():
        short, cin, csrc = ENVS[env]
        for key in ('D_K', 'D_Kbest', 'D_PL', 'D_ES'):
            r = sec.get(key)
            if not r or r.get('n', 0) == 0:
                continue
            vs = {'D_K': 'K', 'D_Kbest': f'K-best ({sec.get("Kbest")})', 'D_PL': 'K (PL as treatment)',
                  'D_ES': 'K at ES'}[key]
            s, i = sec[f'E_minus_PL_{csrc}'], sec[f'E_minus_PL_{cin}']
            tail = (f'{s["mean"]:+.1f} [{s["ci90"][0]:.1f}, {s["ci90"][1]:.1f}], p {s["p_tost"]:.3f} | '
                    f'{i["mean"]:+.1f} [{i["ci90"][0]:.1f}, {i["ci90"][1]:.1f}], p {i["p_tost"]:.3f}'
                    if key == 'D_K' and s['n'] >= 2 and i['n'] >= 2 else ' | ')
            T.append(f'| {env} | {vs} | {r["n"]} | {r["mean_D"]:+.1f} [{r["ci_D"][0]:.1f}, {r["ci_D"][1]:.1f}] | '
                     f'{r["pos"]}/{r["n"]} | {r["p_t"]:.4f} | {r["mean_gap"]:.1f} | {tail} |')
    return '\n'.join(T) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dev', action='store_true', help='dev data (backbones 0-4) instead of S9')
    ap.add_argument('--group', default='s9')
    ap.add_argument('--kbest', default='antmaze=Kawr,cube=Kawr,scene=Kawr',
                    help='K-best per env (env=arm,...); an env left out has no K-best row')
    ap.add_argument('--kitchen', default=None, help='E3 CSV from W7 (arm, cell, seed, score)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--md', default=None)
    ap.add_argument('--json', default=None)
    args = ap.parse_args()
    kbest = dict(kv.split('=') for kv in args.kbest.split(',') if kv)
    if args.dev:
        masks = {(e, a): ((0,) if e == 'antmaze' or a == 'Kawr' else (0, 1)) for e in ENVS for a in ARMS}
        data = Data(range(5), masks, dev_finder)
        title = 'S9 analysis, DRY RUN on dev data (backbones 0-4; masks m0/m1 on cube/scene, m0 on antmaze and K-AWR)'
    else:
        masks = {(e, a): (2, 3) for e in ENVS for a in ARMS}
        for e in ENVS:
            if kbest.get(e) != 'Kawr':
                masks[e, 'Kawr'] = ()  # no K-AWR runs expected where K-best is not K-AWR
        data = Data(range(5, 10), masks, s9_finder(args.group))
        title = f'S9 analysis (confirmatory: backbones 5-9, masks m2/m3, group {args.group})'
    res = analyse(data, kbest, args.kitchen)
    text = report(res, title)
    print(text, end='')
    for path, content in ((args.out, text), (args.md, tables(res) if args.md else None),
                          (args.json, json.dumps(res, indent=1) if args.json else None)):
        if path:
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            open(path, 'w').write(content)


if __name__ == '__main__':
    main()
