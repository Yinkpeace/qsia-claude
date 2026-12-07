"""G0 analysis of S0 (PLAN_2026-12-07.md sections 3 and 7): checkpoint-selection rules, the noise floor of the
regret, whether the K-gap conclusions depend on the rule, and evaluation costs at 80 CPUs.

Only rules that pick a step S0 actually evaluated can be scored: the 8 fixed steps (500 ... 50k) and each run's
selected step (dense held-out argmin, the W1 rule).
  regret(rule) = best evaluated success of the run (fixed steps and selected step) - success at the rule's step.
The best evaluated success is a maximum over about 9 noisy 250-episode evaluations, so even a rule that always picked
the truly best step would show a positive regret. The noise floor is estimated by a parametric bootstrap that takes
each run's observed per-task success rates as the truth (50 episodes per task): E[max over steps of the redrawn
successes] - E[redrawn success at the truly best step].

Usage: python experiments/s0/g0_analysis.py [--root exp/offlinerl-finetune] [--group s0] [--out results/g0_analysis.txt]
"""
import argparse
import glob
import os
import random
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from readout_s0 import load_run, mean_ci, read_csv  # noqa: E402

FIXED = [500, 1000, 2000, 3000, 5000, 10000, 25000, 50000]
SOURCES = {'antmazelarge': ['explore10k'], 'cubedouble': ['noisy10k', 'noisy100k', 'id100k', 'sig10k'],
           'sceneplay': ['noisy10k', 'noisy100k', 'id100k', 'sig10k']}


def task_rates(row):
    return [float(v) for k, v in sorted(row.items()) if re.match(r'evaluation/task\d+(_.*)?_success$', k)]


def load(d):
    r = load_run(d)
    val = {int(x['step']): float(x['heldout/low_actor_loss']) for x in read_csv(os.path.join(d, 'val.csv'))}
    r['val'] = val
    rows = {int(x['step']): x for x in read_csv(os.path.join(d, 'eval.csv'))}
    sel_row = read_csv(os.path.join(d, 'eval_selected.csv'))[0]
    r['tasks'] = {s: task_rates(x) for s, x in rows.items()}
    r['eval_time'] = {s: float(x['time/eval_time']) for s, x in rows.items()}
    r['succ'] = dict(r['evals'])
    if r['sel_step'] not in r['succ']:
        r['succ'][r['sel_step']] = r['sel']
        r['tasks'][r['sel_step']] = task_rates(sel_row)
    r['best'] = max(r['succ'].values())
    tr = read_csv(os.path.join(d, 'train.csv'))
    # train.csv's last row (step 50k) is written before that step's evaluation, so its total_time contains only the
    # evaluations at earlier steps.
    last = int(float(tr[-1]['step'])) if tr else 0
    r['train_time'] = (float(tr[-1]['time/total_time']) - sum(t for s, t in r['eval_time'].items() if s < last)
                       if tr else float('nan'))
    return r


def grid_es(floor=0):
    def rule(r):
        cand = [s for s in FIXED if s >= floor and s in r['val'] and s in r['succ']]
        return min(cand, key=lambda s: r['val'][s])
    return rule


RULES = [('ES dense argmin (W1, current)', lambda r: r['sel_step'])]
RULES += [(f'fixed {s // 1000}k' if s >= 1000 else f'fixed {s}', (lambda s: lambda r: s)(s)) for s in FIXED]
RULES += [('ES over the 8 eval steps', grid_es(0)), ('ES over eval steps >= 5k', grid_es(5000)),
          ('ES over eval steps >= 10k', grid_es(10000))]


def fmt(m, h):
    return f'{m:6.2f} +- {h:5.2f}' if h == h else f'{m:6.2f}         '


def noise_floor(runs, draws=2000, seed=0):
    rng = random.Random(seed)
    floors = {}
    for r in runs:
        steps = sorted(r['tasks'])
        truth = {s: sum(r['tasks'][s]) / len(r['tasks'][s]) for s in steps}
        s_star = max(steps, key=lambda s: truth[s])
        tot = 0.0
        for _ in range(draws):
            sim = {s: 100 * sum(sum(rng.random() < p for _ in range(50)) / 50 for p in r['tasks'][s]) / len(r['tasks'][s])
                   for s in steps}
            tot += max(sim.values()) - sim[s_star]
        floors[r['name']] = tot / draws
    return floors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='exp/offlinerl-finetune')
    ap.add_argument('--group', default='s0')
    ap.add_argument('--out', default=None)
    ap.add_argument('--draws', type=int, default=2000)
    args = ap.parse_args()
    runs = [load(d) for d in sorted(glob.glob(os.path.join(args.root, args.group, '*_K_*')))
            if os.path.exists(os.path.join(d, 'eval_selected.csv'))]
    lines = []
    out = lines.append
    cells = sorted({(r['env'], r['cell']) for r in runs})
    out(f'G0 analysis: {len(runs)} runs, {len(cells)} cells ({args.root}/{args.group})\n')

    # 1. Rules: regret over cells (mean over backbones per cell, then t over cells) and over runs.
    out('1. Checkpoint-selection rules (pts). Regret = best evaluated - rule; success = mean over runs.')
    out(f'{"rule":32s} {"regret, cells (n=12)":>22s} {"regret, runs (n=36)":>21s} {"success":>8s} {"vs ES, runs":>17s} {"vs 50k, runs":>17s}')
    per_rule = {}
    for name, rule in RULES:
        succ = {r['name']: r['succ'][rule(r)] for r in runs}
        per_rule[name] = succ
    meets = []
    for name, _ in RULES:
        succ = per_rule[name]
        reg = {r['name']: r['best'] - succ[r['name']] for r in runs}
        cell_means = [statistics.mean(reg[r['name']] for r in runs if (r['env'], r['cell']) == c) for c in cells]
        mc, hc, _ = mean_ci(cell_means)
        mr, hr, _ = mean_ci(list(reg.values()))
        d_es = mean_ci([succ[k] - per_rule[RULES[0][0]][k] for k in succ])
        d_50 = mean_ci([succ[k] - per_rule['fixed 50k'][k] for k in succ])
        out(f'{name:32s} {fmt(mc, hc):>22s} {fmt(mr, hr):>21s} {statistics.mean(succ.values()):8.2f} '
            f'{fmt(d_es[0], d_es[1]):>17s} {fmt(d_50[0], d_50[1]):>17s}')
        if mc <= 2 and mc + hc <= 4:
            meets.append(name)
    out(f'   Rules meeting the cap criterion on cells (mean regret <= 2, 95% upper bound <= 4): {", ".join(meets) or "none"}')

    # 2. Noise floor of the regret.
    floors = noise_floor(runs, args.draws)
    cell_floor = [statistics.mean(floors[r['name']] for r in runs if (r['env'], r['cell']) == c) for c in cells]
    out('\n2. Noise floor: expected regret of a rule that always picks the truly best evaluated step (parametric '
        f'bootstrap, {args.draws} draws, 50 episodes per task, observed rates as truth)')
    out(f'   mean over cells {statistics.mean(cell_floor):.2f} pts (cells range {min(cell_floor):.2f}-{max(cell_floor):.2f}); '
        f'mean over runs {statistics.mean(floors.values()):.2f} pts')
    out('   This part of any rule\'s regret is evaluation noise in the best-evaluated reference, not a bad choice of step.')

    # 3. Held-out loss vs closed-loop success across the fixed steps, within each run.
    def ranks(xs):
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        rk = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            for k in range(i, j + 1):
                rk[order[k]] = (i + j) / 2
            i = j + 1
        return rk

    rhos = []
    for r in runs:
        ss = [s for s in FIXED if s in r['val'] and s in r['evals']]
        a, b = ranks([r['val'][s] for s in ss]), ranks([r['evals'][s] for s in ss])
        ma, mb = statistics.mean(a), statistics.mean(b)
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
        rhos.append(num / den if den else 0.0)
    m, h, n = mean_ci(rhos)
    out('\n3. Spearman rho between held-out loss and success over the 8 fixed steps, per run '
        '(negative = lower loss goes with higher success)')
    out(f'   mean {m:.2f} +- {h:.2f} (n = {n}); positive in {sum(x > 0 for x in rhos)}/{n} runs')
    for env in sorted({r['env'] for r in runs}):
        xs = [x for x, r in zip(rhos, runs) if r['env'] == env]
        out(f'   {env:13s} mean {statistics.mean(xs):5.2f} (n = {len(xs)})')
    sel_steps = sorted(r['sel_step'] for r in runs)
    out(f'   selected steps: median {statistics.median(sel_steps):.0f}, range {sel_steps[0]}-{sel_steps[-1]}; '
        f'held-out loss at 50k / at the selected step: median '
        f'{statistics.median(r["val"][50000] / r["val"][r["sel_step"]] for r in runs):.2f}x')

    # 4. K gap = id10k - source per env and backbone, under several rules.
    out('\n4. K gap = id10k - source (pts, mean +- 95% t half-width over backbones) under each rule')
    show = ['ES dense argmin (W1, current)', 'fixed 5k', 'fixed 10k', 'fixed 25k', 'fixed 50k', 'ES over eval steps >= 10k']
    out(f'{"env / source":28s} ' + ' '.join(f'{s[:15]:>17s}' for s in show))
    by = {(r['env'], r['cell'], r['bb']): r['name'] for r in runs}
    for env, srcs in SOURCES.items():
        for src in srcs:
            bbs = sorted(bb for (e, c, bb) in by if e == env and c == src and (env, 'id10k', bb) in by)
            if not bbs:
                continue
            cols = []
            for rule in show:
                gaps = [per_rule[rule][by[(env, 'id10k', bb)]] - per_rule[rule][by[(env, src, bb)]] for bb in bbs]
                cols.append(fmt(*mean_ci(gaps)[:2]))
            out(f'{env + " " + src + f" (n={len(bbs)})":28s} ' + ' '.join(f'{c:>17s}' for c in cols))

    # 5. Costs at 80 CPUs (S0 ran 6-8 runs at a time, 12 evaluation workers each).
    out('\n5. Costs (S0, 80 CPUs, 6-8 runs at a time, 12 workers per run)')
    per_env = {}
    for env in sorted({r['env'] for r in runs}):
        et = [t for r in runs if r['env'] == env for t in r['eval_time'].values()]
        tt = [r['train_time'] for r in runs if r['env'] == env]
        q = statistics.quantiles(et, n=4)
        per_env[env] = (statistics.median(et) / 60, statistics.median(tt) / 60)
        out(f'   {env:13s} one 250-episode evaluation: median {per_env[env][0]:5.1f} min '
            f'(IQR {q[0] / 60:.1f}-{q[2] / 60:.1f}); 50k training steps + validation: median {per_env[env][1]:5.1f} min')
    # k_rest (make_jobs_k_rest.sh): cube 9, scene 9, antmaze 16 runs; 50k steps; 2 evaluations (selected, final).
    k_rest = {'cubedouble': 9, 'sceneplay': 9, 'antmazelarge': 16}
    slot_min = sum(n * (per_env[e][1] + 2 * per_env[e][0]) for e, n in k_rest.items() if e in per_env)
    out(f'   Projection, k_rest (34 runs, 50k steps, 2 evaluations each, 6 at a time): about {slot_min / 6 / 60:.1f} h '
        f'(upper estimate: evaluation times measured with 6-8 runs evaluating at once)')
    out('   Wall time per run in the v2 queue (6 at a time), from logs/s0_rest_queue.log:')
    durs = {}
    if os.path.exists('logs/s0_rest_queue.log'):
        for line in open('logs/s0_rest_queue.log'):
            mm = re.search(r'done\s+(\S+) \((\d+) min\)', line)
            if mm:
                durs[mm[1]] = int(mm[2])
    for env in sorted({r['env'] for r in runs}):
        xs = [v for k, v in durs.items() if k.startswith(env)]
        if xs:
            out(f'   {env:13s} {statistics.median(xs):5.0f} min median over {len(xs)} runs (9 evaluations each)')

    text = '\n'.join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        open(args.out, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
