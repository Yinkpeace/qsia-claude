#!/usr/bin/env python
"""Collect run_deteval.sh outputs into results/deteval.csv and print a mean +- s.e. table per (env, labels, budget, mode)."""
import csv, glob, json, os, re, statistics as st, collections
rows = []
for f in sorted(glob.glob('exp/offlinerl-finetune/*/*/eval_*.json')):
    mode = os.path.basename(f)[5:-5]
    if mode not in ('stoch', 'noise0', 'mean16'):
        continue
    run = os.path.basename(os.path.dirname(f)); group = os.path.basename(os.path.dirname(os.path.dirname(f)))
    m = re.match(r'(\w+?)_lowlevel_(?:anoise(\w+?)_)?n(\d+)_random_m0_sd(\d)', run)
    if not m:
        continue
    env, sig, n, sd = m.groups()
    labels = f'sigma{sig.replace("p", ".")}' if sig else ('noisy_source' if group.startswith('ladder_') else 'clean')
    d = json.load(open(f))
    rows.append(dict(group=group, run=run, env=env, labels=labels, budget=int(n), seed=int(sd), mode=mode,
                     overall_success=d['overall_success']))
if not rows:
    raise SystemExit('no eval_<mode>.json files found')
os.makedirs('results', exist_ok=True)
with open('results/deteval.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f'{len(rows)} evaluations -> results/deteval.csv')
agg = collections.defaultdict(list)
for r in rows:
    agg[(r['env'], r['labels'], r['budget'], r['mode'])].append(r['overall_success'])
order = ['clean', 'sigma0.1', 'sigma0.2', 'sigma0.4', 'noisy_source']
for env in sorted({k[0] for k in agg}):
    print(f'\n{env}: mean +- s.e. over backbones (stoch / noise0 / mean16)')
    for lab in order:
        for n in (10000, 100000):
            cells = []
            for mode in ('stoch', 'noise0', 'mean16'):
                v = agg.get((env, lab, n, mode), [])
                cells.append(f'{st.mean(v):.3f}+-{(st.stdev(v) / len(v) ** .5 if len(v) > 1 else 0):.3f}(n{len(v)})' if v else '-')
            print(f'  {lab:13s} {n:>6}  ' + '  '.join(cells))
