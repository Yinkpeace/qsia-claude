import csv, glob, statistics as st
root = '/home/admin1/Documents/qsia-claude/checkpoints'
keys = ['validation/high_value/value_loss', 'training/high_value/value_loss',
        'validation/high_critic/critic_loss', 'training/high_critic/critic_loss',
        'validation/high_actor/actor_loss', 'training/high_actor/actor_loss',
        'validation/dynamics/dynamics_loss', 'training/dynamics/dynamics_loss']
for env in ('antmaze-large-navigate-v0', 'cube-double-play-v0', 'scene-play-v0'):
    runs = []
    for f in sorted(glob.glob(f'{root}/{env}__clean__qsia__sd*/train.csv')):
        rows = list(csv.DictReader(open(f)))
        runs.append({int(float(r['step'])): r for r in rows if r.get('step')})
    if not runs: print(env, 'no logs'); continue
    have = [k for k in keys if k in next(iter(runs[0].values()))]
    steps = [s for s in (10000, 50000, 100000, 200000, 300000, 500000, 700000, 900000) if all(s in r for r in runs)]
    print(f'\n{env} (n={len(runs)} backbones; mean over backbones)')
    print('metric'.ljust(38), ' '.join(f'{s//1000:>6}k' for s in steps), '  argmin')
    for k in have:
        vals = [st.mean(float(r[s][k]) for r in runs if r[s].get(k) not in (None, '')) for s in steps]
        allsteps = sorted(set.intersection(*[set(r) for r in runs]))
        curve = [(s, st.mean(float(r[s][k]) for r in runs if r[s].get(k) not in (None, ''))) for s in allsteps if all(r[s].get(k) not in (None,'') for r in runs)]
        amin = min(curve, key=lambda x: x[1])[0] if curve else -1
        print(k.ljust(38), ' '.join(f'{v:7.4f}' for v in vals), f'  {amin//1000}k')
