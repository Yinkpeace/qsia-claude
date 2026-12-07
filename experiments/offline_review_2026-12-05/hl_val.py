import csv, glob, os
root = '/home/admin1/Documents/qsia-claude/exp/offlinerl-finetune'
keys = ['validation/high_value/value_loss', 'validation/high_critic/critic_loss', 'validation/high_actor/actor_loss',
        'training/high_value/value_loss', 'training/high_critic/critic_loss']
pats = sorted(glob.glob(f'{root}/gate0_mixed/*/train.csv')) + sorted(glob.glob(f'{root}/gate0_joint/*n100000*sd0*/train.csv'))[:2] \
     + sorted(glob.glob(f'{root}/gate0_lowlevel/antmaze*n100000_random_m0_sd0/train.csv'))
for f in pats:
    rows = [r for r in csv.DictReader(open(f)) if r.get('step')]
    if not rows: continue
    first, last = rows[0], rows[-1]
    name = f.split('/')[-3] + '/' + f.split('/')[-2]
    def g(r, k):
        v = r.get(k); return f'{float(v):.4f}' if v not in (None, '') else '   -  '
    print(name[:70].ljust(70), f"step {int(float(first['step']))}->{int(float(last['step']))}")
    for k in keys:
        print('    ', k.ljust(36), g(first, k), '->', g(last, k))
