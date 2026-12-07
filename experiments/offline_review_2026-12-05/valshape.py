import csv, glob, os, statistics as st
root = '/home/admin1/Documents/qsia-claude/exp/offlinerl-finetune'
def curve(path):
    out = {}
    for r in csv.DictReader(open(path)):
        v = r.get('validation/low_actor/actor_loss')
        if v not in (None, '') and r.get('step'): out[int(float(r['step']))] = float(v)
    return out
arms = {
 'cube clean 100k (lowlevel)':  f'{root}/gate0_lowlevel/cubedouble*_n100000_random_m0_sd*',
 'cube s0.2 100k (lowlevel)':   f'{root}/anoise/cubedouble_lowlevel_anoise0p2_n100000_random_m0_sd*',
 'scene clean 100k (lowlevel)': f'{root}/gate0_lowlevel/scene*_n100000_random_m0_sd*',
 'antmaze clean 100k (lowlevel)': f'{root}/gate0_lowlevel/antmaze*_n100000_random_m0_sd*',
 'antmaze clean 10k (lowlevel)':  f'{root}/gate0_lowlevel/antmaze*_n10000_random_m0_sd*',
 'antmaze joint 100k (gate0_joint)': f'{root}/gate0_joint/antmaze*_n100000_random_m0_sd*',
 'cube decoder-only 100k (gate0)': f'{root}/gate0/cubedouble*_n100000_random_m0_sd*',
}
show = [1000,2000,3000,5000,8000,10000,15000,20000,25000,35000,50000]
print('arm'.ljust(34), ' '.join(f'{s//1000:>5}k' for s in show))
for name, pat in arms.items():
    cs = [curve(os.path.join(d,'train.csv')) for d in sorted(glob.glob(pat)) if os.path.exists(os.path.join(d,'train.csv'))]
    cs = [c for c in cs if c]
    if not cs: print(name.ljust(34), 'none'); continue
    row = []
    for s in show:
        vals = [c[s] for c in cs if s in c]
        row.append(f'{st.mean(vals):6.3f}' if vals else '     -')
    print(f'{name} n={len(cs)}'.ljust(34), ' '.join(row))
