import csv, glob, os, sys, statistics as st
root = '/home/admin1/Documents/qsia-claude/exp/offlinerl-finetune'
def curve(path):
    rows = list(csv.DictReader(open(path)))
    out = []
    for r in rows:
        v = r.get('validation/low_actor/actor_loss'); t = r.get('training/low_actor/actor_loss')
        if v not in (None, '') and r.get('step'):
            out.append((int(float(r['step'])), float(v), float(t) if t else float('nan')))
    return out
def succ(path):
    rows = list(csv.DictReader(open(path)))
    res = {}
    for r in rows:
        s = r.get('step'); m = r.get('evaluation/overall_success') or r.get('evaluation/success')
        if s and m not in (None, ''): res[int(float(s))] = float(m)
    return res
arms = {
 'cube clean 100k':  f'{root}/gate0_lowlevel/cubedouble*_n100000_random_m0_sd*',
 'cube s0.1 100k':   f'{root}/anoise/cubedouble_lowlevel_anoise0p1_n100000_random_m0_sd*',
 'cube s0.2 100k':   f'{root}/anoise/cubedouble_lowlevel_anoise0p2_n100000_random_m0_sd*',
 'cube s0.4 100k':   f'{root}/anoise/cubedouble_lowlevel_anoise0p4_n100000_random_m0_sd*',
 'cube noisy 100k':  f'{root}/ladder_cubedoublenoisyv0/*lowlevel*_n100000_random_m0_sd*',
 'cube clean 10k':   f'{root}/gate0_lowlevel/cubedouble*_n10000_random_m0_sd*',
 'cube s0.2 10k':    f'{root}/anoise/cubedouble_lowlevel_anoise0p2_n10000_random_m0_sd*',
 'scene clean 100k': f'{root}/gate0_lowlevel/scene*_n100000_random_m0_sd*',
 'scene s0.2 100k':  f'{root}/anoise/scene*_anoise0p2_n100000_random_m0_sd*',
 'scene noisy 100k': f'{root}/ladder_scenenoisyv0/*lowlevel*_n100000_random_m0_sd*',
}
print(f"{'arm':18s} n | val@1k  val_min(step)  val@25k val@50k | train@50k | succ@25k succ@50k")
for name, pat in arms.items():
    dirs = sorted(glob.glob(pat))
    if not dirs: print(name, 'no runs', pat); continue
    v1=[];vmin=[];smin=[];v25=[];v50=[];t50=[];s25=[];s50=[]
    for d in dirs:
        c = curve(os.path.join(d,'train.csv'))
        if not c: continue
        dd = {s:(v,t) for s,v,t in c}
        steps = sorted(dd)
        v1.append(dd[steps[0]][0])
        m = min(steps, key=lambda s: dd[s][0]); vmin.append(dd[m][0]); smin.append(m)
        v25.append(dd.get(25000,(float('nan'),))[0]); v50.append(dd[steps[-1]][0]); t50.append(dd[steps[-1]][1])
        sc = succ(os.path.join(d,'eval.csv')); s25.append(sc.get(25000,float('nan'))); s50.append(sc.get(max(sc) if sc else 0,float('nan')))
    f=lambda x: st.mean(x)
    print(f"{name:18s} {len(v1)} | {f(v1):.3f}  {f(vmin):.3f}({int(st.median(smin))//1000}k)  {f(v25):.3f}  {f(v50):.3f} | {f(t50):.3f} | {f(s25):.3f}  {f(s50):.3f}")
