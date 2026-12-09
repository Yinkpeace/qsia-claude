"""G1 memo statistics (12-10): per-backbone D for E2 (BN, mask mean of m0/m1), the pooled E2 estimate over cube + scene
(n = 10, PLAN §3), D_PL, and the S5 HIQL vs QSIA D per family (m0). Dev backbones 0-4, protocol checkpoint 50k.
  python experiments/g1/g1_stats.py > results/g1_stats.txt
p(D>0): one-sided paired t and exact sign-flip; p(D>5): one-sided t against 5. Env fixed effect: residual sd within env, df 8.
"""
import itertools
import os
import sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w5c'))
from readout_bias import ROOT, one, success
from readout_s2more import run as run_s2

def v(short, arm, cell, mask):
    return [success(run_s2(short, arm, cell, mask, b)) for b in range(5)]

def mm(short, arm, cell):
    a, b = v(short, arm, cell, 0), v(short, arm, cell, 1)
    return np.array([(x + y) / 2 for x, y in zip(a, b)])

def signflip(d, alt=0.0):
    d = np.asarray(d) - alt
    obs = d.mean(); n = len(d); cnt = 0; tot = 0
    for s in itertools.product([1, -1], repeat=n):
        tot += 1; cnt += (np.array(s) * np.abs(d)).mean() >= obs - 1e-12
    return cnt / tot

def summ(name, d):
    d = np.asarray(d, float); n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    t0 = stats.t.sf(d.mean() / se, n - 1)
    t5 = stats.t.sf((d.mean() - 5) / se, n - 1)
    print(f'{name:34s} n={n} mean {d.mean():6.2f} sd {d.std(ddof=1):5.2f} 95%CI [{d.mean()-stats.t.ppf(.975,n-1)*se:6.2f},{d.mean()+stats.t.ppf(.975,n-1)*se:6.2f}] '
          f'p(D>0) t {t0:.4f} flip {signflip(d):.4f} | p(D>5) t {t5:.3f} | pos {np.sum(d>0)}/{n}')

D = {}
for short in ('cubedouble', 'sceneplay'):
    Ki, Ks = mm(short, 'K', 'id10k'), mm(short, 'K', 'noisy10k')
    Ei, Es = mm(short, 'E', 'id10k'), mm(short, 'E', 'noisy10k')
    Pi, Ps = mm(short, 'PL', 'id10k'), mm(short, 'PL', 'noisy10k')
    D[short] = (Ki - Ks) - (Ei - Es)
    D[short + 'PL'] = (Ki - Ks) - (Pi - Ps)
    print(short, 'per-bb D', np.round(D[short], 1), ' D_PL', np.round(D[short + 'PL'], 1))
    summ(f'{short} E2 D (mask mean)', D[short])
    summ(f'{short} D_PL (mask mean)', D[short + 'PL'])
    summ(f'{short} K gap', Ki - Ks)
    summ(f'{short} E_in - K_in', Ei - Ki)
pool = np.concatenate([D['cubedouble'], D['sceneplay']])
summ('POOLED E2 (n=10)', pool)
# env fixed effect: residual sd within env, df 8
res = np.concatenate([D['cubedouble'] - D['cubedouble'].mean(), D['sceneplay'] - D['sceneplay'].mean()])
se = np.sqrt((res ** 2).sum() / 8) / np.sqrt(10)
print(f'pooled with env FE: mean {pool.mean():.2f} se {se:.2f} t {pool.mean()/se:.2f} p {stats.t.sf(pool.mean()/se, 8):.4f}; within-env sd {np.sqrt((res**2).sum()/8):.2f}')
poolpl = np.concatenate([D['cubedoublePL'], D['sceneplayPL']])
summ('POOLED D_PL (n=10)', poolpl)

# HIQL and QSIA D per family, m0
def r(group, short, arm, cell, b):
    return success(one(f'{ROOT}/{group}/{short}_{arm}_{cell}_m0_sd{b}'))
def kref(short, cell, b):
    for g in ('s0', 'k_rest'):
        x = r(g, short, 'K', cell, b)
        if x is not None: return x
print()
for short, src, eg in (('cubedouble', 'noisy10k', 's2_e'), ('sceneplay', 'noisy10k', 's2_e'), ('antmazelarge', 'explore10k', 's4_e')):
    hk = np.array([[r('s5_hiql', short, 'HK', c, b) for b in range(5)] for c in ('id10k', src)], float)
    he = np.array([[r('s5_hiql', short, 'HE', c, b) for b in range(5)] for c in ('id10k', src)], float)
    k = np.array([[kref(short, c, b) for b in range(5)] for c in ('id10k', src)], float)
    e = np.array([[r(eg, short, 'E', c, b) for b in range(5)] for c in ('id10k', src)], float)
    dh = (hk[0] - hk[1]) - (he[0] - he[1]); dq = (k[0] - k[1]) - (e[0] - e[1])
    summ(f'{short} HIQL D ({src})', dh)
    summ(f'{short} QSIA D m0 ({src})', dq)
    if short == 'antmazelarge':
        p = np.array([[r('s4_pl', short, 'PL', c, b) for b in range(5)] for c in ('id10k', src)], float)
        summ(f'{short} QSIA D_PL ({src})', (k[0] - k[1]) - (p[0] - p[1]))
        print('antmaze K', k.mean(1), 'E', e.mean(1), 'PL', p.mean(1), 'HK', hk.mean(1), 'HE', he.mean(1))
