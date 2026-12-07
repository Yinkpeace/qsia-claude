"""Is the MG action identifiable from (s_t, s_t+1) within MG, and does a PH-trained IDM work on MG? (Lift, full state)"""
import sys
import h5py, numpy as np, torch, torch.nn as nn
R = sys.argv[1]
KEYS = ['robot0_joint_pos', 'robot0_joint_vel', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'robot0_gripper_qvel', 'object']
def load(f, sl=slice(None)):
    with h5py.File(R + f, 'r') as h:
        ks = sorted(h['data'].keys(), key=lambda s: int(s.split('_')[1]))[sl]
        out = []
        for k in ks:
            g = h['data'][k]
            o = np.concatenate([g['obs'][x][()] for x in KEYS], 1); e = np.concatenate([g['next_obs'][x][-1:] for x in KEYS], 1)
            out.append((np.concatenate([o, e]).astype(np.float32), g['actions'][()].astype(np.float32)))
    return out
def pairs(ds):
    X = np.concatenate([np.concatenate([S[:-1], S[1:] - S[:-1]], 1) for S, A in ds]); Y = np.concatenate([A for S, A in ds]); return X, Y
class MLP(nn.Module):
    def __init__(s, i, o, h=512):
        super().__init__(); L, d = [], i
        for _ in range(3): L += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]; d = h
        s.net = nn.Sequential(*L, nn.Linear(d, o))
    def forward(s, x): return s.net(x)
def train(X, Y, steps=8000):
    torch.manual_seed(0); mu, sd = X.mean(0), X.std(0); sd[sd < 1e-6] = 1
    T = lambda a: torch.tensor(a, device='cuda'); x, y = T((X - mu) / sd), T(Y)
    m = MLP(X.shape[1], 7).cuda(); opt = torch.optim.Adam(m.parameters(), 3e-4)
    for s in range(steps):
        i = torch.randint(0, len(x), (1024,), device='cuda'); l = ((m(x[i]) - y[i]) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
    return lambda Xq: m(T((Xq - mu) / sd)).detach().cpu().numpy()
def r2(P, Y):
    mse, v = ((P - Y) ** 2).mean(0), Y.var(0)
    return f'pos {1 - mse[:3].mean() / v[:3].mean():6.3f} rot {1 - mse[3:6].mean() / v[3:6].mean():6.3f} grip {1 - mse[6] / v[6]:6.3f}'
ph = load('lift/ph/low_dim_v15.hdf5'); mg = load('lift/mg/low_dim_sparse_v15.hdf5', slice(1200, 1500))  # late checkpoint
rng = np.random.default_rng(0)
ph_tr, ph_te = [ph[i] for i in range(150)], [ph[i] for i in range(150, 200)]
mg_tr, mg_te = [mg[i] for i in range(250)], [mg[i] for i in range(250, 300)]
f_ph = train(*pairs(ph_tr)); f_mg = train(*pairs(mg_tr)); f_both = train(*[np.concatenate(z) for z in zip(pairs(ph_tr), pairs(mg_tr))])
for name, f in (('IDM trained on PH', f_ph), ('IDM trained on MG-late', f_mg), ('IDM trained on PH+MG', f_both)):
    print(f'{name:24s} -> PH test: {r2(f(pairs(ph_te)[0]), pairs(ph_te)[1])} | MG test: {r2(f(pairs(mg_te)[0]), pairs(mg_te)[1])}')
X, Y = pairs(mg_tr); jv = X[:, 7:14]
print('joint-velocity magnitude |qd| mean: PH', np.abs(pairs(ph_tr)[0][:, 7:14]).mean().round(3), 'MG', np.abs(jv).mean().round(3))
