"""Shared pieces of the W5b coverage metrics (experiments/w5b/COVERAGE_DESIGN.md).

cov(S) = fraction of target points x with d(x, S) <= r, where d is the nearest-neighbour distance in standardised
features and r is the 95th percentile over the target of d(x, I) for an in-domain reference label set I.
Torch only (no JAX), so the same file serves the qsia env and the cross-benchmark env (qsia-ext)."""
import numpy as np
import torch

Q = 0.95


def target_standardiser(*arrays):
    """Per-dim mean/sd over the target domain (no labels); dims with sd < 1e-6 are dropped. Returns f(x) -> z."""
    x = np.concatenate([np.asarray(a, np.float64) for a in arrays])
    mu, sd = x.mean(0), x.std(0)
    keep = sd >= 1e-6

    def f(a):
        return ((np.asarray(a, np.float64)[:, keep] - mu[keep]) / sd[keep]).astype(np.float32)

    f.n_kept, f.n_dropped = int(keep.sum()), int((~keep).sum())
    return f


def nn_dist(x, s, device=None, chunk=2048):
    """Euclidean distance from each row of x to its nearest row of s (exact, chunked)."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    S = torch.as_tensor(np.ascontiguousarray(s), device=device)
    s2 = (S * S).sum(1)
    out = np.empty(len(x), np.float32)
    for i in range(0, len(x), chunk):
        X = torch.as_tensor(np.ascontiguousarray(x[i:i + chunk]), device=device)
        # |x - s|^2 = |x|^2 + |s|^2 - 2 x.s, in float64 for the subtraction to stay non-negative and exact enough
        d2 = (X * X).sum(1, keepdim=True).double() + s2[None].double() - 2.0 * (X @ S.T).double()
        out[i:i + chunk] = d2.min(1).values.clamp_min(0).sqrt().float().cpu().numpy()
    return out


def subsample(a, n, rng):
    return a if len(a) <= n else a[np.sort(rng.choice(len(a), n, replace=False))]


def coverage(t, s, i, seed=0, device=None):
    """cov, median-distance ratio, and the pieces, for target t, source s, reference i (standardised arrays).
    S and I are subsampled to the same size first (np.random.default_rng(seed))."""
    n = min(len(s), len(i))
    rng = np.random.default_rng(seed)
    s, i = subsample(s, n, rng), subsample(i, n, rng)
    d_i, d_s = nn_dist(t, i, device), nn_dist(t, s, device)
    r = float(np.quantile(d_i, Q))
    return dict(cov=float((d_s <= r).mean()), cov_ref=float((d_i <= r).mean()), ratio=float(np.median(d_s) / np.median(d_i)),
                r=r, n=n, n_t=len(t), d50_s=float(np.median(d_s)), d50_i=float(np.median(d_i)))


def spearman(a, b):
    """Spearman rho with average ranks for ties (no scipy dependency)."""
    def rank(v):
        v = np.asarray(v, float)
        o = np.argsort(v, kind='mergesort')
        r = np.empty(len(v))
        r[o] = np.arange(len(v))
        for val in np.unique(v):
            m = v == val
            r[m] = r[m].mean()
        return r
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])
