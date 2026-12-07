"""Share of the one-step exogenous change that the K-step subgoal reveals beyond the current observation:
   frac(K) = 1 - tr Var(x_{t+1} | x_t, x_{t+K}) / tr Var(x_{t+1} | x_t)   (QSIA's leakage incentive, Gaussian case).
Exact Gaussian conditioning from the lag covariances C(h) = Cov(x_{t+h}, x_t)."""
import numpy as np

def frac(C, K, d):
    # joint of (x_{t+1}; x_t, x_{t+K}); C(h) = Cov(x_{t+h}, x_t), C(-h) = C(h)^T
    Cm = lambda h: C(h) if h >= 0 else C(-h).T
    cond = [0, K]
    S_cc = np.block([[Cm(i - j) for j in cond] for i in cond])
    S_yc = np.hstack([Cm(1 - j) for j in cond])
    full = Cm(0) - S_yc @ np.linalg.solve(S_cc, S_yc.T)
    only = Cm(0) - Cm(1) @ np.linalg.solve(Cm(0), Cm(1).T)
    return 1 - np.trace(full) / np.trace(only)

rho = 0.95
# (a) scalar AR(1), the E0 'markov' preset: reversible
ar1 = lambda h: np.array([[rho ** h]])
# (b) 2-D Gaussian VAR(1) with rotation: x_{t+1} = rho R(th) x_t + w, Sigma = I.  Same |eigenvalues|, IRREVERSIBLE
th = 2 * np.pi / 20
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
A = rho * R
rot = lambda h: np.linalg.matrix_power(A, h)
current = A - A.T  # lag-1 cross-covariance asymmetry (Sigma = I): zero iff time-reversible
# (c) scalar Gaussian AR(2), poles rho*exp(+-i th): a damped oscillator seen through one coordinate.
#     Univariate stationary Gaussian => time-REVERSIBLE (Weiss 1975), but the observation hides its velocity.
p1, p2 = 2 * rho * np.cos(th), -rho ** 2
g = np.zeros(200); g[0] = 1.0; g[1] = p1 / (1 - p2)
for h in range(2, 200): g[h] = p1 * g[h - 1] + p2 * g[h - 2]
ar2 = lambda h: np.array([[g[h]]])

print(f"rotating VAR(1): ||lag-1 asymmetry|| = {np.linalg.norm(current):.2f} (nonzero -> probability current, irreversible)")
print(f"{'K':>3} {'f(K) formula':>12} {'AR(1) rev.':>11} {'rotating VAR(1) irrev.':>23} {'AR(2) rev., hidden velocity':>28}")
for K in (1, 3, 10, 25):
    f = rho ** (2 * (K - 1)) * (1 - rho ** 2) / (1 - rho ** (2 * K))
    print(f"{K:>3} {f:12.4f} {frac(ar1, K, 1):11.4f} {frac(rot, K, 2):23.4f} {frac(ar2, K, 1):28.4f}")
