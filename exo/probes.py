"""Linear leakage probes for latent intentions (experiment E0).

For a trained agent with 'intention_rep' (z = intention(s_t, s_{t+k})) and 'state_rep' (psi(s_t)),
fit ridge-regression probes on held-out transitions from the labeled split and report test R^2:

  z   -> a_t                 action information kept by the intention (higher is better)
  z   -> e_t                 current noise in the intention
  z   -> e_{t+k}             noise at the subgoal
  z   -> innov               part of e_{t+k} NOT predictable from e_t (the exogenous innovation).
                             This is the leakage measure that matters: a good intention should not
                             encode how the noise happened to evolve.
  inp -> innov               same target from the raw inputs [s_t, s_{t+k}]: how much leakage is
                             available to the encoder at all (reference ceiling)
  z   -> innov_exo           innovation after also removing what the actions a_t..a_{t+k-1} explain.
                             Equals innov for markov/iid noise; for 'actdriven' it is the only clean
                             leakage measure (z legitimately encodes the agent's own actions).
  psi -> e_t, psi -> state   noise / true state in the state representation
  z   -> innov1              one-step innovation u_{t+1} = e_{t+1} - E[e_{t+1} | e_t]: the only part of
                             the subgoal noise that helps QSIA's one-step dynamics loss (stage 2 / B)
  bound_innov1               AR(1) bound on the fraction of u_{t+1} that the subgoal noise e_{t+k} can
                             explain: mean_d rho^(2(k-1)) (1 - rho^2) / (1 - rho^(2k)), rho fitted per dim
                             (meaningful for iid / markov; not for actdriven)
  ctrl -> e_t, ctrl -> state controllable encoder phi of QSIA-C (only if the agent has 'ctrl_rep')

Works for QSIA, QSIA-C, GCLAOM and HIQL-GCLAOM (all define 'intention_rep' and 'state_rep'; agents
with an `intention(s, g)` method, e.g. QSIA-C, are probed through it).
"""

import numpy as np


def _batched(fn, *arrays, bs=8192):
    n = len(arrays[0])
    out = [np.asarray(fn(*[a[i : i + bs] for a in arrays])) for i in range(0, n, bs)]
    return np.concatenate(out, axis=0)


def ridge_r2(X, Y, rng, lam=1e-3, train_frac=0.8):
    """Test R^2 (averaged over target dims) of a ridge probe X -> Y."""
    X = np.asarray(X, np.float64).reshape(len(X), -1)
    Y = np.asarray(Y, np.float64).reshape(len(Y), -1)
    n = len(X)
    perm = rng.permutation(n)
    ntr = int(train_frac * n)
    tr, te = perm[:ntr], perm[ntr:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xs = (X - mu) / sd
    Xs = np.concatenate([Xs, np.ones((n, 1))], axis=1)
    A = Xs[tr].T @ Xs[tr] + lam * ntr * np.eye(Xs.shape[1])
    B = np.linalg.solve(A, Xs[tr].T @ Y[tr])
    pred = Xs[te] @ B
    sst = ((Y[te] - Y[te].mean(0)) ** 2).sum(0)
    sse = ((Y[te] - pred) ** 2).sum(0)
    # Skip (near-)constant target dims: their R^2 is dominated by numerical noise (e.g. a fixed joint in
    # cube-double gives R^2 ~ -27 and drags the mean below zero). E0's psi_to_state predates this fix.
    sd_te = Y[te].std(0)
    keep = (sst > 1e-10) & (sd_te > 1e-3 * max(float(sd_te.max()), 1e-12))
    return float(np.mean(1.0 - sse[keep] / sst[keep])) if keep.any() else float('nan')


def run_probes(agent, dataset, subgoal_steps, obs_dim, num_samples=50000, seed=0):
    """dataset: utils.datasets.Dataset (raw, labeled split, with 'exo' if noisy). Returns a dict."""
    rng = np.random.default_rng(seed)
    obs = np.asarray(dataset['observations'])
    acts = np.asarray(dataset['actions'])
    term_locs = dataset.terminal_locs
    n = len(obs)

    idx = np.sort(rng.choice(n, size=min(num_samples, n), replace=False))
    ends = term_locs[np.searchsorted(term_locs, idx)]
    sub = np.minimum(idx + subgoal_steps, ends)

    intention_fn = agent.intention if hasattr(agent, 'intention') else agent.network.select('intention_rep')
    z = _batched(intention_fn, obs[idx], obs[sub])
    psi = _batched(agent.network.select('state_rep'), obs[idx])
    has_ctrl = 'modules_ctrl_rep' in agent.network.params
    ctrl = _batched(agent.network.select('ctrl_rep'), obs[idx]) if has_ctrl else None

    if 'true_obs' in dataset:
        true_state = np.asarray(dataset['true_obs'])[idx]
    else:
        true_state = obs[idx, :obs_dim]

    res = dict(n_samples=int(len(idx)), z_dim=int(z.shape[-1]), subgoal_steps=int(subgoal_steps))
    res['z_to_action'] = ridge_r2(z, acts[idx], rng)
    res['psi_to_state'] = ridge_r2(psi, true_state, rng)
    if has_ctrl:
        res['ctrl_to_state'] = ridge_r2(ctrl, true_state, rng)
        res['ctrl_to_action'] = ridge_r2(ctrl, acts[idx], rng)

    if 'exo' in dataset:
        exo = np.asarray(dataset['exo'])
        e_t, e_k = exo[idx], exo[sub]
        # Innovation: residual of a linear regression of e_{t+k} on e_t (fit on the same samples).
        X = np.concatenate([e_t, np.ones((len(e_t), 1))], axis=1)
        coef, *_ = np.linalg.lstsq(X, e_k, rcond=None)
        innov = e_k - X @ coef
        inputs = np.concatenate([obs[idx], obs[sub]], axis=1)

        # Exogenous-only innovation: also remove what the agent's own actions a_t..a_{t+k-1} explain.
        # For action-driven noise this separates true leakage from legitimate action information.
        steps = np.arange(subgoal_steps)
        act_idx = np.minimum(idx[:, None] + steps[None, :], np.maximum(sub - 1, idx)[:, None])
        in_window = (idx[:, None] + steps[None, :]) < sub[:, None]
        act_seq = (acts[act_idx] * in_window[..., None]).reshape(len(idx), -1)
        Xa = np.concatenate([e_t, act_seq, np.ones((len(e_t), 1))], axis=1)
        coef_a, *_ = np.linalg.lstsq(Xa, e_k, rcond=None)
        innov_exo = e_k - Xa @ coef_a

        res['z_to_exo_t'] = ridge_r2(z, e_t, rng)
        res['z_to_exo_tk'] = ridge_r2(z, e_k, rng)
        res['z_to_exo_innov'] = ridge_r2(z, innov, rng)
        res['inputs_to_exo_innov'] = ridge_r2(inputs, innov, rng)
        res['z_to_exo_innov_exo'] = ridge_r2(z, innov_exo, rng)
        res['inputs_to_exo_innov_exo'] = ridge_r2(inputs, innov_exo, rng)
        res['actions_explain_innov'] = ridge_r2(act_seq, innov, rng)
        res['psi_to_exo_t'] = ridge_r2(psi, e_t, rng)
        if has_ctrl:
            res['ctrl_to_exo_t'] = ridge_r2(ctrl, e_t, rng)

        # One-step innovation (what the one-step dynamics loss can gain from leaking) and its AR(1) bound.
        nxt = np.minimum(idx + 1, ends)
        e_1 = exo[nxt]
        X1 = np.concatenate([e_t, np.ones((len(e_t), 1))], axis=1)
        c1, *_ = np.linalg.lstsq(X1, e_1, rcond=None)
        innov1 = e_1 - X1 @ c1
        valid = nxt > idx
        res['z_to_exo_innov1'] = ridge_r2(z[valid], innov1[valid], rng)
        res['inputs_to_exo_innov1'] = ridge_r2(inputs[valid], innov1[valid], rng)
        rho = np.clip(np.array([np.corrcoef(e_t[valid, d], e_1[valid, d])[0, 1] for d in range(e_t.shape[1])]), 0.0, 0.999)
        k = int(subgoal_steps)
        res['rho_hat'] = float(rho.mean())
        res['bound_innov1'] = float(np.mean(rho ** (2 * (k - 1)) * (1 - rho ** 2) / (1 - rho ** (2 * k))))
        ceiling = res['inputs_to_exo_innov']
        res['leakage_ratio'] = float(res['z_to_exo_innov'] / ceiling) if ceiling > 1e-6 else float('nan')
    return res
