"""Effects decoding (PLAN_2026-12-07.md, method E): a_t = IDM(e_t, e_t + F_e(psi(s_t), e_t, z)).

Effect readers (plan §4, "IDM input"): e(s) is the robot-effect part of the state observation.
  cube-*, scene-*, puzzle-*  dims 0-18: arm joint pos 6, joint vel 6, effector pos 3, effector yaw cos/sin 2,
                             gripper opening 1, gripper contact 1
  antmaze-*, humanoidmaze-*  obs[2:]: everything except the x-y position
  kitchen-*                  obs[0:18]: robot qpos 9 (arm 7, gripper fingers 2) + robot qvel 9 (W7, envs/kitchen.py)
  space='full'               the whole observation (E-full ablation)
  space='pos'                kitchen-* only: obs[0:9], robot joint positions (arm 7, fingers 2), no velocities
                             (dev variant, W7 DEV_E: the IDM cannot copy the current velocity into the action)
  space='vel'                kitchen-* only: obs[9:18], robot joint velocities (arm 7, fingers 2), no positions
                             (exploratory, after E3: an IDM that cannot key on the arm's configuration)
Pixel effects come with the pixel track.

Action slices used by every R2 readout: cube/scene/puzzle arm = action dims 0-3 (x, y, z, yaw), gripper = dim 4;
kitchen arm = joint velocities 0-6, gripper = finger velocities 7-8; the maze agents have no gripper, so 'arm' is
every action dim.

Models (one file each, applied with no other code than this module):
  IDM_h   (e_t, e_{t+h} - e_t)          -> a_t              trained on SOURCE labels (any labelling policy)
  F_e,h   (psi(s_t), e_t, z)            -> e_{t+h} - e_t    trained on TARGET action-free data, frozen backbone,
                                                            z = intention_rep(s_t, s_{min(t+k, end)}) as in training
An MLP (utils.networks.MLP: 3 x 512, GELU, LayerNorm) maps standardised inputs to standardised targets. The file keeps
the input and output statistics, so EffectModel(x) takes and returns raw units.
"""
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from utils.networks import MLP

HIDDEN = (512, 512, 512)
STD_FLOOR = 1e-3  # dims that barely move (e.g. a wrist joint with sd 0.001) must not dominate a standardised loss


def env_family(env_name):
    name = env_name.split('/')[-1]
    if name.startswith('visual-'):
        raise ValueError(f'{env_name}: pixel effects are not defined here (pixel track)')
    for fam in ('cube', 'scene', 'puzzle', 'antmaze', 'humanoidmaze', 'antsoccer', 'kitchen'):
        if name.startswith(fam):
            return fam
    raise ValueError(f'no effect reader for {env_name}')


def effect_dims(env_name, obs_dim, space='robot'):
    """Indices of the effect vector in the state observation."""
    if space == 'full':
        return np.arange(obs_dim)
    if space in ('pos', 'vel'):
        if env_family(env_name) != 'kitchen':
            raise ValueError(f"effect space {space!r} is defined for Kitchen only, not {env_name}")
        return np.arange(9) if space == 'pos' else np.arange(9, 18)
    if space != 'robot':
        raise ValueError(f'effect space {space!r}: use robot, full, pos or vel (E-psi takes psi from the backbone instead)')
    fam = env_family(env_name)
    if fam in ('cube', 'scene', 'puzzle'):
        return np.arange(19)
    if fam in ('antmaze', 'humanoidmaze'):
        return np.arange(2, obs_dim)
    if fam == 'kitchen':
        return np.arange(18)
    raise ValueError(f'no robot-effect reader for {env_name}')


def effect_groups(env_name, n_effect, space=None):
    """Position-like vs velocity dims of the robot effect vector (for F_e readouts: velocity deltas are accelerations)."""
    fam = env_family(env_name)
    if fam in ('cube', 'scene', 'puzzle'):
        return {'pos': np.r_[0:6, 12:19], 'vel': np.arange(6, 12)}
    if fam in ('antmaze', 'humanoidmaze'):  # obs[2:] = qpos[2:] (nv - 1 dims: free-joint quaternion) then qvel (nv)
        n_pos = (n_effect - 1) // 2
        return {'pos': np.arange(n_pos), 'vel': np.arange(n_pos, n_effect)}
    if fam == 'kitchen' and n_effect == 18:
        return {'arm_pos': np.arange(7), 'grip_pos': np.arange(7, 9), 'arm_vel': np.arange(9, 16),
                'grip_vel': np.arange(16, 18)}
    if fam == 'kitchen' and n_effect == 9 and space == 'vel':
        return {'arm_vel': np.arange(7), 'grip_vel': np.arange(7, 9)}
    if fam == 'kitchen' and n_effect == 9:  # space 'pos'
        return {'arm_pos': np.arange(7), 'grip_pos': np.arange(7, 9)}
    return {'all': np.arange(n_effect)}


def action_slices(env_name, action_dim):
    """Named action-dim groups for R2 readouts."""
    if env_family(env_name) in ('cube', 'scene', 'puzzle'):
        return {'arm': np.arange(4), 'gripper': np.array([4])}
    if env_family(env_name) == 'kitchen':
        return {'arm': np.arange(7), 'gripper': np.arange(7, 9)}
    return {'arm': np.arange(action_dim)}


def r2(pred, true, dims=None):
    """1 - mean squared error / mean variance over `dims` (the convention of experiments/crossbench)."""
    pred, true = np.asarray(pred), np.asarray(true)
    if dims is not None:
        pred, true = pred[:, dims], true[:, dims]
    return float(1.0 - ((pred - true) ** 2).mean() / true.var(0).mean())


def pair_rows(terminals, rows, h):
    """The rows t of `rows` whose t + h lies in the same trajectory (a trajectory ends at its terminal row)."""
    terminal_locs = np.nonzero(np.asarray(terminals) > 0)[0]
    rows = np.asarray(rows)
    end = terminal_locs[np.searchsorted(terminal_locs, rows)]
    return rows[rows + h <= end]


def goal_rows(terminals, rows, k):
    """min(t + k, end of t's trajectory): the low-actor goal of HGCDataset (and of utils.protocol)."""
    terminal_locs = np.nonzero(np.asarray(terminals) > 0)[0]
    rows = np.asarray(rows)
    return np.minimum(rows + k, terminal_locs[np.searchsorted(terminal_locs, rows)])


def stats(x):
    """Per-dim mean and std (floored at STD_FLOOR) as float32 NumPy; computed on the device for JAX inputs."""
    if isinstance(x, jax.Array):
        m = jnp.mean(x, 0)
        s = jnp.sqrt(jnp.mean((x - m) ** 2, 0))
        return np.asarray(m, np.float32), np.maximum(np.asarray(s, np.float32), STD_FLOOR)
    x = np.asarray(x, np.float64)
    return x.mean(0).astype(np.float32), np.maximum(x.std(0), STD_FLOOR).astype(np.float32)


class EffectModel:
    """A trained IDM or F_e head: callable on raw inputs (NumPy or JAX, batch first), jit-friendly."""

    def __init__(self, blob):
        self.blob = blob
        self.module = MLP(hidden_dims=(*blob['hidden_dims'], len(blob['out_mean'])), layer_norm=True)
        self.params = jax.tree_util.tree_map(jnp.asarray, blob['params'])
        self.in_mean, self.in_std = jnp.asarray(blob['in_mean']), jnp.asarray(blob['in_std'])
        self.out_mean, self.out_std = jnp.asarray(blob['out_mean']), jnp.asarray(blob['out_std'])
        self.kind, self.h = blob['kind'], int(blob['h'])

    def __call__(self, x):
        y = self.module.apply({'params': self.params}, (x - self.in_mean) / self.in_std)
        return y * self.out_std + self.out_mean

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            return cls(pickle.load(f))

    # Input builders, so callers never assemble the vectors by hand.
    @staticmethod
    def idm_input(e_t, e_next):
        return jnp.concatenate([e_t, e_next - e_t], -1)

    @staticmethod
    def fe_input(psi, e_t, z):
        return jnp.concatenate([psi, e_t, z], -1)


def save_blob(path, blob):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(blob, f)
    os.replace(tmp, path)


def batched(fn, *arrays, batch=65536, host=True):
    """Apply a (jitted) function to row batches of equal-length arrays; a NumPy array, or a device array (host=False)."""
    n = len(arrays[0])
    out = [fn(*(a[i:i + batch] for a in arrays)) for i in range(0, n, batch)]
    return np.concatenate([np.asarray(o) for o in out]) if host else jnp.concatenate(out)


def fit_mlp(x_tr, y_tr, x_sel, y_sel, *, seed, steps, eval_every, batch_size=1024, lr=3e-4, hidden=HIDDEN,
            in_norm=None, log=print, noise=None):
    """MSE regression on standardised inputs and targets, keeping the checkpoint with the lowest selection loss.

    Inputs may be NumPy or JAX arrays; standardisation happens on the device. x_sel/y_sel is the selection set (held-out source labels for an IDM, target val for F_e). The selection loss is the
    standardised MSE averaged over output dims. in_norm: (mean, std) for the inputs (default: from x_tr).
    noise (A7 only; default None leaves the fit unchanged): dict(pool=(P, d) raw-unit vectors, cols=(c0, c1), scale=c):
    each training batch adds c * pool[j] (j uniform per row, whole vectors) to input columns c0:c1. The caller adds its
    own fixed draw to x_sel.
    Returns a blob with params, statistics and the selection curve (kind/h/meta are added by the caller).
    """
    if noise is not None:
        return _fit_mlp_noisy(x_tr, y_tr, x_sel, y_sel, seed=seed, steps=steps, eval_every=eval_every,
                              batch_size=batch_size, lr=lr, hidden=hidden, in_norm=in_norm, log=log, noise=noise)
    t0 = time.time()
    in_mean, in_std = in_norm if in_norm is not None else stats(x_tr)
    out_mean, out_std = stats(y_tr)
    norm = lambda a, m, s: (jnp.asarray(a, jnp.float32) - jnp.asarray(m)) / jnp.asarray(s)  # on the device
    xt, yt = norm(x_tr, in_mean, in_std), norm(y_tr, out_mean, out_std)
    xs, ys = norm(x_sel, in_mean, in_std), norm(y_sel, out_mean, out_std)
    module = MLP(hidden_dims=(*hidden, yt.shape[1]), layer_norm=True)
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = module.init(init_key, xt[:1])['params']
    tx = optax.adam(lr)
    opt_state = tx.init(params)
    n = xt.shape[0]
    bs = min(batch_size, n)

    def loss_fn(p, x, y):
        return jnp.mean((module.apply({'params': p}, x) - y) ** 2)

    @jax.jit
    def train_chunk(params, opt_state, key, xt, yt):  # data as arguments: closed-over arrays become HLO constants
        def body(_, carry):
            params, opt_state, key = carry
            key, k = jax.random.split(key)
            idx = jax.random.randint(k, (bs,), 0, n)
            grads = jax.grad(loss_fn)(params, xt[idx], yt[idx])
            updates, opt_state = tx.update(grads, opt_state, params)
            return optax.apply_updates(params, updates), opt_state, key
        return jax.lax.fori_loop(0, eval_every, body, (params, opt_state, key))

    @jax.jit
    def sel_sum(params, x, y):
        return jnp.sum(jnp.mean((module.apply({'params': params}, x) - y) ** 2, axis=1))

    def sel_loss(params):
        tot = sum(float(sel_sum(params, xs[i:i + 65536], ys[i:i + 65536])) for i in range(0, xs.shape[0], 65536))
        return tot / xs.shape[0]

    best = dict(loss=np.inf, step=None, params=None)
    curve = []
    for step in range(eval_every, steps + 1, eval_every):
        params, opt_state, key = train_chunk(params, opt_state, key, xt, yt)
        loss = sel_loss(params)
        curve.append((step, loss))
        if loss < best['loss']:
            best = dict(loss=loss, step=step, params=jax.device_get(params))
    final_loss = curve[-1][1]
    log(f'    fit: {n} train rows, {xs.shape[0]} selection rows; selected step {best["step"]} (loss {best["loss"]:.4f}, '
        f'final {final_loss:.4f}) in {time.time() - t0:.0f}s')
    return dict(params=best['params'], hidden_dims=tuple(hidden), in_mean=in_mean, in_std=in_std, out_mean=out_mean,
                out_std=out_std, selected_step=best['step'], selected_loss=best['loss'], final_step=steps,
                final_loss=final_loss, curve=curve, n_train=int(n), n_selection=int(xs.shape[0]), seed=int(seed),
                fit_seconds=time.time() - t0)


def _fit_mlp_noisy(x_tr, y_tr, x_sel, y_sel, *, seed, steps, eval_every, batch_size, lr, hidden, in_norm, log, noise):
    """fit_mlp with per-batch input noise (A7, PLAN §4): see fit_mlp's `noise`. A separate path, so the default fit is
    untouched."""
    t0 = time.time()
    in_mean, in_std = in_norm if in_norm is not None else stats(x_tr)
    out_mean, out_std = stats(y_tr)
    norm = lambda a, m, s: (jnp.asarray(a, jnp.float32) - jnp.asarray(m)) / jnp.asarray(s)
    xt, yt = norm(x_tr, in_mean, in_std), norm(y_tr, out_mean, out_std)
    xs, ys = norm(x_sel, in_mean, in_std), norm(y_sel, out_mean, out_std)
    c0, c1 = noise['cols']
    pool = jnp.asarray(noise['pool'], jnp.float32) * float(noise['scale']) / jnp.asarray(in_std[c0:c1])  # standardised
    assert pool.shape[1] == c1 - c0
    module = MLP(hidden_dims=(*hidden, yt.shape[1]), layer_norm=True)
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = module.init(init_key, xt[:1])['params']
    tx = optax.adam(lr)
    opt_state = tx.init(params)
    n, n_pool = xt.shape[0], pool.shape[0]
    bs = min(batch_size, n)

    def loss_fn(p, x, y):
        return jnp.mean((module.apply({'params': p}, x) - y) ** 2)

    @jax.jit
    def train_chunk(params, opt_state, key, xt, yt, pool):
        def body(_, carry):
            params, opt_state, key = carry
            key, k, kn = jax.random.split(key, 3)
            idx = jax.random.randint(k, (bs,), 0, n)
            j = jax.random.randint(kn, (bs,), 0, n_pool)
            xb = xt[idx].at[:, c0:c1].add(pool[j])
            grads = jax.grad(loss_fn)(params, xb, yt[idx])
            updates, opt_state = tx.update(grads, opt_state, params)
            return optax.apply_updates(params, updates), opt_state, key
        return jax.lax.fori_loop(0, eval_every, body, (params, opt_state, key))

    @jax.jit
    def sel_sum(params, x, y):
        return jnp.sum(jnp.mean((module.apply({'params': params}, x) - y) ** 2, axis=1))

    def sel_loss(params):
        tot = sum(float(sel_sum(params, xs[i:i + 65536], ys[i:i + 65536])) for i in range(0, xs.shape[0], 65536))
        return tot / xs.shape[0]

    best = dict(loss=np.inf, step=None, params=None)
    curve = []
    for step in range(eval_every, steps + 1, eval_every):
        params, opt_state, key = train_chunk(params, opt_state, key, xt, yt, pool)
        loss = sel_loss(params)
        curve.append((step, loss))
        if loss < best['loss']:
            best = dict(loss=loss, step=step, params=jax.device_get(params))
    final_loss = curve[-1][1]
    log(f'    fit (input noise x{noise["scale"]} on cols {c0}:{c1}, pool {n_pool}): {n} train rows, {xs.shape[0]} '
        f'selection rows; selected step {best["step"]} (loss {best["loss"]:.4f}, final {final_loss:.4f}) '
        f'in {time.time() - t0:.0f}s')
    return dict(params=best['params'], hidden_dims=tuple(hidden), in_mean=in_mean, in_std=in_std, out_mean=out_mean,
                out_std=out_std, selected_step=best['step'], selected_loss=best['loss'], final_step=steps,
                final_loss=final_loss, curve=curve, n_train=int(n), n_selection=int(xs.shape[0]), seed=int(seed),
                fit_seconds=time.time() - t0, input_noise=dict(scale=float(noise['scale']), cols=[int(c0), int(c1)],
                                                                pool_size=int(n_pool)))


# ------------------------------------------------------------------------------------------- QSIA-PL (W3, 12-09)
def pseudo_label(env_name, observations, terminals, idm_blob, batch=65536):
    """Label an action-free split with a source-trained effect IDM: a_t = clip(IDM(e_t, e_{t+1}), -1, 1).

    The same IDM file (and so the same gripper treatment, plain IDM) as QSIA-E. Rows whose t + 1 leaves the
    trajectory (the terminal rows) get no label (valid 0). The caller passes observations and terminals only, so a
    split's stored actions are never read. Returns (actions float32 (n, action_dim), valids float32 (n,), info).
    """
    if idm_blob['kind'] != 'idm' or int(idm_blob['h']) != 1:
        raise ValueError(f'pseudo-labels need a one-step IDM, got kind={idm_blob["kind"]} h={idm_blob["h"]}')
    t0 = time.time()
    obs = np.asarray(observations, np.float32)
    dims = effect_dims(env_name, obs.shape[1], idm_blob.get('space', 'robot'))
    if tuple(int(d) for d in dims) != tuple(int(d) for d in idm_blob['effect_dims']):
        raise ValueError(f'IDM effect dims {idm_blob["effect_dims"]} differ from the reader for {env_name}')
    model = EffectModel(idm_blob)
    rows = pair_rows(terminals, np.arange(len(obs)), 1)
    e = obs[:, dims]
    fn = jax.jit(lambda e_t, e_next: jnp.clip(model(EffectModel.idm_input(e_t, e_next)), -1.0, 1.0))
    pred = np.asarray(batched(fn, e[rows], e[rows + 1], batch=batch), np.float32)
    actions = np.zeros((len(obs), pred.shape[1]), np.float32)
    actions[rows] = pred
    valids = np.zeros(len(obs), np.float32)
    valids[rows] = 1.0
    info = dict(n_rows=int(len(obs)), n_pseudo=int(len(rows)), label_seconds=time.time() - t0,
                pseudo_abs_mean=[float(v) for v in np.abs(pred).mean(0)],
                pseudo_clip_frac=float((np.abs(pred) >= 1.0 - 1e-6).mean()))
    return actions, valids, info


def pl_dataset(source, env_name, target_path, idm_blob, mode):
    """Training fields for QSIA-PL: the label file's rows first, then the pseudo-labelled target split.

    Keeping the source rows first leaves their indices, trajectories and held-out split (utils.protocol) unchanged, so
    the held-out loss on true source labels is the same as K's. mode 'union' (SS-ORL style): the source's labelled
    training rows keep their true actions, the target rows get pseudo-labels, and batches draw uniformly from both.
    mode 'pseudo' (VPT style): only the target rows train (source valids 0); the source rows stay for the held-out
    loss. Only observations and terminals of the target are loaded.
    """
    if mode not in ('union', 'pseudo'):
        raise ValueError(f'pl mode {mode!r}: union or pseudo')
    with np.load(target_path) as d:
        t_obs = np.asarray(d['observations'], np.float32)
        t_term = np.asarray(d['terminals'], np.float32)
    acts, t_valids, info = pseudo_label(env_name, t_obs, t_term, idm_blob)
    s_term = np.asarray(source['terminals'], np.float32)
    if s_term[-1] <= 0 or t_term[-1] <= 0:
        raise ValueError('source and target must each end with a terminal row')
    n_src = len(s_term)
    s_valids = np.asarray(source['valids'], np.float32) if 'valids' in source else np.ones(n_src, np.float32)
    if mode == 'pseudo':
        s_valids = np.zeros_like(s_valids)
    fields = dict(observations=np.concatenate([np.asarray(source['observations'], np.float32), t_obs]),
                  actions=np.concatenate([np.asarray(source['actions'], np.float32), acts]),
                  terminals=np.concatenate([s_term, t_term]),
                  valids=np.concatenate([s_valids, t_valids]))
    info.update(mode=mode, target=os.path.basename(target_path), n_source_rows=int(n_src),
                n_true_train=int(s_valids.sum()), pseudo_share=float(t_valids.sum() / max(fields['valids'].sum(), 1)))
    return fields, info


# ----------------------------------------------------------------------------------------------- backbone access
def backbone_config(backbone_dir):
    """Config of a pretrained backbone (its flags.json; QSIA or HIQL by agent_name), with the low level enabled
    (pretrain=False)."""
    import importlib
    import json

    with open(os.path.join(backbone_dir, 'flags.json')) as f:
        saved = json.load(f)['agent']
    name = saved.get('agent_name', 'qsia')
    if name not in ('qsia', 'hiql'):
        raise ValueError(f'{backbone_dir}: backbone agent {name!r} (qsia or hiql)')
    config = importlib.import_module(f'agents.{name}').get_config()
    for k, v in saved.items():
        if k in config and k not in ('pretrain', 'action_dim', 'goal_dim') and v is not None:
            config[k] = tuple(v) if isinstance(v, list) else v
    config['pretrain'] = False
    return config


def example_batch(example_obs, action_dim):
    """The minimal batch QSIAAgent.create needs (observations, actions, high_actor_goals)."""
    o = np.asarray(example_obs[:1], np.float32)
    return dict(observations=o, actions=np.zeros((1, action_dim), np.float32), high_actor_goals=o)


def restore_backbone(backbone_dir, example_obs, action_dim, epoch=900000, config=None):
    """Restore a frozen backbone (params_<epoch>.pkl) as a QSIAAgent or HIQLAgent (by the config's agent_name; the
    low level, absent from an action-free checkpoint, is freshly initialised)."""
    from agents import agents
    from utils.flax_utils import restore_agent

    config = config if config is not None else backbone_config(backbone_dir)
    agent = agents[config['agent_name']].create(0, example_batch(example_obs, action_dim), config)
    return restore_agent(agent, backbone_dir, epoch)


def load_backbone(backbone_dir, example_obs, action_dim, epoch=900000, k_modules=None):
    """Backbone (QSIA) or HIQLBackbone, by the backbone's agent_name."""
    name = backbone_config(backbone_dir)['agent_name']
    cls = HIQLBackbone if name == 'hiql' else Backbone
    return cls(backbone_dir, example_obs, action_dim, epoch=epoch, k_modules=k_modules)


class Backbone:
    """Frozen QSIA backbone (plus, optionally, a fine-tuned K checkpoint's modules): batched psi, z, planner and K.

    plan() and k_actions() reproduce QSIAAgent.sample_actions for a batch: the planner draws num_samples subgoals from
    high_actor_flow and keeps the one high_critic rates best; z = intention_rep(s, subgoal); K integrates
    low_actor_flow(z) from Gaussian noise. Randomness comes from (seed, batch index), so results are reproducible.
    """

    def __init__(self, backbone_dir, example_obs, action_dim, epoch=900000, k_modules=None):
        from utils.protocol import load_modules

        agent = restore_backbone(backbone_dir, example_obs, action_dim, epoch)
        if k_modules is not None:
            agent = load_modules(agent, k_modules)
        self.agent, self.config, self.dir = agent, agent.config, backbone_dir
        self.subgoal_steps = int(self.config['subgoal_steps'])
        self.psi_dim, self.z_dim = int(self.config['state_rep_dim']), int(self.config['intention_dim'])
        self.inputs = 'concat(psi(s_t) [state_rep], e_t, z [intention_rep(s_t, s_{min(t+k,end)})])'
        net, cfg = agent.network, agent.config
        self.params = net.params
        ns, fs = int(cfg['num_samples']), int(cfg['flow_steps'])

        def psi(params, o):
            return net.select('state_rep')(o, params=params)

        def z(params, o, g):
            return net.select('intention_rep')(o, g, params=params)

        def plan(params, o, g, key):
            b = o.shape[0]
            x = jax.random.normal(key, (ns, b, g.shape[-1]))
            no, ng = jnp.broadcast_to(o, (ns, *o.shape)), jnp.broadcast_to(g, (ns, *g.shape))
            for i in range(fs):
                t = jnp.full((ns, b, 1), i / fs)
                x = x + net.select('high_actor_flow')(no, ng, x, t, params=params) / fs
            q = net.select('high_critic')(no, goals=ng, actions=x, params=params).min(axis=0)  # (ns, b)
            return x[jnp.argmax(q, axis=0), jnp.arange(b)]

        def k_act(params, o, sub, key, m):
            zz = net.select('intention_rep')(o, sub, params=params)
            zz = jnp.broadcast_to(zz, (m, *zz.shape))
            a = jax.random.normal(key, (m, o.shape[0], action_dim))
            for i in range(fs):
                t = jnp.full((m, o.shape[0], 1), i / fs)
                a = a + net.select('low_actor_flow')(zz, None, a, t, params=params) / fs
            return jnp.clip(a.mean(0), -1, 1), jnp.clip(a[0], -1, 1)

        self._psi, self._z, self._plan = jax.jit(psi), jax.jit(z), jax.jit(plan)
        self._k = jax.jit(k_act, static_argnums=4)

    def psi(self, obs, batch=65536, host=True):
        return batched(lambda o: self._psi(self.params, o), obs, batch=batch, host=host)

    def z(self, obs, goals, batch=65536, host=True):
        return batched(lambda o, g: self._z(self.params, o, g), obs, goals, batch=batch, host=host)

    def plan(self, obs, goals, seed, batch=4096):
        out = [np.asarray(self._plan(self.params, obs[i:i + batch], goals[i:i + batch],
                                     jax.random.fold_in(jax.random.PRNGKey(seed), i // batch)))
               for i in range(0, len(obs), batch)]
        return np.concatenate(out)

    def k_actions(self, obs, subgoals, seed, m=16, batch=4096):
        """(mean of m flow samples, first sample), both clipped to [-1, 1]. The first sample is what is executed."""
        mean, one = [], []
        for i in range(0, len(obs), batch):
            a, b = self._k(self.params, obs[i:i + batch], subgoals[i:i + batch],
                           jax.random.fold_in(jax.random.PRNGKey(seed), i // batch), m)
            mean.append(np.asarray(a)); one.append(np.asarray(b))
        return np.concatenate(mean), np.concatenate(one)


class HIQLBackbone:
    """Frozen HIQL backbone (pretrain=True; plus, optionally, a fine-tuned HIQL-K low actor): batched psi, z, planner.

    HIQL-E's F_e inputs (PLAN §4): psi = s (the state; HIQL learns no separate state representation on state inputs, and
    its low actor also reads s), z = phi_w = goal_rep([s; w]) for the subgoal w = s_{min(t+k, end)}, k =
    actor_subgoal_steps, in hindsight. In closed loop phi_w is the high actor's sample, length-normalised exactly as
    HIQLAgent.sample_actions does. Same interface as Backbone.
    """

    def __init__(self, backbone_dir, example_obs, action_dim, epoch=900000, k_modules=None):
        from utils.protocol import load_modules

        agent = restore_backbone(backbone_dir, example_obs, action_dim, epoch)
        if not agent.config['use_rep'] or agent.config['encoder'] is not None:
            raise ValueError('HIQLBackbone: state HIQL with use_rep=True only (pixels: the W9/W10 track)')
        if k_modules is not None:
            agent = load_modules(agent, k_modules)
        self.agent, self.config, self.dir = agent, agent.config, backbone_dir
        self.subgoal_steps = int(self.config['actor_subgoal_steps'])
        self.psi_dim, self.z_dim = int(np.asarray(example_obs).shape[-1]), int(self.config['rep_dim'])
        self.inputs = 'concat(psi = s_t, e_t, z = phi_w [goal_rep([s_t; s_{min(t+k,end)}])])'
        net = agent.network
        self.params = net.params

        def z(params, o, g):
            return net.select('goal_rep')(jnp.concatenate([o, g], -1), params=params)

        def plan(params, o, g, key, temperature):
            reps = net.select('high_actor')(o, g, temperature=temperature, params=params).sample(seed=key)
            return reps / jnp.linalg.norm(reps, axis=-1, keepdims=True) * jnp.sqrt(reps.shape[-1])

        def k_act(params, o, rep, key, temperature):
            dist = net.select('low_actor')(o, rep, goal_encoded=True, temperature=temperature, params=params)
            return jnp.clip(dist.mode(), -1, 1), jnp.clip(dist.sample(seed=key), -1, 1)

        self._z, self._plan = jax.jit(z), jax.jit(plan)
        self._k = jax.jit(k_act)

    def psi(self, obs, batch=65536, host=True):
        return np.asarray(obs, np.float32) if host else jnp.asarray(obs, jnp.float32)

    def z(self, obs, goals, batch=65536, host=True):
        return batched(lambda o, g: self._z(self.params, o, g), obs, goals, batch=batch, host=host)

    def plan(self, obs, goals, seed, batch=4096, temperature=0.0):
        """phi_w from the high actor (temperature 0 = its mode, as in evaluation with eval_temperature=0)."""
        out = [np.asarray(self._plan(self.params, obs[i:i + batch], goals[i:i + batch],
                                     jax.random.fold_in(jax.random.PRNGKey(seed), i // batch), temperature))
               for i in range(0, len(obs), batch)]
        return np.concatenate(out)

    def k_actions(self, obs, reps, seed, m=None, batch=4096, temperature=0.0):
        """(mode, one sample) of the HIQL-K low actor, both clipped to [-1, 1]."""
        mode, one = [], []
        for i in range(0, len(obs), batch):
            a, b = self._k(self.params, obs[i:i + batch], reps[i:i + batch],
                           jax.random.fold_in(jax.random.PRNGKey(seed), i // batch), temperature)
            mode.append(np.asarray(a)); one.append(np.asarray(b))
        return np.concatenate(mode), np.concatenate(one)
