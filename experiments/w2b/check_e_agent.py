"""W2b check: QSIAEAgent reproduces the offline-probe pipeline (utils.effects.Backbone + EffectModel) exactly.

  python experiments/w2b/check_e_agent.py [--env_name cube-double-play-v0] [--bb 0] [--cell noisy10k]
Checks at full float32 matmul precision (max abs difference must be <= 1e-4):
  1. batched planner == Backbone.plan's (same key)
  2. decode (IDM on F_e) == EffectModel IDM(e, F_e(psi, e, z)) on the same subgoals
  3. gripper 'k' == K's flow decoder (Backbone with the K modules, one sample, same key)
  4. unbatched path: QSIAAgent.sample_actions with K's modules == E's planner + K decoder (same seed split)
  5. effect_tracking on the true effect changes == 0; sign rule gives +-1 gripper
  6. hot-swap: with_idm(another IDM) changes only the IDM output
  7. gripper 'idm2': gripper dim from a second IDM (with_grip_idm), arm dims unchanged
"""
import argparse
import glob
import os
import pickle
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.numpy as jnp
import numpy as np

# Full float32 matmuls: with the GPU's default (TF32) the fused E graph and the separately jitted reference differ by
# ~1e-3 from rounding alone. Evaluation workers run on the CPU in full float32.
jax.config.update('jax_default_matmul_precision', 'highest')

from agents import qsia_e
from utils.effects import Backbone, EffectModel, effect_dims, restore_backbone
from utils.protocol import load_modules

D = os.path.expanduser('~/.ogbench/data/')
CELLS = {'id10k': '{e}-play-v0-100k-n10000-random-m0', 'noisy10k': '{e}-noisy-v0-100k-n10000-random-m0'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env_name', default='cube-double-play-v0')
    ap.add_argument('--bb', type=int, default=0)
    ap.add_argument('--cell', default='noisy10k')
    ap.add_argument('--idm_root', default='checkpoints/effects/idm')
    args = ap.parse_args()
    env, bb = args.env_name, args.bb
    fam = env.replace('-play-v0', '')
    short = fam.replace('-', '') + ('play' if fam == 'scene' else '')
    stem = CELLS[args.cell].format(e=fam)
    other = CELLS['id10k' if args.cell != 'id10k' else 'noisy10k'].format(e=fam)
    bdir = f'checkpoints/{env}__clean__qsia__sd{bb}'
    k_run = glob.glob(f'exp/offlinerl-finetune/*/{short}_K_{args.cell}_m0_sd{bb}/final.pkl')[0]
    fe_path = f'checkpoints/effects/fe/{os.path.basename(bdir)}/fe_h1.pkl'
    idm_path = f'{args.idm_root}/{stem}/idm_h1_s{bb}.pkl'
    print('backbone', bdir, '| K', k_run, '| IDM', idm_path)

    val = np.load(os.path.join(D, f'{env}-val.npz'))
    obs = val['observations'][:4000:8].astype(np.float32)
    goals = val['observations'][200:4200:8].astype(np.float32)
    adim = val['actions'].shape[1]
    fe_blob, idm_blob = (pickle.load(open(p, 'rb')) for p in (fe_path, idm_path))
    k_modules = pickle.load(open(k_run, 'rb'))['modules']

    base = restore_backbone(bdir, obs, adim)
    agent = qsia_e.build(base, env, fe_blob, idm_blob, gripper='idm', k_modules=k_modules)
    ref = Backbone(bdir, obs, adim)
    ref_k = Backbone(bdir, obs, adim, k_modules=k_run)
    fe, idm = EffectModel(fe_blob), EffectModel(idm_blob)
    dims = effect_dims(env, obs.shape[1])
    key = jax.random.PRNGKey(7)
    hi, lo = jax.random.split(key)
    worst = {}

    sub_e = np.asarray(jax.jit(lambda a, o, g, k: a._plan(o, g, k))(agent, obs, goals, hi))
    sub_r = np.asarray(ref._plan(ref.params, obs, goals, hi))
    worst['1 planner'] = np.abs(sub_e - sub_r).max()

    dec = jax.jit(lambda a, o, s, k: a.decode(o, s, k))
    a_e, info = dec(agent, obs, sub_r, lo)
    e = obs[:, dims]
    de = fe(EffectModel.fe_input(ref.psi(obs), e, ref.z(obs, sub_r)))
    a_r = np.clip(np.asarray(idm(EffectModel.idm_input(e, e + de))), -1, 1)
    worst['2 decode (actions)'] = np.abs(np.asarray(a_e) - a_r).max()
    worst['2 decode (de_hat)'] = np.abs(np.asarray(info['de_hat']) - np.asarray(de)).max()

    agent_k = agent.replace(config=agent.config.copy({'e_gripper': 'k'}))
    a_k, _ = dec(agent_k, obs, sub_r, lo)
    k_ref = np.asarray(ref_k._k(ref_k.params, obs, sub_r, lo, 1)[1])
    worst['3 gripper k'] = np.abs(np.asarray(a_k)[:, 4] - k_ref[:, 4]).max()
    worst['3 arm unchanged under k'] = np.abs(np.asarray(a_k)[:, :4] - np.asarray(a_e)[:, :4]).max()

    k_agent = load_modules(base, k_modules)
    seed = jax.random.PRNGKey(11)
    a_q = np.asarray(k_agent.sample_actions(obs[0], goals=goals[0], seed=seed))
    h1, l1 = jax.random.split(seed)
    s1 = agent._plan(jnp.asarray(obs[0]), jnp.asarray(goals[0]), h1)
    a_mine = np.asarray(agent._k_actions(jnp.asarray(obs[0]), s1, l1))
    worst['4 unbatched planner + K == QSIA sample_actions'] = np.abs(a_q - a_mine).max()
    one, one_info = agent.sample_actions_info(obs[0], goals=goals[0], seed=seed)
    assert one.shape == (adim,) and one_info['de_hat'].shape == (len(dims),), (one.shape, one_info['de_hat'].shape)

    traj = val['observations'][:201].astype(np.float32)
    true_de = traj[1:, dims] - traj[:-1, dims]
    tr = agent.effect_tracking(traj, true_de, val['actions'][:200])
    worst['5 tracking of the truth'] = tr['effect/track_smse']
    a_s, _ = dec(agent.replace(config=agent.config.copy({'e_gripper': 'sign'})), obs, sub_r, lo)
    assert set(np.unique(np.asarray(a_s)[:, 4])) <= {-1.0, 0.0, 1.0}

    swapped = agent.with_idm(pickle.load(open(f'{args.idm_root}/{other}/idm_h1_s{bb}.pkl', 'rb')))
    a_w, info_w = dec(swapped, obs, sub_r, lo)
    other_ref = np.clip(np.asarray(EffectModel.load(f'{args.idm_root}/{other}/idm_h1_s{bb}.pkl')(
        EffectModel.idm_input(e, e + de))), -1, 1)
    worst['6 hot-swap'] = np.abs(np.asarray(a_w) - other_ref).max()
    worst['6 hot-swap leaves de_hat'] = np.abs(np.asarray(info_w['de_hat']) - np.asarray(info['de_hat'])).max()

    other_blob = pickle.load(open(f'{args.idm_root}/{other}/idm_h1_s{bb}.pkl', 'rb'))
    mixed = agent.with_grip_idm(other_blob)
    a_m, _ = dec(mixed.replace(config=mixed.config.copy({'e_gripper': 'idm2'})), obs, sub_r, lo)
    worst['7 idm2: gripper from the second IDM'] = np.abs(np.asarray(a_m)[:, 4] - other_ref[:, 4]).max()
    worst['7 idm2: arm from the main IDM'] = np.abs(np.asarray(a_m)[:, :4] - np.asarray(a_e)[:, :4]).max()

    ok = True
    for k, v in worst.items():
        flag = 'ok' if v <= 1e-4 else 'FAIL'
        ok &= flag == 'ok'
        print(f'  {k:50s} max |diff| {v:.2e}  {flag}')
    print('ALL OK' if ok else 'SOME CHECKS FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
