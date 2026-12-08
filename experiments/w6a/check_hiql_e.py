"""W6a check: HIQLEAgent (agents/hiql_e.py) against HIQLAgent and the offline effect models.

  python experiments/w6a/check_hiql_e.py --backbone DIR --restore_epoch N --fe FE.pkl --idm IDM.pkl [--env_name ...]
At full float32 matmul precision (max abs difference must be <= 1e-4):
  1. gripper 'k' with HIQL's own low actor in extra['k']: HIQLEAgent.sample_actions == HIQLAgent.sample_actions on the
     gripper dim, unbatched and batched, at temperature 0 and 1 (same seed split, so the same phi_w)
  2. decode == IDM(e, e + F_e(s, e, phi_w)) with utils.effects.EffectModel, phi_w from HIQLBackbone.z (hindsight)
  3. HIQLBackbone.plan == HIQLEAgent._plan (same key, temperature 0)
  4. effect tracking of the true effect changes == 0; hot-swap changes only the IDM output
  5. build() refuses an F_e trained on QSIA features
"""
import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_default_matmul_precision', 'highest')

from agents import qsia_e
from utils.effects import EffectModel, HIQLBackbone, effect_dims, restore_backbone

D = os.path.expanduser('~/.ogbench/data/')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env_name', default='cube-double-play-v0')
    ap.add_argument('--backbone', required=True)
    ap.add_argument('--restore_epoch', type=int, default=900000)
    ap.add_argument('--fe', required=True)
    ap.add_argument('--idm', required=True)
    ap.add_argument('--idm_other', default=None, help='a second IDM for the hot-swap check')
    ap.add_argument('--qsia_fe', default='checkpoints/effects/fe/cube-double-play-v0__clean__qsia__sd0/fe_h1.pkl')
    args = ap.parse_args()
    env = args.env_name
    val = np.load(os.path.join(D, f'{env}-val.npz'))
    obs = val['observations'][:4000:8].astype(np.float32)
    goals = val['observations'][200:4200:8].astype(np.float32)
    adim = val['actions'].shape[1]
    fe_blob, idm_blob = (pickle.load(open(p, 'rb')) for p in (args.fe, args.idm))
    base = restore_backbone(args.backbone, obs, adim, args.restore_epoch)
    own_low = {'modules_low_actor': base.network.params['modules_low_actor']}
    agent = qsia_e.build(base, env, fe_blob, idm_blob, gripper='k', k_modules=own_low)
    print(type(agent).__name__, agent.config['agent_name'], '| F_e inputs:', fe_blob.get('inputs'))
    worst = {}
    g = int(agent.config['e_gripper_dim'])

    for temp in (0.0, 1.0):
        for i in range(3):
            seed = jax.random.PRNGKey(100 + i)
            a_h = np.asarray(base.sample_actions(obs[i], goals=goals[i], seed=seed, temperature=temp))
            a_e = np.asarray(agent.sample_actions(obs[i], goals=goals[i], seed=seed, temperature=temp))
            worst[f'1 gripper k == HIQL (unbatched, T={temp:g})'] = max(
                worst.get(f'1 gripper k == HIQL (unbatched, T={temp:g})', 0), abs(a_h[g] - a_e[g]))
        seed = jax.random.PRNGKey(7)
        a_h = np.asarray(base.sample_actions(obs, goals=goals, seed=seed, temperature=temp))
        a_e = np.asarray(agent.sample_actions(obs, goals=goals, seed=seed, temperature=temp))
        worst[f'1 gripper k == HIQL (batched, T={temp:g})'] = np.abs(a_h[:, g] - a_e[:, g]).max()

    bb = HIQLBackbone(args.backbone, obs, adim, epoch=args.restore_epoch)
    reps = bb.z(obs, goals)
    plain = agent.replace(config=agent.config.copy({'e_gripper': 'idm'}))
    dec = jax.jit(lambda a, o, r, k: a.decode(o, r, k, 0.0))
    a_d, info = dec(plain, obs, reps, jax.random.PRNGKey(3))
    dims = effect_dims(env, obs.shape[1])
    e = obs[:, dims]
    fe, idm = EffectModel(fe_blob), EffectModel(idm_blob)
    de = np.asarray(fe(EffectModel.fe_input(bb.psi(obs), e, reps)))
    a_r = np.clip(np.asarray(idm(EffectModel.idm_input(e, e + de))), -1, 1)
    worst['2 decode (actions)'] = np.abs(np.asarray(a_d) - a_r).max()
    worst['2 decode (de_hat)'] = np.abs(np.asarray(info['de_hat']) - de).max()

    key = jax.random.PRNGKey(5)
    p_agent = np.asarray(jax.jit(lambda a, o, gg, k: a._plan(o, gg, k, 0.0))(agent, obs, goals, key))
    p_bb = np.asarray(bb._plan(bb.params, obs, goals, key, 0.0))
    worst['3 HIQLBackbone.plan == agent._plan'] = np.abs(p_agent - p_bb).max()

    traj = val['observations'][:201].astype(np.float32)
    tr = agent.effect_tracking(traj, traj[1:, dims] - traj[:-1, dims], val['actions'][:200])
    worst['4 tracking of the truth'] = tr['effect/track_smse']
    if args.idm_other:
        other = pickle.load(open(args.idm_other, 'rb'))
        a_w, info_w = dec(plain.with_idm(other), obs, reps, jax.random.PRNGKey(3))
        ref = np.clip(np.asarray(EffectModel(other)(EffectModel.idm_input(e, e + de))), -1, 1)
        worst['4 hot-swap'] = np.abs(np.asarray(a_w) - ref).max()
        worst['4 hot-swap leaves de_hat'] = np.abs(np.asarray(info_w['de_hat']) - np.asarray(info['de_hat'])).max()

    try:
        qsia_e.build(base, env, pickle.load(open(args.qsia_fe, 'rb')), idm_blob)
        worst['5 QSIA F_e refused'] = np.inf
    except ValueError as err:
        print('  5 refused as expected:', err)
        worst['5 QSIA F_e refused'] = 0.0

    ok = True
    for k, v in worst.items():
        flag = 'ok' if v <= 1e-4 else 'FAIL'
        ok &= flag == 'ok'
        print(f'  {k:46s} max |diff| {v:.2e}  {flag}')
    print('ALL OK' if ok else 'SOME CHECKS FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
