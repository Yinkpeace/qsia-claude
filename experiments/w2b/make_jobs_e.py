"""Job file for the QSIA-E arms on the dev backbones (W2b pilot = S2-core E arms + S4 antmaze E, PLAN_2026-12-07.md).

  python experiments/w2b/make_jobs_e.py > experiments/w2b/jobs_e.tsv
cube-double, scene: {noisy10k, id10k, sig10k, noisy100k, id100k} x backbones 0-4, gripper rules idm, sign, k (D-GO-4)
antmaze-large (exploratory, D-GO-3): {explore10k, id10k, explore100k, id100k} x backbones 0-4, rule idm (no gripper)
Primary cells first. IDMs come from checkpoints/effects/idm_sel (D-GO-2 selection); K's run of the same cell and
backbone (S0 or k_rest, final.pkl) gives the 'k' gripper and K's training time for the cost log.
Columns: name, RAM to keep free (GB), command (experiments/server/run_queue.py format).
"""
import glob
import sys

ENVS = {
    'cubedouble': ('cube-double-play-v0', 'cube-double', ['noisy10k', 'id10k', 'sig10k', 'noisy100k', 'id100k'], 'idm,sign,k'),
    'sceneplay': ('scene-play-v0', 'scene', ['noisy10k', 'id10k', 'sig10k', 'noisy100k', 'id100k'], 'idm,sign,k'),
    'antmazelarge': ('antmaze-large-navigate-v0', 'antmaze-large', ['explore10k', 'id10k', 'explore100k', 'id100k'], 'idm'),
}
MEM_GB = 12


def label(fam, cell):
    tgt = 'navigate' if fam == 'antmaze-large' else 'play'
    src = {'id': tgt, 'noisy': 'noisy', 'explore': 'explore', 'sig': tgt}[cell.rstrip('0123456789k')]
    n = {'10k': 10000, '100k': 100000}[cell[-4:] if cell.endswith('100k') else cell[-3:]]
    noise = '-anoise0p2' if cell.startswith('sig') else ''
    return f'{fam}-{src}-v0-100k{noise}-n{n}-random-m0.npz'


def main():
    rows = []
    for short, (env, fam, cells, rules) in ENVS.items():
        group = 's4_e' if short == 'antmazelarge' else 's2_e'
        for cell in cells:
            for bb in range(5):
                k = glob.glob(f'exp/offlinerl-finetune/[sk]*/{short}_K_{cell}_m0_sd{bb}/final.pkl')
                k = [p for p in k if '/s0/' in p or '/k_rest/' in p]
                if len(k) != 1:
                    sys.exit(f'K run for {short} {cell} sd{bb}: {k}')
                name = f'{short}_E_{cell}_m0_sd{bb}'
                cmd = (f'python main_effects.py --env_name={env} --restore_path=checkpoints/{env}__clean__qsia__sd{bb} '
                       f'--train_dataset={label(fam, cell)} --seed={bb} --gripper={rules} --k_run={k[0][:-len("/final.pkl")]} '
                       f'--eval_episodes=50 --eval_workers=12 --run_group={group} --exp_name={name} --require_gpu=True')
                rows.append((cell.startswith(('noisy10k', 'explore10k')), cell == 'id10k', name, cmd))
    # primary source cells, then id10k, then the rest (stable within each class)
    rows.sort(key=lambda r: (not r[0], not r[1]))
    for _, _, name, cmd in rows:
        print(f'{name}\t{MEM_GB}\t{cmd}')


if __name__ == '__main__':
    main()
