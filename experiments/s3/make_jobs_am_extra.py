"""Job files for two antmaze additions (user 12-11: "yes" to both), dev backbones 0-4, mask m0.

  python experiments/s3/make_jobs_am_extra.py hiqlpl [--code DIR] > experiments/s3/jobs_am_hiqlpl.tsv
  python experiments/s3/make_jobs_am_extra.py eh     [--code DIR] > experiments/s3/jobs_am_eh.tsv

hiqlpl  HIQL-PL on antmaze-large {explore10k, id10k} x HIQL backbones 0-4 = 10 runs, group s5_hiql.
        The command is W6a's HIQL-PL (experiments/w6a/make_jobs_w6a.py `finetune`, pl_mode union, the IDM file QSIA-E
        and HIQL-E use). W6a left antmaze out only for budget (PLAN §5 S5 "HIQL antmaze 20"). This supplies the
        missing PL arm for the framing call.
eh      E-h on antmaze-large: h in {2, 5, 10} x {id10k, explore10k} x QSIA backbones 0-4 = 30 runs, group s3_eh.
        This is the E-h second cell under R3; scene noisy10k could not test it (E at the floor).
        Command as experiments/s3/make_jobs_s3a.py; antmaze E uses gripper rule idm, as s4_e did.
        Needs F_e,h (checkpoints/effects/fe/<backbone>/fe_h<h>.pkl) and the D-GO-2-selected IDM_h
        (checkpoints/effects/idm_sel/<label>/idm_h<h>_s<b>.pkl); experiments/s3/am_extra_chain.sh builds both first.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'w6a'))
sys.path.insert(0, os.path.join(HERE, '..', 'w2b'))
from make_jobs_w6a import finetune  # noqa: E402

ENV, SHORT = 'antmaze-large-navigate-v0', 'antmazelarge'
LABELS = {'explore10k': 'antmaze-large-explore-v0-100k-n10000-random-m0.npz',
          'id10k': 'antmaze-large-navigate-v0-100k-n10000-random-m0.npz'}
DATA = os.path.expanduser('~/.ogbench/data')


def need(p):
    if not os.path.exists(p):
        sys.exit(f'missing {p}')
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arm', choices=['hiqlpl', 'eh'])
    ap.add_argument('--code', default='logs/s3/code_am_extra')
    args = ap.parse_args()
    c = args.code
    rows = []
    for cell, lab in LABELS.items():
        need(os.path.join(DATA, lab))
        for b in range(5):
            if args.arm == 'hiqlpl':
                bb = f'checkpoints/{ENV}__hiql__sd{b}'
                need(f'{bb}/params_900000.pkl')
                idm = need(f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h1_s{b}.pkl')
                rows.append(finetune(c, ENV, lab, 'hiql', '', 'low_actor', b, bb, 's5_hiql',
                                     f'{SHORT}_HPL_{cell}_m0_sd{b}', pl_idm=idm))
            else:
                bb = f'checkpoints/{ENV}__clean__qsia__sd{b}'
                for h in (2, 5, 10):
                    need(f'checkpoints/effects/idm_sel/{lab[:-4]}/idm_h{h}_s{b}.pkl')
                    need(f'checkpoints/effects/fe/{ENV}__clean__qsia__sd{b}/fe_h{h}.pkl')
                    name = f'{SHORT}_Eh{h}_{cell}_m0_sd{b}'
                    rows.append((name, 12,
                                 f'python {c}/main_effects.py --env_name={ENV} --restore_path={bb} --train_dataset={lab} '
                                 f'--seed={b} --h={h} --gripper=idm --eval_episodes=50 --eval_workers=12 '
                                 f'--run_group=s3_eh --exp_name={name} --require_gpu=True'))
    rows.sort(key=lambda r: 'explore10k' not in r[0])  # source cell first
    for name, mem, cmd in rows:
        print(f'{name}\t{mem}\t{cmd}')
    print(f'{args.arm}: {len(rows)} jobs', file=sys.stderr)


if __name__ == '__main__':
    main()
