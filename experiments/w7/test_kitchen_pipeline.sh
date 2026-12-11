#!/bin/bash
# W7 test T5 (experiments/w7/DESIGN.md): the whole Kitchen chain at toy length, in conda env qsia-ext.
#   QSIA and HIQL pretrain 2k steps -> K fine-tune 300 steps + 2-episode eval -> F_e + IDM fit -> E (main_effects,
#   2 episodes) -> PL fine-tune 300 steps; then checks the outputs (scores logged, effect dims, gripper guard).
# Usage (repo root):  bash experiments/w7/test_kitchen_pipeline.sh <out dir>
set -euo pipefail
OUT=${1:?usage: test_kitchen_pipeline.sh <out dir>}
mkdir -p "$OUT"
PY=${PY:-/home/admin1/anaconda3/envs/qsia-ext/bin/python}
export WANDB_MODE=disabled PYTHONNOUSERSITE= EVAL_CORES=${EVAL_CORES:-0-11}
D=kitchen-partial-v2
K=25
BB=$OUT/action-free-pretraining/t5/qsia_bb
HB=$OUT/action-free-pretraining/t5/hiql_bb
step() { echo "== $(date +%T) $1"; }

step "pretrain QSIA 2k"
$PY main_pretrain.py --dataset_name=$D.npz --agent=agents/qsia.py --agent.subgoal_steps=$K --offline_steps=2000 \
  --save_interval=2000 --log_interval=1000 --seed=0 --save_dir=$OUT --run_group=t5 --exp_name=qsia_bb > $OUT/pre_qsia.log 2>&1
step "pretrain HIQL 2k"
$PY main_pretrain.py --dataset_name=$D.npz --agent=agents/hiql.py --offline_steps=2000 \
  --save_interval=2000 --log_interval=1000 --seed=0 --save_dir=$OUT --run_group=t5 --exp_name=hiql_bb > $OUT/pre_hiql.log 2>&1

FT="--env_name=$D --restore_epoch=2000 --seed=0 --offline_steps=300 --eval_steps=300 --eval_episodes=2 --video_episodes=0
    --eval_workers=4 --save_agent=False --val_frac=0.1 --val_seed=0 --save_dir=$OUT --run_group=t5"
step "K fine-tune (QSIA, id5)"
$PY main_finetune.py $FT --train_dataset=$D-id5-m0.npz --agent=agents/qsia.py --agent.subgoal_steps=$K --restore_path=$BB \
  --trainable_modules=low_actor_flow,intention_rep,state_rep --exp_name=k > $OUT/k.log 2>&1
step "K fine-tune (HIQL, id5)"
$PY main_finetune.py $FT --train_dataset=$D-id5-m0.npz --agent=agents/hiql.py --restore_path=$HB --exp_name=hk > $OUT/hk.log 2>&1

step "F_e (noval data, val selection) + IDM (nokettle5)"
$PY train_effects.py fe --env_name=$D --backbone=$BB --restore_epoch=2000 --h=1 --steps=500 --eval_every=250 \
  --data=$D-noval.npz --out_dir=$OUT/effects/fe > $OUT/fe.log 2>&1
$PY train_effects.py idm --env_name=$D --train_dataset=$D-nokettle5-m0.npz --h=1 --seed=0 --steps=500 \
  --out_dir=$OUT/effects/idm > $OUT/idm.log 2>&1
FE=$OUT/effects/fe/qsia_bb/fe_h1.pkl
IDM=$OUT/effects/idm/$D-nokettle5-m0/idm_h1_s0.pkl

step "E (main_effects, 2 episodes)"
$PY main_effects.py --env_name=$D --restore_path=$BB --restore_epoch=2000 --train_dataset=$D-nokettle5-m0.npz --seed=0 \
  --h=1 --gripper=idm --fe=$FE --idm_root=$OUT/effects/idm --eval_episodes=2 --eval_workers=4 --save_dir=$OUT \
  --run_group=t5 --exp_name=e --latency=True > $OUT/e.log 2>&1
step "E gripper guard (must refuse 'sign')"
if $PY main_effects.py --env_name=$D --restore_path=$BB --restore_epoch=2000 --train_dataset=$D-nokettle5-m0.npz \
    --seed=0 --h=1 --gripper=sign --fe=$FE --idm_root=$OUT/effects/idm --eval_episodes=2 --eval_workers=4 \
    --save_dir=$OUT --run_group=t5 --exp_name=e_sign > $OUT/e_sign.log 2>&1; then
  echo "FAIL: gripper 'sign' ran on Kitchen"; exit 1
fi
grep -q "only 'idm' applies" $OUT/e_sign.log

step "PL fine-tune (nokettle5 IDM labels the full file)"
$PY main_finetune.py $FT --train_dataset=$D-nokettle5-m0.npz --agent=agents/qsia.py --agent.subgoal_steps=$K \
  --restore_path=$BB --trainable_modules=low_actor_flow,intention_rep,state_rep --pl_idm=$IDM --pl_dataset=$D.npz \
  --pl_mode=union --eval_selected=False --exp_name=pl > $OUT/pl.log 2>&1

step "checks"
$PY - "$OUT" <<'EOF'
import csv, json, os, pickle, sys
out = sys.argv[1]
F = os.path.join(out, 'offlinerl-finetune', 't5')
def header(p):
    with open(p) as f:
        return next(csv.reader(f))
def last(p):
    with open(p) as f:
        return list(csv.DictReader(f))[-1]
flags = ['microwave', 'kettle', 'light_switch', 'slide_cabinet']
for run in ('k', 'hk', 'pl'):
    h = header(os.path.join(F, run, 'eval.csv'))
    need = ['evaluation/overall_success', 'evaluation/overall_score', 'evaluation/partial_score'] + \
           [f'evaluation/partial_subtask_{t}' for t in flags]
    missing = [c for c in need if c not in h]
    assert not missing, (run, missing)
    r = last(os.path.join(F, run, 'eval.csv'))
    s = float(r['evaluation/overall_score'])
    assert 0 <= s <= 100 and abs(s - 25 * sum(float(r[f'evaluation/partial_subtask_{t}']) for t in flags)) < 1e-6, (run, r)
    print(f'T5 {run}: eval.csv has score + 4 subtask columns; score {s:.1f}')
pl = json.load(open(os.path.join(F, 'pl', 'pl.json')))
assert pl['n_true_train'] > 0 and 0.9 < pl['pseudo_share'] < 1, pl
print(f"T5 pl: {pl['n_true_train']} true + {pl['n_pseudo']} pseudo labels (share {pl['pseudo_share']:.3f})")
E = os.path.join(out, 't5', 'e')
r = last(os.path.join(E, 'eval.csv'))
for c in ('overall_success', 'overall_score', 'partial_score', 'effect/track_smse', 'effect/track_smse_arm_pos',
          'effect/track_smse_grip_vel', 'action/gripper_abs'):
    assert c in r, c
print(f"T5 e: score {float(r['overall_score']):.1f}, tracking sMSE {float(r['effect/track_smse']):.3f}")
fe = pickle.load(open(os.path.join(out, 'effects', 'fe', 'qsia_bb', 'fe_h1.pkl'), 'rb'))
idm = pickle.load(open(os.path.join(out, 'effects', 'idm', 'kitchen-partial-v2-nokettle5-m0', 'idm_h1_s0.pkl'), 'rb'))
assert list(fe['effect_dims']) == list(range(18)) == list(idm['effect_dims']), (fe['effect_dims'], idm['effect_dims'])
assert fe['subgoal_steps'] == 25 and len(idm['out_mean']) == 9
print(f"T5 effects: dims 0-17; F_e sel loss {fe['selected_loss']:.3f}, IDM sel loss {idm['selected_loss']:.3f}")
print('T5 ALL PASSED')
EOF
