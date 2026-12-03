#!/usr/bin/env bash
################################################################################
# Stage 2: the two directions that follow from E0, plus the diagnostic that links them.
#
#   diag  Test-time interventions on the E0 QSIA checkpoints (exo/diagnose_high.py): replace the noise
#         block of the goal / sampled subgoals with e_t and see whether success recovers.
#         No training. 24 runs (3 tasks x iid,markov,actdriven + antmaze markov_s0.3,_s3,_mix; 2 seeds).
#   A     QSIA-C (agents/qsia_c.py): high level planned in a controllable latent phi(s), phi fitted by a
#         multistep inverse model on the labeled split (main_ctrl.py), frozen during action-free
#         pretraining. 28 jobs (3 tasks x clean,markov,iid,actdriven + antmaze markov_s3,markov_mix; 2 seeds).
#   B     Intention-horizon sweep for the leakage bound: QSIA with subgoal_steps K in {1, 3}
#         (K=1 is z = f(s_t, s_{t+1}), the flat latent-action case). The default K (25 antmaze,
#         10 cube/scene) is reused from E0. 36 jobs (3 tasks x markov,iid,clean x 2 K x 2 seeds).
#
# Usage (repo root, conda env active, inside tmux):
#   SMOKE=1 bash experiments/stage2.sh                 # minutes, one tiny job per part
#   MAX_JOBS=12 bash experiments/stage2.sh             # everything: diag, then A and B by seed
#   PARTS="diag" MAX_JOBS=12 bash experiments/stage2.sh
# Resumable: finished jobs are skipped. Writes results_stage2_{diag,a,b}.tar.gz at the end.
# Never edit this file while it is running (bash reads scripts incrementally).
################################################################################
set -u
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
MAX_JOBS=${MAX_JOBS:-4}
DIAG_JOBS=${DIAG_JOBS:-4}         # diagnostic runs at once (each holds several GB during its offline analysis)
SMOKE=${SMOKE:-0}
PARTS=${PARTS:-"diag A B"}
export WANDB_MODE=${WANDB_MODE:-disabled}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
THREADS=${THREADS_PER_JOB:-2}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS

if [ "$SMOKE" = "1" ]; then
    SUFFIX=_smoke
    SEEDS=${SEEDS:-"0"}
    PRE_STEPS=2000; FT_STEPS=1000; EVAL_INTERVAL=1000; EVAL_EPISODES=2; PROBE_SAMPLES=5000
    CTRL_STEPS=500; DIAG_EPISODES=1; DIAG_STATES=256
    TASKS="cube-double-play-v0"
    A_PRESETS="markov"; A_EXTRA="markov_mix"; B_PRESETS="markov"; B_KS="1"
    DIAG_PRESETS="markov"; DIAG_EXTRA="markov_mix"
    E0_GROUP=${E0_GROUP:-stage1_e0}
else
    SUFFIX=""
    SEEDS=${SEEDS:-"0 1"}
    PRE_STEPS=900000; FT_STEPS=10000; EVAL_INTERVAL=5000; EVAL_EPISODES=15; PROBE_SAMPLES=50000
    CTRL_STEPS=${CTRL_STEPS:-20000}; DIAG_EPISODES=15; DIAG_STATES=4096
    TASKS="antmaze-large-navigate-v0 cube-double-play-v0 scene-play-v0"
    A_PRESETS="clean markov iid actdriven"; A_EXTRA="markov_s3 markov_mix"
    B_PRESETS="markov iid clean"; B_KS="1 3"
    DIAG_PRESETS="iid markov actdriven"; DIAG_EXTRA="markov_s0.3 markov_s3 markov_mix"
    E0_GROUP=${E0_GROUP:-stage1_e0}
fi
G_DIAG=stage2_diag$SUFFIX; G_A=stage2_a$SUFFIX; G_B=stage2_b$SUFFIX
mkdir -p logs/$G_DIAG logs/$G_A logs/$G_B

task_flags() {  # $1 = task: default subgoal steps as in E0 / hyperparameters_*.sh
    case "$1" in cube-*|scene-*|puzzle-*) echo "--agent.subgoal_steps=10" ;; *) echo "" ;; esac
}

# --------------------------------------------------------------------------- diag
run_diag() {  # task preset seed
    local task=$1 preset=$2 seed=$3
    local name="${task}__${preset}__qsia__sd${seed}"
    local ft="exp/offlinerl-finetune/$E0_GROUP/$name"
    local out="exp/diagnose/$G_DIAG/$name.json" log="logs/$G_DIAG/$name.log"
    if [ -f "$out" ]; then echo "[skip] diag $name"; return 0; fi
    if [ ! -f "$ft/params_10000.pkl" ]; then echo "[missing] $ft/params_10000.pkl"; return 1; fi
    echo "[start] diag $name"
    XLA_PYTHON_CLIENT_ALLOCATOR=platform $PYTHON -m exo.diagnose_high --env_name="$task" --exo_preset="$preset" --seed="$seed" \
        --restore_path="$ft" --restore_epoch=10000 --eval_episodes=$DIAG_EPISODES --n_states=$DIAG_STATES \
        --agent=agents/qsia.py --agent.expectile=0.7 $(task_flags "$task") --out="$out" >> "$log" 2>&1 \
        || { echo "[FAIL diag] $name (see $log)"; return 1; }
    echo "[done] diag $name"
}

# --------------------------------------------------------------------------- A / B training job
# run_train group task preset agent_file tag seed "extra flags"
run_train() {
    local group=$1 task=$2 preset=$3 agent_file=$4 tag=$5 seed=$6 extra=$7
    local name="${task}__${preset}__${tag}__sd${seed}"
    local log="logs/$group/$name.log"
    local pre_dir="exp/action-free-pretraining/$group/$name"
    local ft_dir="exp/offlinerl-finetune/$group/$name"
    local flags="--agent.expectile=0.7 $extra"

    if [ -f "$ft_dir/probes.json" ]; then echo "[skip] $name"; return 0; fi
    echo "[start] $group $name"

    if [ "$agent_file" = "agents/qsia_c.py" ]; then
        local ctrl_dir="exp/ctrl/$group/$name"
        if [ ! -f "$ctrl_dir/ctrl_rep.pkl" ]; then
            $PYTHON main_ctrl.py --seed="$seed" --agent="$agent_file" $flags \
                --train_dataset="${task}-exo_${preset}-lab.npz" --val_dataset="${task}-exo_${preset}-val.npz" \
                --save_dir="$ctrl_dir" --steps=$CTRL_STEPS >> "$log" 2>&1 \
                || { echo "[FAIL ctrl] $name (see $log)"; return 1; }
        fi
        flags="$flags --agent.ctrl_rep_path=$ctrl_dir/ctrl_rep.pkl"
    fi

    if [ ! -f "$pre_dir/params_${PRE_STEPS}.pkl" ]; then
        rm -rf "$pre_dir"
        $PYTHON main_pretrain.py --run_group="$group" --exp_name="$name" --seed="$seed" \
            --dataset_name="${task}-exo_${preset}-af.npz" --agent="$agent_file" --agent.pretrain=True \
            --offline_steps=$PRE_STEPS --save_interval=$PRE_STEPS $flags >> "$log" 2>&1 \
            || { echo "[FAIL pretrain] $name (see $log)"; return 1; }
    fi

    rm -rf "$ft_dir"
    $PYTHON main_finetune.py --run_group="$group" --exp_name="$name" --seed="$seed" \
        --env_name="$task" --train_dataset="${task}-exo_${preset}-lab.npz" --exo_preset="$preset" \
        --agent="$agent_file" --restore_path="$pre_dir" --restore_epoch=$PRE_STEPS \
        --offline_steps=$FT_STEPS --eval_interval=$EVAL_INTERVAL --eval_episodes=$EVAL_EPISODES \
        --save_interval=$FT_STEPS --video_episodes=0 --probe=True --probe_samples=$PROBE_SAMPLES \
        $flags >> "$log" 2>&1 \
        || { echo "[FAIL finetune] $name (see $log)"; return 1; }

    if [ "$agent_file" = "agents/qsia_c.py" ]; then  # fold stage-0 probes of phi into probes.json
        $PYTHON - "$ft_dir/probes.json" "exp/ctrl/$group/$name/ctrl_probes.json" <<'EOF' >> "$log" 2>&1
import json, sys
p, c = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
p.update({f'stage0_{k}': v for k, v in c.items()})
json.dump(p, open(sys.argv[1], 'w'), indent=2)
EOF
    fi
    echo "[done] $group $name"
}

# GPU memory guard: the first stage-2 launch died from GPU OOM (12 diag processes at once), after which
# new processes could not even create a CUDA context ("no supported devices found") and the rest of the
# queue failed within seconds. Launch only when enough GPU memory is free.
MIN_FREE_MB=${MIN_FREE_MB:-4000}
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }
submit() {  # submit <max parallel> cmd...
    local max=$1; shift
    while [ "$(jobs -rp | wc -l)" -ge "$max" ]; do wait -n; done
    while [ "$(gpu_free_mb || echo 0)" -lt "$MIN_FREE_MB" ]; do sleep 30; done
    "$@" &
    sleep 20
}

has_part() { case " $PARTS " in *" $1 "*) return 0 ;; esac; return 1; }

# --------------------------------------------------------------------------- queue
if has_part diag; then
    for seed in $SEEDS; do
        for preset in $DIAG_PRESETS; do for task in $TASKS; do submit "$DIAG_JOBS" run_diag "$task" "$preset" "$seed"; done; done
        for preset in $DIAG_EXTRA; do submit "$DIAG_JOBS" run_diag antmaze-large-navigate-v0 "$preset" "$seed"; done
    done
    wait  # finish the diagnostic before the training jobs start
fi
for seed in $SEEDS; do
    if has_part A; then
        for preset in $A_PRESETS; do for task in $TASKS; do
            submit "$MAX_JOBS" run_train "$G_A" "$task" "$preset" agents/qsia_c.py qsia_c "$seed" "$(task_flags "$task")"
        done; done
        if [ "$SMOKE" != "1" ]; then
            for preset in $A_EXTRA; do
                submit "$MAX_JOBS" run_train "$G_A" antmaze-large-navigate-v0 "$preset" agents/qsia_c.py qsia_c "$seed" ""
            done
        fi
    fi
    if has_part B; then
        for preset in $B_PRESETS; do for K in $B_KS; do for task in $TASKS; do
            submit "$MAX_JOBS" run_train "$G_B" "$task" "$preset" agents/qsia.py "qsia-k$K" "$seed" "--agent.subgoal_steps=$K"
        done; done; done
    fi
done
wait

# --------------------------------------------------------------------------- collect
if has_part diag; then
    $PYTHON -m exo.collect_diag --group="$G_DIAG" && tar czf "results_${G_DIAG}.tar.gz" "results/$G_DIAG"
fi
for g in A B; do
    has_part $g || continue
    grp=$G_A; [ "$g" = "B" ] && grp=$G_B
    $PYTHON -m exo.collect_results --group="$grp" && tar czf "results_${grp}.tar.gz" "results/$grp"
done
echo "Stage 2 finished."
