#!/usr/bin/env bash
################################################################################
# Stage 2, continued after stopping stage2.sh on 2026-11-30 (A seed-1 dropped: QSIA-C fails on clean).
#   debug  QSIA-C ablations on clean, seed 0, full length (group stage2_a_debug), one change each:
#            qsia_c-raw  high level (V/Q/flow) reads the raw state instead of c_s
#            qsia_c-d64  ctrl_dim 64
#            qsia_c-frz  phi frozen during finetuning (no inverse loss)
#   B      remaining seed-1 jobs of the intention-horizon sweep (group stage2_b).
# B seed-0 jobs started by stage2.sh are still running: their PIDs (EXT_PIDS) count toward MAX_JOBS.
# Usage: EXT_PIDS="..." MAX_JOBS=12 bash experiments/stage2_rest.sh   (resumable; never edit while running)
################################################################################
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
MAX_JOBS=${MAX_JOBS:-12}
EXT_PIDS=${EXT_PIDS:-""}
export WANDB_MODE=${WANDB_MODE:-disabled}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
THREADS=${THREADS_PER_JOB:-2}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
PRE_STEPS=900000; FT_STEPS=10000; EVAL_INTERVAL=5000; EVAL_EPISODES=15; PROBE_SAMPLES=50000
CTRL_STEPS=${CTRL_STEPS:-20000}
TASKS="antmaze-large-navigate-v0 cube-double-play-v0 scene-play-v0"
G_DBG=stage2_a_debug; G_B=stage2_b
mkdir -p logs/$G_DBG logs/$G_B

task_flags() {
    case "$1" in cube-*|scene-*|puzzle-*) echo "--agent.subgoal_steps=10" ;; *) echo "" ;; esac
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

MIN_FREE_MB=${MIN_FREE_MB:-4000}
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }
n_ext() { local n=0 p; for p in $EXT_PIDS; do kill -0 "$p" 2>/dev/null && n=$((n+1)); done; echo $n; }
submit() {  # submit cmd...
    while [ $(( $(jobs -rp | wc -l) + $(n_ext) )) -ge "$MAX_JOBS" ]; do sleep 30; done
    while [ "$(gpu_free_mb || echo 0)" -lt "$MIN_FREE_MB" ]; do sleep 30; done
    "$@" &
    sleep 20
}

# --------------------------------------------------------------------------- queue
for task in antmaze-large-navigate-v0 cube-double-play-v0; do
    tf=$(task_flags "$task")
    submit run_train "$G_DBG" "$task" clean agents/qsia_c.py qsia_c-raw 0 "$tf --agent.high_state_input=raw"
    submit run_train "$G_DBG" "$task" clean agents/qsia_c.py qsia_c-d64 0 "$tf --agent.ctrl_dim=64"
    submit run_train "$G_DBG" "$task" clean agents/qsia_c.py qsia_c-frz 0 "$tf --agent.ctrl_finetune=False"
done
for preset in markov iid clean; do for K in 1 3; do for task in $TASKS; do
    submit run_train "$G_B" "$task" "$preset" agents/qsia.py "qsia-k$K" 1 "--agent.subgoal_steps=$K"
done; done; done
wait
while [ "$(n_ext)" -gt 0 ]; do sleep 60; done

# --------------------------------------------------------------------------- collect
for grp in stage2_a $G_DBG $G_B; do
    $PYTHON -m exo.collect_results --group="$grp" && tar czf "results_${grp}.tar.gz" "results/$grp"
done
$PYTHON -m exo.collect_diag --group=stage2_diag && tar czf results_stage2_diag.tar.gz results/stage2_diag
echo "Stage 2 (rest) finished."
