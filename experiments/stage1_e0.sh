#!/usr/bin/env bash
################################################################################
# Stage 1 / Experiment E0: does current QSIA leak exogenous noise into its intention?
#
# Grid (full run, 60 jobs; each job = pretrain on the action-free split, then finetune on the
# 10% labeled split, evaluate, and probe):
#   tasks    : antmaze-large-navigate-v0, cube-double-play-v0, scene-play-v0
#   presets  : clean, markov, actdriven, iid              (all tasks)
#              markov_s0.3, markov_s3, markov_mix         (antmaze-large only: strength + mixing)
#   agents   : qsia, gclaom
#   seeds    : 0 1
# Jobs are ordered so the most informative ones (clean, markov) finish first.
#
# Usage (from the repo root, on the server):
#   SMOKE=1 bash experiments/stage1_e0.sh        # ~minutes: tiny run to catch errors first
#   bash experiments/stage1_e0.sh                # full run
#   MAX_JOBS=6 SEEDS="0 1 2" bash experiments/stage1_e0.sh
#
# Re-running is safe: finished jobs (probes.json present) are skipped, so you can resume.
# When everything is done the script writes results/<group>/ and results_<group>.tar.gz.
# Download only that tarball (checkpoints stay in exp/).
################################################################################
set -u
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
MAX_JOBS=${MAX_JOBS:-4}          # concurrent jobs sharing the A100
SMOKE=${SMOKE:-0}
# wandb is not needed: all metrics also go to train.csv / eval.csv. 'disabled' makes wandb calls no-ops
# (avoids wandb version/dependency problems on the server). Use WANDB_MODE=online to log to wandb.
export WANDB_MODE=${WANDB_MODE:-disabled}
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # let several JAX processes share one GPU
# Cap CPU threads per process: with many parallel jobs, per-process thread pools oversubscribe the CPU.
THREADS=${THREADS_PER_JOB:-2}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS

if [ "$SMOKE" = "1" ]; then
    GROUP=${GROUP:-stage1_smoke}
    SEEDS=${SEEDS:-"0"}
    PRE_STEPS=2000; FT_STEPS=1000; EVAL_INTERVAL=1000; EVAL_EPISODES=2; PROBE_SAMPLES=5000
    TASKS="antmaze-large-navigate-v0"
    MAIN_PRESETS="clean actdriven"; EXTRA_PRESETS="markov_mix"
else
    GROUP=${GROUP:-stage1_e0}
    SEEDS=${SEEDS:-"0 1"}
    PRE_STEPS=900000; FT_STEPS=10000; EVAL_INTERVAL=5000; EVAL_EPISODES=15; PROBE_SAMPLES=50000
    TASKS="antmaze-large-navigate-v0 cube-double-play-v0 scene-play-v0"
    MAIN_PRESETS="clean markov actdriven iid"; EXTRA_PRESETS="markov_s0.3 markov_s3 markov_mix"
fi
AGENTS="qsia gclaom"
LOG_DIR=logs/$GROUP
mkdir -p "$LOG_DIR"

# Per-task agent flags, copied from hyperparameters_pretrain.sh / hyperparameters_finetune.sh.
agent_flags() {  # $1 = agent, $2 = task
    local f=""
    case "$2" in cube-*|scene-*|puzzle-*) f="--agent.subgoal_steps=10" ;; esac
    if [ "$1" = "qsia" ]; then f="$f --agent.expectile=0.7"; fi
    echo "$f"
}

# ---------------------------------------------------------------------------
# 1) Build noisy datasets (CPU, sequential, skipped if already present).
# ---------------------------------------------------------------------------
for task in $TASKS; do
    presets="$MAIN_PRESETS"
    if [ "$task" = "antmaze-large-navigate-v0" ]; then presets="$presets $EXTRA_PRESETS"; fi
    echo "[data] $task: $presets"
    $PYTHON -m exo.make_datasets --env_name="$task" --presets $presets --percentage=10 \
        || { echo "Dataset build failed for $task"; exit 1; }
done

# ---------------------------------------------------------------------------
# 2) Jobs: pretrain -> finetune + eval + probes.
# ---------------------------------------------------------------------------
run_job() {  # task preset agent seed
    local task=$1 preset=$2 agent=$3 seed=$4
    local name="${task}__${preset}__${agent}__sd${seed}"
    local log="$LOG_DIR/$name.log"
    local pre_dir="exp/action-free-pretraining/$GROUP/$name"
    local ft_dir="exp/offlinerl-finetune/$GROUP/$name"
    local flags; flags=$(agent_flags "$agent" "$task")

    if [ -f "$ft_dir/probes.json" ]; then echo "[skip] $name"; return 0; fi
    echo "[start] $name"

    if [ ! -f "$pre_dir/params_${PRE_STEPS}.pkl" ]; then
        rm -rf "$pre_dir"
        $PYTHON main_pretrain.py --run_group="$GROUP" --exp_name="$name" --seed="$seed" \
            --dataset_name="${task}-exo_${preset}-af.npz" --agent="agents/${agent}.py" --agent.pretrain=True \
            --offline_steps=$PRE_STEPS --save_interval=$PRE_STEPS $flags >> "$log" 2>&1 \
            || { echo "[FAIL pretrain] $name (see $log)"; return 1; }
    fi

    rm -rf "$ft_dir"
    $PYTHON main_finetune.py --run_group="$GROUP" --exp_name="$name" --seed="$seed" \
        --env_name="$task" --train_dataset="${task}-exo_${preset}-lab.npz" --exo_preset="$preset" \
        --agent="agents/${agent}.py" --restore_path="$pre_dir" --restore_epoch=$PRE_STEPS \
        --offline_steps=$FT_STEPS --eval_interval=$EVAL_INTERVAL --eval_episodes=$EVAL_EPISODES \
        --save_interval=$FT_STEPS --video_episodes=0 --probe=True --probe_samples=$PROBE_SAMPLES \
        $flags >> "$log" 2>&1 \
        || { echo "[FAIL finetune] $name (see $log)"; return 1; }
    echo "[done] $name"
}

submit() {  # run a job in the background, at most MAX_JOBS at a time
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do wait -n; done
    run_job "$@" &
    sleep 5
}

for seed in $SEEDS; do
    for preset in $MAIN_PRESETS; do
        for task in $TASKS; do
            for agent in $AGENTS; do submit "$task" "$preset" "$agent" "$seed"; done
        done
    done
done
for seed in $SEEDS; do
    for preset in $EXTRA_PRESETS; do
        for agent in $AGENTS; do submit "antmaze-large-navigate-v0" "$preset" "$agent" "$seed"; done
    done
done
wait

# ---------------------------------------------------------------------------
# 3) Collect results (small, no checkpoints) and pack them for download.
# ---------------------------------------------------------------------------
$PYTHON -m exo.collect_results --group="$GROUP"
tar czf "results_${GROUP}.tar.gz" "results/$GROUP"
echo "Done. Download: $(pwd)/results_${GROUP}.tar.gz"
