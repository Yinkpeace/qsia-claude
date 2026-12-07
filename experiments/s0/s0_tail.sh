#!/usr/bin/env bash
# Finishes S0 after the out-of-memory kills of 12-07: waits until the main S0 queue (jobs_s0_rest.tsv) has nothing left
# to queue and fewer than 6 S0 runs are going, runs the one run that no queue holds (jobs_s0_tail.tsv) through its own
# queue, waits for every S0 run to end, then writes results/s0_readout.txt. Never more than 6 runs at a time: RAM
# per run swings between about 10 GB (training) and 17 GB (evaluating), so a free-RAM check alone lets a 7th slip in.
# Progress: logs/s0_tail.log; free RAM every minute: logs/s0_mem.log.
# Usage (repo root): setsid nohup bash experiments/s0/s0_tail.sh > /dev/null 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate qsia
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 WANDB_MODE=disabled
log () { echo "$(date '+%m-%d %H:%M:%S') $*" >> logs/s0_tail.log; }
runs () { pgrep -fc '[m]ain_finetune[.]py.*--run_group=s0 '; }
main_q () { pgrep -f '[r]un_queue[.]py experiments/s0/jobs_s0_rest' > /dev/null; }
mem () { echo "$(date '+%m-%d %H:%M') avail_GB=$(awk '/MemAvailable/ {printf "%.0f", $2/1048576}' /proc/meminfo) runs=$(runs)" >> logs/s0_mem.log; }
log "waiting until the main queue has nothing queued and fewer than 6 runs go"
while main_q && { ! grep -q '| queued 0 |' logs/s0/QUEUE_STATUS || [ "$(runs)" -ge 6 ]; }; do mem; sleep 60; done
log "starting the extra run (S0 runs going: $(runs))"
python experiments/server/run_queue.py experiments/s0/jobs_s0_tail.tsv --gpus 0 --per_gpu 1 --cpus 0-39,64-103 \
  --logdir logs/s0_tail --retries 1 --stall_min 90 --starve_min 240 --give_up_h 6 >> logs/s0_tail_queue.log 2>&1
log "the extra run's queue exited with code $?"
while main_q || [ "$(runs)" -gt 0 ]; do mem; sleep 60; done
log "all S0 runs have ended; writing the readout"
python experiments/s0/readout_s0.py --out results/s0_readout.txt >> logs/s0_tail.log 2>&1
log "readout exited with code $?"
