#!/usr/bin/env bash
# Server package v3, batch 1b (user 12-11): HIQL-pix K on visual scene, {id10k, noisy10k} m0 x backbones 0-3 (8 jobs).
# Batch 1 (visual cube-double) was at the floor, as state HIQL is on cube; state HIQL on scene has E - K = +24 on id10k.
# Same steps, checks and zip as batch 1 (run_b1.sh with BATCH=b1b): logs/{server,queue,smoke}_b1b, its own lock.
#   git fetch --tags && git checkout server-2026-12-11-b1b
#   mkdir -p logs; setsid nohup bash experiments/server/run_b1b.sh > logs/server_b1b_run.log 2>&1 < /dev/null &
#   cat logs/server_b1b/STATUS logs/queue_b1b/QUEUE_STATUS
BATCH=b1b exec bash "$(dirname "$0")/run_b1.sh"
