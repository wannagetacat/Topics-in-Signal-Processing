#!/usr/bin/env bash
# Run the remaining pre-specified stages after the two Stage C shards finish (one process per GPU, sequential).
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
gpu=$1
while pgrep -f "sample.py --stage C --shard $gpu --num-shards 2" > /dev/null; do sleep 20; done
if [ "$gpu" = "0" ]; then
  CUDA_VISIBLE_DEVICES=0 python scripts/sample.py --stage E   > logs/stageE.log 2>&1
  CUDA_VISIBLE_DEVICES=0 python scripts/sample.py --stage C3M > logs/stageC3M.log 2>&1
  CUDA_VISIBLE_DEVICES=0 python scripts/diag_propagation.py   > logs/diag.log 2>&1
  CUDA_VISIBLE_DEVICES=0 python scripts/sample.py --stage R --shard 0 --num-shards 2 > logs/stageR_shard0.log 2>&1
else
  CUDA_VISIBLE_DEVICES=1 python scripts/sample.py --stage D   > logs/stageD.log 2>&1
  CUDA_VISIBLE_DEVICES=1 python scripts/sample.py --stage R --shard 1 --num-shards 2 > logs/stageR_shard1.log 2>&1
fi
echo "queue $gpu done" > logs/queue_$gpu.done
