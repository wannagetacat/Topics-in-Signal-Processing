#!/usr/bin/env bash
cd "$(dirname "$0")/.."
source .venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
until [ -f logs/queue_0.done ]; do sleep 15; done
CUDA_VISIBLE_DEVICES=0 python scripts/sample.py --stage RV1 > logs/stageRV1.log 2>&1
echo done > logs/queue_rv1.done
