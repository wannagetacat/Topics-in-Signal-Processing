# STATUS

Last update: 2026-12-03 01:25 KST (2026-12-02 16:25 UTC). Resume instructions at the bottom.

| Stage | What | State |
|---|---|---|
| A | env, checkpoint (MD5 ok), smoke 64 imgs, 24 validation tests, FID pipeline check, pilot, budget plan | done |
| B | calibration (128 imgs, seed 31001), grids, validation (256 imgs, seed 32001), ref-convergence (32 imgs) | done |
| freeze | `results/frozen_protocol.json` committed before Stage C | done |
| C | 2 solvers x 3 grids x NFE {5,10,20} x seeds {41001,41002,41003}, 5k each (54 cells) | running (2 GPUs) |
| E | reverse-weight ablation, DDIM 10 NFE, 3 x 5k | pending |
| C3M | official sample.sh solver (3M) 10 NFE, 3 x 5k | pending |
| D | confirmation 10 NFE, {ddim,2M} x {logSNR, error}, seed 51001, 50k each | pending |
| R | reproduction rows FID-50k: DDIM-quad 10/20 (Table 4), DDIM-logSNR 20 (Table 6) | pending |
| diag | error-propagation diagnostic (post-hoc) | pending |
| report | figures, tables, proposal, 4-page paper, README, Korean summary | pending |

GPU ledger: `results/budget_ledger.csv` (each process appends its own wall time x devices; killed runs entered manually).

Known issues / incidents:
- 16:11-16:19 UTC: first Stage C launch spent ~5 min per cell in CPU `scipy.linalg.sqrtm` (two processes x 64 BLAS
  threads contending). Killed; FID/KID moved to float64 GPU (verified equal to pytorch-fid within 1e-11); resumed from
  saved chunks. 0.27 device-h charged conservatively.

## Resume
```
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python scripts/sample.py --stage C --shard 0 --num-shards 2   # re-run = resume
CUDA_VISIBLE_DEVICES=1 python scripts/sample.py --stage C --shard 1 --num-shards 2
```
Completed chunks (config hash + ids verified) and metrics are reused automatically.
