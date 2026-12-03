# STATUS

Last update: 2026-12-03 02:35 KST (2026-12-02 17:35 UTC). **All stages complete.** No GPU job is running.

| Stage | What | State |
|---|---|---|
| A | env, checkpoint (MD5 ok), smoke 64 imgs, 24 validation tests, FID pipeline check, pilot, budget plan | done |
| B | calibration (128 imgs, seed 31001), grids, validation (256 imgs, seed 32001), ref-convergence (32 imgs) | done |
| freeze | `results/frozen_protocol.json` committed before Stage C | done |
| C | 2 solvers x 3 grids x NFE {5,10,20} x seeds {41001,41002,41003}, 5k each (54 cells) | done |
| E | reverse-weight ablation, DDIM 10 NFE, 3 x 5k | done |
| C3M | official sample.sh solver (3M) 10 NFE, 3 x 5k | done |
| D | confirmation 10 NFE, {ddim,2M} x {logSNR, error}, seed 51001, 50k each | done |
| R | reproduction rows FID-50k: DDIM-quad 10/20 (Table 4), DDIM-logSNR 20 (Table 6) | done |
| RV1 | extra, post hoc (D18): paper-era code 8575f52, DPM-Solver-1 Type-2, NFE 10/20, 50k | done |
| RV1b | extra, post hoc (D21): paper-era code, Type-1, NFE 10, 50k (last reproduction run) | done |
| diag | error-propagation diagnostic (post-hoc) | done |
| proposal | 1-page PDF | done (deliverables/proposal/) |
| report | figures, tables, 4-page paper (`deliverables/final_report.pdf`), source zip, README, Korean summary | done |

GPU used: **2.15 device-hours** of 10 (stop-exploration threshold 8 never reached). GPU ledger: `results/budget_ledger.csv` (each process appends its own wall time x devices; killed runs entered manually).

Known issues / incidents:
- 16:11-16:19 UTC: first Stage C launch spent ~5 min per cell in CPU `scipy.linalg.sqrtm` (two processes x 64 BLAS
  threads contending). Killed; FID/KID moved to float64 GPU (verified equal to pytorch-fid within 1e-11); resumed from
  saved chunks. 0.27 device-h charged conservatively.

## Rebuild (CPU only)
```
source .venv/bin/activate
python scripts/fid_cpu.py && scripts/build_report.sh   # tables, figures, report PDF, source zip
```
GPU stages can be re-run with `python scripts/sample.py --stage <C|E|C3M|D|R|RV1|RV1b>`. This is resumable: completed
chunks with a matching config hash are reused.

## Left to the user
Author name/ID were added to the report and proposal on 2026-12-03 at the user's request. Still left: the course AI-use policy check and the eTL submission. Nothing was
uploaded or submitted.
