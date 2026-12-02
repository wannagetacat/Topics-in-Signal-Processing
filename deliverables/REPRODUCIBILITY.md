# Reproducibility notes

**Hardware / software used for every reported number.** 2x NVIDIA H100 NVL (94 GB, driver 580.159.03), one process per
GPU, Linux 6.8, Python 3.10.12, torch 2.5.1+cu124 (cuDNN 9.1), numpy/scipy as in `requirements.lock.txt`,
pytorch-fid 0.3.0. Upstream DPM-Solver @ `52bc3fbcd5de56d60917b826b15d2b69460fc2fa`.

**Determinism.** Strict FP32 (TF32 off for matmul and cuDNN), `cudnn.benchmark=False`, `cudnn.deterministic=True`, batch
500. Initial noise is generated on the CPU by numpy (PCG64, `SeedSequence([seed, id//1000])`), so it is
independent of GPU, batch size and resumption. On the same GPU, re-generating a chunk was bitwise identical (MD5 of
the chunk file unchanged after deletion and resume). Bitwise equality across GPU models, drivers or library versions is
**not** guaranteed. Expect tiny float differences that can move FID by roughly 1e-3 or less, far below the seed s.d.

**Seeds (all fixed in `src/fewstep/noise.py`, frozen in `results/frozen_protocol.json`).** Calibration 31001 (128 images),
validation 32001 (256), reference convergence 33001 (32), evaluation 41001/41002/41003 (5,000 each), confirmation and
reproduction 51001 (50,000). Displayed images: ids 0–5 of seed 41001, fixed before running.

**Sample counts.** Every FID is labelled by sample count (FID-5k or FID-50k). `scripts/aggregate.py` asserts that the
generated count equals the configured count for every run, so a 5k run cannot be recorded as 50k.

**Re-evaluation without re-sampling.** `runs/<id>/gen_stats.npz` (μ, Σ; git-ignored, kept on the server) suffices for FID. `feats.npy` (git-ignored)
and the uint8 chunks (git-ignored) allow KID and precision/recall to be recomputed. `scripts/fid_cpu.py` recomputes FID with
pytorch-fid's own scipy routine. Across all runs it agrees with the reported GPU-float64 value to within 1e-8 (see `fid_abs_diff_gpu_vs_scipy`
in each `metrics.json`).

**Budget.** `results/budget_ledger.csv` lists every GPU process (wall time x devices, including model loading and
CPU-bound evaluation inside the process). An aborted run that died without writing its entry was added manually with
conservative bounds.

**From scratch.**
```bash
scripts/setup_env.sh && source .venv/bin/activate && python scripts/download.py
python scripts/run_tests.py && python scripts/real_stats.py && python scripts/pilot.py
python scripts/calibrate.py && python scripts/validate_grids.py && python scripts/freeze_protocol.py
for s in C E C3M D R RV1 RV1b; do python scripts/sample.py --stage $s; done
python scripts/diag_propagation.py
scripts/build_report.sh
```

**Git history.** Large `gen_stats.npz` files were removed from history with `git filter-branch` (DECISIONS D19). Commit
hashes changed, but messages and dates did not. The protocol-freeze commit is the one titled "Calibration, validation,
frozen protocol (before Stage C evaluation)".

**CIFAR-10 source.** The real features come from the HF parquet mirror `uoft-cs/cifar10`. Its train split equals the
canonical Toronto archive as a multiset of (image, label) pairs (`scripts/check_cifar_sources.py`,
`results/real/cifar_source_check.json`). The order differs, and the fixed 5k precision/recall subset is defined in the
HF order.
