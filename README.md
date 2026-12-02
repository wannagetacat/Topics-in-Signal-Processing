# Few-Step Diffusion Sampling on CIFAR-10: a calibration-based study of error-aware timestep allocation

Course mini-project (Track C, fast sampling). Anonymous: author name and student ID were not provided.

We reproduce few-step deterministic sampling (DDIM and DPM-Solver++(2M)) with the official DPM-Solver code and the
public CIFAR-10 DDPM checkpoint. The extension builds a fixed time grid from the measured local DDIM step-doubling
error on separate calibration trajectories, then compares it with uniform-t and uniform-log-SNR grids at an
equal, counted number of U-Net calls (NFE).

* Paper (4 pages, NeurIPS 2026 style, preprint option): `deliverables/final_report.pdf` (source: `report/`, zipped in `deliverables/final_report_source.zip`)
* Proposal (1 page): `deliverables/proposal/proposal.pdf`
* Korean summary: `deliverables/korean_summary.md`; AI use: `deliverables/AI_USAGE.md`; reproducibility notes: `deliverables/REPRODUCIBILITY.md`
* Progress, incidents and decisions: `STATUS.md`, `DECISIONS.md`. GPU ledger: `results/budget_ledger.csv`

<!-- RESULTS-SUMMARY -->

## 1. Install

Tested on Linux, Python 3.10.12, torch 2.5.1+cu124, 2x NVIDIA H100 NVL (driver 580.159.03).
```bash
scripts/setup_env.sh          # uv venv (.venv) + pinned deps (requirements.lock.txt) + upstream checkout
source .venv/bin/activate
python scripts/download.py    # checkpoint (MD5 vs official registry), official FID stats, CIFAR-10 train (hash-checked)
```
Upstream: `third_party/dpm-solver` = https://github.com/LuChengTHU/dpm-solver @ `52bc3fbcd5de56d60917b826b15d2b69460fc2fa`
(MIT licence, unmodified). Checkpoint: official registry key `ema_cifar10`
(`ema_diffusion_cifar10_model/model-790000.ckpt`, MD5 `1fa350b952534ae442b1d5235cce5cd3`,
SHA-256 `751666384af5152b673fb00de447878b0d1843420a5609f9bf0a0dd38c118517`) → `assets/checkpoints/model-790000.ckpt`
(not in git).

## 2. Pipeline (GPU) — one command per stage

All GPU commands append their wall time to `results/budget_ledger.csv`. Use `CUDA_VISIBLE_DEVICES` to pick a GPU.
Every sampling command is resumable: re-running it reuses 1000-image chunks whose config hash and image ids match.

| Step | Command | Output |
|---|---|---|
| smoke (64 images) | `python scripts/smoke.py` | `results/stageA/smoke.json`, `smoke_ddim_top_2m_bottom.png` |
| validation tests (24) | `python scripts/run_tests.py` | `results/stageA/pytest_junit.xml`, `ddim_equivalence.json` |
| real features / FID-stats check | `python scripts/real_stats.py` | `results/real/real_stats.json` (+ features, git-ignored) |
| pilot + budget plan | `python scripts/pilot.py` | `results/stageA/pilot.json`, `results/budget_plan.json` |
| calibration + grids | `python scripts/calibrate.py` | `results/calibration/`, `results/grids/*.json` |
| validation of grids | `python scripts/validate_grids.py` | `results/validation/validation.json` |
| freeze protocol | `python scripts/freeze_protocol.py` | `results/frozen_protocol.json` |
| Stage C (54 cells x 5k) | `python scripts/sample.py --stage C [--shard i --num-shards 2]` | `runs/C_*` |
| Stage E (reverse-weight ablation) | `python scripts/sample.py --stage E` | `runs/E_*` |
| official 3M check | `python scripts/sample.py --stage C3M` | `runs/C3M_*` |
| Stage D (4 x 50k, 10 NFE) | `python scripts/sample.py --stage D` | `runs/D_*` |
| reproduction rows (3 x 50k) | `python scripts/sample.py --stage R` | `runs/R_*` |
| error-propagation diagnostic | `python scripts/diag_propagation.py` | `results/diagnostics/error_propagation.json` |

Each `runs/<run_id>/` holds `config.json` (resolved config + hash, grid time points, numerics), `sample_meta.json`
(per-chunk wall time, U-Net calls, peak memory, environment, checkpoint SHA-256), `metrics.json` (FID, KID,
precision/recall, evaluator, sample count), `gen_stats.npz` (generated μ, Σ), and the fixed-id sample strip
`samples_ids0-15.png`. The uint8 image chunks and `feats.npy` are git-ignored but are kept on the server for
re-evaluation without re-sampling.

## 3. Tables and figures from saved results (CPU only)

```bash
python scripts/aggregate.py     # results/all_runs.csv, summary_stageC.csv, paired_*.csv, summary.json
python scripts/fid_cpu.py       # optional: adds pytorch-fid scipy-sqrtm FID to every metrics.json (cross-check)
python scripts/make_tables.py   # report/generated/{macros,tab_repro,tab_main,tab_cost}.tex
python scripts/plot.py          # figures/fig1_fid_vs_nfe.pdf, fig2_diagnostics.pdf, fig3_samples.pdf
cd report && latexmk -pdf main.tex
```

| Paper item | Data | Produced by |
|---|---|---|
| Table 1 (reproduction) | `runs/R_*`, `runs/D_ddim_uniform_logsnr_*` | `make_tables.py` → `tab_repro.tex` |
| Table 2 (10-NFE comparison) | `runs/C_*nfe10*`, `runs/E_*`, `runs/C3M_*`, `runs/D_*`, `results/validation/validation.json` | `make_tables.py` → `tab_main.tex` |
| Table 3 (cost) | `results/calibration/calibration.json`, `results/budget_ledger.csv`, run metas | `make_tables.py` → `tab_cost.tex` |
| Figure 1 (FID vs NFE) | `results/summary_stageC.csv` (Stage C/E/C3M) | `plot.py` → `fig1_fid_vs_nfe.pdf` |
| Figure 2 (diagnostics) | `results/calibration/`, `results/grids/`, `results/diagnostics/`, `results/validation/` | `plot.py` → `fig2_diagnostics.pdf` |
| Figure 3 (samples, ids 0–5 of seed 41001) | `runs/C_*_s41001_*/vis_ids0-15_uint8.npy` | `plot.py` → `fig3_samples.pdf` |
| All numbers in the text | `report/generated/macros.tex` (`\val{key}`) | `make_tables.py` |

## 4. Protocol in one paragraph

Model: CIFAR-10 DDPM EMA U-Net (35.7M params, ε-prediction, linear β 1e-4→0.02, 1000 steps; never modified).
Time range t∈[1e-3, 1], no denoise-to-zero, no thresholding, no guidance. Solvers: DDIM (η=0) = official DPM-Solver-1;
DPM-Solver++(2M) (data prediction, 1st-order warm-up, `lower_order_final=True`). Grids: G1 uniform-t, G2 uniform-λ
(official `get_time_steps`), G3 calibrated (`scripts/calibrate.py`): 64 intervals of normalised λ, DDIM full vs two half
steps from 2M-256 reference states on 128 calibration noises; q=0.2/M+0.8·w/Σw with w=(√e+δ)^{1/2}; CDF inversion.
Numerics: strict FP32 (TF32 off), batch 500. Noise: per-image indexed (`src/fewstep/noise.py`), identical across all
conditions. Seeds: calibration 31001, validation 32001, reference-convergence 33001, evaluation 41001/41002/41003 (5k
each), confirmation 51001 (50k). FID: pytorch-fid Inception pool3 vs the official `fid_stats_cifar10_train_pytorch.npz`
(our pipeline reproduces those stats to FID 2e-8). FID-5k and FID-50k are reported separately.

## 5. Tests

`python scripts/run_tests.py` (GPU) checks: custom-grid sampler == official `DPM_Solver.sample` bitwise (DDIM/2M/3M,
logSNR/time-uniform, NFE 5/10/20); == official runner `Diffusion.sample_image` (sample.sh CIFAR-10 config); DDIM
(original `generalized_steps`) vs DPM-Solver-1 (max |Δ| 7e-6); exact NFE counting and refusal of mismatched NFE;
eval-mode determinism; grid monotonicity / endpoints / file round-trip; indexed noise batch/resume independence; uint8
conversion == PNG round-trip.

## 6. Layout

```
src/fewstep/   model.py (checkpoint, call counter) solver.py (custom-grid official sampler) grids.py noise.py
               metrics.py pipeline.py cells.py runlog.py data.py paths.py
scripts/       setup_env.sh download.py smoke.py run_tests.py real_stats.py pilot.py calibrate.py validate_grids.py
               freeze_protocol.py sample.py diag_propagation.py aggregate.py fid_cpu.py make_tables.py plot.py
               build_report.sh queue_after_C.sh
tests/         test_official_equivalence.py
results/       all JSON/CSV results, grids, ledger, frozen protocol, reproduction_target.json
runs/          per-cell configs, metas, metrics, statistics, sample strips
figures/ report/ deliverables/ references/ (hand-off package, lecture excerpts, official snapshot, papers)
```

## 7. Licences and attribution

Upstream DPM-Solver code: MIT (see `third_party/dpm-solver/LICENSE`; cloned by `setup_env.sh`). The DDPM checkpoint is from
Ho et al. (2020), converted by pesser/pytorch_diffusion and distributed through the official DPM-Solver registry.
`report/style/neurips_2026.sty` is the unmodified official NeurIPS 2026 style file. This repository's own code: MIT (`LICENSE`).
