# DECISIONS

Chronological log of protocol and implementation decisions (KST). Each entry: decision, reason, impact.

## 2026-12-03 (KST) — set-up and Stage A

- **D1. Project location / environment.** Repository at `fewstep_diffusion/`, isolated `uv` venv (`.venv`, Python 3.10.12),
  torch 2.5.1+cu124. Lock file: `requirements.lock.txt`. Server: 2x NVIDIA H100 NVL (94 GB), driver 580.159.03, no
  job scheduler, internet available, TeX Live + Poppler present. No other user jobs were running on the GPUs.
- **D2. Upstream pinned.** `third_party/dpm-solver` = LuChengTHU/dpm-solver @ `52bc3fbcd5de56d60917b826b15d2b69460fc2fa`
  (MIT licence kept). SHA-256 of README / cifar10.yml / ckpt_util.py / sample.sh equal the hand-off snapshot.
  Upstream files are **not modified**. Two environment shims instead:
  (a) `runners/diffusion.py` contains an unused `from tkinter import E`; the server has no Tk, so `fewstep.paths`
  inserts an inert `tkinter` stub module when Tk is missing; (b) `lmdb` installed because upstream `datasets/` imports it.
- **D3. Checkpoint.** Official registry entry `ema_cifar10`, URL `https://heibox.uni-heidelberg.de/f/2e4f01e2d9ee49bab1d5/?dl=1`
  (302 -> octet-stream, 143,046,049 bytes). MD5 `1fa350b952534ae442b1d5235cce5cd3` == registry. SHA-256
  `751666384af5152b673fb00de447878b0d1843420a5609f9bf0a0dd38c118517`. One checkpoint for every experiment.
- **D4. FID reference.** Official `fid_stats_cifar10_train_pytorch.npz` (Google-Drive id `1uSsoRN1aaVk3WGUGTUu30pR0Nw9-3qLA`,
  SHA-256 `02c0680d…80bb3`). Feature extractor = `pytorch_fid.inception.InceptionV3` (what upstream `evaluate/fid_score.py`
  imports), FID weights `pt_inception-2015-12-05-6726825d.pth`. Verified: our own features of the 50k CIFAR-10 train images
  (HF mirror `uoft-cs/cifar10`) give FID 2.2e-8 against the official stats (max |Δμ| = 1.8e-6), so the pipeline and the
  reference set are consistent. Clean-FID is **not** used (no mixing of implementations).
- **D5. Images are evaluated in memory** as uint8 produced exactly like the official runner (clamp((x+1)/2) then
  `save_image` quantisation `x*255+0.5`). Test: identical to writing PNG with `torchvision.utils.save_image` and reading back.
- **D6. Custom time grids.** Official `DPM_Solver.sample()` takes no time vector. `GridDPMSolver.sample_grid` is a verbatim
  copy of the multistep branch taking `timesteps`; tests show bitwise equality with official `sample()` for DDIM/2M/3M,
  logSNR/time-uniform, NFE 5/10/20, and with the official runner's `Diffusion.sample_image` (sample.sh CIFAR-10 config).
- **D7. DDIM implementation** = official DPM-Solver-1 (noise-prediction form, `algorithm_type='dpmsolver'`, order 1).
  Verified against the original DDIM code (`functions/denoising.generalized_steps`, η=0) on integer indices
  t=(n+1)/1000: max |Δ| 7.1e-6, RMS 7.5e-7 (fp32). Noise- vs data-prediction first-order forms differ by ≤1.0e-5.
- **D8. DPM-Solver++(2M)** = `algorithm_type='dpmsolver++'`, multistep, order 2, `solver_type='dpmsolver'`, first step 1st
  order (warm-up), `lower_order_final=True` (library default; only affects NFE=5 because the rule applies when steps<10).
  The official runner's CLI default is `lower_order_final=False`; we keep that for the separate 3M sample.sh check.
- **D9. NFE accounting.** A counter wraps the U-Net. Multistep with N steps = N calls (verified for every cell, run aborts
  otherwise). No denoise-to-zero, no guidance, no thresholding. Calibration/teacher calls are counted separately.
- **D10. Precision = strict FP32** (TF32 disabled for matmul and cuDNN). Pilot (batch 500, 10 NFE, H100 NVL):
  FP32 ~202 img/s; TF32 ~610 img/s (RMSE vs FP32 8e-4, 8% of uint8 pixels change); BF16 autocast ~630 img/s
  (RMSE 1.6e-2, 77% of pixels change). Since the full plan fits the budget in FP32 (projection 1.2 device-h, 2.3 with 2x
  safety), we keep the original precision to avoid a confound.
- **D11. Batch size = 500** (throughput plateau: 128 -> 189, 250 -> 194, 500 -> 202, 1000 -> 200 img/s). The hand-off
  suggested 16-128; on a 94 GB H100 larger batches were measured as well and 500 chosen. Noise is indexed per image,
  so batch size cannot change samples.
- **D12. Indexed noise.** Image `i` of seed `s`: numpy PCG64(SeedSequence([s, i//1000])) chunk of 1000 standard normals
  (CPU, float32), row `i%1000`. Batch- and resume-independent (tested). Seeds: calibration 31001, validation 32001,
  reference-convergence 33001 (32 images), evaluation 41001-41003, confirmation 51001. Visualisation ids 0-15 fixed.

## Stage B — calibration and grids

- **D13. Calibration as specified** (M=64 intervals of normalised λ; reference DPM-Solver++(2M) 256 NFE uniform-logSNR;
  boundaries exactly on the reference grid (every 4 steps), r-midpoint = reference point 4j+2; DDIM full vs two half steps
  sharing the first ε; `e_j` mean over 128 images and pixels; `d=sqrt(e)`, `w=sqrt(d+δ)`, `q=0.2/M+0.8 w/Σw`,
  δ=max(1e-12,1e-6·median d)=8.2e-11; CDF inversion with linear interpolation; endpoints fixed). Cost: 384 batched calls
  (49,152 image-evals), 26.5 s GPU compute. Uniform q through the same path reproduces G2 to 6e-8 in t.
- **D14. Observation (not a protocol change).** The defect profile is unimodal, peaked mid-range (λ≈−0.5, t≈0.36), three
  orders of magnitude smaller near both ends. Consequently the pre-registered reverse-weight ablation produces a grid close
  to G3 (10-NFE r-endpoints differ by ≤0.03), so this ablation has weak contrast. Kept as pre-specified; reported as a
  limitation. The calibration-size check (32 vs 128 images) is free (per-image defects stored): 10-NFE r-endpoints
  differ by ≤0.002.
- **D15. Validation (seed 32001, 256 imgs) passed numerically** (all finite, no blow-ups; max |x| ≤ 1.43). Paired endpoint
  MSE vs the 256-NFE reference shows G3 is *worse* than uniform-logSNR at 5/10 NFE for both solvers and uniform-t is best
  for DDIM. This is a scientific result, not a numerical failure, so the rule was **not** changed. The reference is
  converged: 256 vs 512 NFE MSE 2.5e-8 = 3.4e-5 of the smallest 20-NFE coarse error.
- **D16. Protocol frozen** (`results/frozen_protocol.json`, git commit "Calibration, validation, frozen protocol") before
  any FID of the main matrix.

## Reproduction target

- **D17. Paper rows (verified in the arXiv v3 PDF, `references/papers/`):** DPM-Solver (Lu et al., NeurIPS 2022),
  App. E.5 Table 4, CIFAR-10 discrete DDPM [Ho et al.] linear schedule, **DDIM with quadratic time steps** (code of Song et
  al.), FID with 50K samples: 13.58 (NFE 10), 6.94 (NFE 20). This setting is reproducible exactly with the official runner's
  `generalized` + `quad` path (same checkpoint, η=0). Table 6 row "DPM-Solver-1, ε=1e-3, Type-2 discrete, uniform λ":
  16.69 (10), 8.90 (20). Our DDIM/uniform-logSNR uses the pinned code's time conversion t_in=(t−1/N)·1000 with schedule
  knots at t=(n+1)/N, which is the paper's *Type-1*-style scaling, not Type-2 -> only approximate comparison.
  The paper does not state the FID implementation / reference statistics; we use the official repo's stats. The
  DPM-Solver++ paper has no CIFAR-10 table; the sample.sh 3M configuration therefore has no published number (we only
  report our measurement). Details: `results/reproduction_target.json`.

## After Stage C/D (2026-12-03 ~01:50 KST)

- **D18. Extra reproduction stage RV1 (added after seeing a result, clearly labelled).** Stage D gave DDIM/uniform-λ
  10 NFE FID-50k = 20.98 vs. 16.69 in DPM-Solver Table 6 (gap +4.3), while the exact-code-path DDIM-quadratic row matched
  (13.44 vs 13.58). Upstream git history shows that the paper-era implementation (initial commit `8575f52`, 2022-08-07)
  did **not** use the discrete α schedule: it treated the DDPM as the continuous linear VP-SDE (β₀=0.1, β₁=20) and fed
  the network `time_input_type='2'` (t_in = 999·t), i.e. the paper's "Type-2". To test whether this implementation
  difference explains the gap, `third_party/dpm_solver_v1_8575f52/dpm_solver_v1.py` (unmodified `git show`) is run as
  DPM-Solver-1, uniform logSNR, ε=1e-3, Type-2, NFE 10 and 20, 50k samples, seed 51001 (stage `RV1`).
  It does not change any main-matrix result or grid; it only qualifies the reproduction claim. Smoke test: 10 counted
  calls for 10 steps, finite outputs, RMS difference to the current-code DDIM endpoints 0.005 on 8 images.
- **D19. Git hygiene.** `runs/*/gen_stats.npz` (33 MB each) were removed from git history (`git filter-branch`); they
  stay on disk for re-evaluation. Commit hashes before this rewrite (e.g. the protocol-freeze commit) changed; commit
  messages and author dates are preserved.
- **D20. CIFAR-10 source.** The canonical Toronto archive finished downloading (MD5 c58f3010…, matches the official
  value) after the real features had been computed from the HF parquet mirror. `scripts/check_cifar_sources.py`
  verifies that both sources contain identical training images (see results/real/cifar_source_check.json).
- **D21. RV1 result refutes the D18 hypothesis.** Paper-era code with Type-2 gives FID-50k 24.59 at 10 NFE (further from
  16.69 than the pinned code's 20.98). As the **last** reproduction diagnostic (declared before running, regardless of its
  outcome), the paper-era code is run once more with its example-config default `time_input_type='1'` at 10 NFE (stage
  `RV1b`). No further variants will be tried; remaining gaps are reported as unexplained.
- **D22. Reproduction diagnostics closed.** RV1 (paper-era, Type-2): 24.59 / 11.75 at NFE 10 / 20; RV1b (paper-era,
  Type-1): 20.35 at NFE 10. Neither the implementation version nor the time-input type closes the +4.3 gap to Table 6
  (16.69) at 10 NFE. Reported as unexplained (untested possibilities: a different noise draw, undocumented settings
  of the paper's runs, or a different FID pipeline). Because the Table-4 DDIM-quadratic rows of the same paper reproduce
  within 0.15 with our checkpoint and FID pipeline, those two are an unlikely sole cause. No further reproduction runs.
- **D23. Author metadata (2026-12-03).** The user provided name and student ID; they were inserted into the report and
  the proposal. This server's pdfLaTeX has no Korean support (no kotex/CJK; lualatex fails to load fonts), so the
  Hangul name is rendered by `scripts/make_author_name.py` as a vector PDF (WenQuanYi Zen Hei embedded, text extractable)
  and included inline. Name and ID share one line to keep the report at exactly 4 pages. No affiliation was added.
