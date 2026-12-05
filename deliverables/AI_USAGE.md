# Use of generative AI (declaration)

This document states which generative AI tool was used in this project, how it was used, and what it produced.

**Tool.** Claude Code (Anthropic), an agentic coding assistant, run in a terminal session on the GPU server. The exact
model version as seen by the author was not verified; the session reported the model as "Claude Opus 5.5". It is a
tool, not an author.

**Division of work (as stated by the author).** The author chose the topic, planned the experiments, and set and
coordinated the overall direction of the project. AI was used for coding and for producing the tables and figures. In
addition, the tool ran the GPU experiments according to the author's plan and drafted the proposal, the report and the
documentation (details below).

**Input given to the tool.** The author's written experiment plan (topic, hypotheses, calibration rule, seeds, budget
and reporting rules), lecture notes on diffusion models, and the official DPM-Solver code. The plan and lecture notes
are not included in this repository.

**What the tool did.**
- Environment: surveyed the server, created the venv, cloned the pinned upstream code, downloaded and hash-checked the
  checkpoint, FID statistics and CIFAR-10.
- Code: wrote all code in `src/`, `scripts/`, `tests/` (custom-grid wrapper around the official sampler, calibration,
  metrics, bookkeeping, plotting, table generation).
- Experiments: designed the implementation details within the author's plan (decisions logged in `DECISIONS.md`),
  ran all GPU jobs, monitored and fixed one incident (CPU-bound FID computation, see `STATUS.md`).
- Writing: drafted the proposal, the 4-page report, the README, these documents and the Korean summary. The experimental
  numbers in the report and its tables are generated from result files by `scripts/make_tables.py` (`\val{...}`
  macros). A few fixed constants are typed in the LaTeX and were checked against the result/decision files: protocol
  parameters (M=64, floor 0.2, 128/256 images, seeds), the 7×10⁻⁶ DDIM equivalence, the 8% TF32 pixel change, the 35.7M
  parameter count, the "within 0.15" in the abstract, and the λ thresholds of the amplification ranges.
- Post-hoc analysis: after Stage D showed a reproduction gap, the tool proposed and ran the extra paper-era code runs
  `RV1`/`RV1b` (DECISIONS D18, D21, D22). They are labelled as post hoc in the report.
- Literature: extracted the reproduction targets from the DPM-Solver paper PDF (Tables 4 and 6)
  and bibliographic data from arXiv/PMLR pages. Wording about related work (AYS, EDM) is based on abstracts. The
  full AYS paper was **not** read by the tool.

**Points that need human judgement.**
1. The interpretation in Sections 4–5 of the report, especially the hedged explanation of why G3 helps FID.
2. Citations: titles, venues and years in `report/references.bib`.
3. That this statement matches how the author actually used the tool.
