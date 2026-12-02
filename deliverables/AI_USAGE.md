# Use of generative AI (declaration)

As the course allows and requires to be declared (L23, slide 30: name the tool, say how you used it and what it produced).

**Tool.** Claude Code (Anthropic), an agentic coding assistant, run in a terminal session on the GPU server. The exact
model version as seen by the author was not verified; the session reported the model as "Claude Opus 5.5". It is a
tool, not an author.

**Input given to the tool.** A human-written hand-off package (`references/HANDOFF.txt`, `START_HERE.txt`,
`experiment_plan.json`) that fixes the topic, hypotheses, calibration rule, seeds, budget and reporting rules, plus the
lecture excerpts and official code snapshot in `references/`.

**What the tool did.**
- Environment: surveyed the server, created the venv, cloned the pinned upstream code, downloaded and hash-checked the
  checkpoint, FID statistics and CIFAR-10.
- Code: wrote all code in `src/`, `scripts/`, `tests/` (custom-grid wrapper around the official sampler, calibration,
  metrics, bookkeeping, plotting, table generation).
- Experiments: designed the implementation details within the hand-off protocol (decisions logged in `DECISIONS.md`),
  ran all GPU jobs, monitored and fixed one incident (CPU-bound FID computation, see `STATUS.md`).
- Writing: drafted the proposal, the 4-page report, the README, these documents and the Korean summary. Every number
  in the report is generated from result files by `scripts/make_tables.py`, not typed by hand.
- Literature: extracted the reproduction targets from the DPM-Solver paper PDF (`references/papers/`, Tables 4 and 6)
  and bibliographic data from arXiv/PMLR pages. Wording about related work (AYS, EDM) is based on abstracts. The
  full AYS paper was **not** read by the tool.

**What a human must check before submission.**
1. The author name and student ID (deliberately left anonymous), and whether the course wants them on the report.
2. The interpretation in Sections 4–5, especially the hedged explanation of why G3 helps FID.
3. Citations: titles, venues and years in `report/references.bib`.
4. That this AI-use statement matches the course policy and how the author actually used the tool.
5. The course rule on whether references may go beyond 4 pages (the report keeps everything within 4 pages).
