"""Few-step diffusion sampling study on CIFAR-10 (DDIM / DPM-Solver++(2M), error-aware fixed grids).

All numerics for solvers and noise schedules come from the pinned official DPM-Solver code in
third_party/dpm-solver (commit 52bc3fbcd5de56d60917b826b15d2b69460fc2fa). This package only adds
(i) a custom-time-grid entry point that is a verbatim copy of the official multistep loop,
(ii) NFE counting, (iii) indexed noise, (iv) calibration of grids, (v) metrics and bookkeeping.
"""
