"""Time grids: uniform-t (G1), uniform-logSNR (G2), calibrated-error (G3) and the reverse-weight ablation.

lambda(t) = log alpha_t - log sigma_t (half log-SNR) as in the official NoiseScheduleVP.marginal_lambda.
Progress clock r in [0,1]: lambda(r) = (1-r) lambda(T) + r lambda(t_min); t(r) = inverse_lambda(lambda(r)).
"""
import hashlib
import json

import numpy as np
import torch

from .solver import T_END, T_START, DPM_Solver

GRID_NAMES = ["uniform_t", "uniform_logsnr", "calibrated_error"]
ABLATION_GRIDS = ["reverse_weight"]


def official_grid(ns, skip_type, n, device):
    """Exactly the official DPM_Solver.get_time_steps (model function is not used)."""
    dummy = DPM_Solver(lambda x, t: x, ns, algorithm_type="dpmsolver++")
    return dummy.get_time_steps(skip_type=skip_type, t_T=T_START, t_0=T_END, N=n, device=device)


def lambda_range(ns, device):
    lam_T = ns.marginal_lambda(torch.tensor(T_START).to(device))
    lam_0 = ns.marginal_lambda(torch.tensor(T_END).to(device))
    return lam_T.reshape(()), lam_0.reshape(())


def r_to_t(ns, r, device):
    """r (float64 numpy, endpoints exactly 0 and 1) -> float32 time tensor via official inverse_lambda.
    Endpoint lambdas are set to the exact float32 lambda(T), lambda(t_min) as torch.linspace does for G2."""
    lam_T, lam_0 = lambda_range(ns, device)
    lt, l0 = float(lam_T.cpu()), float(lam_0.cpu())
    lam = torch.tensor(lt + np.asarray(r, np.float64) * (l0 - lt), dtype=torch.float32)
    lam[0], lam[-1] = lam_T.cpu(), lam_0.cpu()
    return ns.inverse_lambda(lam.to(device))


def mass_from_defect(e, floor=0.2, reverse=False):
    """e_j: squared DDIM step-doubling defect per r-interval (mean over images & pixels).
    d = sqrt(e) (RMS defect), w = sqrt(d + delta), q = floor/M + (1-floor) * w / sum(w).
    Final weights therefore scale like e^(1/4). reverse=True flips w across intervals (ablation)."""
    e = np.asarray(e, np.float64)
    M = len(e)
    if not np.all(np.isfinite(e)) or np.any(e < 0):
        raise ValueError("defects must be finite and non-negative")
    d = np.sqrt(e)
    delta = max(1e-12, 1e-6 * float(np.median(d)))
    w = np.sqrt(d + delta)
    if reverse:
        w = w[::-1].copy()
    if w.sum() <= 0:
        return None, {"delta": delta, "fallback": "uniform_logsnr"}
    q = floor / M + (1 - floor) * w / w.sum()
    return q, {"delta": delta, "fallback": None, "d": d.tolist(), "w": w.tolist()}


def invert_cdf(q, n):
    """q: interval masses on the uniform r-partition with M intervals. Returns n+1 r endpoints whose
    cumulative mass is i/n, using linear interpolation inside each interval; endpoints fixed to 0, 1."""
    q = np.asarray(q, np.float64)
    M = len(q)
    edges = np.linspace(0.0, 1.0, M + 1)
    cdf = np.concatenate([[0.0], np.cumsum(q)])
    cdf /= cdf[-1]
    targets = np.arange(n + 1) / n
    r = np.interp(targets, cdf, edges)  # cdf strictly increasing since q >= floor/M > 0
    r[0], r[-1] = 0.0, 1.0
    return r


def check_grid(ts, n, min_gap=1e-7):
    ts64 = ts.detach().double().cpu().numpy()
    problems = []
    if len(ts64) != n + 1:
        problems.append(f"length {len(ts64)} != {n + 1}")
    if not np.all(np.isfinite(ts64)):
        problems.append("non-finite")
    gaps = -np.diff(ts64)
    if np.any(gaps <= 0):
        problems.append("not strictly decreasing / duplicate endpoints")
    if np.any(gaps < min_gap):
        problems.append(f"gap below {min_gap}: {gaps.min()}")
    if abs(ts64[0] - T_START) > 1e-5 or abs(ts64[-1] - T_END) > 1e-6:
        problems.append(f"endpoints {ts64[0]}, {ts64[-1]}")
    return problems


def grid_hash(ts):
    a = ts.detach().cpu().to(torch.float32).numpy().tobytes()
    return hashlib.sha256(a).hexdigest()[:16]


def save_grid(path, name, n, ts, ns, extra=None):
    lam = ns.marginal_lambda(ts).detach().cpu().double().numpy()
    obj = {
        "name": name, "nfe": n, "num_endpoints": n + 1,
        "t": [float(v) for v in ts.detach().cpu().to(torch.float32).numpy()],  # exact float32 values
        "lambda": lam.tolist(),
        "sha256_16": grid_hash(ts),
        "checks": check_grid(ts, n),
    }
    if extra:
        obj.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    return obj


def load_grid(path, device):
    with open(path) as f:
        obj = json.load(f)
    ts = torch.tensor(obj["t"], dtype=torch.float32, device=device)
    assert grid_hash(ts) == obj["sha256_16"], "grid hash mismatch"
    return ts, obj
