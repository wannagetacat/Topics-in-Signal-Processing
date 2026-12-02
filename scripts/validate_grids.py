"""Stage B validation: finiteness / range / paired reference-endpoint error of every solver x grid x NFE on the
fixed validation noise (seed 32001, 256 images), and the 256-vs-512 NFE reference-convergence check on a
separate 32-image noise set (seed 33001).

python scripts/validate_grids.py
Outputs results/validation/validation.json (+ endpoints .npy for re-analysis).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fewstep import paths  # noqa: E402
from fewstep.grids import load_grid, official_grid  # noqa: E402
from fewstep.model import load_model, to_uint8  # noqa: E402
from fewstep.noise import SEEDS, noise_range  # noqa: E402
from fewstep.runlog import Timer, environment, gpu_session, set_numerics, stamp, write_json  # noqa: E402
from fewstep.solver import SOLVERS, Sampler  # noqa: E402

GRIDS = ["uniform_t", "uniform_logsnr", "calibrated_error", "reverse_weight", "calibrated_error_cal32"]
NFES = [5, 10, 20]
BS = 256


def endpoint_errors(x, ref):
    d = (x - ref).double()
    u = to_uint8(x).astype(np.float64) - to_uint8(ref).astype(np.float64)
    per_img = d.pow(2).mean(dim=(1, 2, 3)).cpu().numpy()
    return {"mse": float(per_img.mean()), "mse_per_image_sd": float(per_img.std(ddof=1)),
            "mse_clipped": float((x.clamp(-1, 1) - ref.clamp(-1, 1)).double().pow(2).mean()),
            "uint8_rmse": float(np.sqrt((u ** 2).mean())),
            "finite": bool(torch.isfinite(x).all()), "min": float(x.min()), "max": float(x.max()),
            "frac_outside_pm1.05": float((x.abs() > 1.05).float().mean())}


def main():
    out = paths.RESULTS / "validation"
    out.mkdir(parents=True, exist_ok=True)
    res = {"time": stamp(), "env": environment()}
    with gpu_session("B", "validation+refconv"):
        res["numerics"] = set_numerics("fp32")
        model, config = load_model("cuda")
        s = Sampler(model, config)
        # ---- reference convergence (separate 32 noises) ----
        xr = noise_range(SEEDS["refconv"], 0, 32).cuda()
        with torch.inference_mode():
            ref256 = s.sample(SOLVERS["dpmpp2m"], xr.clone(), official_grid(s.ns, "logSNR", 256, "cuda"), 256)
            ref512 = s.sample(SOLVERS["dpmpp2m"], xr.clone(), official_grid(s.ns, "logSNR", 512, "cuda"), 512)
            coarse = {}
            for name in ["ddim", "dpmpp2m"]:
                for g in ["uniform_logsnr", "calibrated_error"]:
                    ts, _ = load_grid(paths.GRIDS / f"{g}_nfe20.json", "cuda")
                    coarse[f"{name}/{g}/20"] = endpoint_errors(s.sample(SOLVERS[name], xr.clone(), ts, 20), ref512)["mse"]
        res["reference_convergence"] = {
            "seed": SEEDS["refconv"], "n": 32, "mse_256_vs_512": endpoint_errors(ref256, ref512),
            "coarse_mse_vs_512_at_nfe20": coarse,
            "ratio_ref_error_to_smallest_coarse": endpoint_errors(ref256, ref512)["mse"] / min(coarse.values())}
        # ---- validation set ----
        xv = noise_range(SEEDS["validation"], 0, 256).cuda()
        with torch.inference_mode(), Timer() as t_ref:
            ref = s.sample(SOLVERS["dpmpp2m"], xv.clone(), official_grid(s.ns, "logSNR", 256, "cuda"), 256)
        res["validation_reference"] = {"solver": "dpmpp2m", "nfe": 256, "grid": "uniform_logsnr",
                                       "seed": SEEDS["validation"], "n": 256, "wall_s": t_ref.s}
        np.save(out / "val_reference_endpoints.npy", ref.cpu().numpy())
        rows = []
        for name in ["ddim", "dpmpp2m"]:
            for g in GRIDS:
                for n in NFES:
                    ts, gobj = load_grid(paths.GRIDS / f"{g}_nfe{n}.json", "cuda")
                    s.counter.reset()
                    with torch.inference_mode():
                        x = s.sample(SOLVERS[name], xv.clone(), ts, requested_nfe=n)
                    row = {"solver": name, "grid": g, "nfe": n, "actual_calls": s.counter.calls,
                           "grid_sha256_16": gobj["sha256_16"], **endpoint_errors(x, ref)}
                    rows.append(row)
                    print(row, flush=True)
        # official sample.sh solver (3M) at 10 NFE, logSNR -- diagnostic only
        ts, gobj = load_grid(paths.GRIDS / "uniform_logsnr_nfe10.json", "cuda")
        with torch.inference_mode():
            x = s.sample(SOLVERS["dpmpp3m_official"], xv.clone(), ts, requested_nfe=10)
        rows.append({"solver": "dpmpp3m_official", "grid": "uniform_logsnr", "nfe": 10, "actual_calls": 10,
                     "grid_sha256_16": gobj["sha256_16"], **endpoint_errors(x, ref)})
        res["rows"] = rows
        res["all_finite"] = all(r["finite"] for r in rows)
    write_json(out / "validation.json", res)
    print(res["reference_convergence"], res["all_finite"])


if __name__ == "__main__":
    main()
