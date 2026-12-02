"""Stage B: calibrate the DDIM step-doubling defect on a normalized log-SNR progress clock and build grids.

python scripts/calibrate.py
Outputs: results/calibration/calibration.json, results/calibration/defect_per_image.npy,
         results/grids/{uniform_t,uniform_logsnr,calibrated_error,reverse_weight,calibrated_error_cal32}_nfe{5,10,20}.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fewstep import paths  # noqa: E402
from fewstep.grids import (check_grid, invert_cdf, mass_from_defect, official_grid, r_to_t,  # noqa: E402
                           save_grid)
from fewstep.model import load_model  # noqa: E402
from fewstep.noise import SEEDS, noise_range  # noqa: E402
from fewstep.runlog import Timer, environment, gpu_session, set_numerics, stamp, write_json  # noqa: E402
from fewstep.solver import SOLVERS, Sampler  # noqa: E402

M = 64            # r-intervals
REF_NFE = 256     # DPM-Solver++(2M) reference on uniform-logSNR; boundaries are every REF_NFE/M = 4 steps
N_CAL = 128
NFES = [5, 10, 20]
FLOOR = 0.2


def main():
    out = paths.RESULTS / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    with gpu_session("B", "calibration"):
        numerics = set_numerics("fp32")
        model, config = load_model("cuda")
        s = Sampler(model, config)
        ns = s.ns
        x = noise_range(SEEDS["calibration"], 0, N_CAL).cuda()
        ts_ref = official_grid(ns, "logSNR", REF_NFE, "cuda")
        stride = REF_NFE // M
        s.counter.reset()
        with Timer() as t_total:
            with torch.inference_mode(), Timer() as t_ref:
                _, inter = s.sample(SOLVERS["dpmpp2m"], x.clone(), ts_ref, requested_nfe=REF_NFE,
                                    return_intermediate=True)
            ref_calls = s.counter.calls
            assert len(inter) == REF_NFE + 1
            boundary_states = [inter[stride * j] for j in range(M + 1)]
            # DDIM (DPM-Solver-1, noise prediction) full step vs two half steps (midpoint in r, i.e. in lambda)
            ddim = s.solver(SOLVERS["ddim"])
            defect = np.zeros((M, N_CAL))
            s.counter.reset()
            with torch.inference_mode(), Timer() as t_def:
                for j in range(M):
                    xs = boundary_states[j]
                    t_s = ts_ref[stride * j: stride * j + 1]
                    t_m = ts_ref[stride * j + stride // 2: stride * j + stride // 2 + 1]
                    t_t = ts_ref[stride * (j + 1): stride * (j + 1) + 1]
                    eps_s = ddim.model_fn(xs, t_s)  # shared first evaluation
                    a = ddim.dpm_solver_first_update(xs, t_s, t_t, model_s=eps_s)
                    b1 = ddim.dpm_solver_first_update(xs, t_s, t_m, model_s=eps_s)
                    b = ddim.dpm_solver_first_update(b1, t_m, t_t)
                    defect[j] = (a - b).pow(2).mean(dim=(1, 2, 3)).double().cpu().numpy()
            defect_calls = s.counter.calls
        assert np.all(np.isfinite(defect))
        lam = ns.marginal_lambda(ts_ref).double().cpu().numpy()
        cal_record = {
            "time": stamp(), "env": environment(), "numerics": numerics,
            "seed": SEEDS["calibration"], "num_images": N_CAL, "M": M, "reference": {
                "solver": "dpmpp2m", "nfe": REF_NFE, "grid": "uniform_logsnr",
                "boundaries_exactly_on_grid": True, "stride": stride},
            "unet_calls": {"reference_batched_calls": ref_calls, "reference_image_evals": ref_calls * N_CAL,
                           "defect_batched_calls": defect_calls, "defect_image_evals": defect_calls * N_CAL,
                           "total_image_evals": (ref_calls + defect_calls) * N_CAL},
            "wall_s": {"reference": t_ref.s, "defect": t_def.s, "total_gpu_compute": t_total.s},
            "r_edges": np.linspace(0, 1, M + 1).tolist(),
            "t_boundaries": [float(ts_ref[stride * j]) for j in range(M + 1)],
            "lambda_boundaries": [float(lam[stride * j]) for j in range(M + 1)],
            "e_mean": defect.mean(1).tolist(),
            "e_mean_cal32": defect[:, :32].mean(1).tolist(),
            "rule": "d=sqrt(e); w=sqrt(d+delta); q=0.2/M+0.8*w/sum(w); delta=max(1e-12,1e-6*median(d))",
        }
        np.save(out / "defect_per_image.npy", defect)

        # ---- grids ----
        grids_dir = paths.GRIDS
        variants = {}
        for name, e, rev in [("calibrated_error", defect.mean(1), False),
                             ("reverse_weight", defect.mean(1), True),
                             ("calibrated_error_cal32", defect[:, :32].mean(1), False)]:
            q, info = mass_from_defect(e, floor=FLOOR, reverse=rev)
            if q is None:
                raise RuntimeError(f"{name}: zero weights -> fallback to uniform_logsnr (not expected)")
            variants[name] = {"q": q.tolist(), "delta": info["delta"], "d": info["d"], "w": info["w"]}
        cal_record["variants"] = variants
        summary = {}
        for n in NFES:
            g1 = official_grid(ns, "time_uniform", n, "cuda")
            g2 = official_grid(ns, "logSNR", n, "cuda")
            save_grid(grids_dir / f"uniform_t_nfe{n}.json", "uniform_t", n, g1, ns, {"source": "official get_time_steps('time_uniform')"})
            save_grid(grids_dir / f"uniform_logsnr_nfe{n}.json", "uniform_logsnr", n, g2, ns, {"source": "official get_time_steps('logSNR')"})
            # consistency: uniform q through our CDF/r->t path reproduces G2
            g2_ours = r_to_t(ns, invert_cdf(np.ones(M) / M, n), "cuda")
            summary[f"g2_reconstruction_max_abs_t_nfe{n}"] = float((g2_ours - g2).abs().max())
            for name, v in variants.items():
                r = invert_cdf(np.array(v["q"]), n)
                tsn = r_to_t(ns, r, "cuda")
                probs = check_grid(tsn, n)
                if probs:
                    raise RuntimeError(f"{name} nfe{n}: grid problems {probs}")
                save_grid(grids_dir / f"{name}_nfe{n}.json", name, n, tsn, ns,
                          {"r": r.tolist(), "source": "scripts/calibrate.py", "calibration_seed": SEEDS["calibration"],
                           "calibration_images": 32 if name.endswith("cal32") else N_CAL})
                summary[f"{name}_nfe{n}_r"] = r.tolist()
        cal_record["grid_summary"] = summary
        write_json(out / "calibration.json", cal_record)
        print({k: v for k, v in cal_record.items() if k in ("unet_calls", "wall_s")})
        print({k: v for k, v in summary.items() if "nfe10" in k or "g2_" in k})


if __name__ == "__main__":
    main()
