"""GPU pilot: batch size / precision / throughput, Inception speed, and the budget projection.

python scripts/pilot.py
Writes results/stageA/pilot.json and results/budget_plan.json.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fewstep import metrics, paths  # noqa: E402
from fewstep.grids import official_grid  # noqa: E402
from fewstep.model import load_model, to_uint8  # noqa: E402
from fewstep.noise import noise_range  # noqa: E402
from fewstep.runlog import Timer, environment, gpu_session, ledger_total, set_numerics, stamp, write_json  # noqa: E402
from fewstep.solver import SOLVERS, Sampler  # noqa: E402

BATCHES = [16, 32, 64, 128, 250, 500, 1000]


def timed(s, spec, x, ts, reps):
    with torch.inference_mode():
        s.sample(spec, x.clone(), ts, requested_nfe=len(ts) - 1)  # warm-up
        torch.cuda.reset_peak_memory_stats()
        with Timer() as t:
            for _ in range(reps):
                s.sample(spec, x.clone(), ts, requested_nfe=len(ts) - 1)
    return t.s / reps, torch.cuda.max_memory_allocated() / 2**30


def main():
    res = {"time": stamp(), "env": environment()}
    with gpu_session("A", "pilot"):
        set_numerics("fp32")
        model, config = load_model("cuda")
        s = Sampler(model, config)
        ts10 = official_grid(s.ns, "logSNR", 10, "cuda")
        # 1) batch size sweep, strict fp32, 10 NFE
        sweep = []
        for bs in BATCHES:
            x = noise_range(41001, 0, bs).cuda()
            for name in ["ddim", "dpmpp2m"]:
                reps = max(2, 2000 // bs)
                sec, mem = timed(s, SOLVERS[name], x, ts10, reps)
                sweep.append({"batch": bs, "solver": name, "nfe": 10, "sec_per_batch": sec,
                              "images_per_s": bs / sec, "ms_per_image": 1000 * sec / bs, "peak_mem_GiB": mem})
                print(sweep[-1], flush=True)
        res["batch_sweep_fp32"] = sweep
        # 2) precision comparison at batch 500 (fixed validation noise, 2M & DDIM 10 NFE)
        x = noise_range(32001, 0, 500).cuda()
        prec = {}
        outs = {}
        for mode in ["fp32", "tf32", "bf16"]:
            set_numerics("tf32" if mode == "tf32" else "fp32")
            s2 = Sampler(model, config, autocast_dtype=torch.bfloat16 if mode == "bf16" else None)
            for name in ["ddim", "dpmpp2m"]:
                sec, mem = timed(s2, SOLVERS[name], x, ts10, 3)
                with torch.inference_mode():
                    outs[(mode, name)] = s2.sample(SOLVERS[name], x.clone(), ts10, requested_nfe=10)
                prec[f"{mode}/{name}"] = {"images_per_s": 500 / sec, "peak_mem_GiB": mem}
        for mode in ["tf32", "bf16"]:
            for name in ["ddim", "dpmpp2m"]:
                d = outs[(mode, name)] - outs[("fp32", name)]
                u = to_uint8(outs[(mode, name)]).astype(int) - to_uint8(outs[("fp32", name)]).astype(int)
                prec[f"{mode}/{name}"].update({"rmse_vs_fp32": d.pow(2).mean().sqrt().item(),
                                               "max_abs_vs_fp32": d.abs().max().item(),
                                               "uint8_frac_changed": float((u != 0).mean())})
        # reference: difference between solvers (scale of the effects we want to measure)
        prec["ddim_vs_2m_fp32_rmse"] = (outs[("fp32", "ddim")] - outs[("fp32", "dpmpp2m")]).pow(2).mean().sqrt().item()
        res["precision"] = prec
        set_numerics("fp32")
        # 3) Inception throughput (5000 images) and Frechet CPU time
        imgs = np.random.default_rng(0).integers(0, 256, (5000, 32, 32, 3), dtype=np.uint8)
        inc = metrics.InceptionFeatures("cuda")
        inc(imgs[:500])
        with Timer() as t:
            f = inc(imgs)
        res["inception"] = {"images": 5000, "seconds": t.s, "images_per_s": 5000 / t.s}
        t0 = time.perf_counter()
        metrics.fid_from_feats(f)
        res["frechet_cpu_seconds"] = time.perf_counter() - t0
    write_json(paths.RESULTS / "stageA" / "pilot.json", res)

    # ---------- budget projection (fp32, chosen batch) ----------
    best = {}
    for r in sweep:
        if r["solver"] == "dpmpp2m":
            best[r["batch"]] = r["images_per_s"]
    bs = max(best, key=best.get)
    evals_per_s = best[bs] * 10  # image-evaluations (U-Net forward per image) per second
    inc_rate = res["inception"]["images_per_s"]
    fr = res["frechet_cpu_seconds"]

    def cost(images, nfe_sum_images, n_fid):
        gen_h = nfe_sum_images / evals_per_s / 3600
        feat_h = images / inc_rate / 3600
        return {"images": images, "image_evaluations": nfe_sum_images, "gen_device_h": gen_h,
                "feature_device_h": feat_h, "frechet_cpu_h": n_fid * fr / 3600,
                "total_device_h_excl_overhead": gen_h + feat_h}

    stage_c = cost(270000, 5000 * 3 * 2 * 3 * (5 + 10 + 20), 54)
    stage_d = cost(200000, 50000 * 4 * 10, 4)
    stage_e = cost(15000, 15000 * 10, 3)
    stage_b = cost(0, 128 * (256 + 128) + 32 * (256 + 512) + 256 * (256 + 2 * 3 * 35 + 10), 0)
    repro = cost(100000 + 50000, 50000 * 10 + 50000 * 20 + 50000 * 10, 3)
    plan = {"time": stamp(), "measured_on": res["env"].get("gpu_name"), "dtype": "fp32 (TF32 off)",
            "chosen_batch": bs, "measured_2m_images_per_s_at_10nfe": best[bs],
            "derived_unet_image_evals_per_s": evals_per_s, "inception_images_per_s": inc_rate,
            "frechet_cpu_s": fr,
            "stages": {"B_calibration_validation": stage_b, "C_screening_54_cells_5k": stage_c,
                       "D_confirmation_4x50k": stage_d, "E_reverse_ablation_3x5k": stage_e,
                       "R_reproduction_rows_50k": repro},
            "overhead_note": "Projection excludes process start-up, model loading, CPU image handling and idle time; "
                             "a 2x safety factor is applied in 'projected_total_device_h_with_2x_safety'.",
            "ledger_device_h_before_plan": ledger_total(), "budget_device_h": 10, "stop_exploration_at": 8}
    tot = sum(v["total_device_h_excl_overhead"] for v in plan["stages"].values())
    plan["projected_total_device_h"] = tot
    plan["projected_total_device_h_with_2x_safety"] = 2 * tot
    write_json(paths.RESULTS / "budget_plan.json", plan)
    print(plan)


if __name__ == "__main__":
    main()
