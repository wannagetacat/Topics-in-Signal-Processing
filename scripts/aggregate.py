"""CPU-only: collect all run metrics into CSV/JSON summaries (means, seed SDs, paired differences, budget).

python scripts/aggregate.py
Outputs: results/all_runs.csv, results/summary_stageC.csv, results/paired_stageC.csv, results/summary.json
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from fewstep import paths  # noqa: E402
from fewstep.runlog import read_json, write_json  # noqa: E402

REPORTED_STAGES = ["C", "E", "C3M", "D", "R", "RV1", "RV1b"]


def collect():
    rows = []
    for d in sorted(paths.RUNS.iterdir()):
        if not (d / "metrics.json").exists():
            continue
        m = read_json(d / "metrics.json")
        meta = read_json(d / "sample_meta.json")
        cfg = read_json(d / "config.json")
        c = m["cell"]
        if c["stage"] not in REPORTED_STAGES:
            continue
        assert m["n_generated"] == c["n"] == meta["n_images"], d  # n bookkeeping check (5k vs 50k)
        gen_imgs = sum(v["n"] for v in meta["chunks"].values())
        rows.append({**{k: c[k] for k in ("run_id", "stage", "solver", "grid", "nfe", "seed", "n")},
                     "fid": m["fid"], "fid_label": m["fid_label"], "kid": m["kid"],
                     "precision_k3": m["precision_k3"], "recall_k3": m["recall_k3"],
                     "actual_nfe": meta["actual_nfe_per_image"], "image_evals": meta["image_evals_total"],
                     "gen_wall_s": meta["gen_wall_s_total"], "images_per_s": gen_imgs / meta["gen_wall_s_total"],
                     "feature_wall_s": m["feature_wall_s"], "frechet_gpu_s": m.get("frechet_gpu_s"),
                     "grid_sha256_16": cfg["grid"]["sha256_16"], "config_hash": cfg["config_hash"],
                     "gpu": meta["env"].get("gpu_name")})
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    rows = collect()
    write_csv(paths.RESULTS / "all_runs.csv", rows)
    out = {"n_runs": len(rows)}
    # ---- Stage C (+E, C3M) summary over the 3 generation seeds ----
    summ, paired = [], []
    groups = {}
    for r in rows:
        if r["stage"] in ("C", "E", "C3M"):
            groups.setdefault((r["solver"], r["grid"], r["nfe"]), []).append(r)
    for (solver, grid, nfe), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        assert len({r["n"] for r in rs}) == 1
        rec = {"solver": solver, "grid": grid, "nfe": nfe, "n_per_seed": rs[0]["n"], "num_seeds": len(rs),
               "seeds": "/".join(str(r["seed"]) for r in rs)}
        for k in ("fid", "kid", "precision_k3", "recall_k3"):
            v = np.array([r[k] for r in rs])
            rec[f"{k}_mean"] = float(v.mean())
            rec[f"{k}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
            rec[f"{k}_per_seed"] = "/".join(f"{x:.4f}" for x in v)
        rec["images_per_s_mean"] = float(np.mean([r["images_per_s"] for r in rs]))
        rec["ms_per_image_mean"] = 1000.0 / rec["images_per_s_mean"]
        summ.append(rec)
    write_csv(paths.RESULTS / "summary_stageC.csv", summ)
    # paired differences vs uniform_logsnr baseline (same solver, NFE, seed => same noise)
    by = {(r["solver"], r["grid"], r["nfe"], r["seed"]): r for r in rows if r["stage"] in ("C", "E", "C3M")}
    for (solver, grid, nfe, seed), r in sorted(by.items()):
        for base in ("uniform_logsnr", "uniform_t"):
            if grid == base:
                continue
            b = by.get((solver, base, nfe, seed))
            if b is None:
                continue
            paired.append({"solver": solver, "grid": grid, "baseline": base, "nfe": nfe, "seed": seed,
                           "fid_method": r["fid"], "fid_baseline": b["fid"], "delta_fid": r["fid"] - b["fid"],
                           "rel_improvement": (b["fid"] - r["fid"]) / b["fid"]})
    write_csv(paths.RESULTS / "paired_stageC.csv", paired)
    pd = {}
    for p in paired:
        pd.setdefault((p["solver"], p["grid"], p["baseline"], p["nfe"]), []).append(p)
    out["paired_summary"] = []
    for (solver, grid, base, nfe), ps in sorted(pd.items()):
        d = np.array([p["delta_fid"] for p in ps])
        out["paired_summary"].append({"solver": solver, "grid": grid, "baseline": base, "nfe": nfe, "num_seeds": len(d),
                                      "delta_fid_mean": float(d.mean()),
                                      "delta_fid_sd": float(d.std(ddof=1)) if len(d) > 1 else None,
                                      "delta_fid_per_seed": d.tolist(), "all_seeds_same_sign": bool(np.all(d < 0) or np.all(d > 0)),
                                      "rel_improvement_mean": float(np.mean([p["rel_improvement"] for p in ps]))})
    write_csv(paths.RESULTS / "paired_summary_stageC.csv", out["paired_summary"])
    out["stage_C_summary"] = summ
    out["large_n"] = [r for r in rows if r["stage"] in ("D", "R", "RV1", "RV1b")]
    # ---- budget ----
    led = list(csv.DictReader(open(paths.RESULTS / "budget_ledger.csv")))
    by_stage = {}
    for l in led:
        by_stage[l["stage"]] = by_stage.get(l["stage"], 0) + float(l["device_hours"])
    out["budget"] = {"total_device_hours": sum(by_stage.values()), "by_stage": by_stage,
                     "entries": len(led), "failed_entries": sum(1 for l in led if l["status"] != "ok")}
    write_json(paths.RESULTS / "summary.json", out)
    print(json.dumps(out["budget"], indent=1))
    for s in summ:
        print(f"{s['solver']:17s} {s['grid']:17s} {s['nfe']:3d}  FID {s['fid_mean']:7.3f} ± {s['fid_sd']:.3f}  "
              f"P {s['precision_k3_mean']:.3f} R {s['recall_k3_mean']:.3f}  ({s['num_seeds']} seeds)")


if __name__ == "__main__":
    main()
