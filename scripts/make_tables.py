"""CPU-only: generate LaTeX tables and number macros for the report from results/ (no hand-copied numbers).

python scripts/make_tables.py   -> report/generated/{macros.tex,tab_repro.tex,tab_main.tex,tab_cost.tex}
In LaTeX: \\val{key} prints a value; keys are listed in report/generated/macros_index.json.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from fewstep import paths  # noqa: E402

GEN = paths.ROOT / "report" / "generated"
GN = {"uniform_t": "G1 unif.-$t$", "uniform_logsnr": "G2 unif.-$\\lambda$", "calibrated_error": "G3 calibrated",
      "reverse_weight": "reverse-weight (abl.)"}
SHORT = {"uniform_t": "unit", "uniform_logsnr": "unilam", "calibrated_error": "cal", "reverse_weight": "rev",
         "official_quad_discrete": "quad", "v1_logsnr_continuous": "vonelam"}
SV = {"ddim": "ddim", "dpmpp2m": "twom", "dpmpp3m_official": "threem", "ddim_quad_official": "ddimquad",
      "ddim_v1_type2": "ddimvone", "ddim_v1_type1": "ddimvonet"}
M = {}


def put(k, v, fmt=None):
    M[k] = (fmt.format(v) if fmt else str(v))


def rd(p):
    return json.load(open(p))


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    summ = list(csv.DictReader(open(paths.RESULTS / "summary_stageC.csv")))
    allr = list(csv.DictReader(open(paths.RESULTS / "all_runs.csv")))
    S = rd(paths.RESULTS / "summary.json")
    val = rd(paths.RESULTS / "validation" / "validation.json")
    cal = rd(paths.RESULTS / "calibration" / "calibration.json")
    real = rd(paths.RESULTS / "real" / "real_stats.json")
    pilot = rd(paths.RESULTS / "stageA" / "pilot.json")
    mse = {(r["solver"], r["grid"], r["nfe"]): r["mse"] for r in val["rows"]}
    sm = {(r["solver"], r["grid"], int(r["nfe"])): r for r in summ}
    for (s, g, n), r in sm.items():
        key = f"{SV[s]}-{SHORT[g]}-{n}"
        put(key + "-fid", float(r["fid_mean"]), "{:.2f}")
        put(key + "-fidsd", float(r["fid_sd"]), "{:.2f}")
        put(key + "-prec", float(r["precision_k3_mean"]), "{:.3f}")
        put(key + "-rec", float(r["recall_k3_mean"]), "{:.3f}")
        put(key + "-kid", 1e3 * float(r["kid_mean"]), "{:.2f}")
        if (s, g, n) in mse:
            put(key + "-mse", 1e3 * mse[(s, g, n)], "{:.2f}")
    paired = {(p["solver"], p["grid"], p["baseline"], p["nfe"]): p for p in S["paired_summary"]}
    for (s, g, b, n), p in paired.items():
        key = f"{SV[s]}-{SHORT[g]}-vs-{SHORT[b]}-{n}"
        put(key + "-dfid", p["delta_fid_mean"], "{:+.2f}")
        put(key + "-dfidsd", p["delta_fid_sd"] or 0, "{:.2f}")
        put(key + "-rel", 100 * p["rel_improvement_mean"], "{:.1f}")
        put(key + "-samesign", "all 3 seeds" if p["all_seeds_same_sign"] else "mixed signs")
    large = {(r["stage"], r["solver"], r["grid"], int(r["nfe"])): r for r in allr if r["stage"] in ("D", "R", "RV1", "RV1b")}
    for (st, s, g, n), r in large.items():
        k = f"{st}-{SV[s]}-{SHORT[g]}-{n}"
        put(k + "-fid", float(r["fid"]), "{:.2f}")
        put(k + "-prec", float(r["precision_k3"]), "{:.3f}")
        put(k + "-rec", float(r["recall_k3"]), "{:.3f}")
    # misc
    put("real-fid-check", real["fid_ours_train50k_vs_official_stats"], "{:.1e}")
    put("real-fid5k-floor", real["fid5k_real_subset_vs_official"], "{:.2f}")
    put("cal-gpu-s", cal["wall_s"]["total_gpu_compute"], "{:.1f}")
    put("cal-evals", cal["unet_calls"]["total_image_evals"], "{:,}")
    rc = val["reference_convergence"]
    put("refconv-mse", rc["mse_256_vs_512"]["mse"], "{:.1e}")
    put("refconv-ratio", rc["ratio_ref_error_to_smallest_coarse"], "{:.1e}")
    prec = pilot["precision"]
    put("tf32-speedup", prec["tf32/dpmpp2m"]["images_per_s"] / prec["fp32/dpmpp2m"]["images_per_s"], "{:.1f}")
    put("budget-total", S["budget"]["total_device_hours"], "{:.2f}")
    # calibration-size stability (10 NFE r endpoints)
    gs = cal["grid_summary"]
    put("cal32-maxdr", float(np.max(np.abs(np.array(gs["calibrated_error_cal32_nfe10_r"]) - np.array(gs["calibrated_error_nfe10_r"])))), "{:.4f}")
    put("rev-maxdr", float(np.max(np.abs(np.array(gs["reverse_weight_nfe10_r"]) - np.array(gs["calibrated_error_nfe10_r"])))), "{:.3f}")
    lam_peak = cal["lambda_boundaries"][int(np.argmax(cal["e_mean"]))]
    put("defect-peak-lambda", lam_peak, "{:.2f}")
    put("defect-ratio", max(cal["e_mean"]) / min(cal["e_mean"]), "{:.0f}")
    dp = paths.RESULTS / "diagnostics" / "error_propagation.json"
    if dp.exists():
        d = rd(dp)
        amp = np.array([r["amplification"] for r in d["rows"]])
        glob = np.array([r["global_rms"] for r in d["rows"]])
        lam = np.array([r["lambda_start"] for r in d["rows"]])
        put("amp-first", amp[0], "{:.1f}")
        put("amp-last", amp[-2], "{:.2f}")
        put("glob-peak-lambda", lam[int(np.argmax(glob))], "{:.2f}")
        noisy, clean = amp[lam < -1.4], amp[lam > 0]
        put("amp-noisy-min", noisy.min(), "{:.0f}")
        put("amp-noisy-max", noisy.max(), "{:.0f}")
        put("amp-clean-min", clean.min(), "{:.1f}")
        put("amp-clean-max", clean.max(), "{:.1f}")
    # throughput at 10 NFE (Stage C, batch 500, fp32)
    for s in ["ddim", "dpmpp2m"]:
        ips = [float(r["images_per_s"]) for r in allr if r["stage"] == "C" and r["solver"] == s and int(r["nfe"]) == 10]
        put(f"{SV[s]}-ms10", 1000 / np.mean(ips), "{:.2f}")
    by = S["budget"]["by_stage"]

    # ---------------- tables ----------------
    def f(k, default="--"):
        return M.get(k, default)

    # reproduction table
    rows = [
        ("DDIM, quadratic steps (Tab.~4)", 10, "13.58", f("R-ddimquad-quad-10-fid"), "exact code path"),
        ("DDIM, quadratic steps (Tab.~4)", 20, "6.94", f("R-ddimquad-quad-20-fid"), "exact code path"),
        ("DPM-Solver-1, unif.-$\\lambda$ (Tab.~6), pinned code", 10, "16.69", f("D-ddim-unilam-10-fid"), "discrete $\\alpha$, Type-1-like"),
        ("DPM-Solver-1, unif.-$\\lambda$ (Tab.~6), pinned code", 20, "8.90", f("R-ddim-unilam-20-fid"), "discrete $\\alpha$, Type-1-like"),
        ("\\quad same, paper-era code (\\texttt{8575f52})", 10, "16.69", f("RV1-ddimvone-vonelam-10-fid"), "contin.\\ VP, Type-2"),
        ("\\quad same, paper-era code (\\texttt{8575f52})", 20, "8.90", f("RV1-ddimvone-vonelam-20-fid"), "contin.\\ VP, Type-2"),
        ("\\quad same, paper-era code (\\texttt{8575f52})", 10, "16.69", f("RV1b-ddimvonet-vonelam-10-fid"), "contin.\\ VP, Type-1"),
    ]
    for tag, (_, _, p, o, _) in zip(["quad10", "quad20", "lam10", "lam20", "vtwo10", "vtwo20", "vone10"], rows):
        if o != "--":
            put(f"repro-gap-{tag}", float(o) - float(p), "{:+.2f}")
    with open(GEN / "tab_repro.tex", "w") as fo:
        fo.write("\\begin{tabular}{lrrrrl}\\toprule\n"
                 "Setting (\\citet{lu2022dpmsolver}) & NFE & paper & ours & gap & setting match \\\\\\midrule\n")
        for name, n, p, o, note in rows:
            gap = f"{float(o) - float(p):+.2f}" if o != "--" else "--"
            fo.write(f"{name} & {n} & {p} & {o} & {gap} & {note} \\\\\n")
        fo.write("\\bottomrule\\end{tabular}\n")
    # main 10-NFE table
    with open(GEN / "tab_main.tex", "w") as fo:
        fo.write("\\begin{tabular}{llrrrrrr}\\toprule\n"
                 "Solver & Grid & FID-5k & $\\Delta$ vs G2 & Prec. & Rec. & MSE$\\times$10$^3$ & FID-50k \\\\\\midrule\n")
        for s in ["ddim", "dpmpp2m"]:
            grids = ["uniform_t", "uniform_logsnr", "calibrated_error"] + (["reverse_weight"] if s == "ddim" else [])
            for g in grids:
                k = f"{SV[s]}-{SHORT[g]}-10"
                dk = f"{SV[s]}-{SHORT[g]}-vs-unilam-10"
                dcol = "--" if g == "uniform_logsnr" else f"{f(dk + '-dfid')}$\\pm${f(dk + '-dfidsd')}"
                fo.write(f"{'DDIM' if s == 'ddim' else '2M'} & {GN[g]} & {f(k + '-fid')}$\\pm${f(k + '-fidsd')} & {dcol} & "
                         f"{f(k + '-prec')} & {f(k + '-rec')} & {f(k + '-mse')} & {f('D-' + k + '-fid')} \\\\\n")
            if s == "ddim":
                fo.write("\\midrule\n")
        k = "threem-unilam-10"
        fo.write(f"\\midrule 3M (sample.sh) & G2 unif.-$\\lambda$ & {f(k + '-fid')}$\\pm${f(k + '-fidsd')} & -- & "
                 f"{f(k + '-prec')} & {f(k + '-rec')} & {f(k + '-mse')} & -- \\\\\n")
        fo.write("\\bottomrule\\end{tabular}\n")
    # cost table
    with open(GEN / "tab_cost.tex", "w") as fo:
        fo.write("\\begin{tabular}{lr}\\toprule\nItem & value \\\\\\midrule\n")
        fo.write(f"Calibration (one-off): U-Net image-evals / GPU time & {f('cal-evals')} / {f('cal-gpu-s')} s \\\\\n")
        fo.write(f"Online generation, 10 NFE, DDIM / 2M (ms/image) & {f('ddim-ms10')} / {f('twom-ms10')} \\\\\n")
        fo.write("Extra online calls of G3 vs G1/G2 & 0 \\\\\n")
        for st, lab in [("A", "Stage A (setup, tests, pilot)"), ("B", "Stage B (calibration, validation)"),
                        ("C", "Stage C (54 cells, 5k)"), ("E", "Stage E + C3M"), ("D", "Stage D (4$\\times$50k)"),
                        ("R", "Reproduction rows (3$\\times$50k)"), ("diag", "Diagnostic")]:
            v = by.get(st, 0) + (by.get("C3M", 0) if st == "E" else 0) + (by.get("T", 0) if st == "A" else 0)
            fo.write(f"{lab} & {v:.2f} device-h \\\\\n")
        fo.write(f"\\midrule Total charged (2$\\times$H100 NVL, ledger) & {S['budget']['total_device_hours']:.2f} device-h \\\\\n")
        fo.write("\\bottomrule\\end{tabular}\n")
    with open(GEN / "macros.tex", "w") as fo:
        fo.write("% generated by scripts/make_tables.py -- do not edit\n")
        fo.write("\\makeatletter\\newcommand{\\val}[1]{\\@ifundefined{fsv@#1}{\\textbf{??#1??}}{\\csname fsv@#1\\endcsname}}\\makeatother\n")
        for k, v in sorted(M.items()):
            fo.write(f"\\expandafter\\def\\csname fsv@{k}\\endcsname{{{v}}}\n")
    json.dump(M, open(GEN / "macros_index.json", "w"), indent=1, sort_keys=True)
    print(len(M), "macros;", "tables in", GEN)


if __name__ == "__main__":
    main()
