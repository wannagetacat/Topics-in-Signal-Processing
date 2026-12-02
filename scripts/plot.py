"""CPU-only: regenerate all paper figures from results/ and runs/ (no GPU, no re-sampling).

python scripts/plot.py
Outputs figures/fig1_fid_vs_nfe.pdf, figures/fig2_diagnostics.pdf, figures/fig3_samples.png (+ .png previews)
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fewstep import paths  # noqa: E402

# Categorical slots 1-3 of the validated reference palette (all-pairs safe); grey for the ablation.
COL = {"uniform_t": "#257de0", "uniform_logsnr": "#f47230", "calibrated_error": "#00b894", "reverse_weight": "#666666"}
MRK = {"uniform_t": "o", "uniform_logsnr": "s", "calibrated_error": "^", "reverse_weight": "v"}
LAB = {"uniform_t": "uniform-$t$ (G1)", "uniform_logsnr": "uniform-$\\lambda$ (G2)",
       "calibrated_error": "calibrated (G3)", "reverse_weight": "reverse-weight"}
SOLV = {"ddim": "DDIM", "dpmpp2m": "DPM-Solver++(2M)", "dpmpp3m_official": "DPM-Solver++(3M)"}
TEXT2 = "#666666"

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.linewidth": 0.6,
                     "xtick.color": "#444444", "ytick.color": "#444444", "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.5, "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})


def load_summary():
    with open(paths.RESULTS / "summary_stageC.csv") as f:
        return list(csv.DictReader(f))


def fig1(summary):
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.0), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for ax, solver in zip(axes[:2], ["ddim", "dpmpp2m"]):
        for g in ["uniform_t", "uniform_logsnr", "calibrated_error"]:
            rs = sorted([r for r in summary if r["solver"] == solver and r["grid"] == g], key=lambda r: int(r["nfe"]))
            if not rs:
                continue
            x = np.array([int(r["nfe"]) for r in rs])
            y = np.array([float(r["fid_mean"]) for r in rs])
            e = np.array([float(r["fid_sd"]) for r in rs])
            ax.errorbar(x, y, yerr=e, color=COL[g], marker=MRK[g], ms=4, capsize=2.5, elinewidth=0.9,
                        mec="white", mew=0.6, label=LAB[g], zorder=3)
        if solver == "ddim":
            rr = [r for r in summary if r["solver"] == "ddim" and r["grid"] == "reverse_weight"]
            for r in rr:
                ax.errorbar([int(r["nfe"]) * 1.06], [float(r["fid_mean"])], yerr=[float(r["fid_sd"])],
                            color=COL["reverse_weight"], marker=MRK["reverse_weight"], ms=4, capsize=2.5,
                            elinewidth=0.9, ls="none", mec="white", mew=0.6, label=LAB["reverse_weight"], zorder=3)
        else:
            r3 = [r for r in summary if r["solver"] == "dpmpp3m_official"]
            for r in r3:
                ax.errorbar([int(r["nfe"]) * 1.06], [float(r["fid_mean"])], yerr=[float(r["fid_sd"])], color="#191919",
                            marker="*", ms=6, capsize=2.5, elinewidth=0.9, ls="none",
                            label="3M, uniform-$\\lambda$ (sample.sh)", zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20])
        ax.set_xticklabels(["5", "10", "20"])
        ax.minorticks_off()
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.set_xlabel("NFE (counted U-Net calls)")
        ax.set_title(SOLV[solver], loc="left")
        ax.grid(True, which="both", axis="y")
        if solver == "ddim":
            ax.legend(frameon=False, loc="upper right", handlelength=1.4, fontsize=6.0)
        else:
            h, l = ax.get_legend_handles_labels()
            ax.legend(h[3:], l[3:], frameon=False, loc="upper right", handlelength=1.0, fontsize=6.0)
    axes[0].set_ylabel("FID-5k (log scale)")
    # (c) paired per-seed differences to G2 (same noise), mean +- sd over the 3 seeds
    ax = axes[2]
    pairs = list(csv.DictReader(open(paths.RESULTS / "paired_summary_stageC.csv")))
    off = {("ddim", "uniform_t"): -0.27, ("ddim", "calibrated_error"): -0.09,
           ("dpmpp2m", "uniform_t"): 0.09, ("dpmpp2m", "calibrated_error"): 0.27}
    for p in pairs:
        if p["baseline"] != "uniform_logsnr" or (p["solver"], p["grid"]) not in off:
            continue
        x = [5, 10, 20].index(int(p["nfe"])) + off[(p["solver"], p["grid"])]
        sd = float(p["delta_fid_sd"]) if p["delta_fid_sd"] not in ("", "None") else 0.0
        face = COL[p["grid"]] if p["solver"] == "dpmpp2m" else "white"
        ax.errorbar([x], [float(p["delta_fid_mean"])], yerr=[sd], color=COL[p["grid"]], marker=MRK[p["grid"]],
                    ms=4, mfc=face, capsize=2, elinewidth=0.9, ls="none", zorder=3)
    ax.axhline(0, color="#999999", lw=0.8, zorder=1)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["5", "10", "20"])
    ax.set_xlabel("NFE")
    ax.set_ylabel("$\\Delta$FID-5k vs. G2 (paired)")
    ax.set_title("paired difference", loc="left")
    ax.grid(True, axis="y")
    fig.tight_layout(pad=0.3, w_pad=0.9)
    for ext in ("pdf", "png"):
        fig.savefig(paths.FIGURES / f"fig1_fid_vs_nfe.{ext}")
    plt.close(fig)


def fig2(summary):
    cal = json.load(open(paths.RESULTS / "calibration" / "calibration.json"))
    val = json.load(open(paths.RESULTS / "validation" / "validation.json"))
    diag_p = paths.RESULTS / "diagnostics" / "error_propagation.json"
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.95), gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})
    # (a) local defect and global contribution vs lambda
    ax = axes[0]
    lb = np.array(cal["lambda_boundaries"])
    lmid = (lb[:-1] + lb[1:]) / 2
    e = np.array(cal["e_mean"])
    ax.plot(lmid, np.sqrt(e), color=COL["calibrated_error"], label="local DDIM defect $\\sqrt{e_j}$")
    if diag_p.exists():
        d = json.load(open(diag_p))
        lam = np.array([r["lambda_start"] for r in d["rows"]]) + (lb[1] - lb[0]) / 2
        ax.plot(lam, [r["local_rms"] for r in d["rows"]], color="#191919", lw=1.0, ls=":",
                label="local error vs. ref.")
        ax.plot(lam, [r["global_rms"] for r in d["rows"]], color=COL["uniform_t"], lw=1.4, ls="--",
                label="its endpoint effect")
    ax.set_yscale("log")
    ax.set_ylim(3e-8, 3e-2)  # free the lower band for the legend
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=6))
    ax.set_xlabel("$\\lambda$ (noise $\\rightarrow$ data)")
    ax.set_ylabel("RMS (pixels in [-1,1])")
    ax.set_title("(a) local vs. propagated error", loc="left")
    ax.legend(frameon=False, loc="lower center", fontsize=5.8, handlelength=1.8)
    ax.grid(True, axis="y", which="major")
    # (b) where the 10-NFE grids put their points (in lambda)
    ax = axes[1]
    for k, g in enumerate(["uniform_t", "uniform_logsnr", "calibrated_error", "reverse_weight"]):
        gj = json.load(open(paths.GRIDS / f"{g}_nfe10.json"))
        lam = np.array(gj["lambda"])
        ax.scatter(lam, np.full_like(lam, -k), color=COL[g], marker=MRK[g], s=12, edgecolors="white",
                   linewidths=0.4, zorder=3)
        ax.plot([lam.min(), lam.max()], [-k, -k], color="#d0d0d0", lw=0.6, zorder=1)
    ax.set_yticks([0, -1, -2, -3])
    ax.set_yticklabels(["G1 unif.-$t$", "G2 unif.-$\\lambda$", "G3 calibr.", "reverse"])
    ax.set_ylim(-3.6, 0.6)
    ax.set_xlabel("$\\lambda$ of the 11 time points")
    ax.set_title("(b) 10-NFE grids", loc="left")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    # (c) teacher endpoint MSE (validation) vs FID-5k (Stage C means)
    ax = axes[2]
    mse = {(r["solver"], r["grid"], r["nfe"]): r["mse"] for r in val["rows"]}
    for r in summary:
        key = (r["solver"], r["grid"], int(r["nfe"]))
        if key not in mse or r["grid"] not in COL:
            continue
        face = COL[r["grid"]] if r["solver"] == "dpmpp2m" else "white"
        ax.scatter(mse[key], float(r["fid_mean"]), marker=MRK[r["grid"]], s=16, facecolors=face,
                   edgecolors=COL[r["grid"]], linewidths=0.9, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.tick_params(axis="y", which="minor", labelsize=5.5)
    ax.set_xlabel("endpoint MSE to teacher")
    ax.set_ylabel("FID-5k")
    ax.set_title("(c) MSE vs. FID", loc="left")
    ax.grid(True, which="major")
    ax.text(0.03, 0.97, "filled: 2M   open: DDIM", transform=ax.transAxes, va="top", fontsize=5.8, color=TEXT2)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(paths.FIGURES / f"fig2_diagnostics.{ext}")
    plt.close(fig)


def fig3(k=4):
    """Fixed ids 0..k-1 of seed 41001 (pre-specified: the first k of the fixed ids 0-15), rows = solver x grid, column blocks = NFE."""
    rows = [(s, g) for s in ["ddim", "dpmpp2m"] for g in ["uniform_t", "uniform_logsnr", "calibrated_error"]]
    gap = 4
    H = len(rows) * 32 + (len(rows) - 1) * 1 + gap
    W = 3 * k * 32 + 2 * gap
    canvas = np.full((H, W, 3), 255, np.uint8)
    for bi, nfe in enumerate([5, 10, 20]):
        for ri, (s, g) in enumerate(rows):
            f = paths.RUNS / f"C_{s}_{g}_nfe{nfe}_s41001_n5000" / "vis_ids0-15_uint8.npy"
            if not f.exists():
                continue
            v = np.load(f)[:k]
            y = ri * 33 + (gap if ri >= 3 else 0)
            x = bi * (k * 32 + gap)
            canvas[y:y + 32, x:x + k * 32] = np.concatenate(list(v), axis=1)
    fig, ax = plt.subplots(figsize=(5.5, 5.5 * H / W + 0.2))
    ax.imshow(canvas, interpolation="nearest")
    ax.set_xticks([(bi * (k * 32 + gap)) + k * 16 for bi in range(3)])
    ax.set_xticklabels(["NFE 5", "NFE 10", "NFE 20"])
    ax.xaxis.tick_top()
    ax.set_yticks([ri * 33 + (gap if ri >= 3 else 0) + 16 for ri in range(len(rows))])
    ax.set_yticklabels([("DDIM " if s == "ddim" else "2M ") + {"uniform_t": "G1", "uniform_logsnr": "G2",
                                                                "calibrated_error": "G3"}[g] for s, g in rows])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(paths.FIGURES / f"fig3_samples.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    paths.FIGURES.mkdir(exist_ok=True)
    s = load_summary()
    fig1(s)
    fig2(s)
    fig3()
    print("figures written to", paths.FIGURES)


if __name__ == "__main__":
    main()
