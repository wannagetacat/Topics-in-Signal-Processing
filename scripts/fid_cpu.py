"""CPU-only cross-check: recompute every run's FID with pytorch-fid's own calculate_frechet_distance (scipy sqrtm)
from the saved generated statistics and store it next to the GPU value.

OMP_NUM_THREADS=16 python scripts/fid_cpu.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from fewstep import metrics, paths  # noqa: E402
from fewstep.runlog import read_json, write_json  # noqa: E402


def main():
    ref = metrics.load_reference_stats()
    worst = 0.0
    for d in sorted(paths.RUNS.iterdir()):
        mp = d / "metrics.json"
        if not mp.exists():
            continue
        m = read_json(mp)
        if "fid_pytorchfid_scipy" in m:
            worst = max(worst, abs(m["fid_pytorchfid_scipy"] - m["fid"]))
            continue
        g = np.load(d / "gen_stats.npz")
        v = metrics.frechet_distance(g["mu"], g["sigma"], *ref)
        m["fid_pytorchfid_scipy"] = v
        m["fid_abs_diff_gpu_vs_scipy"] = abs(v - m["fid"])
        worst = max(worst, m["fid_abs_diff_gpu_vs_scipy"])
        write_json(mp, m)
        print(d.name, m["fid"], v, flush=True)
    print("max |gpu - scipy| =", worst)


if __name__ == "__main__":
    main()
