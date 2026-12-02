"""Freeze the evaluation protocol (grids, seeds, solvers, numerics, metric pipeline) before Stage C.

python scripts/freeze_protocol.py   (refuses to overwrite an existing freeze unless --force)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fewstep import paths  # noqa: E402
from fewstep.cells import stage_cells  # noqa: E402
from fewstep.model import file_hash  # noqa: E402
from fewstep.noise import SEEDS  # noqa: E402
from fewstep.pipeline import BATCH, VIS_IDS  # noqa: E402
from fewstep.runlog import read_json, stamp, write_json  # noqa: E402
from fewstep.solver import SOLVERS  # noqa: E402


def main():
    out = paths.RESULTS / "frozen_protocol.json"
    if out.exists() and "--force" not in sys.argv:
        print("already frozen:", out)
        return
    grids = {}
    for f in sorted(paths.GRIDS.glob("*.json")):
        g = json.load(open(f))
        grids[f.stem] = {"sha256_16": g["sha256_16"], "t": g["t"], "checks": g["checks"]}
    val = read_json(paths.RESULTS / "validation" / "validation.json")
    proto = {
        "frozen_at": stamp(),
        "statement": "Frozen after calibration (seed 31001) and validation (seed 32001, 33001); before any FID "
                     "evaluation of the main matrix. Calibration rule, exponent and 0.2 floor were fixed in the "
                     "handoff protocol and not tuned.",
        "checkpoint": {"md5": paths.CKPT_MD5, "sha256": file_hash(paths.CKPT_PATH), "url": paths.CKPT_URL},
        "upstream_commit": paths.UPSTREAM_COMMIT,
        "solvers": {k: v.to_dict() for k, v in SOLVERS.items()},
        "t_start": 1.0, "t_end": 1e-3, "denoise_to_zero": False, "dynamic_thresholding": False,
        "numerics": "strict fp32 (TF32 off), cudnn.benchmark off, deterministic on", "batch_size": BATCH,
        "seeds": SEEDS, "visualisation_ids": VIS_IDS,
        "grids": grids,
        "validation_all_finite": val["all_finite"],
        "metric_pipeline": {
            "fid": "pytorch-fid 0.3.0 InceptionV3 pool3 (FID weights pt_inception-2015-12-05-6726825d), "
                   "uint8 -> /255 -> bilinear 299 -> [-1,1]; reference = official fid_stats_cifar10_train_pytorch.npz",
            "kid": "poly-3 kernel, 100 subsets x 1000 vs CIFAR-10 train 50k features",
            "precision_recall": "k=3 on Inception pool3, generated ids 0-4999 vs real 5k subset (seed 0)",
            "endpoint_mse": "validation seed 32001, 256 images, reference DPM-Solver++(2M) 256 NFE uniform-logSNR"},
        "stages": {s: [c.run_id for c in stage_cells(s)] for s in ["C", "E", "C3M", "D", "R"]},
        "primary_comparison": "Stage C, NFE 10, both solvers, 3 grids, seeds 41001-3, FID-5k mean +- sd and paired differences",
    }
    write_json(out, proto)
    print("frozen:", out)


if __name__ == "__main__":
    main()
