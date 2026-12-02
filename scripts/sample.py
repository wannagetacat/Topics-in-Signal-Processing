"""Sample (+ evaluate) all cells of a pre-specified stage; resumable at 1000-image chunk granularity.

python scripts/sample.py --stage C [--shard 0 --num-shards 2] [--no-eval]
Stages: C (54 screening cells, 5k each), E (reverse-weight ablation), C3M (official 3M check),
        D (4 x 50k confirmation), R (reproduction rows, 50k).
Run one process per GPU (CUDA_VISIBLE_DEVICES=k); each process charges its own wall time to the ledger.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fewstep import metrics  # noqa: E402
from fewstep.cells import stage_cells  # noqa: E402
from fewstep.model import load_model  # noqa: E402
from fewstep.pipeline import evaluate_cell, sample_cell  # noqa: E402
from fewstep.runlog import gpu_session, set_numerics  # noqa: E402
from fewstep.solver import Sampler  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on run_id")
    a = ap.parse_args()
    cells = stage_cells(a.stage)[a.shard::a.num_shards]
    if a.only:
        cells = [c for c in cells if a.only in c.run_id]
    with gpu_session(a.stage, f"sample+eval shard {a.shard}/{a.num_shards} ({len(cells)} cells)"):
        numerics = set_numerics("fp32")
        model, config = load_model("cuda")
        s = Sampler(model, config)
        inc = None if a.no_eval else metrics.InceptionFeatures("cuda")
        for i, c in enumerate(cells):
            print(f"[{i + 1}/{len(cells)}] {c.run_id}", flush=True)
            imgs = sample_cell(s, c, numerics)
            if inc is not None:
                m = evaluate_cell(c, inc, imgs)
                print(f"    {m['fid_label']}={m['fid']:.3f} KID={m['kid']:.5f} P={m['precision_k3']:.3f} "
                      f"R={m['recall_k3']:.3f}", flush=True)


if __name__ == "__main__":
    main()
