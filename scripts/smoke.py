"""Stage A smoke test: load the official EMA checkpoint on GPU, sample 64 images with DDIM and
DPM-Solver++(2M) at 10 NFE (uniform-logSNR), check finiteness/range/NFE, save an image grid and metadata.

python scripts/smoke.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.utils as tvu  # noqa: E402

from fewstep import paths  # noqa: E402
from fewstep.grids import official_grid  # noqa: E402
from fewstep.model import file_hash, load_model  # noqa: E402
from fewstep.noise import noise_range  # noqa: E402
from fewstep.runlog import Timer, environment, gpu_session, set_numerics, stamp, write_json  # noqa: E402
from fewstep.solver import SOLVERS, Sampler  # noqa: E402


def main():
    out = paths.RESULTS / "stageA"
    with gpu_session("A", "smoke"):
        numerics = set_numerics("fp32")
        with Timer() as tl:
            model, config = load_model("cuda")
        s = Sampler(model, config)
        x0 = noise_range(41001, 0, 64).cuda()
        res = {"time": stamp(), "env": environment(), "numerics": numerics,
               "checkpoint": {"path": paths.rel(paths.CKPT_PATH), "sha256": file_hash(paths.CKPT_PATH),
                              "md5": file_hash(paths.CKPT_PATH, "md5"), "md5_expected": paths.CKPT_MD5,
                              "url": paths.CKPT_URL},
               "load_s": tl.s, "runs": {}}
        ts = official_grid(s.ns, "logSNR", 10, "cuda")
        imgs = []
        for name in ["ddim", "dpmpp2m"]:
            s.counter.reset()
            with torch.inference_mode(), Timer() as t:
                x = s.sample(SOLVERS[name], x0.clone(), ts, requested_nfe=10)
            res["runs"][name] = {"calls": s.counter.calls, "image_evals": s.counter.image_evals, "wall_s": t.s,
                                 "finite": bool(torch.isfinite(x).all()), "min": x.min().item(),
                                 "max": x.max().item(), "mean": x.mean().item(), "std": x.std().item()}
            imgs.append(torch.clamp((x + 1) / 2, 0, 1).cpu())
        out.mkdir(parents=True, exist_ok=True)
        tvu.save_image(torch.cat(imgs), out / "smoke_ddim_top_2m_bottom.png", nrow=16)
        res["ddim_vs_2m_rmse"] = float(((imgs[0] - imgs[1]) ** 2).mean().sqrt())
        write_json(out / "smoke.json", res)
        print(res)


if __name__ == "__main__":
    main()
