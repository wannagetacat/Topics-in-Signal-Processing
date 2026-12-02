"""POST-HOC DIAGNOSTIC (added after validation showed that G3 does not reduce endpoint error; it is NOT used to
change any grid). For each calibration interval j we take the actual one-step DDIM local error
delta_j = DDIM(x_j^ref; t_j -> t_{j+1}) - x_{j+1}^ref, add it to the reference state at t_{j+1}, and propagate
with the reference solver (2M on the remaining 256-NFE logSNR grid) to t_min. The endpoint deviation g_j measures
the *global* contribution of the local error made in interval j; A_j = RMS(g_j)/RMS(delta_j) is its amplification.

python scripts/diag_propagation.py   (32 calibration noises, seed 31001 ids 0-31)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fewstep import paths  # noqa: E402
from fewstep.grids import official_grid  # noqa: E402
from fewstep.model import load_model  # noqa: E402
from fewstep.noise import SEEDS, noise_range  # noqa: E402
from fewstep.runlog import Timer, gpu_session, set_numerics, stamp, write_json  # noqa: E402
from fewstep.solver import SOLVERS, Sampler  # noqa: E402

M, REF, N = 64, 256, 32


def main():
    with gpu_session("diag", "error-propagation (post-hoc)"):
        set_numerics("fp32")
        model, config = load_model("cuda")
        s = Sampler(model, config)
        x = noise_range(SEEDS["calibration"], 0, N).cuda()
        ts = official_grid(s.ns, "logSNR", REF, "cuda")
        st = REF // M
        ddim = s.solver(SOLVERS["ddim"])
        s.counter.reset()
        rows = []
        with torch.inference_mode(), Timer() as tt:
            x_end, inter = s.sample(SOLVERS["dpmpp2m"], x.clone(), ts, REF, return_intermediate=True)
            for j in range(M):
                xj, xj1 = inter[st * j], inter[st * (j + 1)]
                a = ddim.dpm_solver_first_update(xj, ts[st * j:st * j + 1], ts[st * (j + 1):st * (j + 1) + 1])
                delta = a - xj1
                if j == M - 1:
                    g = delta
                else:
                    sub = ts[st * (j + 1):]
                    g = s.sample(SOLVERS["dpmpp2m"], xj1 + delta, sub, len(sub) - 1) - x_end
                rd = delta.pow(2).mean().sqrt().item()
                rg = g.pow(2).mean().sqrt().item()
                rows.append({"j": j, "t_start": float(ts[st * j]), "lambda_start": float(s.ns.marginal_lambda(ts[st * j:st * j + 1])),
                             "local_rms": rd, "global_rms": rg, "amplification": rg / rd})
        res = {"time": stamp(), "label": "post-hoc diagnostic, not used for grid construction", "n_images": N,
               "seed": SEEDS["calibration"], "unet_batched_calls": s.counter.calls, "wall_s": tt.s, "rows": rows}
        write_json(paths.RESULTS / "diagnostics" / "error_propagation.json", res)
        for r in rows[::4]:
            print(r)


if __name__ == "__main__":
    main()
