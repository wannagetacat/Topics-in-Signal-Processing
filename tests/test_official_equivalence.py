"""Checks that matter for trusting the results (GPU, official checkpoint).

Tolerances: strict FP32 (TF32 off). Paths that execute the same kernels in the same order must be
bitwise identical (atol=0). DDIM-vs-DPM-Solver-1 compares two algebraically equal but numerically
different formulas (and the official continuous-time conversion t_input=(t-1/N)*1000 in float32), so we
use max|diff| <= 2e-3 and RMS <= 2e-4 on [-1,1]-scaled images and report the measured value.
"""
import argparse
import json

import numpy as np
import pytest
import torch

from fewstep import paths
from fewstep.grids import check_grid, load_grid, official_grid, save_grid
from fewstep.noise import indexed_noise, noise_range
from fewstep.solver import SOLVERS, DPM_Solver, SolverSpec

REPORT = {}


def _x(n=16, seed=32001):
    return noise_range(seed, 0, n).cuda()


@pytest.mark.parametrize("skip_type", ["logSNR", "time_uniform"])
@pytest.mark.parametrize("name,steps", [("ddim", 5), ("ddim", 10), ("dpmpp2m", 5), ("dpmpp2m", 10),
                                        ("dpmpp2m", 20), ("dpmpp3m_official", 10)])
def test_custom_grid_path_matches_official_sample(sampler, name, steps, skip_type):
    spec = SOLVERS[name]
    x = _x()
    official = DPM_Solver(sampler.model_fn_continuous, sampler.ns, algorithm_type=spec.algorithm_type)
    with torch.inference_mode():
        ref = official.sample(x.clone(), steps=steps, order=spec.order, skip_type=skip_type, method="multistep",
                              lower_order_final=spec.lower_order_final, denoise_to_zero=False,
                              solver_type=spec.solver_type)
        ts = official_grid(sampler.ns, skip_type, steps, "cuda")
        ours = sampler.sample(spec, x.clone(), ts, requested_nfe=steps)
    assert torch.equal(ref, ours), (ref - ours).abs().max().item()


def test_grid_file_roundtrip(sampler, tmp_path):
    for n in [5, 10, 20]:
        for st in ["logSNR", "time_uniform"]:
            ts = official_grid(sampler.ns, st, n, "cuda")
            save_grid(tmp_path / "g.json", st, n, ts, sampler.ns)
            ts2, obj = load_grid(tmp_path / "g.json", "cuda")
            assert torch.equal(ts, ts2)
            assert obj["checks"] == [], obj["checks"]
            assert check_grid(ts, n) == []


def test_official_runner_sample_image_matches(sampler):
    """Official runners/diffusion.py Diffusion.sample_image (sample.sh CIFAR-10 example: dpmsolver++,
    multistep, order 3, logSNR, 10 steps, no denoise) vs our wrapper on the same noise."""
    paths.add_upstream()
    from runners.diffusion import Diffusion

    args = argparse.Namespace(sample_type="dpmsolver++", skip_type="logSNR", timesteps=10, dpm_solver_order=3,
                              dpm_solver_method="multistep", lower_order_final=False, denoise=False,
                              dpm_solver_type="dpmsolver", dpm_solver_atol=0.0078, dpm_solver_rtol=0.05,
                              thresholding=False, scale=None, eta=0.0, fixed_class=None)
    runner = Diffusion(args, sampler.config, rank=torch.device("cuda"))
    x = _x()
    with torch.inference_mode():
        ref, _ = runner.sample_image(x.clone(), sampler.model)
        ts = official_grid(sampler.ns, "logSNR", 10, "cuda")
        ours = sampler.sample(SOLVERS["dpmpp3m_official"], x.clone(), ts, requested_nfe=10)
    assert torch.equal(ref, ours), (ref - ours).abs().max().item()
    # same training betas as our schedule construction (never modified)
    from fewstep.model import official_betas
    assert torch.equal(runner.betas, official_betas(sampler.config, "cuda"))


def test_ddim_equals_first_order_exponential_integrator(sampler):
    """Original DDIM (functions/denoising.generalized_steps, eta=0, integer time indices) vs
    DPM-Solver-1 on t_i = (n_i + 1)/1000 (discrete index n <-> continuous t = (n+1)/N)."""
    paths.add_upstream()
    from functions.denoising import generalized_steps

    seq = list(range(0, 1000, 100))  # 10 indices: 0,100,...,900; DDIM goes 900->800->...->0->(x0)
    x = _x()
    with torch.inference_mode():
        from fewstep.model import official_betas
        betas = official_betas(sampler.config, "cuda")
        xs, _ = generalized_steps(x.clone(), seq, sampler.model, betas, eta=0.0)
        ddim_state_at_index0 = xs[-2].cuda()  # state after the step 100 -> 0
        ts = torch.tensor([(n + 1) / 1000 for n in reversed(seq)], dtype=torch.float32, device="cuda")
        ours_noise = sampler.sample(SOLVERS["ddim"], x.clone(), ts, requested_nfe=9)
        ours_data = sampler.sample(SolverSpec("ddim_data", "dpmsolver++", 1), x.clone(), ts, requested_nfe=9)
    d1 = (ours_noise - ddim_state_at_index0)
    d2 = (ours_noise - ours_data)
    REPORT["ddim_vs_dpmsolver1"] = {"max_abs": d1.abs().max().item(), "rms": d1.pow(2).mean().sqrt().item(),
                                    "noise_vs_data_form_max_abs": d2.abs().max().item()}
    json.dump(REPORT, open(paths.RESULTS / "stageA" / "ddim_equivalence.json", "w"), indent=1)
    assert d1.abs().max().item() <= 2e-3 and d1.pow(2).mean().sqrt().item() <= 2e-4, REPORT
    assert d2.abs().max().item() <= 2e-3, REPORT


@pytest.mark.parametrize("name", ["ddim", "dpmpp2m"])
@pytest.mark.parametrize("nfe", [5, 10, 20])
def test_nfe_counter(sampler, name, nfe):
    ts = official_grid(sampler.ns, "logSNR", nfe, "cuda")
    x = _x(4)
    sampler.counter.reset()
    with torch.inference_mode():
        sampler.sample(SOLVERS[name], x, ts, requested_nfe=nfe)
    assert sampler.counter.calls == nfe and sampler.counter.image_evals == 4 * nfe
    with pytest.raises(ValueError):
        sampler.sample(SOLVERS[name], x, ts, requested_nfe=nfe + 1)


def test_eval_mode_deterministic_forward(sampler):
    x = _x(8)
    t = torch.full((8,), 500.0, device="cuda")
    with torch.inference_mode():
        a, b = sampler.model(x, t), sampler.model(x, t)
    assert not sampler.model.training
    assert torch.equal(a, b)  # dropout (p=0.1 in config) inactive


def test_indexed_noise_batch_and_resume_independent():
    a = noise_range(41001, 0, 2500)
    b = indexed_noise(41001, np.arange(1500, 1700))
    assert torch.equal(a[1500:1700], b)
    assert not torch.equal(noise_range(41002, 0, 10), noise_range(41001, 0, 10))
    m = noise_range(31001, 0, 2000)
    assert abs(m.mean().item()) < 0.01 and abs(m.std().item() - 1) < 0.01


def test_uint8_matches_png_roundtrip(tmp_path):
    import torchvision.utils as tvu
    from PIL import Image

    from fewstep.model import to_uint8

    x = torch.randn(4, 3, 32, 32) * 0.7
    u = to_uint8(x)
    for i in range(4):
        img = torch.clamp((x[i] + 1) / 2, 0, 1)  # official inverse_data_transform
        tvu.save_image(img, tmp_path / f"{i}.png")
        back = np.array(Image.open(tmp_path / f"{i}.png").convert("RGB"))
        assert np.array_equal(back, u[i])
