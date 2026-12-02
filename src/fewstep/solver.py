"""Official DPM-Solver multistep sampler with a custom time-grid entry point.

`GridDPMSolver.sample_grid` is a verbatim copy of the `method == 'multistep'` branch of
`DPM_Solver.sample` (third_party/.../dpm_solver/sampler.py, pinned commit) with the single change that
`timesteps` is passed in instead of being produced by `get_time_steps`. Variable-step ratios
(r0 = h_0 / h in the multistep updates) are untouched because the update functions are inherited.
tests/test_official_equivalence.py checks bitwise equality against the official `sample()`.
"""
from dataclasses import dataclass, asdict

import torch

from . import paths
from .model import CallCounter, make_noise_model_fn, official_betas

paths.add_upstream()
from dpm_solver.sampler import DPM_Solver, NoiseScheduleVP, model_wrapper  # noqa: E402

T_START = 1.0
T_END = 1.0 / 1000  # official default t_0 = 1/total_N for discrete-time DPMs


@dataclass(frozen=True)
class SolverSpec:
    name: str
    algorithm_type: str
    order: int
    solver_type: str = "dpmsolver"
    lower_order_final: bool = True
    denoise_to_zero: bool = False

    def expected_nfe(self, steps):
        # multistep: one model call per timestep except the last; no extra denoise call.
        return steps + (1 if self.denoise_to_zero else 0)

    def to_dict(self):
        return asdict(self)


SOLVERS = {
    # DDIM (eta=0) == DPM-Solver-1 (noise-prediction form), official first-order update.
    "ddim": SolverSpec("ddim", "dpmsolver", 1),
    # DPM-Solver++(2M): data prediction, 2nd-order multistep, first step is 1st order (warm-up).
    # lower_order_final=True is the library default (affects only steps < 10, i.e. NFE=5 here).
    "dpmpp2m": SolverSpec("dpmpp2m", "dpmsolver++", 2, "dpmsolver", True),
    # Official sample.sh CIFAR-10 example: dpmsolver++, multistep, order 3, logSNR, runner default
    # lower_order_final=False (store_true flag not given in sample.sh). Used only for one 10-NFE check.
    "dpmpp3m_official": SolverSpec("dpmpp3m_official", "dpmsolver++", 3, "dpmsolver", False),
}


def make_noise_schedule(config, device):
    return NoiseScheduleVP(schedule="discrete", betas=official_betas(config, device))


class GridDPMSolver(DPM_Solver):
    def sample_grid(self, x, timesteps, order, lower_order_final=True, solver_type="dpmsolver",
                    denoise_to_zero=False, return_intermediate=False):
        steps = timesteps.shape[0] - 1
        validate_timesteps(timesteps, self.noise_schedule)
        t_0 = timesteps[-1]
        device = x.device
        intermediates = []
        with torch.no_grad():
            # ---- verbatim from official DPM_Solver.sample(method='multistep') ----
            assert steps >= order
            assert timesteps.shape[0] - 1 == steps
            step = 0
            t = timesteps[step]
            t_prev_list = [t]
            model_prev_list = [self.model_fn(x, t)]
            if self.correcting_xt_fn is not None:
                x = self.correcting_xt_fn(x, t, step)
            if return_intermediate:
                intermediates.append(x)
            for step in range(1, order):
                t = timesteps[step]
                x = self.multistep_dpm_solver_update(x, model_prev_list, t_prev_list, t, step, solver_type=solver_type)
                if self.correcting_xt_fn is not None:
                    x = self.correcting_xt_fn(x, t, step)
                if return_intermediate:
                    intermediates.append(x)
                t_prev_list.append(t)
                model_prev_list.append(self.model_fn(x, t))
            for step in range(order, steps + 1):
                t = timesteps[step]
                if lower_order_final and steps < 10:
                    step_order = min(order, steps + 1 - step)
                else:
                    step_order = order
                x = self.multistep_dpm_solver_update(x, model_prev_list, t_prev_list, t, step_order, solver_type=solver_type)
                if self.correcting_xt_fn is not None:
                    x = self.correcting_xt_fn(x, t, step)
                if return_intermediate:
                    intermediates.append(x)
                for i in range(order - 1):
                    t_prev_list[i] = t_prev_list[i + 1]
                    model_prev_list[i] = model_prev_list[i + 1]
                t_prev_list[-1] = t
                if step < steps:
                    model_prev_list[-1] = self.model_fn(x, t)
            if denoise_to_zero:
                t = torch.ones((1,)).to(device) * t_0
                x = self.denoise_to_zero_fn(x, t)
                if return_intermediate:
                    intermediates.append(x)
            # ---- end verbatim ----
        if return_intermediate:
            return x, intermediates
        return x


def validate_timesteps(ts, ns=None):
    if ts.dim() != 1 or ts.shape[0] < 2:
        raise ValueError("timesteps must be a 1-D tensor with N+1 >= 2 entries")
    if not torch.isfinite(ts).all():
        raise ValueError("non-finite timestep")
    d = ts[1:] - ts[:-1]
    if not (d < 0).all():
        raise ValueError(f"timesteps must be strictly decreasing; min gap {d.max().item()}")
    if ts[0].item() > 1.0 + 1e-6 or ts[-1].item() < 1e-3 - 1e-9:
        raise ValueError(f"timesteps out of range [{ts[-1].item()}, {ts[0].item()}]")


class Sampler:
    """Model + schedule + counters. One instance per process."""

    def __init__(self, model, config, device="cuda", autocast_dtype=None):
        self.model, self.config, self.device = model, config, device
        self.ns = make_noise_schedule(config, device)
        self.counter = CallCounter()
        self.raw_fn = make_noise_model_fn(model, self.counter, autocast_dtype)
        self.model_fn_continuous = model_wrapper(self.raw_fn, self.ns, model_type="noise", model_kwargs={},
                                                 guidance_type="uncond")

    def solver(self, spec: SolverSpec):
        return GridDPMSolver(self.model_fn_continuous, self.ns, algorithm_type=spec.algorithm_type,
                             correcting_x0_fn=None)

    def sample(self, spec: SolverSpec, x, timesteps, requested_nfe=None, return_intermediate=False):
        steps = timesteps.shape[0] - 1
        exp = spec.expected_nfe(steps)
        if requested_nfe is not None and exp != requested_nfe:
            raise ValueError(f"{spec.name}: grid with {steps} steps gives NFE {exp} != requested {requested_nfe}")
        before = self.counter.calls
        out = self.solver(spec).sample_grid(x, timesteps.to(x.device), order=spec.order,
                                            lower_order_final=spec.lower_order_final,
                                            solver_type=spec.solver_type,
                                            denoise_to_zero=spec.denoise_to_zero,
                                            return_intermediate=return_intermediate)
        used = self.counter.calls - before
        if used != exp:
            raise RuntimeError(f"{spec.name}: actual U-Net calls {used} != expected {exp}")
        return out
