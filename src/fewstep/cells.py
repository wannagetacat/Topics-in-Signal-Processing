"""Experiment cells (one solver x grid x NFE x noise seed x sample count) and the run directory layout."""
from dataclasses import asdict, dataclass

import numpy as np

from . import paths
from .grids import grid_hash, load_grid

CHUNK = 1000


@dataclass(frozen=True)
class Cell:
    stage: str
    solver: str
    grid: str
    nfe: int
    seed: int
    n: int

    @property
    def run_id(self):
        return f"{self.stage}_{self.solver}_{self.grid}_nfe{self.nfe}_s{self.seed}_n{self.n}"

    @property
    def run_dir(self):
        return paths.RUNS / self.run_id

    def to_dict(self):
        d = asdict(self)
        d["run_id"] = self.run_id
        return d


def quad_seq(nfe, num_timesteps=1000):
    """Official runner 'generalized' + skip_type 'quad' (DDIM code): seq used by generalized_steps."""
    seq = np.linspace(0, np.sqrt(num_timesteps * 0.8), nfe) ** 2
    return [int(s) for s in list(seq)]


def resolve_grid(cell, device):
    """Returns (timesteps tensor or None, grid record). 'ddim_quad_official' uses discrete DDIM indices."""
    if cell.grid == "official_quad_discrete":
        seq = quad_seq(cell.nfe)
        return None, {"name": cell.grid, "seq": seq, "sha256_16": "seq:" + "-".join(map(str, seq)),
                      "note": "DDIM generalized_steps indices; final step goes to alpha=1 (x0) inside the NFE"}
    if cell.grid == "v1_logsnr_continuous":
        return None, {"name": cell.grid, "sha256_16": "v1:logSNR:eps1e-3:continuous-linear-VP:type2",
                      "note": "paper-era dpm_solver_v1 (commit 8575f52): DPM-Solver-1, uniform logSNR on the continuous "
                              "linear VP schedule (beta 0.1..20), eps=1e-3, time_input_type='2'"}
    ts, obj = load_grid(paths.GRIDS / f"{cell.grid}_nfe{cell.nfe}.json", device)
    assert obj["sha256_16"] == grid_hash(ts)
    return ts, obj


def stage_cells(name):
    """Pre-specified cell lists. Sample counts are equal within every compared set."""
    S = [41001, 41002, 41003]
    cells = []
    if name == "C":
        for nfe in [10, 5, 20]:  # 10 NFE first (priority 1)
            for solver in ["ddim", "dpmpp2m"]:
                for grid in ["uniform_t", "uniform_logsnr", "calibrated_error"]:
                    for s in S:
                        cells.append(Cell("C", solver, grid, nfe, s, 5000))
    elif name == "E":
        cells = [Cell("E", "ddim", "reverse_weight", 10, s, 5000) for s in S]
    elif name == "C3M":  # official sample.sh solver, small check (not part of the main matrix)
        cells = [Cell("C3M", "dpmpp3m_official", "uniform_logsnr", 10, s, 5000) for s in S]
    elif name == "D":
        for solver in ["ddim", "dpmpp2m"]:
            for grid in ["uniform_logsnr", "calibrated_error"]:
                cells.append(Cell("D", solver, grid, 10, 51001, 50000))
    elif name == "R":  # reproduction rows (FID-50k), same confirmation noise
        cells = [Cell("R", "ddim_quad_official", "official_quad_discrete", 10, 51001, 50000),
                 Cell("R", "ddim_quad_official", "official_quad_discrete", 20, 51001, 50000),
                 Cell("R", "ddim", "uniform_logsnr", 20, 51001, 50000)]
    elif name == "RV1":  # EXTRA reproduction (added after Stage D showed a +4.3 gap to Tab. 6): paper-era code
        cells = [Cell("RV1", "ddim_v1_type2", "v1_logsnr_continuous", n, 51001, 50000) for n in (10, 20)]
    elif name == "RV1b":  # last reproduction diagnostic (D21): paper-era code, Type-1 time input
        cells = [Cell("RV1b", "ddim_v1_type1", "v1_logsnr_continuous", 10, 51001, 50000)]
    elif name == "T":  # pipeline/resume smoke test only (not reported)
        cells = [Cell("T", "ddim", "uniform_logsnr", 5, 41001, 1500),
                 Cell("T", "ddim_quad_official", "official_quad_discrete", 10, 41001, 1000)]
    else:
        raise ValueError(name)
    return cells
