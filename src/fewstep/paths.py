import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_REPO = ROOT / "third_party" / "dpm-solver"
UPSTREAM = UPSTREAM_REPO / "examples" / "ddpm_and_guided-diffusion"
UPSTREAM_COMMIT = "52bc3fbcd5de56d60917b826b15d2b69460fc2fa"
CKPT_PATH = Path(os.environ.get("FEWSTEP_CKPT", ROOT / "assets" / "checkpoints" / "model-790000.ckpt"))
CKPT_MD5 = "1fa350b952534ae442b1d5235cce5cd3"  # official registry MD5 for 'ema_cifar10'
CKPT_URL = "https://heibox.uni-heidelberg.de/f/2e4f01e2d9ee49bab1d5/?dl=1"
FID_STATS = ROOT / "data" / "fid_stats" / "fid_stats_cifar10_train_pytorch.npz"
FID_STATS_GDRIVE_ID = "1uSsoRN1aaVk3WGUGTUu30pR0Nw9-3qLA"
CIFAR_PARQUET = ROOT / "data" / "cifar10_hf" / "train-00000-of-00001.parquet"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
FIGURES = ROOT / "figures"
GRIDS = RESULTS / "grids"


def add_upstream():
    p = str(UPSTREAM)
    if p not in sys.path:
        sys.path.insert(0, p)
    # Upstream runners/diffusion.py has an unused `from tkinter import E`; headless servers often lack Tk.
    # Provide an inert stub instead of editing the pinned upstream file.
    try:
        import tkinter  # noqa: F401
    except ImportError:
        import types
        stub = types.ModuleType("tkinter")
        stub.E = "e"
        sys.modules["tkinter"] = stub


def rel(p) -> str:
    """Path relative to the project root (never store absolute server paths in artifacts)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)
