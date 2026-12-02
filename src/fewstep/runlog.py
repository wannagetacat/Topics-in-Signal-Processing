"""Run metadata, GPU device-hour ledger, deterministic settings."""
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager

import torch

from . import paths

KST = dt.timezone(dt.timedelta(hours=9))
LEDGER = paths.RESULTS / "budget_ledger.csv"
LEDGER_FIELDS = ["entry", "stage", "label", "start_utc", "end_utc", "wall_s", "num_devices",
                 "device_hours", "cumulative_device_hours", "status", "note"]


def now_utc():
    return dt.datetime.now(dt.timezone.utc)


def stamp(t=None):
    t = t or now_utc()
    return {"utc": t.isoformat(timespec="seconds"), "kst": t.astimezone(KST).isoformat(timespec="seconds")}


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def set_numerics(dtype_mode="fp32"):
    """fp32 = strict IEEE fp32 (TF32 disabled for matmul and cuDNN). cuDNN benchmark off, deterministic algos
    requested where available (bitwise reproducibility across GPUs/versions is still not guaranteed)."""
    tf32 = dtype_mode == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {"dtype_mode": dtype_mode, "matmul_allow_tf32": tf32, "cudnn_allow_tf32": tf32,
            "cudnn_benchmark": False, "cudnn_deterministic": True}


def _git(args, cwd):
    try:
        return subprocess.check_output(["git"] + args, cwd=cwd, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def environment():
    env = {
        "python": platform.python_version(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "platform": platform.platform(),
        "upstream_commit": _git(["rev-parse", "HEAD"], paths.UPSTREAM_REPO),
        "code_commit": _git(["rev-parse", "HEAD"], paths.ROOT),
        "code_dirty": bool(_git(["status", "--porcelain"], paths.ROOT)),
    }
    if torch.cuda.is_available():
        i = torch.cuda.current_device()
        p = torch.cuda.get_device_properties(i)
        env.update({"gpu_name": p.name, "gpu_mem_GiB": round(p.total_memory / 2**30, 1),
                    "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")})
        try:
            env["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).decode().split()[0]
        except Exception:
            env["driver"] = None
    return env


def _ledger_rows():
    if not LEDGER.exists():
        return []
    with open(LEDGER) as f:
        return list(csv.DictReader(f))


def ledger_total():
    return sum(float(r["device_hours"]) for r in _ledger_rows())


def ledger_append(stage, label, start, end, num_devices=1, status="ok", note=""):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    rows = _ledger_rows()
    wall = (end - start).total_seconds()
    dh = wall * num_devices / 3600.0
    total = sum(float(r["device_hours"]) for r in rows) + dh
    new = not LEDGER.exists()
    with open(LEDGER, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"entry": len(rows) + 1, "stage": stage, "label": label,
                    "start_utc": start.isoformat(timespec="seconds"), "end_utc": end.isoformat(timespec="seconds"),
                    "wall_s": f"{wall:.1f}", "num_devices": num_devices, "device_hours": f"{dh:.5f}",
                    "cumulative_device_hours": f"{total:.5f}", "status": status, "note": note})
    return dh, total


@contextmanager
def gpu_session(stage, label, num_devices=1, note="", budget=10.0, stop_exploration_at=8.0, exploratory=False):
    """Wall-clock of the whole process section (incl. model loading / idle) is charged to the ledger."""
    used = ledger_total()
    if used >= budget:
        raise RuntimeError(f"GPU budget exhausted: {used:.3f} >= {budget} device-hours")
    if exploratory and used >= stop_exploration_at:
        raise RuntimeError(f"exploration stopped at {used:.3f} device-hours (>= {stop_exploration_at})")
    start = now_utc()
    status = "ok"
    import signal

    def _term(signum, frame):  # make SIGTERM run the finally-clause so the ledger is written
        raise SystemExit(f"signal {signum}")

    old = signal.signal(signal.SIGTERM, _term)
    try:
        yield
    except BaseException as e:  # noqa: BLE001
        status = f"failed:{type(e).__name__}"
        raise
    finally:
        signal.signal(signal.SIGTERM, old)
        end = now_utc()
        ledger_append(stage, label, start, end, num_devices, status, note)


class Timer:
    def __init__(self, cuda=True):
        self.cuda = cuda and torch.cuda.is_available()

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if self.cuda:
            torch.cuda.synchronize()
        self.s = time.perf_counter() - self.t0


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)
