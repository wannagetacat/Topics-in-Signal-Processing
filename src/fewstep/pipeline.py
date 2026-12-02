"""Chunked, resumable sampling and evaluation of a Cell."""
import time

import numpy as np
import torch
import torchvision.utils as tvu

from . import metrics, paths
from .cells import CHUNK, Cell, resolve_grid
from .model import file_hash, to_uint8
from .noise import indexed_noise
from .runlog import Timer, config_hash, environment, read_json, stamp, write_json
from .solver import SOLVERS

BATCH = 500
VIS_IDS = list(range(16))  # fixed before any run


def cell_config(cell: Cell, grid_rec, numerics):
    solver = SOLVERS[cell.solver].to_dict() if cell.solver in SOLVERS else {
        "name": cell.solver, "algorithm": {
            "ddim_quad_official": "official functions.denoising.generalized_steps (DDIM, eta=0)",
            "ddim_v1_type2": "paper-era dpm_solver_v1 (8575f52) DPM-Solver-1, continuous linear VP, Type-2 time input",
            "ddim_v1_type1": "paper-era dpm_solver_v1 (8575f52) DPM-Solver-1, continuous linear VP, Type-1 time input",
        }[cell.solver]}
    return {"cell": cell.to_dict(), "solver": solver, "grid": {k: grid_rec[k] for k in grid_rec
                                                               if k in ("name", "nfe", "t", "seq", "sha256_16")},
            "t_start": 1.0, "t_end": 1e-3 if cell.grid != "official_quad_discrete" else "discrete index 0 -> x0",
            "noise_schedule": "continuous linear VP (paper-era)" if cell.solver.startswith("ddim_v1") else "official discrete",
            "denoise_to_zero": False, "dynamic_thresholding": False, "guidance": None,
            "batch_size": BATCH, "chunk": CHUNK, "numerics": numerics,
            "noise": "fewstep.noise.indexed_noise(seed, ids) numpy PCG64(SeedSequence([seed, id//1000]))",
            "image_ids": [0, cell.n], "checkpoint_md5": paths.CKPT_MD5, "upstream_commit": paths.UPSTREAM_COMMIT,
            "output": "uint8 via clamp((x+1)/2)*255+0.5 (official inverse_data_transform + save_image)"}


def _ddim_quad(sampler, x, seq):
    paths.add_upstream()
    from functions.denoising import generalized_steps
    from .model import official_betas

    betas = official_betas(sampler.config, x.device)
    xs, _ = generalized_steps(x, seq, sampler.raw_fn, betas, eta=0.0)
    return xs[-1].to(x.device)


_V1 = {}


def _ddim_v1(sampler, x, nfe, time_input_type="2"):
    """Paper-era DPM-Solver-1 (== DDIM) exactly as in upstream commit 8575f52 (third_party/dpm_solver_v1_8575f52)."""
    if time_input_type not in _V1:
        _V1[time_input_type] = _load_v1(sampler, time_input_type)
    return _V1[time_input_type].sample(x, steps=nfe, eps=1e-3, order=1, skip_type="logSNR", adaptive_step_size=False,
                                fast_version=False).to(x.device)


def _load_v1(sampler, time_input_type):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "dpm_solver_v1", paths.ROOT / "third_party" / "dpm_solver_v1_8575f52" / "dpm_solver_v1.py")
    v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1)
    ns = v1.NoiseScheduleVP(schedule="linear")
    fn = v1.model_wrapper(sampler.raw_fn, ns, time_input_type=time_input_type, total_N=1000, model_kwargs={})
    return v1.DPM_Solver(fn, ns)


def sample_cell(sampler, cell: Cell, numerics, log=print):
    rd = cell.run_dir
    rd.mkdir(parents=True, exist_ok=True)
    ts, grid_rec = resolve_grid(cell, "cuda")
    cfg = cell_config(cell, grid_rec, numerics)
    h = config_hash(cfg)
    if (rd / "config.json").exists() and read_json(rd / "config.json")["config_hash"] != h:
        raise RuntimeError(f"{cell.run_id}: existing run dir has a different config hash; refusing to mix")
    write_json(rd / "config.json", {"config_hash": h, **cfg})
    meta_path = rd / "sample_meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {"chunks": {}}
    meta.update({"run_id": cell.run_id, "status": "running", "config_hash": h, "env": environment(),
                 "checkpoint_sha256": file_hash(paths.CKPT_PATH)})
    n_chunks = (cell.n + CHUNK - 1) // CHUNK
    for c in range(n_chunks):
        f = rd / f"chunk_{c:05d}.npz"
        ids = np.arange(c * CHUNK, min(cell.n, (c + 1) * CHUNK))
        if f.exists():
            try:
                z = np.load(f)
                if str(z["config_hash"]) == h and np.array_equal(z["ids"], ids) and z["images"].shape[0] == len(ids):
                    continue
            except Exception:  # noqa: BLE001
                pass
            log(f"{cell.run_id}: chunk {c} invalid, regenerating")
        imgs = []
        sampler.counter.reset()
        t0 = time.perf_counter()
        with Timer() as tg:
            for b in range(0, len(ids), BATCH):
                x = indexed_noise(cell.seed, ids[b:b + BATCH]).cuda()
                with torch.inference_mode():
                    if cell.solver in ("ddim_v1_type2", "ddim_v1_type1"):
                        y = _ddim_v1(sampler, x, cell.nfe, cell.solver[-1])
                    elif ts is None:
                        y = _ddim_quad(sampler, x, grid_rec["seq"])
                    else:
                        y = sampler.sample(SOLVERS[cell.solver], x, ts, requested_nfe=cell.nfe)
                if not torch.isfinite(y).all():
                    raise RuntimeError(f"{cell.run_id}: non-finite samples in chunk {c}")
                imgs.append(to_uint8(y))
        n_batches = (len(ids) + BATCH - 1) // BATCH
        if sampler.counter.calls != cell.nfe * n_batches:
            raise RuntimeError(f"{cell.run_id}: calls {sampler.counter.calls} != {cell.nfe}*{n_batches}")
        imgs = np.concatenate(imgs)
        np.savez(f, images=imgs, ids=ids, config_hash=h)
        meta["chunks"][str(c)] = {"n": int(len(ids)), "gen_wall_s": tg.s, "chunk_wall_s": time.perf_counter() - t0,
                                  "batched_calls": sampler.counter.calls, "image_evals": sampler.counter.image_evals,
                                  "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30, "finished": stamp()}
        write_json(meta_path, meta)
    imgs = load_images(cell)
    assert len(imgs) == cell.n, (len(imgs), cell.n)
    vis = torch.from_numpy(imgs[VIS_IDS]).permute(0, 3, 1, 2).float() / 255
    tvu.save_image(vis, rd / "samples_ids0-15.png", nrow=16, padding=0)
    np.save(rd / "vis_ids0-15_uint8.npy", imgs[VIS_IDS])
    gen = sum(v["gen_wall_s"] for v in meta["chunks"].values())
    meta.update({"status": "sampled", "n_images": int(len(imgs)), "gen_wall_s_total": gen,
                 "actual_nfe_per_image": cell.nfe,
                 "image_evals_total": int(sum(v["image_evals"] for v in meta["chunks"].values())),
                 "sampled_at": stamp()})
    write_json(meta_path, meta)
    return imgs


def load_images(cell: Cell):
    n_chunks = (cell.n + CHUNK - 1) // CHUNK
    return np.concatenate([np.load(cell.run_dir / f"chunk_{c:05d}.npz")["images"] for c in range(n_chunks)])


_REAL = {}


def _real():
    if not _REAL:
        f = np.load(paths.RESULTS / "real" / "train50k_feats.npy")
        sub = np.load(paths.RESULTS / "real" / "pr_real_subset_ids.npy")
        _REAL.update(feats=f, pr=f[sub], ref=metrics.load_reference_stats())
    return _REAL


def evaluate_cell(cell: Cell, inception, imgs=None, force=False):
    rd = cell.run_dir
    mpath = rd / "metrics.json"
    if mpath.exists() and not force:
        return read_json(mpath)
    if imgs is None:
        imgs = load_images(cell)
    assert len(imgs) == cell.n
    with Timer() as tf:
        feats = inception(imgs)
    np.save(rd / "feats.npy", feats)
    mu, sig = metrics.stats(feats)
    np.savez(rd / "gen_stats.npz", mu=mu, sigma=sig)
    R = _real()
    t0 = time.perf_counter()
    fid = metrics.frechet_distance_gpu(mu, sig, *R["ref"])
    t_fid = time.perf_counter() - t0
    kid_m, kid_s = metrics.kid(feats, R["feats"])
    p, r = metrics.precision_recall(R["pr"], feats[:5000], k=3)
    res = {"run_id": cell.run_id, "cell": cell.to_dict(), "n_generated": int(len(feats)),
           "fid": fid, "fid_label": f"FID-{len(feats) // 1000}k",
           "fid_method": "float64 GPU eigh form of pytorch-fid's Frechet distance; scipy-sqrtm value added by scripts/fid_cpu.py",
           "fid_reference": "official fid_stats_cifar10_train_pytorch.npz (CIFAR-10 train 50k)",
           "evaluator": "pytorch-fid 0.3.0 InceptionV3 pool3 (pt_inception-2015-12-05), bilinear resize to 299",
           "kid": kid_m, "kid_subset_sd": kid_s, "kid_setup": "poly kernel deg3, 100 subsets x 1000, vs real train 50k feats",
           "precision_k3": p, "recall_k3": r,
           "pr_setup": "k=3, Inception pool3 features, generated ids 0-4999 vs fixed real 5k subset (seed 0)",
           "feature_wall_s": tf.s, "frechet_gpu_s": t_fid, "evaluated_at": stamp()}
    write_json(mpath, res)
    return res
