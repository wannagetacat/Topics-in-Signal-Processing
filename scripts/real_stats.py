"""Inception features of the 50k CIFAR-10 training images with the frozen pipeline, and a consistency check
against the official reference statistics (fid_stats_cifar10_train_pytorch.npz).
Also fixes the 5k real subset (seed 0) used for precision/recall.

python scripts/real_stats.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from fewstep import metrics, paths  # noqa: E402
from fewstep.data import load_cifar10_train  # noqa: E402
from fewstep.model import file_hash  # noqa: E402
from fewstep.runlog import environment, gpu_session, set_numerics, stamp, write_json  # noqa: E402


def main():
    out = paths.RESULTS / "real"
    out.mkdir(parents=True, exist_ok=True)
    imgs, labels, source = load_cifar10_train()
    assert imgs.shape == (50000, 32, 32, 3) and imgs.dtype == np.uint8
    with gpu_session("A", "real-features-50k"):
        set_numerics("fp32")
        inc = metrics.InceptionFeatures("cuda")
        t0 = time.perf_counter()
        feats = inc(imgs)
        t_feat = time.perf_counter() - t0
    np.save(out / "train50k_feats.npy", feats)
    mu, sig = metrics.stats(feats)
    np.savez(out / "train50k_stats_ours.npz", mu=mu, sigma=sig)
    mu_o, sig_o = metrics.load_reference_stats()
    t0 = time.perf_counter()
    fid_ours_vs_official = metrics.frechet_distance(mu, sig, mu_o, sig_o)
    t_fid = time.perf_counter() - t0
    rng = np.random.default_rng(0)
    subset = np.sort(rng.choice(50000, 5000, replace=False))
    np.save(out / "pr_real_subset_ids.npy", subset)
    # sanity: FID of a 5k real subset vs the full official stats (finite-sample floor for FID-5k)
    fid5k_real = metrics.fid_from_feats(feats[subset])
    res = {"time": stamp(), "env": environment(), "source": source, "n": int(len(imgs)),
           "label_counts": np.bincount(labels).tolist(),
           "official_stats": {"path": paths.rel(paths.FID_STATS), "sha256": file_hash(paths.FID_STATS),
                              "gdrive_id": paths.FID_STATS_GDRIVE_ID},
           "inception_weights": "pt_inception-2015-12-05-6726825d.pth (sha256 6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2)",
           "fid_ours_train50k_vs_official_stats": fid_ours_vs_official,
           "max_abs_mu_diff": float(np.abs(mu - mu_o).max()),
           "fid5k_real_subset_vs_official": fid5k_real,
           "feature_seconds_50k": t_feat, "frechet_cpu_seconds": t_fid,
           "pr_real_subset": {"seed": 0, "n": 5000, "file": "results/real/pr_real_subset_ids.npy"}}
    write_json(out / "real_stats.json", res)
    print({k: v for k, v in res.items() if k != "env"})


if __name__ == "__main__":
    main()
