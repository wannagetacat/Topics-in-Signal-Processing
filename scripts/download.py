"""Download and verify all external assets (idempotent).

python scripts/download.py
- checkpoint: official 'ema_cifar10' (MD5 checked against the official registry)
- FID reference stats: official fid_stats_cifar10_train_pytorch.npz (Google Drive, via gdown; SHA-256 checked)
- CIFAR-10 train (HF mirror parquet; only needed for KID / precision-recall real features and the stats check)
- Inception FID weights are fetched by pytorch-fid on first use (sha256 6726825d...).
"""
import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fewstep import paths  # noqa: E402

ASSETS = [
    (paths.CKPT_PATH, paths.CKPT_URL, "md5", paths.CKPT_MD5),
    (paths.FID_STATS, f"gdrive:{paths.FID_STATS_GDRIVE_ID}", "sha256",
     "02c0680dbb660fd38f2969718bb2cf2d438e7829c2a4d8d2de6eb95785380bb3"),
    (paths.CIFAR_PARQUET, "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet",
     "sha256", "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883"),
]


def digest(p, algo):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ok = True
    for path, url, algo, want in ASSETS:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or digest(path, algo) != want:
            print("downloading", url, "->", paths.rel(path))
            if url.startswith("gdrive:"):
                subprocess.check_call([sys.executable, "-m", "gdown", url[7:], "-O", str(path)])
            else:
                subprocess.check_call(["curl", "-sSL", "-o", str(path), url])
        got = digest(path, algo)
        status = "OK" if got == want else "MISMATCH"
        ok &= got == want
        print(f"{status} {paths.rel(path)} {algo}={got}")
    if not ok:
        sys.exit("hash mismatch - do not proceed (an HTML error page is not a checkpoint)")


if __name__ == "__main__":
    main()
