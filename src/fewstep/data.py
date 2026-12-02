"""CIFAR-10 training images (50k, uint8 NHWC) for real-feature statistics and precision/recall."""
import io
import pickle
import tarfile

import numpy as np

from . import paths


def load_cifar10_train():
    """Prefer the canonical Toronto archive if fully downloaded and verified; else the HF parquet mirror
    (uoft-cs/cifar10). Returns (uint8 [50000,32,32,3], int labels, source string)."""
    tgz = paths.ROOT / "data" / "cifar10" / "cifar-10-python.tar.gz"
    if tgz.exists():
        import hashlib
        md5 = hashlib.md5(tgz.read_bytes()).hexdigest()
        if md5 == "c58f30108f718f92721af3b95e74349a":
            xs, ys = [], []
            with tarfile.open(tgz) as tf:
                for i in range(1, 6):
                    d = pickle.load(tf.extractfile(f"cifar-10-batches-py/data_batch_{i}"), encoding="bytes")
                    xs.append(d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
                    ys.append(np.array(d[b"labels"]))
            return np.concatenate(xs), np.concatenate(ys), "toronto:cifar-10-python.tar.gz(md5 ok)"
    import pyarrow.parquet as pq
    from PIL import Image

    t = pq.read_table(paths.CIFAR_PARQUET).to_pydict()
    imgs = np.stack([np.array(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in t["img"]])
    return imgs.astype(np.uint8), np.array(t["label"]), "hf:uoft-cs/cifar10 train parquet"
