"""CPU: verify that the HF parquet mirror and the canonical Toronto archive contain identical CIFAR-10 train images
(as multisets of (image, label)), so the real features do not depend on the download source."""
import hashlib
import io
import pickle
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402

from fewstep import paths  # noqa: E402
from fewstep.runlog import write_json  # noqa: E402


def main():
    tgz = paths.ROOT / "data" / "cifar10" / "cifar-10-python.tar.gz"
    xs, ys = [], []
    with tarfile.open(tgz) as tf:
        for i in range(1, 6):
            d = pickle.load(tf.extractfile(f"cifar-10-batches-py/data_batch_{i}"), encoding="bytes")
            xs.append(d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
            ys.append(np.array(d[b"labels"]))
    a, la = np.concatenate(xs), np.concatenate(ys)
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(paths.CIFAR_PARQUET).to_pydict()
    b = np.stack([np.array(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in t["img"]])
    lb = np.array(t["label"])
    key = lambda im, l: hashlib.sha1(im.tobytes() + bytes([int(l)])).hexdigest()  # noqa: E731
    ka = sorted(key(im, l) for im, l in zip(a, la))
    kb = sorted(key(im, l) for im, l in zip(b, lb))
    res = {"toronto_md5": hashlib.md5(tgz.read_bytes()).hexdigest(), "n_toronto": len(ka), "n_hf": len(kb),
           "identical_multiset": ka == kb, "same_order": bool(np.array_equal(a, b))}
    write_json(paths.RESULTS / "real" / "cifar_source_check.json", res)
    print(res)


if __name__ == "__main__":
    main()
