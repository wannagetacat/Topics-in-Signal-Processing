"""Batch-size- and resume-independent indexed Gaussian noise.

Image id i of seed s uses chunk c = i // CHUNK, generated on the CPU by
numpy Generator(PCG64(SeedSequence([s, c]))).standard_normal((CHUNK,3,32,32), float32), row i % CHUNK.
The same (seed, id) therefore gives the same initial noise for every solver / grid / NFE / batch size.
"""
import numpy as np
import torch

CHUNK = 1000
SHAPE = (3, 32, 32)

SEEDS = {
    "calibration": 31001,
    "validation": 32001,
    "refconv": 33001,
    "eval": [41001, 41002, 41003],
    "confirm": 51001,
}


def _chunk(seed, c):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), int(c)])))
    return rng.standard_normal((CHUNK,) + SHAPE, dtype=np.float32)


def indexed_noise(seed, ids):
    ids = np.asarray(ids, dtype=np.int64)
    out = np.empty((len(ids),) + SHAPE, dtype=np.float32)
    cache = {}
    for k, i in enumerate(ids):
        c = int(i) // CHUNK
        if c not in cache:
            cache[c] = _chunk(seed, c)
        out[k] = cache[c][int(i) % CHUNK]
    return torch.from_numpy(out)


def noise_range(seed, start, n):
    return indexed_noise(seed, np.arange(start, start + n))
