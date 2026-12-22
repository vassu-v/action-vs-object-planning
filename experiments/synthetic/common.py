"""Shared pieces for the synthetic set-decoding experiments.

Setting: known codebook C (M x d), present set S (|S| = N, uniform without
replacement), pooled vector z = (1/N) sum_{j in S} C[j] (+ optional Gaussian
noise). Decoders try to recover S from z (and, for the position task, the
position of a target t in S under the canonical ordering = increasing
codebook index, mirroring the repo's sorted-path indexing).
"""
import hashlib
import os
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np

CODEBOOKS = ["gaussian", "rademacher", "hash"]
N_GRID = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40,
          48, 56, 64, 72, 80]


def cell_seed(*parts):
    """Deterministic 32-bit seed from the cell parameters (logged in CSVs)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def sha_bytes(text, n):
    """n genuine pseudo-random bytes from SHA-256 (counter mode), no tiling."""
    out = bytearray()
    ctr = 0
    while len(out) < n:
        out += hashlib.sha256(f"{text}#{ctr}".encode()).digest()
        ctr += 1
    return np.frombuffer(bytes(out[:n]), dtype=np.uint8).astype(np.float64)


def make_codebook(kind, M, d, seed):
    """Return an (M, d) codebook.

    gaussian:   iid N(0, 1)
    rademacher: iid +-1
    hash:       mimics Core/perception.py::hash_to_vec (SHA-256 bytes / 255,
                values in [0, 1], mean ~0.5, var ~1/12) but with d genuine
                bytes per vector (counter-mode SHA-256) instead of tiling 32
                bytes.
    hash_tiled: the repo's exact file layout at d=128: [tile(sha(content),2),
                tile(sha(meta),2)] -> only 64 distinct coordinates; for other
                d it tiles 32-byte digests the same way.
    """
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return rng.standard_normal((M, d))
    if kind == "rademacher":
        return rng.choice([-1.0, 1.0], size=(M, d))
    if kind == "hash":
        return np.stack([sha_bytes(f"obj{seed}:{j}", d) for j in range(M)]) / 255.0
    if kind == "hash_tiled":
        rows = []
        half = d // 2
        for j in range(M):
            a = sha_bytes(f"content{seed}:{j}", 32)
            b = sha_bytes(f"meta{seed}:{j}", 32)
            va = np.tile(a, half // 32 + 1)[:half]
            vb = np.tile(b, (d - half) // 32 + 1)[: d - half]
            rows.append(np.concatenate([va, vb]))
        return np.stack(rows) / 255.0
    raise ValueError(kind)


def sample_sets(rng, M, N, T):
    """T sorted index sets of size N drawn uniformly from [M]."""
    return np.stack([np.sort(rng.choice(M, size=N, replace=False)) for _ in range(T)])


def pooled(C, S, noise_sd=0.0, rng=None):
    z = C[S].mean(axis=1)  # (T, d)
    if noise_sd > 0:
        z = z + noise_sd * rng.standard_normal(z.shape)
    return z


def position_correct(S_true, S_hat, t):
    """Target t in S_true; correct iff t in S_hat and its rank in S_hat equals
    its rank in S_true (rank = position in increasing-index order)."""
    if t not in set(S_hat.tolist()):
        return False
    return int(np.sum(S_hat < t)) == int(np.sum(S_true < t))
