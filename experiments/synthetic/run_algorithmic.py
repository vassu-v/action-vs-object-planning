"""Sweep: codebook kind x d x M x N x decoder, noiseless pooled vector.

Writes results/algorithmic.csv with one row per (cell, trial):
kind, d, M, N, decoder, codebook_seed, set_seed, trial, exact, pos_correct, overlap
Trials per cell = N_CODEBOOKS codebooks x SETS_PER_CB sets = 40.
Early stop along N for a (kind, d, M, decoder) curve after 3 consecutive
grid points with zero exact recoveries (remaining points recorded as not run;
analysis treats them as 0).
"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "1")
import sys
import time
import csv
import warnings
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import make_codebook, sample_sets, pooled, position_correct, cell_seed
from decoders import DECODERS

warnings.filterwarnings("ignore")

N_GRID = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 48,
          56, 64, 72, 80, 96, 112, 128, 160, 192, 224, 256]
DS = [16, 32, 64, 128, 256]
MS = [64, 256, 1024]
N_CODEBOOKS, SETS_PER_CB = 5, 8

DEC_FOR = {
    "gaussian": ["mf", "omp", "nnls", "nnls_simplex"],
    "rademacher": ["mf", "omp", "nnls", "nnls_simplex"],
    "hash": ["mf", "omp", "nnls", "nnls_simplex", "mf_c", "omp_c", "nnls_c", "nnls_simplex_c"],
    "hash_tiled": ["mf_c", "nnls_simplex", "nnls_simplex_c"],
}


def run(out_path, kinds, ds, ms):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    new = not os.path.exists(out_path)
    f = open(out_path, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["kind", "d", "M", "N", "decoder", "codebook_seed", "set_seed",
                    "trial", "exact", "pos_correct", "overlap"])
    for kind in kinds:
        for d in ds:
            if kind == "hash_tiled" and d not in (64, 128):
                continue
            for M in ms:
                t0 = time.time()
                cbs = [make_codebook(kind, M, d, cell_seed(kind, M, d, "cb", c))
                       for c in range(N_CODEBOOKS)]
                for dec_name in DEC_FOR[kind]:
                    dec = DECODERS[dec_name]
                    zeros_run = 0
                    for N in N_GRID:
                        if N >= M:
                            break
                        if zeros_run >= 3:
                            break
                        n_exact = 0
                        trial = 0
                        for c, C in enumerate(cbs):
                            sseed = cell_seed(kind, M, d, N, "sets", c)
                            rng = np.random.default_rng(sseed)
                            S = sample_sets(rng, M, N, SETS_PER_CB)
                            Z = pooled(C, S)
                            tgt = rng.integers(0, N, size=SETS_PER_CB)
                            for s, z, ti in zip(S, Z, tgt):
                                sh = dec(C, z, N)
                                ex = bool(np.array_equal(sh, s))
                                pc = position_correct(s, sh, s[ti])
                                ov = len(np.intersect1d(sh, s)) / N
                                w.writerow([kind, d, M, N, dec_name,
                                            cell_seed(kind, M, d, "cb", c), sseed,
                                            trial, int(ex), int(pc), f"{ov:.4f}"])
                                n_exact += ex
                                trial += 1
                        zeros_run = zeros_run + 1 if n_exact == 0 else 0
                    f.flush()
                print(f"{kind} d={d} M={M} done in {time.time()-t0:.1f}s", flush=True)
    f.close()


if __name__ == "__main__":
    kinds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["gaussian", "rademacher", "hash", "hash_tiled"]
    out = os.path.join(os.path.dirname(__file__), "results", "algorithmic.csv")
    run(out, kinds, DS, MS)
