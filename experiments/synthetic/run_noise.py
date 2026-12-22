"""Noise-floor sweep: z = (1/N) sum_{j in S} c_j + eta, eta ~ N(0, sn^2 I_d),
with an ABSOLUTE noise level sn = ratio * sigma (sigma = codebook entry std).

Gaussian codebook, M = 256, decoders nnls_simplex (and mf for reference).
Writes results/noise.csv (same columns as algorithmic.csv plus noise_ratio).
"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "1")
import sys
import csv
import time
import warnings
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import make_codebook, sample_sets, pooled, position_correct, cell_seed
from decoders import DECODERS

warnings.filterwarnings("ignore")
N_GRID = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 48,
          56, 64, 72, 80, 96, 112, 128]
RATIOS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
DS = [64, 128, 256]
M = 256
N_CB, SETS = 5, 8


def main():
    out = os.path.join(os.path.dirname(__file__), "results", "noise.csv")
    f = open(out, "w", newline="")
    w = csv.writer(f)
    w.writerow(["kind", "d", "M", "N", "decoder", "noise_ratio", "codebook_seed", "set_seed",
                "trial", "exact", "pos_correct", "overlap"])
    kind = "gaussian"
    for d in DS:
        cbs = [make_codebook(kind, M, d, cell_seed(kind, M, d, "cb", c)) for c in range(N_CB)]
        for ratio in RATIOS:
            t0 = time.time()
            for dec_name in ["nnls_simplex", "mf"]:
                dec = DECODERS[dec_name]
                zeros_run = 0
                for N in N_GRID:
                    if N >= M or zeros_run >= 3:
                        break
                    n_ex = 0
                    trial = 0
                    for c, C in enumerate(cbs):
                        sseed = cell_seed("noise", kind, M, d, N, ratio, c)
                        rng = np.random.default_rng(sseed)
                        S = sample_sets(rng, M, N, SETS)
                        Z = pooled(C, S, noise_sd=ratio * 1.0, rng=rng)
                        tgt = rng.integers(0, N, size=SETS)
                        for s, z, ti in zip(S, Z, tgt):
                            sh = dec(C, z, N)
                            ex = bool(np.array_equal(sh, s))
                            pc = position_correct(s, sh, s[ti])
                            ov = len(np.intersect1d(sh, s)) / N
                            w.writerow([kind, d, M, N, dec_name, ratio, cell_seed(kind, M, d, "cb", c),
                                        sseed, trial, int(ex), int(pc), f"{ov:.4f}"])
                            n_ex += ex
                            trial += 1
                    zeros_run = zeros_run + 1 if n_ex == 0 else 0
                f.flush()
            print(f"d={d} ratio={ratio} done {time.time()-t0:.1f}s", flush=True)
    f.close()


if __name__ == "__main__":
    main()
