"""Round-1 review check (issue 13): does imposing sum(w) = 1 as a weighted
penalty row (decoders.nnls_simplex) differ from imposing it exactly?

Exact version: linear program  min ||C^T w - z||_1  s.t.  sum(w) = 1, w >= 0
(SciPy HiGHS). In the noiseless case the true w_S is feasible with zero
residual, so the LP returns a zero-residual nonnegative solution; when that
solution is unique (the Donoho-Tanner / Bruckstein-Elad-Zibulevsky regime)
it is w_S. Same codebooks and sets as run_algorithmic.py (same seeds), so the
comparison is paired. Writes results/exact_simplex_check.csv.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
import csv
import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(__file__))
from common import make_codebook, sample_sets, pooled, cell_seed
from decoders import nnls_simplex, _topn

CELLS = [("gaussian", 64, 256, [16, 20, 24, 28, 32]),
         ("gaussian", 32, 1024, [4, 5, 6, 7, 8])]
N_CB, SETS = 5, 8


def lp_simplex(C, z, N):
    M, d = C.shape
    # variables: w (M), u (d) with -u <= C^T w - z <= u; minimise sum(u)
    c = np.concatenate([np.zeros(M), np.ones(d)])
    A_ub = np.block([[C.T, -np.eye(d)], [-C.T, -np.eye(d)]])
    b_ub = np.concatenate([z, -z])
    A_eq = np.concatenate([np.ones(M), np.zeros(d)])[None, :]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * (M + d), method="highs")
    w = res.x[:M]
    return _topn(w + 1e-12 * (C @ z), N)


def main():
    out = os.path.join(os.path.dirname(__file__), "results", "exact_simplex_check.csv")
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["kind", "d", "M", "N", "trials", "penalty_exact", "lp_exact", "agree"])
        for kind, d, M, Ns in CELLS:
            cbs = [make_codebook(kind, M, d, cell_seed(kind, M, d, "cb", c)) for c in range(N_CB)]
            for N in Ns:
                pe = le = ag = n = 0
                for c, C in enumerate(cbs):
                    rng = np.random.default_rng(cell_seed(kind, M, d, N, "sets", c))
                    S = sample_sets(rng, M, N, SETS)
                    Z = pooled(C, S)
                    for s, z in zip(S, Z):
                        a = nnls_simplex(C, z, N)
                        b = lp_simplex(C, z, N)
                        pe += np.array_equal(a, s)
                        le += np.array_equal(b, s)
                        ag += np.array_equal(a, b)
                        n += 1
                wr.writerow([kind, d, M, N, n, pe / n, le / n, ag / n])
                print(kind, d, M, N, n, pe / n, le / n, ag / n, flush=True)


if __name__ == "__main__":
    main()
