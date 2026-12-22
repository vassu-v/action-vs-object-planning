"""Algorithmic set decoders: z (pooled) + known codebook C -> estimated support.

All return an index array of size N (sorted).
"""
import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import orthogonal_mp


def _topn(scores, N):
    return np.sort(np.argpartition(-scores, N - 1)[:N])


def matched_filter(C, z, N):
    """Correlate-and-take-top-N: score_j = <c_j, z>."""
    return _topn(C @ z, N)


def omp(C, z, N):
    """Orthogonal matching pursuit with N atoms (columns unit-normalised)."""
    norms = np.linalg.norm(C, axis=1)
    A = (C / norms[:, None]).T  # d x M
    w = orthogonal_mp(A, z, n_nonzero_coefs=min(N, A.shape[0]))
    w = np.asarray(w).ravel()
    if np.count_nonzero(w) < N:  # N > d: pad with largest correlations
        sc = np.abs(w) + 1e-12 * (C @ z)
        return _topn(sc, N)
    return _topn(np.abs(w), N)


def nnls_decoder(C, z, N):
    """Non-negative least squares min ||C^T w - z||, w >= 0; top-N weights."""
    w, _ = nnls(C.T, z, maxiter=50 * C.shape[0])
    return _topn(w + 1e-12 * (C @ z), N)


def nnls_simplex(C, z, N, lam=10.0):
    """NNLS plus the known affine constraint sum(w) = 1 (weights are 1/N),
    imposed as a heavily weighted extra row."""
    scale = lam * np.sqrt(np.mean(np.sum(C ** 2, axis=1)))
    A = np.vstack([C.T, scale * np.ones((1, C.shape[0]))])
    b = np.concatenate([z, [scale]])
    w, _ = nnls(A, b, maxiter=50 * C.shape[0])
    return _topn(w + 1e-12 * (C @ z), N)


def centered(dec):
    """Wrap a decoder so it runs on the mean-centred codebook (m = codebook
    mean, known to the decoder): z - m = (1/N) sum_{j in S} (c_j - m)."""
    def f(C, z, N):
        m = C.mean(axis=0)
        return dec(C - m, z - m, N)
    f.__name__ = dec.__name__ + "_c"
    return f


DECODERS = {
    "mf": matched_filter,
    "omp": omp,
    "nnls": nnls_decoder,
    "nnls_simplex": nnls_simplex,
    "mf_c": centered(matched_filter),
    "omp_c": centered(omp),
    "nnls_c": centered(nnls_decoder),
    "nnls_simplex_c": centered(nnls_simplex),
}
