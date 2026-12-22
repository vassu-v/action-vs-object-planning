"""f=1 with a discrete joint reader: soft interference cancellation over the known codes, then greedy single-value descent on ||z - sum codes||."""
import json, sys, numpy as np
from known_fraction import bound, V
def decode(E, z):
    N, _, d = E.shape; p = np.full((N, V), 1 / V); 
    for t in range(40):
        mu = np.einsum("nv,nvd->nd", p, E); r = z - mu.sum(0); s2 = max((p * (1 - p)).sum() / d, 1e-3)
        u = np.einsum("nvd,nd->nv", E, r + mu) / s2 - .5 * (E ** 2).sum(-1) / s2; q = np.exp(u - u.max(1, keepdims=True)); p = .5 * p + .5 * q / q.sum(1, keepdims=True)
    v = p.argmax(1); r = z - E[np.arange(N), v].sum(0)
    for t in range(50 * N):
        c = ((r + E[np.arange(N), v][:, None] - E) ** 2).sum(-1); i, w = np.unravel_index(c.argmin(), c.shape)
        if c[i, w] >= (r ** 2).sum() - 1e-12: break
        r = r + E[i, v[i]] - E[i, w]; v[i] = w
    return v
out = []
for d, N in ((32, 16), (64, 32), (128, 64), (32, 32), (64, 64)):
    a = []
    for s in range(100):
        g = np.random.default_rng([s, d, N]); E = g.standard_normal((N, V, d)) / d ** .5; v = g.integers(0, V, N)
        a.append((decode(E, E[np.arange(N), v].sum(0)) == v).mean())
    out.append(dict(d=d, N=N, acc=float(np.mean(a)), se=float(np.std(a) / 10), bound_f0=bound(d, N))); print(out[-1], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
