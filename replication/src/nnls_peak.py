"""Why joint decoding dips at d=256, sigma=.5: test the interpolation-peak explanation (peak at dictionary = 2d; ridge removes it)."""
import json, sys, numpy as np
from scipy.optimize import nnls
V, d, N, T = 4, 256, 8, 30
out = []
for K in (64, 96, 128, 160, 256):
    r = {0.0: [], .1: [], .3: []}
    for t in range(T):
        g = np.random.default_rng([t, K]); E = g.standard_normal((K, V, d)) / d ** .5
        k = g.permutation(K)[:N]; v = g.integers(0, V, N); z = E[k, v].mean(0); z = z + .5 * np.sqrt((z ** 2).mean()) * g.standard_normal(d)
        A = E.reshape(-1, d).T
        for lam in r:
            B, y = (A, z) if lam == 0 else (np.vstack([A, lam ** .5 * np.eye(K * V)]), np.concatenate([z, np.zeros(K * V)]))
            r[lam].append((np.argmax(nnls(B, y, maxiter=20000)[0].reshape(K, V)[k], 1) == v).mean())
    out.append(dict(atoms=K * V, atoms_over_d=K * V / d, **{f"ridge_{l}": round(float(np.mean(x)), 3) for l, x in r.items()})); print(out[-1], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
