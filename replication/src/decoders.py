"""E3: is the ceiling in the pooled vector or in the decoder?
Scene = N distinct keys (of K), each with one of V values. z = mean of N object embeddings in R^d.
Query a present key, return its value (chance 1/V). Same z, different readers:
  mf    matched filter: argmax_v <e(k,v), z>, i.e. treats the other objects as noise
  nnls  joint non-negative decode over the whole known dictionary (scipy nnls); all V values of all K keys compete
  code  designed embedding (base-(V+1) digits packed in float32), plain mean pooling, N given
sigma = noise std added to z, relative to the rms of z."""
import json, sys, numpy as np, multiprocessing as mp
from scipy.optimize import nnls
K, V = 128, 4
RIDGE = float(__import__('os').environ.get('RIDGE', 0.1))   # 0 gives an interpolation peak at K*V = 2d, see nnls_peak.py
PER = int(np.floor(23 / np.log2(V + 1)))      # keys per float32 coordinate
DC = int(np.ceil(K / PER))                    # coordinates needed for ANY N <= K

def code_book():
    E = np.zeros((K, V, DC), np.float64)
    for k in range(K):
        for v in range(V): E[k, v, k // PER] = (v + 1) * (V + 1) ** (k % PER)
    return E
def code_decode(z, n):
    """N is given. Without it the code is ambiguous: {(k0,v0),(k1,v0)} and {(k0,v2)} both have mean 3."""
    s = np.round(z.astype(np.float64) * n)
    return np.array([(int(s[k // PER]) // (V + 1) ** (k % PER)) % (V + 1) for k in range(K)]) - 1

def cell(a):
    d, N, sigma, seed, trials = a
    g = np.random.default_rng([seed, d, N, int(sigma * 1000)])
    ac = {"mf": [], "nnls": []}; ex = []
    for _ in range(trials):
        E = g.standard_normal((K, V, d)) / np.sqrt(d)          # fresh embedding per scene
        keys = g.permutation(K)[:N]; val = g.integers(0, V, N)
        z = E[keys, val].mean(0); z = z + sigma * np.sqrt((z ** 2).mean()) * g.standard_normal(d)
        ac["mf"].append((np.argmax(E[keys] @ z, 1) == val).mean())
        A = np.vstack([E.reshape(-1, d).T, RIDGE ** .5 * np.eye(K * V)])
        try: w = nnls(A, np.concatenate([z, np.zeros(K * V)]), maxiter=20000)[0].reshape(K, V)
        except RuntimeError: w = np.zeros((K, V))
        ok = np.argmax(w[keys], 1) == val; ac["nnls"].append(ok.mean()); ex.append(ok.all())
    return dict(d=d, N=N, sigma=sigma, seed=seed, trials=trials, mf=float(np.mean(ac["mf"])), nnls=float(np.mean(ac["nnls"])), nnls_exact=float(np.mean(ex)))
def code_cell(a):
    """Random scenes, plus adversarial ones: keys packed into the fewest coordinates, all top digits."""
    N, seed, trials = a; g = np.random.default_rng([seed, N]); E = code_book(); ok = {"random": 0, "packed": 0, "top": 0}
    for _ in range(trials):
        for kind in ok:
            keys = g.permutation(K)[:N] if kind == "random" else np.arange(N)
            val = np.full(N, V - 1) if kind == "top" else g.integers(0, V, N)
            z = np.mean(E[keys, val].astype(np.float32), 0, dtype=np.float64).astype(np.float32)
            t = np.full(K, -1); t[keys] = val; ok[kind] += np.array_equal(code_decode(z, N), t)
    return dict(code=True, d=DC, N=N, seed=seed, trials=trials, **{k: v / trials for k, v in ok.items()})
if __name__ == "__main__":
    D = [8, 16, 32, 64, 128, 256]; NS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    J = [(d, N, s, sd, 20) for d in D for N in NS for s in (0.0, .1, .5) for sd in range(5)]
    with mp.Pool(4) as p, open(sys.argv[1], "w") as f:
        for r in p.imap_unordered(code_cell, [(N, sd, 40) for N in NS for sd in range(5)]): f.write(json.dumps(r) + "\n")
        for r in p.imap_unordered(cell, J, chunksize=4): f.write(json.dumps(r) + "\n"); f.flush()
