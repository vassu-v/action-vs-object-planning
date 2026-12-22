"""E3b: the rescued theorem. Codes are fresh iid Gaussian per scene; the reader knows the queried object's V codes plus the codes of a
fraction f of the other N-1 objects. At f=0 the rest is Gaussian noise for ANY reader, so
    log V - h(eps) - eps log(V-1) <= (d/2) log(1 + 1/(N-1)).
Reader: ridge regression over the known objects' codes; the penalty is picked per cell on separate calibration scenes."""
import json, sys, collections, numpy as np, multiprocessing as mp
from scipy.optimize import brentq
V, LAM = 4, (.01, .1, 1., 10.)
def bound(d, N):
    c = d / 2 * np.log1p(1 / (N - 1)); F = lambda e: np.log(V) + e * np.log(e) + (1 - e) * np.log(1 - e) - e * np.log(V - 1) - c
    return 1.0 if c >= np.log(V) else float(1 - brentq(F, 1e-12, 1 - 1 / V))
def scene(g, d, N, f, nq=6):
    E = g.standard_normal((N, V, d)) / d ** .5; v = g.integers(0, V, N); z = E[np.arange(N), v].sum(0); out = []
    for q in range(min(nq, N)):
        oth = np.delete(np.arange(N), q); kn = np.r_[q, oth[:int(round(f * (N - 1)))]]
        A = E[kn].reshape(-1, d); u = N - len(kn)                        # u unknown objects = noise of variance u/d
        Ac = A.reshape(len(kn), V, d); m = Ac.mean(1, keepdims=True); y = z - m.sum((0, 1)); C = (Ac - m).reshape(-1, d)
        G = C @ C.T; b = C @ y; r = []
        for l in LAM: r.append(np.argmax(np.linalg.solve(G + l * (V * u / d + .05) * np.eye(len(G)), b)[:V]) == v[q])
        out.append(r)
    return np.mean(out, 0)
def cell(a):
    d, N, f, seed = a; g = np.random.default_rng([seed, d, N, int(100 * f)])
    cal = np.mean([scene(g, d, N, f) for _ in range(20)], 0); te = np.mean([scene(g, d, N, f) for _ in range(40)], 0)
    return dict(d=d, N=N, f=f, seed=seed, acc=float(te[cal.argmax()]))
if __name__ == "__main__":
    if len(sys.argv) > 2:
        g = collections.defaultdict(list)
        for l in open(sys.argv[1]): r = json.loads(l); g[r["d"], r["N"], r["f"]].append(r["acc"])
        print("| d | N | bound for any reader at f=0 | f=0 | f=0.5 | f=1 |\n|---|---|---|---|---|---|")
        for d, N in sorted({k[:2] for k in g}): print(f"| {d} | {N} | {bound(d,N):.3f} | " + " | ".join(f"{np.mean(g[d,N,f]):.3f}" for f in (0., .5, 1.)) + " |")
        sys.exit()
    J = [(d, N, f, s) for d in (32, 64, 128, 256) for N in (4, 8, 16, 32, 64) for f in (0., .5, 1.) for s in range(5)]
    with mp.Pool(2) as p, open(sys.argv[1], "w") as o:
        for r in p.imap_unordered(cell, J): o.write(json.dumps(r) + "\n"); o.flush()
