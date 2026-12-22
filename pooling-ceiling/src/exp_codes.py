"""E1: random codebooks. Matched filter vs iterative joint (AMP) vs brute-force ML vs bounds, over d, N, V, rho."""
import numpy as np, pandas as pd, itertools, sys, os
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__)); import theory as th
DATA = os.path.join(os.path.dirname(__file__), "../data")

def softmax(u): u = u-u.max(-1, keepdims=True); e = np.exp(u); return e/e.sum(-1, keepdims=True)

def amp(y, C, N, V, noise, T=60):
    """AMP for sparse regression codes (Rush, Greig & Venkataramanan 2017), flat power. C: d x NV, entries N(0,1)."""
    d = len(y); A = C/np.sqrt(d); y = y/np.sqrt(d)*1.0      # columns ~ unit norm, y = A beta + w
    b = np.zeros(N*V); z = y.copy(); tau2 = None
    for _ in range(T):
        tau2 = max((z@z)/d, 1e-12)
        s = (b + A.T@z).reshape(N, V)/tau2
        bn = softmax(s).ravel()
        z = y - A@bn + z/tau2*(N - (bn@bn))/d
        if np.abs(bn-b).max() < 1e-6: b = bn; break
        b = bn
    return b.reshape(N, V).argmax(1)

def job(a):
    d, N, V, rho, seed = a; r = np.random.default_rng(hash(a) % 2**32); trials = max(4, 256//N)
    mf = am = 0
    for _ in range(trials):
        C = r.standard_normal((d, N*V)); x = r.integers(V, size=N)
        nv = 0 if np.isinf(rho) else N/rho
        y = C[:, np.arange(N)*V+x].sum(1) + np.sqrt(nv)*r.standard_normal(d)
        mf += ((C.T@y).reshape(N, V).argmax(1) == x).mean(); am += (amp(y, C, N, V, nv) == x).mean()
    return dict(d=d, N=N, V=V, rho=rho, seed=seed, trials=trials, mf=mf/trials, amp=am/trials)

def ml_job(a):
    d, N, V, rho, seed = a; r = np.random.default_rng(1000+hash(a) % 2**32); T = 200; ok = mf = 0
    X = np.array(list(itertools.product(range(V), repeat=N)))
    for _ in range(T):
        C = r.standard_normal((N, V, d)); x = r.integers(V, size=N)
        cand = sum(C[i][X[:, i]] for i in range(N))
        y = sum(C[i][x[i]] for i in range(N)) + (0 if np.isinf(rho) else np.sqrt(N/rho))*r.standard_normal(d)
        ok += (X[((cand-y)**2).sum(1).argmin()] == x).mean(); mf += (np.einsum('nvd,d->nv', C, y).argmax(1) == x).mean()
    return dict(d=d, N=N, V=V, rho=rho, seed=seed, ml=ok/T, mf=mf/T)

if __name__ == "__main__":
    grid = [(d, N, V, rho, s) for d in (16, 32, 64, 128, 256, 512, 1024) for V in (4, 16, 64) for rho in (1., 10., 100., np.inf)
            for N in sorted({max(1, round(d/(2*np.log(V))*f)) for f in (.1, .2, .35, .5, .7, 1, 1.4, 2, 2.8, 4, 5.6, 8)}) if N*V <= 9000 for s in range(3)]
    grid.sort(key=lambda g: -g[0]*g[1]*g[2])
    ml = [(d, N, V, rho, s) for V, Ns in ((4, range(1, 9)), (16, range(1, 5))) for d in (1, 2, 4, 8, 16) for N in Ns for rho in (1., 10., 100., np.inf) for s in range(3)]
    with Pool(int(os.environ.get("P", "3"))) as p:
        A = pd.DataFrame(p.imap_unordered(job, grid, 4)); B = pd.DataFrame(p.imap_unordered(ml_job, ml, 4))
    for D in (A, B):
        D["mf_theory"] = [th.mf_accuracy(*k) for k in zip(D.d, D.N, D.V, D.rho)]
        D["fano"] = [th.fano_accuracy(*k) for k in zip(D.d, D.N, D.V, D.rho)]
    B["union"] = [th.union_bound(*k) if np.isfinite(k[3]) else 0 for k in zip(B.d, B.N, B.V, B.rho)]
    A.to_csv(f"{DATA}/codes.csv", index=False); B.to_csv(f"{DATA}/codes_ml.csv", index=False)
    g = A.groupby(["d", "N", "V", "rho"])[["mf", "amp", "mf_theory", "fano"]].mean()
    print("max |mf-theory|", (g.mf-g.mf_theory).abs().max(), " rms", ((g.mf-g.mf_theory)**2).mean()**.5)
    print("max amp-fano", (g.amp-g.fano).max()); gb = B.groupby(["d", "N", "V", "rho"]).mean(); print("max ml-fano", (gb.ml-gb.fano).max())
    print("noiseless ML min acc", gb.xs(np.inf, level="rho").ml.min()); print(g.xs((128, 16), level=("d", "V")).round(3).to_string())
