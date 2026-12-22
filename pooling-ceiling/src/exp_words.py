"""E4: semantic embeddings. Objects = English words, 300-d vectors from spaCy en_core_web_md 3.8.0.
A category = V words (k-means siblings, or random words). One member of each of N categories is present; name it.
Usage: exp_words.py path/to/en_core_web_md.whl"""
import sys, io, zipfile, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); from exp_codes import amp; import theory as th
from scipy.cluster.vq import kmeans2
V = 16
def load(p):
    z = zipfile.ZipFile(p); X = np.load(io.BytesIO(z.read([n for n in z.namelist() if n.endswith("vocab/vectors")][0])))
    X = X[np.linalg.norm(X, axis=1) > 1e-6]; X = X/np.linalg.norm(X, axis=1, keepdims=True)
    # the released table holds many exact and near duplicates (case variants); keep one row per group with cosine > 0.95
    X = X[np.sort(np.unique(X.round(5), axis=0, return_index=True)[1])].astype(np.float32); keep = np.ones(len(X), bool)
    for i in range(len(X)):
        if keep[i]: c = X[i+1:]@X[i]; keep[i+1:] &= c <= .95
    return X[keep].astype(np.float64)
def pr(X): s = np.linalg.eigvalsh(np.cov(X.T)); return s.sum()**2/(s**2).sum()
if __name__ == "__main__":
    X = load(sys.argv[1]); X /= np.linalg.norm(X, axis=1, keepdims=True); rows = []; print("vectors", X.shape, "PR", pr(X))
    NC = len(X)//40
    _, lab = kmeans2(X, NC, seed=0, minit="points", iter=15); cl = [np.flatnonzero(lab == c) for c in range(NC)]; cl = [c for c in cl if len(c) >= V]; print(len(cl), "clusters")
    for seed in range(3):
        r = np.random.default_rng(seed)
        for D in (32, 64, 128, 300):
            P = np.linalg.qr(r.standard_normal((300, 300)))[0][:, :D]; Y = X@P
            mu = Y.mean(0); S = np.cov(Y.T); w, U = np.linalg.eigh(S); W = U/np.sqrt(w)
            Z = (Y-mu)@W; G = r.standard_normal(Y.shape)
            for groups in ("siblings", "random"):
                for emb, E in (("raw", (Y-mu)/np.sqrt(S.trace()/D)), ("whitened", Z), ("gaussian", G)):
                    for N in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128):
                        if len(cl) < N: continue
                        for rho in (100.,):
                            mf = am = 0; T = max(3, 128//N)
                            for _ in range(T):
                                if groups == "siblings": ids = np.concatenate([r.choice(cl[c], V, replace=False) for c in r.choice(len(cl), N, replace=False)])
                                else: ids = r.choice(len(X), N*V, replace=False)
                                C = E[ids].T; x = r.integers(V, size=N); s = C[:, np.arange(N)*V+x].sum(1); nv = N/rho
                                y = s + np.sqrt(nv)*r.standard_normal(D)
                                # centred nearest-code rule: subtract each category's mean code (known to the decoder)
                                Cc = C.reshape(D, N, V); m = Cc.mean(2, keepdims=True); yc = y - m.sum(1)[:, 0]; Ct = (Cc-m).reshape(D, -1)
                                sc = Ct.T@yc - .5*(Ct**2).sum(0); mf += (sc.reshape(N, V).argmax(1) == x).mean()
                                q = np.sqrt((Ct**2).mean()); am += (amp(yc/q, Ct/q, N, V, nv/q**2) == x).mean()
                            rows.append(dict(seed=seed, D=D, groups=groups, emb=emb, N=N, rho=rho, mf=mf/T, amp=am/T, pr=pr(E)))
            print(seed, D, flush=True); pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(__file__), "../data/words.csv"), index=False)
    d = pd.DataFrame(rows); print(d[d.rho == 100].pivot_table(index=["groups", "emb", "D"], columns="N", values="mf").round(2).to_string()); print(d[d.rho == 100].pivot_table(index=["groups", "emb", "D"], columns="N", values="amp").round(2).to_string())
