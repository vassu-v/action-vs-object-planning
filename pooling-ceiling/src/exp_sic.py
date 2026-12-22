"""E1b: polynomial-time successive cancellation on a pooled state whose codes have geometrically decaying norms
(Theorem 'efficient'), against flat AMP. Also flat AMP state evolution as V grows. ~1 min on one core."""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(__file__)); import theory as th; from exp_codes import softmax
def powers(N, rho):                         # noise variance 1, sum P = rho, equal SINR s at every stage
    s = (1+rho)**(1/N)-1; r = (1+rho)**(np.arange(N, 0, -1)/N); return r*s/(1+s), s
def sic(r, d, N, V, rho):
    P, s = powers(N, rho); C = r.standard_normal((N, V, d)); x = r.integers(V, size=N); a = np.sqrt(P)
    y = np.einsum('n,nd->d', a, C[np.arange(N), x]) + r.standard_normal(d); ok = np.zeros(N, bool)
    for j in range(N):
        v = (a[j]*(C[j]@y) - .5*P[j]*(C[j]**2).sum(1)).argmax(); ok[j] = v == x[j]; y = y - a[j]*C[j, v]
    return ok.mean(), ok.all()
def se(V, R, rho, r, T=400, M=4000):        # flat AMP state evolution; R = N/d; returns section accuracy
    t2 = 1/rho+1
    for _ in range(T):
        g = r.standard_normal((M, V)); m = 1/(R*t2)          # effective SNR per section
        u = np.sqrt(m)*g; u[:, 0] += m; b = softmax(u); n = 1/rho + 1 - b[:, 0].mean()
        if abs(n-t2) < 1e-4: break
        t2 = max(n, 1e-9)
    return (u.argmax(1) == 0).mean()
if __name__ == "__main__":
    r = np.random.default_rng(0); D = os.path.dirname(__file__)+"/../data/"; rows = []
    for rho in (10., 100., 1000.):
        for d in (128, 512):
            for f in (.25, .5, .75, 1, 1.25, 1.5, 2, 3, 4, 5, 6, 8):
                N = max(1, round(f*th.n_lin(d, 16, rho)))
                if N > 600: continue
                z = np.array([sic(r, d, N, 16, rho) for _ in range(max(6, 400//N))]); rows.append(dict(d=d, V=16, rho=rho, N=N, f=N/th.n_lin(d, 16, rho), sic=z[:, 0].mean(), block=z[:, 1].mean(), ninfo=th.n_ch(d, 16, rho)))
    a = pd.DataFrame(rows); a.to_csv(D+"sic.csv", index=False); print(a.pivot_table(index=["rho", "d"], columns=a.f.round(1), values="sic").round(2).to_string())
    rows = []
    for V in (4, 16, 64, 256, 1024):
        lo, hi = .3, 8
        for _ in range(9):
            m = (lo*hi)**.5; acc = se(V, m/(2*np.log(V))*100/101, 100., r, T=150, M=1500 if V > 200 else 4000); lo, hi = (m, hi) if acc > .7 else (lo, m)
        nmf = [q for q in np.geomspace(.2, 4, 200) if th.mf_accuracy(8192, max(1, q*th.n_lin(8192, V, 100.)), V, 100.) > .7][-1]
        rows.append(dict(V=V, amp=lo, mf=nmf)); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(D+"se.csv", index=False)
