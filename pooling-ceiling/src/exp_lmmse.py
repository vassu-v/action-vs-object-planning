"""E1c: decorrelating linear readout (LMMSE, knows codebook, A, rho) against the matched filter and AMP on the same scenes."""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(__file__)); import theory as th; from exp_codes import amp
r = np.random.default_rng(1); rows = []
for V, d in ((4, 256), (16, 64), (16, 256), (64, 256)):
    for f in (.25, .5, .75, 1, 1.4, 2, 2.8, 4, 5.6):
        N = max(1, round(f*th.n_lin(d, V, 100.))); T = max(3, 200//N); a = np.zeros(3)
        if N*V > 9000: continue
        for _ in range(T):
            C = r.standard_normal((d, N*V)); x = r.integers(V, size=N); nv = N/100.
            y = C[:, np.arange(N)*V+x].sum(1) + np.sqrt(nv)*r.standard_normal(d)
            Cc = C.reshape(d, N, V); m = Cc.mean(2, keepdims=True); B = (Cc-m).reshape(d, -1); yc = y - m.sum(1)[:, 0]
            Sg = B@B.T/V + nv*np.eye(d); u = np.linalg.solve(Sg, yc)
            a += [((C.T@y).reshape(N, V).argmax(1) == x).mean(), ((B.T@u).reshape(N, V).argmax(1) == x).mean(), (amp(y, C, N, V, nv) == x).mean()]
        rows.append(dict(V=V, d=d, N=N, f=f, mf=a[0]/T, lmmse=a[1]/T, amp=a[2]/T))
D = pd.DataFrame(rows); D.to_csv(os.path.dirname(os.path.abspath(__file__))+"/../data/lmmse.csv", index=False); print(D.round(2).to_string())
