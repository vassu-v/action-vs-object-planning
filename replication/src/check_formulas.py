"""Cross-check, on independently generated data: (a) the published N* table against its own equation,
(b) an exact matched-filter accuracy formula, re-derived here, against decoders.jsonl.
Derivation: y = N z has per-coordinate variance N(1+s^2)/d; given y the true code is N(k y, (1-k)/d) with k = 1/(N(1+s^2));
wrong codes are independent of y. So accuracy = E[Phi(sqrt(k) R + sqrt(1-k) G)^(V-1)], R ~ chi_d.
Exact at sigma=0; approximate with noise, because decoders.py scales sigma by the rms of each sample."""
import json, sys, collections, numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, chi
pub = {32: 7, 64: 12, 128: 22, 256: 40, 512: 71, 1024: 94, 2048: 142, 4096: 228}
print("| d | published N* | root of d/(2(N-1)) = ln N |\n|---|---|---|")
for d, p in pub.items(): print(f"| {d} | {p} | {brentq(lambda n: d/(2*(n-1))-np.log(n), 1.01, 1e6):.1f} |")
x, w = np.polynomial.hermite_e.hermegauss(80); w = w / w.sum()
def acc(d, N, V, s):
    k = 1 / (N * (1 + s * s)); r = chi.ppf((np.arange(400) + .5) / 400, d)[:, None]
    return float((norm.cdf(np.sqrt(k) * r + np.sqrt(max(0, 1 - k)) * x[None]) ** (V - 1) * w).sum(1).mean())
g = collections.defaultdict(list)
for l in open(sys.argv[1]):
    r = json.loads(l)
    if not r.get("code"): g[r["d"], r["N"], r["sigma"]].append(r["mf"])
e = [(np.mean(v) - acc(k[0], k[1], 4, k[2]), k) for k, v in g.items()]
print("\nRMSE", round(float(np.sqrt(np.mean([a * a for a, _ in e]))), 4))
print("formula vs simulation:", len(e), "cells, mean error", round(np.mean([a for a, _ in e]), 4), ", worst", max(e, key=lambda t: abs(t[0])))
