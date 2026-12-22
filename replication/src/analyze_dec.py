"""N* = largest N such that accuracy >= .9 at it and at all smaller N, against the matched-filter prediction."""
import json, sys, collections, numpy as np
from scipy.stats import norm
R = [json.loads(l) for l in open(sys.argv[1])]
code = [r for r in R if r.get("code")]
print("designed code, d=15: worst exact-decode rate over all N <= 128:", {k: min(r[k] for r in code) for k in ("random", "packed", "top")}, "scenes", sum(r["trials"] for r in code) * 3)
g = collections.defaultdict(list)
for r in R:
    if not r.get("code"): g[r["sigma"], r["d"], r["N"]].append(r)
Ds, Ns = sorted({k[1] for k in g}), sorted({k[2] for k in g})
def star(s, d, m):
    b = 0
    for n in Ns:
        if np.mean([r[m] for r in g[s, d, n]]) < .9: break
        b = n
    return b
print("\n| sigma | d | N* matched filter | N* joint (nnls) | d/(2 Qinv^2) |\n|---|---|---|---|---|")
for s in sorted({k[0] for k in g}):
    for d in Ds: print(f"| {s} | {d} | {star(s,d,'mf')} | {star(s,d,'nnls')} | {d/(2*norm.isf(.1/3)**2):.1f} |")
print("\naccuracy, sigma=0 (mf / nnls)\n| d | " + " | ".join(f"N={n}" for n in Ns) + " |\n|" + "---|" * (len(Ns) + 1))
for d in Ds: print(f"| {d} | " + " | ".join(f"{np.mean([r['mf'] for r in g[0.0,d,n]]):.2f} / {np.mean([r['nnls'] for r in g[0.0,d,n]]):.2f}" for n in Ns) + " |")
