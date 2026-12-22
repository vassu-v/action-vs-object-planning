"""Test accuracy over seeds, per encoder and training length."""
import json, sys, collections, numpy as np
g = collections.defaultdict(dict)
for l in open(sys.argv[1]): r = json.loads(l); g[r["enc"], r["d"], r["N"], r["steps"]][r["seed"]] = r["acc"]
Ns = sorted({k[2] for k in g})
for T in sorted({k[3] for k in g}):
    print(f"\n{T} steps, chance 0.125. Mean over seeds (min-max), [n seeds] if not 3\n| encoder | d | " + " | ".join(f"N={n}" for n in Ns) + " |\n|" + "---|" * (len(Ns) + 2))
    for e, d in sorted({k[:2] for k in g if k[3] == T}):
        c = [list(g[e, d, n, T].values()) if (e, d, n, T) in g else [] for n in Ns]
        print(f"| {e} | {d} | " + " | ".join("" if not x else f"{np.mean(x):.3f} ({min(x):.2f}-{max(x):.2f})" + (f" [{len(x)}]" if len(x) != 3 else "") for x in c) + " |")
