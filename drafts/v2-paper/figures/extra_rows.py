#!/usr/bin/env python3
"""Seed-clustered t-intervals for the 600-episode readouts of the named world, computed exactly
as experiments/fs/round3/analyze.py does for every other row (that script does not list them).
Reads only the stored logs; writes drafts/v2-paper/figures/extra_rows.json.
Run from the repository root:  python drafts/v2-paper/figures/extra_rows.py
"""
import glob, json, os
from collections import defaultdict
import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
FS = os.path.join(ROOT, "experiments", "fs")


def load(pattern, kind):
    out = []
    for f in sorted(glob.glob(pattern)):
        for l in open(f):
            r = json.loads(l)
            if r["kind"] == kind:
                out.append(r)
    return out


def cube(rows, key):
    c = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if key in r:
            c[r["d"]][r["seed"]][r["N"]].append(float(r[key]))
    return {d: {s: {N: np.mean(v) for N, v in sn.items()} for s, sn in ds.items()} for d, ds in c.items()}


def tci(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return float(x.mean()), None, None
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


old = [r for r in load(os.path.join(FS, "logs", "r3_named_[abd]*.jsonl"), "r3") if "slot_big" in r]
r2 = load(os.path.join(FS, "round2", "logs", "setdec_s*.jsonl"), "setdec")
rows = []
for lab, rr, key in [("slot head h256 600 [r1]", old, "slot_orig"),
                     ("set dec. h512 600 + fixed rank, N given [r2]", r2, "set600")]:
    C = cube(rr, key)
    for d in sorted(C):
        seeds = sorted(C[d]); Ns = sorted(C[d][seeds[0]])
        seeds = [s for s in seeds if len(C[d][s]) == len(Ns)]
        A = np.array([[C[d][s][N] for N in Ns] for s in seeds])
        K = (A - 1 / np.array(Ns)) / (1 - 1 / np.array(Ns))
        m, lo, hi = tci(K.mean(1))
        rows.append(dict(method=lab, d=d, n=len(seeds), pk=m, lo=lo, hi=hi))
        print(f"{lab:48s} d={d:3d} n={len(seeds)} {m:.3f} [{lo:.3f}, {hi:.3f}]")
json.dump(rows, open(os.path.join(os.path.dirname(__file__), "extra_rows.json"), "w"), indent=1)

# kappa = 0.5 point of OMP (dict + N), 5 seeds: log-linear interpolation of the seed-mean
# kappa(N) curve over the 13-point grid; "<2" if kappa(2) < 0.5 (as in experiments/fs/round2).
n50 = {}
C = cube(old, "omp")
for d in sorted(C):
    seeds = sorted(C[d]); Ns = np.array(sorted(C[d][seeds[0]]))
    A = np.array([[C[d][s][N] for N in Ns] for s in seeds])
    k = ((A - 1 / Ns) / (1 - 1 / Ns)).mean(0)
    val = None
    if k[0] >= 0.5:
        for i in range(1, len(Ns)):
            if k[i] < 0.5:
                x0, x1 = np.log(Ns[i - 1]), np.log(Ns[i])
                val = float(np.exp(x0 + (k[i - 1] - 0.5) / (k[i - 1] - k[i]) * (x1 - x0)))
                break
    n50[int(d)] = val
    print("OMP kappa=0.5 point", d, len(seeds), val)
json.dump(dict(rows=rows, omp_n50=n50), open(os.path.join(os.path.dirname(__file__), "extra_rows.json"), "w"), indent=1)
