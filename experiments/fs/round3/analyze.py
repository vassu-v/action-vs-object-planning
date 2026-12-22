"""Round-3 analysis. Pooled kappa per method x d with seed-clustered t-intervals (the seed is
the unit: pooled kappa is computed per seed, then mean +- t_{n-1} sd/sqrt(n)), seed count
in every cell, per-N kappa at a few N, per-doubling slopes (d = 128 -> 512, fitted per seed).
python round3/analyze.py   (from experiments/fs)
"""
import glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

FS = Path(__file__).resolve().parent.parent
OUT = FS / "round3"


def load(pattern, kind):
    rows = []
    for f in sorted(glob.glob(str(pattern))):
        for l in open(f):
            r = json.loads(l)
            if r["kind"] == kind:
                rows.append(r)
    return rows


old = [r for r in load(FS / "logs/r3_named_[abd]*.jsonl", "r3") if "slot_big" in r]
dat = load(FS / "logs/r3_named_data.jsonl", "r3data")
r2 = load(FS / "round2/logs/setdec_s*.jsonl", "setdec")
new = load(OUT / "logs/ctl*.jsonl", "ctl")

M = [  # (group, label, rows, key)
    ("ref", "OMP (dict + N)", old, "omp"),
    ("ref", "OMP (dict, no N)", r2, "omp_noN"),
    ("r2", "set dec. h512 20k + fixed rank, N given [r2]", r2, "set20k"),
    ("r2", "set dec. h512 100k + fixed rank, N given [r2]", r2, "set100k"),
    ("r2", "set dec. h512 20k + fixed rank, N inferred [r2]", r2, "set20k_inferN"),
    ("r2", "set dec. h512 100k + fixed rank, N inferred [r2]", r2, "set100k_inferN"),
    ("old", "slot head h256 20k, mask N+2 [r1]", old, "slot_big"),
    ("old", "goal-cond. slot head h256 20k, mask N+2 [r1]", old, "slotg_big"),
    ("old", "slot head h256 100k, mask N+2 [r1]", dat, "slot_big5x"),
    ("old", "goal-cond. slot head h256 100k, mask N+2 [r1]", dat, "slotg_big5x"),
    ("ptr", "pointer, pooled+const query (ptr_pg)", old, "ptr_pg"),
    ("ptr", "pointer, constant query only (ptr_g)", old, "ptr_g"),
    ("ptr", "pointer, pooled-only query (ptr_p)", old, "ptr_p"),
    ("ptr", "per-object scorer (perobj)", old, "perobj"),
]
for b in ["b20k", "b100k"]:
    for mk in ["mN", "mF"]:
        M += [("A", f"slot head h256 {b}, mask {mk}", new, f"slot256_{b}_{mk}"),
              ("A", f"slot head h512 {b}, mask {mk}", new, f"slot512_{b}_{mk}")]
    M += [("A", f"set dec. h256 {b} + fixed rank, N given", new, f"set256_{b}_fix"),
          ("A", f"set dec. h512 {b} + fixed rank, N given", new, f"set512_{b}_fix"),
          ("A", f"set dec. h256 {b} + fixed rank, N inferred", new, f"set256_{b}_fixinf"),
          ("A", f"set dec. h512 {b} + fixed rank, N inferred", new, f"set512_{b}_fixinf")]
    for mk in ["mN", "mF"]:
        M += [("B", f"set dec. h512 + learned rank, two-stage {b}, mask {mk}", new, f"rank2s_{b}_{mk}"),
              ("B", f"learned rank trained on true set, input = true set {b}, mask {mk}", new, f"rankOr_true_{b}_{mk}"),
              ("B", f"learned rank trained on true set, input = decoded set {b}, mask {mk}", new, f"rankOr_dec_{b}_{mk}"),
              ("B", f"set dec. + learned rank, end-to-end (CE+BCE) {b}, mask {mk}", new, f"e2e_{b}_{mk}"),
              ("C", f"slot head h256 + aux set loss {b}, mask {mk}", new, f"aux256_{b}_{mk}"),
              ("C", f"slot head h512 + aux set loss {b}, mask {mk}", new, f"aux512_{b}_{mk}")]


def cube(rows, key):
    c = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if key in r:
            c[r["d"]][r["seed"]][r["N"]].append(float(r[key]))
    return {d: {s: {N: np.mean(v) for N, v in sn.items()} for s, sn in ds.items()} for d, ds in c.items()}


def tci(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return x.mean(), np.nan, np.nan
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), x.mean() - h, x.mean() + h


def kap(a, N):
    return (a - 1 / N) / (1 - 1 / N)


rows, slopes = [], []
SHOWN = [2, 4, 10, 20, 60]
for grp, lab, rr, key in M:
    C = cube(rr, key)
    if not C:
        continue
    per_seed = {}
    for d in sorted(C):
        seeds = sorted(C[d]); Ns = sorted(C[d][seeds[0]])
        if any(len(C[d][s]) != len(Ns) for s in seeds):
            seeds = [s for s in seeds if len(C[d][s]) == len(Ns)]
        A = np.array([[C[d][s][N] for N in Ns] for s in seeds]); K = kap(A, np.array(Ns))
        pk = K.mean(1); per_seed[d] = dict(zip(seeds, pk))
        m, lo, hi = tci(pk)
        cells = {N: K[:, Ns.index(N)].mean() for N in SHOWN if N in Ns}
        rows.append(dict(group=grp, method=lab, d=d, n=len(seeds), pk=m, lo=lo, hi=hi, cells=cells,
                         seeds=[round(float(v), 3) for v in pk]))
    ds = [d for d in (128, 256, 512) if d in per_seed]
    if len(ds) >= 2:
        common = sorted(set.intersection(*[set(per_seed[d]) for d in ds]))
        if common:
            sl = [np.polyfit(np.log2(ds), [per_seed[d][s] for d in ds], 1)[0] for s in common]
            m, lo, hi = tci(sl)
            slopes.append(dict(group=grp, method=lab, ds=f"{ds[0]}-{ds[-1]}", n=len(common), s=m, lo=lo, hi=hi))

json.dump(dict(rows=rows, slopes=slopes), open(OUT / "summary.json", "w"), indent=1, default=float)
L = ["| group | method | d | seeds | pooled kappa [95% t-CI] | " + " | ".join(f"N={N}" for N in SHOWN) + " |",
     "|---|---|---|---|---|" + "---|" * len(SHOWN)]
for r in rows:
    ci = "" if np.isnan(r["lo"]) else f" [{r['lo']:.3f}, {r['hi']:.3f}]"
    L.append(f"| {r['group']} | {r['method']} | {r['d']} | {r['n']} | {r['pk']:.3f}{ci} | "
             + " | ".join(f"{r['cells'].get(N, float('nan')):.2f}" for N in SHOWN) + " |")
L += ["", "| group | method | d range | seeds | slope of pooled kappa per doubling [95% t-CI] |", "|---|---|---|---|---|"]
for s in slopes:
    ci = "" if np.isnan(s["lo"]) else f" [{s['lo']:+.3f}, {s['hi']:+.3f}]"
    L.append(f"| {s['group']} | {s['method']} | {s['ds']} | {s['n']} | {s['s']:+.3f}{ci} |")
(OUT / "tables.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
