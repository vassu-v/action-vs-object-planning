"""R6 (review round 1, item 17): multi-seed checks of the learned MLP decoders.

Reuses run_mlp.run_cell unchanged; only the codebook/training/test seed differs.
  part "short": 2000 steps, seeds 1-3, gaussian, M=256, d in {64,128}, N in {8,16},
                models support + goalcond  -> results/mlp_seeds.csv  (seed 0 is in mlp_gauss.csv)
  part "long" : 12000 steps, d=128 seed 0 and d=64 seed 1, N in {8,16}
                -> results/mlp_long_seeds.csv  (d=64 seed 0 is in mlp_long.csv)
  part "summary": merges seed 0 (mlp_gauss.csv, mlp_long.csv) with the new seeds
                -> results/mlp_seed_summary.csv (mean, sd, min, max over seeds per cell)
Usage: python run_mlp_seeds.py short|long|summary
"""
import csv, os, sys
part = sys.argv[1]
if part == "summary":
    import collections, numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    rows = []
    for f in ["mlp_gauss.csv", "mlp_seeds.csv", "mlp_long.csv", "mlp_long_seeds.csv"]:
        rows += list(csv.DictReader(open(os.path.join(here, "results", f))))
    g = collections.defaultdict(list)
    for r in rows:
        if (r["kind"] == "gaussian" and r["M"] == "256" and r["d"] in ("64", "128") and r["N"] in ("8", "16")
                and r["model"] in ("support", "goalcond")):
            g[(int(r["d"]), int(r["N"]), r["model"], int(r["steps"]))].append((int(r["seed"]), float(r["acc"])))
    with open(os.path.join(here, "results", "mlp_seed_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d", "M", "N", "model", "steps", "n_seeds", "seeds", "mean", "sd", "min", "max"])
        for k in sorted(g):
            a = np.array([x for _, x in sorted(g[k])])
            w.writerow([k[0], 256, k[1], k[2], k[3], len(a), " ".join(str(s) for s, _ in sorted(g[k])),
                        f"{a.mean():.4f}", f"{a.std(ddof=1):.4f}" if len(a) > 1 else "", f"{a.min():.4f}", f"{a.max():.4f}"])
    sys.exit(0)
os.environ["MLP_STEPS"] = "2000" if part == "short" else "12000"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_mlp  # noqa: E402

if part == "short":
    plan = [(d, N, s) for s in (1, 2, 3) for d in (64, 128) for N in (8, 16)]
    out = "mlp_seeds.csv"
else:
    plan = [(128, 8, 0), (128, 16, 0), (64, 8, 1), (64, 16, 1)]
    out = "mlp_long_seeds.csv"
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", out)
new = not os.path.exists(path)
f = open(path, "a", newline=""); w = csv.writer(f)
if new:
    w.writerow(["kind", "d", "M", "N", "model", "seed", "steps", "test_n", "acc", "acc_pos_from_support"])
for d, N, s in plan:
    for r in run_mlp.run_cell("gaussian", d, 256, N, ["support", "goalcond"], seed=s):
        w.writerow(r)
    f.flush()
