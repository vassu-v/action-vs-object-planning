"""Round-1 review re-analysis (R2, R3, R4, R5). Seed-clustered statistics throughout.

  python analyze_r.py r4   # re-analysis of logs/fs_gauss_mean_{a,b}.jsonl.gz
  python analyze_r.py r2   # logs/r2_pointer.jsonl
  python analyze_r.py r3   # logs/r3_named_*.jsonl
  python analyze_r.py r5   # logs/r5_traces.jsonl
Every CI is a percentile bootstrap over training seeds (2000 resamples): a resample
draws seeds with replacement and keeps all episodes of each drawn seed.
"""
import glob, gzip, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
B = 2000
RNG = np.random.default_rng(0)


def load(pattern):
    rows = []
    for f in sorted(glob.glob(str(HERE / "logs" / pattern))):
        op = gzip.open if f.endswith(".gz") else open
        with op(f, "rt") as fh:
            rows += [json.loads(l) for l in fh]
    return rows


def cluster_boot(per_seed):
    """per_seed: dict seed -> (k, n). Returns mean, lo, hi (ratio estimator)."""
    seeds = sorted(per_seed); k = np.array([per_seed[s][0] for s in seeds], float)
    n = np.array([per_seed[s][1] for s in seeds], float)
    est = k.sum() / n.sum()
    idx = RNG.integers(0, len(seeds), (B, len(seeds)))
    bs = k[idx].sum(1) / n[idx].sum(1)
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]"


def agg(rows, keyf, valf):
    """-> dict key -> dict seed -> [k, n]"""
    out = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        k = keyf(r)
        if k is None:
            continue
        v = valf(r)
        out[k][r["seed"]][0] += v; out[k][r["seed"]][1] += 1
    return out


def logit_fit(N, y):
    """MLE of p = sigmoid(a + b log N). Returns (a, b)."""
    x = np.log(np.asarray(N, float)); y = np.asarray(y, float)

    def nll(p):
        z = p[0] + p[1] * x
        return np.sum(np.logaddexp(0, z) - y * z)
    r = minimize(nll, [0.0, -1.0], method="BFGS")
    return r.x


def n_at(a, b, level):
    """N where sigmoid(a+b log N) = level (inf/0 if out of reach)."""
    if b >= 0:
        return float("inf")
    return math.exp((math.log(level / (1 - level)) - a) / b)


def nstar_boot(rows_by_seed, level=0.5, rel=False, Nref=2):
    """Logistic-in-log-N fit on episode data pooled over seeds; bootstrap over seeds.
    rel=True: N where the fitted curve falls to half of its value at Nref."""
    seeds = sorted(rows_by_seed)

    def est(ss):
        N = np.concatenate([rows_by_seed[s][0] for s in ss]); y = np.concatenate([rows_by_seed[s][1] for s in ss])
        a, b = logit_fit(N, y)
        if rel:
            p0 = 1 / (1 + math.exp(-(a + b * math.log(Nref))))
            return n_at(a, b, p0 / 2)
        return n_at(a, b, level)
    e = est(seeds)
    bs = [est(list(RNG.choice(seeds, len(seeds)))) for _ in range(300)]
    bs = np.array(bs)
    return e, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def seed_trend(per_seed_by_d, ds):
    """per_seed_by_d: d -> seed -> (k, n). Per-seed OLS slope of rate on log2 d."""
    seeds = sorted(set.intersection(*[set(per_seed_by_d[d]) for d in ds]))
    x = np.log2(ds)
    slopes, mat = [], []
    for s in seeds:
        y = np.array([per_seed_by_d[d][s][0] / per_seed_by_d[d][s][1] for d in ds])
        mat.append(y)
        slopes.append(np.polyfit(x, y, 1)[0])
    slopes = np.array(slopes)
    bs = [np.mean(RNG.choice(slopes, len(slopes))) for _ in range(B)]
    return dict(seeds=seeds, per_seed_rates=np.round(np.array(mat), 3).tolist(),
                slopes=np.round(slopes, 4).tolist(), mean_slope=float(slopes.mean()),
                slope_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                n_positive=int((slopes > 0).sum()))


BINS = [(2, 8), (10, 20), (25, 40), (50, 60)]


def binof(N):
    for lo, hi in BINS:
        if lo <= N <= hi:
            return f"{lo}-{hi}"


# ---------------------------------------------------------------- R4
def r4():
    rows = load("fs_gauss_mean_[ab].jsonl.gz")
    sel = [r for r in rows if r["kind"] == "sel"]; plan = [r for r in rows if r["kind"] == "plan"]
    ds = [32, 64, 128, 256]
    rep = {}
    lines = ["# R4: seed-clustered re-analysis of the Gaussian mean-pooling sweep (10 seeds)\n"]
    # selection top-1, seed-clustered, at selected N
    lines.append("## Selection probe top-1 (cluster bootstrap over 10 seeds)\n")
    lines.append("| head | d | N=2 | N=10 | N=30 | N=60 | pooled |")
    lines.append("|---|---|---|---|---|---|---|")
    for h in ["slot", "slot_goal", "pointer", "perobj"]:
        for d in ds:
            cells = []
            for N in [2, 10, 30, 60]:
                a = agg([r for r in sel if r["d"] == d and r["N"] == N], lambda r: 0, lambda r: r[f"rank_{h}"] == 1)[0]
                cells.append(fmt(cluster_boot(a)))
            a = agg([r for r in sel if r["d"] == d], lambda r: 0, lambda r: r[f"rank_{h}"] == 1)[0]
            cells.append(fmt(cluster_boot(a)))
            lines.append(f"| {h} | {d} | " + " | ".join(cells) + " |")
    # chance-normalised slot selection: mean over N of (top1 - 1/(N+2)), per seed trend
    lines.append("\n## Planner success, seed-clustered CIs (N bins and pooled)\n")
    lines.append("| head/top_k/task | d | 2-8 | 10-20 | 25-40 | 50-60 | pooled | at N=10 | at N=30 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    cfgs = [("slot", "10", "ident"), ("slot", "all", "ident"), ("slot_goal", "10", "ident"),
            ("pointer", "10", "ident"), ("perobj", "10", "ident"), ("slot", "10", "category"),
            ("slot", "10", "log"), ("slot", "all", "log")]
    rep["planner"] = {}
    for h, k, t in cfgs:
        P = [r for r in plan if r["head"] == h and r["top_k"] == k and r["task"] == t]
        for d in ds:
            Pd = [r for r in P if r["d"] == d]
            cells = []
            for lo, hi in BINS:
                cells.append(fmt(cluster_boot(agg([r for r in Pd if lo <= r["N"] <= hi], lambda r: 0, lambda r: r["success"])[0])))
            pooled = cluster_boot(agg(Pd, lambda r: 0, lambda r: r["success"])[0])
            cells.append(fmt(pooled))
            for N in [10, 30]:
                cells.append(fmt(cluster_boot(agg([r for r in Pd if r["N"] == N], lambda r: 0, lambda r: r["success"])[0])))
            rep["planner"][f"{h}/{k}/{t}/d{d}"] = pooled
            lines.append(f"| {h}/{k}/{t} | {d} | " + " | ".join(cells) + " |")
    # logistic N* per d (absolute 50% and relative half-of-N=2 value)
    lines.append("\n## Planner collapse point from a logistic fit in log N (slot/10/ident), bootstrap over seeds\n")
    lines.append("| d | fitted p(N=2) | N50 (absolute 50%) | N_half (falls to half of p(2)) | paper's N* |")
    lines.append("|---|---|---|---|---|")
    P = [r for r in plan if r["head"] == "slot" and r["top_k"] == "10" and r["task"] == "ident"]
    rep["nstar"] = {}
    for d in ds:
        bys = {}
        for s in range(10):
            rr = [r for r in P if r["d"] == d and r["seed"] == s]
            bys[s] = (np.array([r["N"] for r in rr]), np.array([r["success"] for r in rr], float))
        Nall = np.concatenate([v[0] for v in bys.values()]); yall = np.concatenate([v[1] for v in bys.values()])
        a, b = logit_fit(Nall, yall); p2 = 1 / (1 + math.exp(-(a + b * math.log(2))))
        n50 = nstar_boot(bys, 0.5); nh = nstar_boot(bys, rel=True)
        pred = {32: 8.5, 64: 13.4, 128: 21.8, 256: 36.6}[d]
        rep["nstar"][d] = dict(p2=p2, n50=n50, nhalf=nh, a=a, b=b)
        lines.append(f"| {d} | {p2:.2f} | {n50[0]:.1f} [{n50[1]:.1f},{n50[2]:.1f}] | {nh[0]:.1f} [{nh[1]:.1f},{nh[2]:.1f}] | {pred} |")
    # per-seed d trend
    lines.append("\n## Per-seed d trend (slope of success rate on log2 d, OLS per seed)\n")
    rep["trend"] = {}
    for name, rowsel, val in [
        ("planner slot/10/ident (pooled over N)", lambda r: r["kind"] == "plan" and r["head"] == "slot" and r["top_k"] == "10" and r["task"] == "ident", lambda r: r["success"]),
        ("planner pointer/10/ident", lambda r: r["kind"] == "plan" and r["head"] == "pointer" and r["task"] == "ident", lambda r: r["success"]),
        ("planner perobj/10/ident", lambda r: r["kind"] == "plan" and r["head"] == "perobj" and r["task"] == "ident", lambda r: r["success"]),
        ("selection slot top-1 (pooled over N)", lambda r: r["kind"] == "sel", lambda r: r["rank_slot"] == 1),
        ("selection slot_goal top-1", lambda r: r["kind"] == "sel", lambda r: r["rank_slot_goal"] == 1),
    ]:
        rr = [r for r in rows if rowsel(r)]
        a = agg(rr, lambda r: r["d"], val)
        tr = seed_trend(a, ds)
        rep["trend"][name] = tr
        lines.append(f"* {name}: mean slope per doubling of d = {tr['mean_slope']:+.4f} "
                     f"[{tr['slope_ci'][0]:+.4f},{tr['slope_ci'][1]:+.4f}], positive in {tr['n_positive']}/10 seeds. "
                     f"Per-seed rates (rows = seeds, cols = d 32/64/128/256): {tr['per_seed_rates']}")
    # paired d128 - d32 for slot/10/ident
    a = agg([r for r in plan if r["head"] == "slot" and r["top_k"] == "10" and r["task"] == "ident"], lambda r: r["d"], lambda r: r["success"])
    diff = [a[128][s][0] / a[128][s][1] - a[32][s][0] / a[32][s][1] for s in range(10)]
    lines.append(f"* slot/10/ident, d128 - d32 by seed id: {np.round(diff, 3).tolist()} (mean {np.mean(diff):+.3f}, "
                 f"{sum(x > 0 for x in diff)}/10 positive). Seed ids are not truly paired (data draws use seed*7919+d).")
    (RES / "r4_reanalysis.md").write_text("\n".join(lines) + "\n")
    json.dump(rep, open(RES / "r4_reanalysis.json", "w"), indent=1, default=float)
    print("\n".join(lines))


# ---------------------------------------------------------------- R2 / R3 tables
def head_table(rows, heads, ds, Ns, title):
    lines = [f"## {title}\n", "| head | d | " + " | ".join(f"N={N}" for N in Ns) + " | pooled |",
             "|---|---|" + "---|" * (len(Ns) + 1)]
    out = {}
    for h in heads:
        for d in ds:
            cells = []
            for N in Ns:
                a = agg([r for r in rows if r["d"] == d and r["N"] == N], lambda r: 0, lambda r: r[h])
                if not a:
                    cells.append("–"); continue
                t = cluster_boot(a[0]); out[(h, d, N)] = t
                cells.append(f"{t[0]:.2f} [{t[1]:.2f},{t[2]:.2f}]")
            a = agg([r for r in rows if r["d"] == d], lambda r: 0, lambda r: r[h])
            if a:
                t = cluster_boot(a[0]); cells.append(f"{t[0]:.3f}")
            nseed = len({r["seed"] for r in rows if r["d"] == d})
            lines.append(f"| {h} | {d} (n_seeds={nseed}) | " + " | ".join(cells) + " |")
    return lines, out


def r2():
    rows = [r for r in load("r2_pointer.jsonl") if r["kind"] == "r2"]
    ds = sorted({r["d"] for r in rows})
    lines = ["# R2: pointer-query ablation and template baseline, original controlled world\n"]
    l, _ = head_table(rows, ["ptr_pg", "ptr_g", "ptr_p", "tmpl_ex"], ds, [2, 6, 10, 20, 30, 60],
                      "Selection top-1 (cluster bootstrap over seeds)")
    lines += l
    (RES / "r2_pointer.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


def r3():
    rows = [r for r in load("r3_named_*.jsonl") if r["kind"] == "r3"]
    tr = [r for r in load("r3_named_*.jsonl") if r["kind"] == "r3train"]
    ds = sorted({r["d"] for r in rows})
    heads = ["slot_orig", "slot_big", "slotg_big", "ptr_pg", "ptr_g", "ptr_p", "perobj", "tmpl_ex", "tmpl_mean",
             "mf", "omp", "mf_tid", "omp_tid"]
    lines = ["# R3: named world (names embedded, target varies), selection top-1\n"]
    for r in rows:
        r["chance"] = False
    Ns = [2, 4, 6, 8, 10, 15, 20, 30, 60]
    l, tab = head_table(rows, heads, ds, Ns, "Selection top-1 (cluster bootstrap over seeds)")
    lines += l
    lines.append("\nChance for the slot task = 1/(N+2) (uniform over all files) and 1/N among docs files: "
                 + ", ".join(f"N={N}: {1/(N+2):.3f}" for N in Ns))
    # slot heads above chance: mean over N of (acc - 1/(N+2)), and N where the logistic falls to 50% / to 2x chance
    lines.append("\n## Collapse points from a logistic fit in log N (bootstrap over seeds)\n")
    lines.append("| head | d | N50 | N where acc = 2x chance (1/(N+2)) |")
    lines.append("|---|---|---|---|")
    nst = {}
    for h in ["slot_orig", "slot_big", "slotg_big", "mf", "omp", "perobj", "ptr_pg"]:
        for d in ds:
            bys = {}
            for s in sorted({r["seed"] for r in rows if r["d"] == d}):
                rr = [r for r in rows if r["d"] == d and r["seed"] == s]
                bys[s] = (np.array([r["N"] for r in rr]), np.array([r[h] for r in rr], float))
            n50 = nstar_boot(bys, 0.5)
            # 2x chance: solve sigmoid(a+b log N) = 2/(N+2) on the full fit
            Nall = np.concatenate([v[0] for v in bys.values()]); yall = np.concatenate([v[1] for v in bys.values()])
            a, b = logit_fit(Nall, yall)
            grid = np.linspace(2, 200, 4000)
            p = 1 / (1 + np.exp(-(a + b * np.log(grid))))
            above = p > 2 / (grid + 2)
            n2c = grid[np.argmin(above)] if not above.all() else float("inf")
            if not above[0]:
                n2c = float("nan")
            nst[(h, d)] = (n50, n2c)
            lines.append(f"| {h} | {d} | {n50[0]:.1f} [{n50[1]:.1f},{n50[2]:.1f}] | {n2c:.1f} |")
    lines.append("\n## Per-seed d trend of slot heads (slope of top-1 on log2 d, pooled over N <= 10 and over all N)\n")
    for h in ["slot_orig", "slot_big", "slotg_big", "mf", "omp"]:
        for lab, cond in [("N<=10", lambda r: r["N"] <= 10), ("all N", lambda r: True)]:
            a = agg([r for r in rows if cond(r)], lambda r: r["d"], lambda r: r[h])
            for dd in ([d for d in ds if d <= 256], ds):
                t = seed_trend(a, dd)
                lines.append(f"* {h}, {lab}: slope {t['mean_slope']:+.4f} per doubling [{t['slope_ci'][0]:+.4f},{t['slope_ci'][1]:+.4f}], "
                             f"positive in {t['n_positive']}/{len(t['seeds'])} seeds (d = {dd})")
                if dd == ds:
                    break
    dat = [r for r in load("r3_named_data.jsonl") if r["kind"] == "r3data"]
    if dat:
        dtr = [r for r in load("r3_named_data.jsonl") if r["kind"] == "r3datatrain"]
        lines.append("\n## Data-scaling check: slot heads with 100k training episodes, 15k steps (seeds in the file only)\n")
        lines.append("| d | seeds | N | slot_big (20k eps) | slot_big5x (100k eps) | slotg_big (20k) | slotg_big5x (100k) | omp |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for d in sorted({r["d"] for r in dat}):
            seeds = sorted({r["seed"] for r in dat if r["d"] == d})
            for N in [2, 4, 6, 8, 10, 15, 20, 30, 60, "all"]:
                sel = lambda rr: [r for r in rr if r["d"] == d and r["seed"] in seeds and (N == "all" or r["N"] == N)]
                def m(rr, k):
                    a = agg(rr, lambda r: 0, lambda r: r[k])
                    return fmt(cluster_boot(a[0])) if a else "–"
                lines.append(f"| {d} | {seeds} | {N} | {m(sel(rows), 'slot_big')} | {m(sel(dat), 'slot_big5x')} | "
                             f"{m(sel(rows), 'slotg_big')} | {m(sel(dat), 'slotg_big5x')} | {m(sel(rows), 'omp')} |")
        for t in dtr:
            lines.append(f"* d={t['d']} seed={t['seed']}: train top-1 {t['info']['train_acc']}, data {t['t_data']:.0f}s, train {t['t_train']:.0f}s")
    lines.append("\n## Training diagnostics (mean over seeds)\n")
    for d in ds:
        tt = [t for t in tr if t["d"] == d]
        if not tt:
            continue
        ta = {k: np.mean([t["info"]["train_acc"][k] for t in tt]) for k in tt[0]["info"]["train_acc"]}
        lines.append(f"* d={d}: train top-1 {', '.join(f'{k} {v:.2f}' for k, v in ta.items())}; "
                     f"final loss slot_big {np.mean([t['info']['slot_big'] for t in tt]):.2f}; "
                     f"time per unit {np.mean([t['t_data'] + t['t_train'] + t['t_eval'] for t in tt]):.0f}s")
    (RES / "r3_named.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


def r5():
    rows = [r for r in load("r5_traces.jsonl") if r["kind"] == "plan"]
    lines = ["# R5: full planner traces (d=64, seeds 0-2, top_k=10)\n",
             "| head | task | episodes | success | failures | failures ending in a repeated no-op loop | "
             "failures with >=3 identical consecutive actions | mean distinct actions in failed eps |",
             "|---|---|---|---|---|---|---|---|"]
    for h in sorted({r["head"] for r in rows}):
        for t in sorted({r["task"] for r in rows if r["head"] == h}):
            rr = [r for r in rows if r["head"] == h and r["task"] == t]
            fails = [r for r in rr if not r["success"]]
            loop = sum(r["noop_loop"] for r in fails)
            rep3 = sum(r["max_repeat"] >= 3 for r in fails)
            nd = np.mean([r["n_distinct"] for r in fails]) if fails else float("nan")
            lines.append(f"| {h} | {t} | {len(rr)} | {sum(r['success'] for r in rr)} | {len(fails)} | "
                         f"{loop} ({loop / max(1, len(fails)):.2f}) | {rep3} ({rep3 / max(1, len(fails)):.2f}) | {nd:.2f} |")
    # tie-breaking: fraction of steps where >1 candidate shares the best score
    st = [s for r in rows for s in r["steps_info"]]
    lines.append(f"\nSteps with a tie at the best score: {sum(s['n_tied'] > 1 for s in st)}/{len(st)} "
                 f"({sum(s['n_tied'] > 1 for s in st) / len(st):.2f}); "
                 f"steps where the chosen action had no state change (no-op): {sum(s['noop'] for s in st)}/{len(st)}")
    for h in sorted({r["head"] for r in rows}):
        ss = [s for r in rows if r["head"] == h and r["task"] == "ident" for s in r["steps_info"]]
        ok = [r for r in rows if r["head"] == h and r["task"] == "ident" and r["N"] <= 8]
        lines.append(f"* {h}/ident: tie at best in {sum(s['n_tied'] > 1 for s in ss) / max(1, len(ss)):.2f} of steps; "
                     f"target in slate at step 1 for N<=8 in {np.mean([r['target_in_slate0'] for r in ok]):.2f} of episodes")
    (RES / "r5_traces.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    {"r4": r4, "r2": r2, "r3": r3, "r5": r5}[sys.argv[1]]()
