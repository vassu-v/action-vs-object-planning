"""Round-2 analysis of the named world: chance-normalised accuracy, N_kappa50 with "<2"
censoring, per-doubling slopes with seed-clustered CIs, for OMP, OMP without N, the learned
set decoder + fixed rank step, and the slot heads.

  python round2/analyze.py     (from experiments/fs)
Inputs : logs/r3_named_{a,b,d512,d512b}.jsonl (slot heads, omp; 5 seeds),
         logs/r3_named_data.jsonl (slot heads at 100k episodes; d 64-256, 3 seeds),
         round2/logs/setdec_s*.jsonl (set decoder, omp recomputed, omp_noN; 3 seeds).
Outputs: round2/summary.csv, round2/slopes.csv, round2/plots/*.{png,pdf}, round2/tables.md
"""
import glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

FS = Path(__file__).resolve().parent.parent
OUT = FS / "round2"
(OUT / "plots").mkdir(exist_ok=True)
RNG = np.random.default_rng(0)
B = 4000


def load(pattern, kind):
    rows = []
    for f in sorted(glob.glob(str(pattern))):
        for l in open(f):
            r = json.loads(l)
            if r["kind"] == kind:
                rows.append(r)
    return rows


old = load(FS / "logs/r3_named_[abd]*.jsonl", "r3")
old = [r for r in old if "slot_big" in r]
dat = load(FS / "logs/r3_named_data.jsonl", "r3data")
new = load(OUT / "logs/setdec_s*.jsonl", "setdec")

# (method label, rows, key)
METHODS = [
    ("OMP (dict + N)", new, "omp"),
    ("OMP (dict, no N)", new, "omp_noN"),
    ("set dec. 600 + rank (N given)", new, "set600"),
    ("set dec. 20k + rank (N given)", new, "set20k"),
    ("set dec. 100k + rank (N given)", new, "set100k"),
    ("set dec. 20k + rank (N inferred)", new, "set20k_inferN"),
    ("set dec. 100k + rank (N inferred)", new, "set100k_inferN"),
    ("slot head 600 (slot_orig)", old, "slot_orig"),
    ("slot head 20k (slot_big)", old, "slot_big"),
    ("goal-cond. slot head 20k (slotg_big)", old, "slotg_big"),
    ("slot head 100k (slot_big5x)", dat, "slot_big5x"),
    ("goal-cond. slot head 100k (slotg_big5x)", dat, "slotg_big5x"),
    ("OMP, original run (5 seeds)", old, "omp"),
]


def cube(rows, key):
    """acc[d][seed][N] = mean correctness."""
    c = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if key in r:
            c[r["d"]][r["seed"]][r["N"]].append(float(r[key]))
    return {d: {s: {N: np.mean(v) for N, v in sn.items()} for s, sn in ds.items()} for d, ds in c.items()}


def kappa(acc, N):
    ch = 1.0 / N
    return (acc - ch) / (1 - ch)


def n50(Ns, kap):
    """N where kappa crosses 0.5, log-linear interpolation. '<2' / '>60' censoring."""
    Ns = np.asarray(Ns, float); k = np.asarray(kap)
    if k[0] < 0.5:
        return -np.inf          # below the grid
    for i in range(1, len(Ns)):
        if k[i] < 0.5:
            f = (k[i - 1] - 0.5) / (k[i - 1] - k[i])
            return float(np.exp(np.log(Ns[i - 1]) + f * (np.log(Ns[i]) - np.log(Ns[i - 1]))))
    return np.inf


def fmt_n50(x):
    return "<2" if x == -np.inf else (">60" if x == np.inf else f"{x:.1f}")


def boot_seeds(seeds, stat):
    seeds = list(seeds)
    vals = []
    for _ in range(B):
        ss = RNG.choice(seeds, len(seeds), replace=True)
        vals.append(stat(ss))
    return np.percentile(vals, [2.5, 97.5])


summary, slopes, n50rows = [], [], []
curves = {}
for label, rows, key in METHODS:
    C = cube(rows, key)
    if not C:
        continue
    for d in sorted(C):
        seeds = sorted(C[d]); Ns = sorted(C[d][seeds[0]])
        A = np.array([[C[d][s][N] for N in Ns] for s in seeds])         # seeds x N
        K = kappa(A, np.array(Ns))
        mk = K.mean(0); ma = A.mean(0)
        lo_hi = [boot_seeds(range(len(seeds)), lambda ss, j=j: K[ss, j].mean()) for j in range(len(Ns))]
        lo_hi_a = [boot_seeds(range(len(seeds)), lambda ss, j=j: A[ss, j].mean()) for j in range(len(Ns))]
        for j, N in enumerate(Ns):
            summary.append(dict(method=label, key=key, d=d, N=N, n_seeds=len(seeds), chance=1 / N,
                                acc=ma[j], acc_lo=lo_hi_a[j][0], acc_hi=lo_hi_a[j][1],
                                kappa=mk[j], kappa_lo=lo_hi[j][0], kappa_hi=lo_hi[j][1]))
        pk = K.mean(1)  # pooled kappa per seed
        pk_ci = boot_seeds(range(len(seeds)), lambda ss: pk[ss].mean())
        nn = n50(Ns, mk)
        nci = boot_seeds(range(len(seeds)), lambda ss: np.clip(n50(Ns, K[ss].mean(0)), 1, 100))
        n50rows.append(dict(method=label, d=d, n_seeds=len(seeds), pooled_acc=A.mean(), pooled_chance=np.mean(1 / np.array(Ns)),
                            pooled_kappa=pk.mean(), pk_lo=pk_ci[0], pk_hi=pk_ci[1], n50=nn, n50_lo=nci[0], n50_hi=nci[1]))
        curves[(label, d)] = (Ns, ma, mk, np.array(lo_hi))
    # per-doubling slopes of pooled kappa and pooled top-1 on log2 d, per seed
    nmax = max(len(C[d]) for d in C)
    ds = sorted(d for d in C if len(C[d]) >= min(3, nmax))
    common = sorted(set.intersection(*[set(C[d]) for d in ds]))
    if len(ds) >= 2 and len(common) >= 2:
        for what in ["kappa", "top1"]:
            for rng_lab, dsel in [("all d", ds), ("d<=128", [d for d in ds if d <= 128]), ("d>=128", [d for d in ds if d >= 128])]:
                if len(dsel) < 2:
                    continue
                per = []
                for s in common:
                    y = []
                    for d in dsel:
                        Ns = sorted(C[d][s]); a = np.array([C[d][s][N] for N in Ns])
                        y.append(kappa(a, np.array(Ns)).mean() if what == "kappa" else a.mean())
                    per.append(np.polyfit(np.log2(dsel), y, 1)[0])
                per = np.array(per)
                ci = boot_seeds(range(len(per)), lambda ss: per[ss].mean())
                slopes.append(dict(method=label, metric=what, d_range=f"{rng_lab} ({min(dsel)}-{max(dsel)})",
                                   n_seeds=len(per), slope=per.mean(), lo=ci[0], hi=ci[1],
                                   n_pos=int((per > 0).sum())))


def wcsv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.4f}" if isinstance(r[k], (float, np.floating)) else str(r[k]) for k in keys) + "\n")


wcsv(OUT / "summary.csv", summary)
wcsv(OUT / "slopes.csv", slopes)
wcsv(OUT / "n50.csv", n50rows)

# ---------------------------------------------------------------- markdown tables
L = []
SHOWN = [2, 4, 6, 10, 20, 60]
L.append("## Chance-normalised accuracy kappa = (top-1 - 1/N)/(1 - 1/N), mean over seeds [seed-bootstrap 95% CI]\n")
L.append("| method | d | " + " | ".join(f"N={N}" for N in SHOWN) + " | pooled kappa | N at kappa=0.5 |")
L.append("|---|---|" + "---|" * (len(SHOWN) + 2))
nidx = {(r["method"], r["d"]): r for r in n50rows}
for (label, d), (Ns, ma, mk, ci) in curves.items():
    cells = []
    for N in SHOWN:
        if N in Ns:
            j = Ns.index(N); cells.append(f"{mk[j]:.2f} [{ci[j,0]:.2f},{ci[j,1]:.2f}]")
        else:
            cells.append("-")
    r = nidx[(label, d)]
    L.append(f"| {label} | {d} (n={r['n_seeds']}) | " + " | ".join(cells)
             + f" | {r['pooled_kappa']:.3f} [{r['pk_lo']:.3f},{r['pk_hi']:.3f}] | {fmt_n50(r['n50'])} [{fmt_n50(r['n50_lo'] if r['n50_lo']>=2 else -np.inf)},{fmt_n50(-np.inf if r['n50_hi']<2 else (r['n50_hi'] if r['n50_hi']<=60 else np.inf))}] |")
L.append("\n## Raw pooled top-1 vs pooled chance (mean of 1/N over the 13-point N grid)\n")
L.append("| method | d | pooled top-1 | pooled chance | ratio |")
L.append("|---|---|---|---|---|")
for r in n50rows:
    L.append(f"| {r['method']} | {r['d']} | {r['pooled_acc']:.3f} | {r['pooled_chance']:.3f} | {r['pooled_acc']/r['pooled_chance']:.2f}x |")
L.append("\n## Per-doubling slopes of pooled kappa / pooled top-1 on log2 d (per seed; mean [seed-bootstrap 95% CI], #seeds positive)\n")
L.append("| method | metric | d range | slope per doubling | seeds > 0 |")
L.append("|---|---|---|---|---|")
for r in slopes:
    L.append(f"| {r['method']} | {r['metric']} | {r['d_range']} | {r['slope']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}] | {r['n_pos']}/{r['n_seeds']} |")
(OUT / "tables.md").write_text("\n".join(L) + "\n")

# ---------------------------------------------------------------- plots
COL = {"OMP (dict + N)": ("#257de0", "-"), "OMP (dict, no N)": ("#257de0", "--"),
       "set dec. 100k + rank (N given)": ("#f47230", "-"), "set dec. 20k + rank (N given)": ("#f47230", "--"),
       "slot head 20k (slot_big)": ("#00b894", "-"), "goal-cond. slot head 20k (slotg_big)": ("#6a4ce2", "-")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666"})
DS = [32, 64, 128, 256, 512]
for metric in ["top1", "kappa"]:
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.0), sharey=True)
    for ax, d in zip(axs, DS):
        for lab, (c, ls) in COL.items():
            if (lab, d) not in curves:
                continue
            Ns, ma, mk, ci = curves[(lab, d)]
            y = ma if metric == "top1" else mk
            ax.plot(Ns, y, color=c, ls=ls, lw=2, label=lab)
            if metric == "kappa":
                ax.fill_between(Ns, ci[:, 0], ci[:, 1], color=c, alpha=0.12, lw=0)
        Ng = np.arange(2, 61)
        if metric == "top1":
            ax.plot(Ng, 1 / Ng, color="#666666", ls=":", lw=1.2, label="chance 1/N")
        else:
            ax.axhline(0, color="#666666", ls=":", lw=1.2, label="chance (kappa=0)")
            ax.axhline(0.5, color="#c8c8c8", lw=0.8)
        ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([2, 5, 10, 20, 60]); ax.set_xticklabels(["2", "5", "10", "20", "60"])
        ax.set_title(f"d = {d}", color="#191919"); ax.set_xlabel("N (files in docs/)")
        ax.grid(axis="y", color="#e8e8e8", lw=0.6)
    axs[0].set_ylabel("top-1" if metric == "top1" else "kappa = (top-1 - 1/N)/(1 - 1/N)")
    h, l = axs[-1].get_legend_handles_labels()
    if not h:
        h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / "plots" / f"named_{metric}_vs_N.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)

# pooled kappa vs d
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for lab, (c, ls) in COL.items():
    rs = [r for r in n50rows if r["method"] == lab]
    if not rs:
        continue
    dd = [r["d"] for r in rs]
    ax.plot(dd, [r["pooled_kappa"] for r in rs], color=c, ls=ls, lw=2, marker="o", ms=4, label=lab)
    ax.fill_between(dd, [r["pk_lo"] for r in rs], [r["pk_hi"] for r in rs], color=c, alpha=0.12, lw=0)
ax.axhline(0, color="#666666", ls=":", lw=1.2, label="chance")
ax.set_xscale("log", base=2); ax.set_xticks(DS); ax.set_xticklabels([str(d) for d in DS])
ax.set_xlabel("d"); ax.set_ylabel("pooled kappa (mean over N = 2..60)")
ax.grid(axis="y", color="#e8e8e8", lw=0.6)
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(OUT / "plots" / f"named_pooled_kappa_vs_d.{ext}", dpi=160, bbox_inches="tight")
print((OUT / "tables.md").read_text()[:3000])
