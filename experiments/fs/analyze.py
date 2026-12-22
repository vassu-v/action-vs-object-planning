"""Summaries, CSVs and plots for the baseline and the controlled-N sweeps."""
import glob, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES, PLOTS = HERE / "results", HERE / "plots"
RES.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def predicted_Nstar(d):
    # solve d/(2(N-1)) = ln N for N > 1
    lo, hi = 1.0001, 1e6
    f = lambda N: d / (2 * (N - 1)) - math.log(N)
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > 0: lo = mid
        else: hi = mid
    return lo


def crossing(Ns, ps, level=0.5):
    """First N where the success curve falls below `level` (linear interpolation)."""
    Ns, ps = list(Ns), list(ps)
    if ps[0] < level:
        return Ns[0]
    for i in range(1, len(Ns)):
        if ps[i] < level <= ps[i - 1]:
            return Ns[i - 1] + (ps[i - 1] - level) / (ps[i - 1] - ps[i]) * (Ns[i] - Ns[i - 1])
    return float("inf")


def load(pattern):
    rows = []
    for f in glob.glob(str(HERE / "logs" / pattern)):
        rows += [json.loads(l) for l in open(f)]
    return rows


# ------------------------------------------------------------------ baseline
def baseline():
    out = []
    for cfg, pat in [("mixed300", "baseline_mixed300.jsonl"), ("std100", "baseline_std100.jsonl")]:
        rows = load(pat)
        if not rows:
            continue
        df = pd.DataFrame(rows)
        g = df.groupby(["env", "task", "variant"])["success"].agg(["sum", "count"]).reset_index()
        for _, r in g.iterrows():
            p, lo, hi = wilson(int(r["sum"]), int(r["count"]))
            out.append(dict(config=cfg, env=r["env"], task=r["task"], variant=r["variant"],
                            successes=int(r["sum"]), n_seeds=int(r["count"]), rate=p, ci_lo=lo, ci_hi=hi))
    if out:
        pd.DataFrame(out).to_csv(RES / "baseline_summary.csv", index=False)
        piv = pd.DataFrame(out).pivot_table(index=["config", "env", "task"], columns="variant",
                                            values="successes", aggfunc="first")
        print(piv.to_string())


# ------------------------------------------------------------------ controlled-N sweep
def sweep(tag, pattern):
    rows = load(pattern)
    if not rows:
        return
    df = pd.DataFrame(rows)
    sel = df[df.kind == "sel"].copy()
    plan = df[df.kind == "plan"].copy()
    train = df[df.kind == "train"]
    train.to_csv(RES / f"{tag}_train.csv", index=False)

    # selection probe: top-1 and top-10 accuracy per head
    srows = []
    for head in ["slot", "slot_goal", "pointer", "perobj"]:
        sel[f"top1_{head}"] = sel[f"rank_{head}"] == 1
        sel[f"top10_{head}"] = sel[f"rank_{head}"] <= 10
        for (d, N), gg in sel.groupby(["d", "N"]):
            for m in ["top1", "top10"]:
                k, n = int(gg[f"{m}_{head}"].sum()), len(gg)
                p, lo, hi = wilson(k, n)
                srows.append(dict(d=d, N=N, head=head, metric=m, k=k, n=n, rate=p, ci_lo=lo, ci_hi=hi,
                                  n_seeds=gg.seed.nunique(), chance=(1 / (N + 2) if m == "top1" else min(1, 10 / (N + 2)))))
    S = pd.DataFrame(srows); S.to_csv(RES / f"{tag}_selection.csv", index=False)

    prows = []
    for (d, head, k_, task, N), gg in plan.groupby(["d", "head", "top_k", "task", "N"]):
        k, n = int(gg.success.sum()), len(gg)
        p, lo, hi = wilson(k, n)
        # per-seed rates for seed-level spread
        ps = gg.groupby("seed").success.mean()
        prows.append(dict(d=d, head=head, top_k=k_, task=task, N=N, k=k, n=n, rate=p, ci_lo=lo, ci_hi=hi,
                          n_seeds=gg.seed.nunique(), seed_rate_min=ps.min(), seed_rate_max=ps.max()))
    Pdf = pd.DataFrame(prows); Pdf.to_csv(RES / f"{tag}_planner.csv", index=False)

    # N* table
    nrows = []
    for (head, k_, task, d), gg in Pdf.groupby(["head", "top_k", "task", "d"]):
        gg = gg.sort_values("N")
        nrows.append(dict(head=head, top_k=k_, task=task, d=d, Nstar_50=crossing(gg.N, gg.rate),
                          predicted=predicted_Nstar(d),
                          rates=" ".join(f"{int(N)}:{r:.2f}" for N, r in zip(gg.N, gg.rate))))
    for (head, metric, d), gg in S.groupby(["head", "metric", "d"]):
        gg = gg.sort_values("N")
        nrows.append(dict(head=head, top_k=f"sel_{metric}", task="ident", d=d, Nstar_50=crossing(gg.N, gg.rate),
                          predicted=predicted_Nstar(d),
                          rates=" ".join(f"{int(N)}:{r:.2f}" for N, r in zip(gg.N, gg.rate))))
    NS = pd.DataFrame(nrows); NS.to_csv(RES / f"{tag}_Nstar.csv", index=False)

    ds = sorted(Pdf.d.unique())
    colors = dict(zip(ds, plt.cm.viridis(np.linspace(0, 0.85, max(1, len(ds))))))

    # plot 1: planner success vs N, one panel per (head, top_k, task)
    panels = sorted(Pdf.groupby(["head", "top_k", "task"]).groups.keys())
    nc = 3; nr = math.ceil(len(panels) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.2 * nr), squeeze=False)
    for ax, key in zip(axes.flat, panels):
        gg = Pdf[(Pdf["head"] == key[0]) & (Pdf.top_k == key[1]) & (Pdf.task == key[2])]
        for d in ds:
            q = gg[gg.d == d].sort_values("N")
            ax.errorbar(q.N, q.rate, yerr=[(q.rate - q.ci_lo).clip(lower=0), (q.ci_hi - q.rate).clip(lower=0)], marker="o", ms=3,
                        capsize=2, color=colors[d], label=f"d={d}")
            ax.axvline(predicted_Nstar(d), color=colors[d], ls=":", lw=1)
        ax.set_title(f"head={key[0]} top_k={key[1]} task={key[2]}", fontsize=9)
        ax.set_ylim(-0.05, 1.05); ax.set_xlabel("N (same-category docs files)"); ax.set_ylabel("success")
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"{tag}: Variant B planner success vs N (95% Wilson CI); dotted = paper's predicted N*(d)", fontsize=10)
    fig.tight_layout(); fig.savefig(PLOTS / f"{tag}_planner_vs_N.png", dpi=130); plt.close(fig)

    # plot 2: selection top-1 vs N per head
    heads = ["slot", "slot_goal", "pointer", "perobj"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.4), squeeze=False)
    for j, head in enumerate(heads):
        for i, m in enumerate(["top1", "top10"]):
            ax = axes[i, j]
            gg = S[(S["head"] == head) & (S.metric == m)]
            for d in ds:
                q = gg[gg.d == d].sort_values("N")
                ax.errorbar(q.N, q.rate, yerr=[(q.rate - q.ci_lo).clip(lower=0), (q.ci_hi - q.rate).clip(lower=0)], marker="o", ms=3,
                            capsize=2, color=colors[d], label=f"d={d}")
            q = gg[gg.d == ds[0]].sort_values("N")
            ax.plot(q.N, q.chance, "k--", lw=1, label="chance")
            ax.set_title(f"{head}: target {m}", fontsize=9); ax.set_ylim(-0.05, 1.05); ax.set_xlabel("N")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{tag}: one-step argument selection under MOVE (target rank), 95% Wilson CI", fontsize=10)
    fig.tight_layout(); fig.savefig(PLOTS / f"{tag}_selection_vs_N.png", dpi=130); plt.close(fig)

    # plot 3: N* vs d
    fig, ax = plt.subplots(figsize=(5.5, 4))
    dd = np.linspace(min(ds), max(ds), 100)
    ax.plot(dd, [predicted_Nstar(x) for x in dd], "k-", label="paper: d/(2(N-1)) = ln N")
    for (head, k_, task), gg in NS[NS.task.isin(["ident"])].groupby(["head", "top_k", "task"]):
        if not str(k_).startswith("sel_top1") and k_ not in ("10", "all"):
            continue
        gg = gg.sort_values("d")
        y = [min(v, 70) for v in gg.Nstar_50]
        ax.plot(gg.d, y, marker="o", label=f"{head} {k_}")
    ax.set_xlabel("d"); ax.set_ylabel("N* (50% crossing; 70 = never within grid)")
    ax.set_xscale("log", base=2); ax.legend(fontsize=6); ax.set_title(f"{tag}: N* vs d", fontsize=10)
    fig.tight_layout(); fig.savefig(PLOTS / f"{tag}_Nstar_vs_d.png", dpi=130); plt.close(fig)
    print(NS.to_string())


def probe():
    f = RES / "probe_superposition.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), squeeze=False)
    rows = []
    for ax, emb in zip(axes.flat, ["gauss", "orig", "orig_centered"]):
        for d in sorted(df.d.unique()):
            for kind, ls in [("member", "-"), ("absent", "--")]:
                q = df[(df.emb == emb) & (df.d == d) & (df.kind == kind)].sort_values("N")
                ax.plot(q.N, q.acc, ls, marker=".", label=f"d={d} {kind}")
                rows.append(dict(emb=emb, d=d, kind=kind, Nstar_50=crossing(q.N, q.acc), predicted=predicted_Nstar(d)))
            ax.axvline(predicted_Nstar(d), color="gray", ls=":", lw=1)
        ax.set_title(f"superposition probe, emb={emb}"); ax.set_xlabel("N"); ax.set_ylabel("accuracy")
    axes.flat[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(PLOTS / "probe_superposition.png", dpi=130); plt.close(fig)
    pd.DataFrame(rows).to_csv(RES / "probe_superposition_Nstar.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    import sys
    what = sys.argv[1:] or ["baseline", "main", "probe"]
    if "baseline" in what:
        baseline()
    if "main" in what:
        sweep("fs_gauss_mean", "fs_gauss_mean*.jsonl")
    if "orig" in what:
        sweep("fs_orig_mean", "fs_orig_mean*.jsonl")
    if "max" in what:
        sweep("fs_gauss_max", "fs_gauss_max*.jsonl")
    if "probe" in what:
        probe()
