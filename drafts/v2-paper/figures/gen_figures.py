#!/usr/bin/env python3
"""Regenerate the paper's figures from the stored result files.

Run from the repository root:  python drafts/v2-paper/figures/gen_figures.py
Inputs (read only):
  experiments/synthetic/results/nstar.csv        (algorithmic decoders, cluster-bootstrap CIs)
  experiments/synthetic/results/mlp_gauss.csv    (MLP(z) -> set, seed 0, 2000 steps)
  experiments/synthetic/results/mlp_long.csv     (MLP(z) -> set, seed 0, 12000 steps)
  experiments/synthetic/results/noise_nstar.csv  (absolute post-pooling noise)
  experiments/fs/round3/summary.json             (named filesystem world: pooled kappa per method x d,
                                                  95% t-intervals over training seeds; written by
                                                  experiments/fs/round3/analyze.py)
Outputs: fig_main (named world, two panels), fig_synthetic (synthetic codebooks), fig_noise.
"""
import json
import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SYN = os.path.join(ROOT, "experiments", "synthetic", "results")
FS3 = os.path.join(ROOT, "experiments", "fs", "round3")
OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "legend.fontsize": 7, "legend.frameon": False,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 4,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
# Okabe-Ito colours, one per decoder family, reused in every panel.
C = {"mf": "#E69F00", "omp": "#0072B2", "nnls": "#009E73", "mlp": "#CC79A7",
     "slot": "#D55E00", "slotg": "#882255", "old": "#7F7F7F", "fano": "#000000"}


def old_formula(d):
    """Root of d/(2(N-1)) = ln N (the earlier analysis' N*)."""
    lo, hi = 1.0001, 1e4
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if d / (2 * (mid - 1)) > np.log(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def crossing(N, acc, tau=0.5):
    """Linear interpolation of the first grid point where acc < tau (as in RESULTS.md)."""
    for i in range(len(N)):
        if acc[i] < tau:
            if i == 0:
                return np.nan
            return N[i - 1] + (acc[i - 1] - tau) / (acc[i - 1] - acc[i]) * (N[i] - N[i - 1])
    return np.inf


def log2_axis(ax, xt, yt):
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_major_formatter(FixedFormatter([str(x) for x in xt]))
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(FixedFormatter([str(y) for y in yt]))
    ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", alpha=0.15, linewidth=0.5)


def panel_synthetic(ax):
    ns = pd.read_csv(os.path.join(SYN, "nstar.csv"))
    sel = ns[(ns.kind == "gaussian") & (ns.M == 256) & (np.isclose(ns.tau, 0.5))]
    spec = [("mf", "matched filter", "o", C["mf"]), ("omp", "OMP", "s", C["omp"]),
            ("nnls_simplex", r"NNLS + $\Sigma w{=}1$", "^", C["nnls"])]
    for dec, lab, mk, col in spec:
        s = sel[(sel.decoder == dec) & (~sel.below_grid)].sort_values("d")
        unc = s[~s.censored]
        ax.errorbar(unc.d, unc.nstar, yerr=[unc.nstar - unc.ci_lo, unc.ci_hi - unc.nstar],
                    color=col, marker=mk, label=lab, capsize=1.5, elinewidth=0.7)
        cen = s[s.censored]
        if len(cen):  # success never fell below 50% on the grid (N < M)
            ax.plot(cen.d, cen.nstar, marker=mk, mfc="white", color=col, ls="none")
            last = unc.iloc[-1]
            ax.plot([last.d, cen.d.iloc[0]], [last.nstar, cen.nstar.iloc[0]], color=col, ls=":")
    mlp = pd.read_csv(os.path.join(SYN, "mlp_gauss.csv"))
    mlp = mlp[(mlp.model == "support") & (mlp.M == 256) & (mlp.kind == "gaussian")]
    ds, vals = [], []
    for d, g in mlp.groupby("d"):
        g = g.sort_values("N")
        ds.append(d); vals.append(crossing(g.N.values, g.acc.values))
    ax.plot(ds, vals, color=C["mlp"], marker="D", label=r"MLP$(z)$, 2k steps")
    lg = pd.read_csv(os.path.join(SYN, "mlp_long.csv"))
    lg = lg[(lg.model == "support")].sort_values("N")
    v12 = crossing(lg.N.values, lg.acc.values)
    ax.plot([64 * 1.12], [v12], color=C["mlp"], marker="D", mfc="white", ls="none", label=r"MLP$(z)$, 12k steps")
    dd = np.array([16, 32, 64, 128, 256])
    ax.plot(dd, [old_formula(d) for d in dd], color=C["old"], ls="--", lw=1.0,
            label=r"formula of Gupta (2026)")
    log2_axis(ax, [16, 32, 64, 128, 256], [2, 4, 8, 16, 32, 64, 128, 256])
    ax.set_xlim(13, 300); ax.set_ylim(1.8, 300)
    ax.set_xlabel(r"embedding dimension $d$")
    ax.set_ylabel(r"$N^\star$ (50% exact set recovery)")
    return {"mlp_2k": dict(zip(ds, vals)), "mlp_12k_d64": v12}


def load_named():
    S = json.load(open(os.path.join(FS3, "summary.json")))
    return {(r["method"], r["d"]): r for r in S["rows"]}


def kappa_axis(ax, xt, xlim, ylim):
    ax.axhline(0, color="black", lw=0.7, ls="--")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_major_formatter(FixedFormatter([str(x) for x in xt]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", alpha=0.15, linewidth=0.5)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xlabel(r"embedding dimension $d$")


def plot_rows(ax, R, spec, ds, dx=1.0):
    for i, (key, lab, mk, col, ls, mfc) in enumerate(spec):
        pts = [R[(key, d)] for d in ds if (key, d) in R and R[(key, d)]["n"] >= 3]
        x = np.array([p["d"] for p in pts], float) * dx ** (i - len(spec) / 2)
        y = np.array([p["pk"] for p in pts])
        lo = np.array([p["lo"] for p in pts]); hi = np.array([p["hi"] for p in pts])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=col, marker=mk, mfc=col if mfc else "white",
                    ls=ls, label=lab, capsize=1.5, elinewidth=0.7)


def panel_readouts(ax, R):
    """Readouts of z, d = 32..512 (seed counts in the paper's caption).
    The set decoder uses the round-3 run (5 seeds) at d >= 128, the run the text quotes; the earlier
    round-2 run (3 seeds) is drawn only at d = 32, 64 (grey, unconnected), where round 3 has no cells.
    The pointer reads each object's embedding, not only z, and is drawn for reference only."""
    spec = [("OMP (dict + N)", "OMP, knows $N$", "s", C["omp"], "-", True),
            ("OMP (dict, no N)", "OMP, infers $N$", "s", C["omp"], ":", False),
            ("set dec. h512 b20k + fixed rank, N given", "set decoder + fixed rank", "o", C["nnls"], "-", True),
            ("set dec. h512 b20k + fixed rank, N inferred", "same, $N$ inferred", "o", C["nnls"], ":", False),
            ("slot head h256 20k, mask N+2 [r1]", "slot head", "v", C["slot"], "-", True),
            ("goal-cond. slot head h256 20k, mask N+2 [r1]", "goal-cond. slot head", ">", C["slotg"], "-", True)]
    plot_rows(ax, R, spec, [32, 64, 128, 256, 512], dx=1.015)
    early = [("set dec. h512 20k + fixed rank, N given [r2]", True), ("set dec. h512 20k + fixed rank, N inferred [r2]", False)]
    for key, filled in early:
        pts = [R[(key, d)] for d in (32, 64)]
        x = np.array([p["d"] for p in pts], float); y = np.array([p["pk"] for p in pts])
        lo = np.array([p["lo"] for p in pts]); hi = np.array([p["hi"] for p in pts])
        ax.errorbar(x * (1.0 if filled else 1.03), y, yerr=[y - lo, hi - y], color=C["nnls"], alpha=0.55,
                    marker="o", mfc=C["nnls"] if filled else "white", ls="none", capsize=1.5, elinewidth=0.7)
    key = "pointer, pooled-only query (ptr_p)"
    pts = [R[(key, d)] for d in [32, 64, 128, 256, 512]]
    x = np.array([p["d"] for p in pts], float); y = np.array([p["pk"] for p in pts])
    lo = np.array([p["lo"] for p in pts]); hi = np.array([p["hi"] for p in pts])
    ax.errorbar(x, y, yerr=[y - lo, hi - y], color=C["old"], marker="D", mfc="white", ls="--", lw=0.9,
                label="pointer (also sees\neach object)", capsize=1.5, elinewidth=0.7)
    kappa_axis(ax, [32, 64, 128, 256, 512], (26, 620), (-0.09, 0.92))
    ax.set_ylabel(r"pooled $\kappa$ (0 = chance, 1 = perfect)")
    ax.set_title("(a) readouts of $z$ (pointer for reference)", loc="left")
    ax.legend(loc="upper left", fontsize=5.8, handlelength=1.8, labelspacing=0.22)


def panel_controls(ax, R):
    """Output-format controls, d = 128..512, 20k episodes, 5 seeds each."""
    spec = [("set dec. h512 b20k + fixed rank, N given", "set dec. + fixed rank", "o", C["nnls"], "-", True),
            ("learned rank trained on true set, input = decoded set b20k, mask mN",
             "set dec. + rank head\n(trained on true sets)", "o", C["omp"], "-", False),
            ("set dec. h512 + learned rank, two-stage b20k, mask mN", "set dec. + rank head\n(two-stage)", "o",
             C["mf"], "-", False),
            ("set dec. + learned rank, end-to-end (CE+BCE) b20k, mask mN", "set dec. + rank head\n(end to end)", "o",
             C["slotg"], ":", False),
            ("slot head h512 b20k, mask mN", "slot head, width 512", "v", C["slot"], "-", True),
            ("slot head h512 + aux set loss b20k, mask mN", "slot head + set loss", "v", C["slot"], ":", False),
            ("learned rank trained on true set, input = true set b20k, mask mN", "rank head on the\ntrue set (no $z$)",
             "x", C["old"], "--", True)]
    plot_rows(ax, R, spec, [128, 256, 512], dx=1.02)
    kappa_axis(ax, [128, 256, 512], (110, 600), (-0.03, 0.40))
    ax.set_title("(b) learning the position step", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=5.8, handlelength=1.8, labelspacing=0.5)


def fig_main():
    R = load_named()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.35), gridspec_kw=dict(width_ratios=[1.15, 1]))
    panel_readouts(axes[0], R)
    panel_controls(axes[1], R)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(OUT, "fig_main.pdf"))
    fig.savefig(os.path.join(OUT, "fig_main.png"), dpi=300)
    plt.close(fig)


def fig_synthetic():
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    info = panel_synthetic(ax)
    ax.set_title(r"synthetic Gaussian codebook, $M=256$", loc="left")
    h, l = ax.get_legend_handles_labels()
    order = ["matched filter", "OMP", r"NNLS + $\Sigma w{=}1$", r"MLP$(z)$, 2k steps", r"MLP$(z)$, 12k steps",
             r"formula of Gupta (2026)"]
    hl = dict(zip(l, h))
    ax.legend([hl[k] for k in order], order, loc="upper left", fontsize=6.0, handlelength=1.8, labelspacing=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_synthetic.pdf"))
    fig.savefig(os.path.join(OUT, "fig_synthetic.png"), dpi=300)
    plt.close(fig)
    return info


def fig_noise():
    nz = pd.read_csv(os.path.join(SYN, "noise_nstar.csv"))
    nz = nz[nz.decoder == "nnls_simplex"]
    fig, ax = plt.subplots(figsize=(4.4, 2.3))
    ratios = [0.0, 0.01, 0.03, 0.1, 0.3]
    cols = ["#000000", "#56B4E9", "#009E73", "#CC79A7", "#D55E00"]
    for r, col in zip(ratios, cols):
        s = nz[np.isclose(nz.noise_ratio, r)].sort_values("d")
        unc = s[~s.censored]
        ax.errorbar(unc.d, unc.nstar_set, yerr=[unc.nstar_set - unc.set_lo, unc.set_hi - unc.nstar_set],
                    color=col, marker="o", capsize=1.5, elinewidth=0.7, label=rf"$\sigma_n/\sigma={r:g}$")
        cen = s[s.censored]
        if len(cen):
            ax.plot(cen.d, cen.nstar_set, marker="o", mfc="white", color=col, ls="none")
        if r > 0.02:
            ax.plot(s.d, s.fano_set, color=col, ls=":", lw=0.9)
    dd = np.array([64, 128, 256])
    ax.plot(dd, 5.263 * np.sqrt(dd / 64), color="#999999", lw=0.8, ls="-.", label=r"$\propto\sqrt{d}$ (guide)")
    log2_axis(ax, [64, 128, 256], [4, 8, 16, 32, 64, 128, 256])
    ax.set_xlim(56, 290); ax.set_ylim(3.5, 300)
    ax.set_xlabel(r"embedding dimension $d$")
    ax.set_ylabel(r"$N^\star$ (50%), NNLS + $\Sigma w{=}1$")
    ax.plot([], [], color="#444444", ls=":", lw=0.9, label="Fano upper limit\n(same colour)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_noise.pdf"))
    fig.savefig(os.path.join(OUT, "fig_noise.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_main()
    info = fig_synthetic()
    fig_noise()
    print("MLP 2k-step N* (M=256):", {k: round(v, 2) for k, v in info["mlp_2k"].items()})
    print("MLP 12k-step N* (d=64, M=256):", round(info["mlp_12k_d64"], 2))
    print("earlier N*:", {d: round(old_formula(d), 1) for d in [16, 32, 64, 128, 256, 512]})
