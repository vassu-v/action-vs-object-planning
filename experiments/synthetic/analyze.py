"""Analysis: N*(d) thresholds with cluster-bootstrap CIs, scaling fits, plots.

Round-1 review changes: reads results/algorithmic.csv.gz directly; CIs from a
cluster bootstrap (codebooks, then sets within codebook, paired across N);
thresholds below the smallest grid point are reported as "<2" (NaN with
below_grid=True), never extrapolated; the circular R^2 is replaced by the
relative error of the one-parameter prediction; the Donoho-Tanner comparison
is restricted to delta = d/M <= 1/8; Thm 7.1's bound is flagged as applying to
Rademacher rows only; noise_nstar.csv gains an ML-achievability column.

Outputs (results/): nstar.csv, fits.csv, noise_nstar.csv, mlp_summary.csv
        (figures/): *.png
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.special import gammaln
from scipy.stats import hypergeom
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
B = 1000
RNG = np.random.default_rng(12345)

N_GRID = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 48,
          56, 64, 72, 80, 96, 112, 128, 160, 192, 224, 256]

DEC_LABEL = {
    "mf": "matched filter (top-N of <c_j,z>)",
    "omp": "OMP",
    "nnls": "NNLS",
    "nnls_simplex": "NNLS + sum(w)=1",
    "mf_c": "matched filter, centred",
    "omp_c": "OMP, centred",
    "nnls_c": "NNLS, centred",
    "nnls_simplex_c": "NNLS + sum(w)=1, centred",
}


def paper_nstar(d):
    """Root of d/(2(N-1)) = log N (paper's Corollary 1)."""
    return brentq(lambda N: d / (2 * (N - 1)) - np.log(N), 1.0001, 1e4)


PAPER_REPORTED = {  # paper's d-sweep table (UNVERIFIED: no code/logs survive)
    64: ([5, 8, 10, 12, 15, 20], [100, 100, 80, 60, 20, 0]),
    128: ([9, 15, 20, 25, 30, 40], [100, 100, 80, 40, 20, 0]),
    256: ([9, 20, 30, 40, 50], [100, 100, 100, 80, 40]),
}


def crossing(Ns, p, tau):
    """Largest N with p >= tau at every grid point up to N, linearly
    interpolated to the first grid point where p < tau. Returns (value,
    censored_flag) where censored means p never dropped below tau on the grid.
    If p < tau already at the smallest grid point the threshold is below the
    grid: returns (nan, False). (p(1) = 1 is not guaranteed, so no
    extrapolation towards N = 1 is attempted.)"""
    Ns = np.asarray(Ns, float)
    p = np.asarray(p, float)
    if p[0] < tau:
        return (np.nan, False)
    for i in range(1, len(Ns)):
        if p[i] < tau:
            frac = (p[i - 1] - tau) / max(p[i - 1] - p[i], 1e-12)
            return (Ns[i - 1] + frac * (Ns[i] - Ns[i - 1]), False)
    return (Ns[-1], True)


def full_curve(g, M, grid=None):
    """Per-N trial arrays, filling early-stopped grid points with zeros.
    `grid` = the N grid the producing script iterated over."""
    grid = N_GRID if grid is None else grid
    Ns = [n for n in grid if n < M]
    by = {n: grp.sort_values("trial")["exact"].to_numpy() for n, grp in g.groupby("N")}
    T = max(len(v) for v in by.values())
    out = []
    for n in Ns:
        out.append(by.get(n, np.zeros(T, int)))
    return Ns, out


N_CB, SETS_PER_CB = 5, 8  # trial index = codebook * SETS_PER_CB + set


def cluster_indices(T):
    """One cluster-bootstrap resample of trial indices: draw codebooks with
    replacement, then sets with replacement within each drawn codebook. The
    same indices are used at every N, because the same codebooks are used
    across N (run_algorithmic.py, run_noise.py)."""
    assert T == N_CB * SETS_PER_CB, T
    cb = RNG.integers(0, N_CB, N_CB)
    st = RNG.integers(0, SETS_PER_CB, (N_CB, SETS_PER_CB))
    return (cb[:, None] * SETS_PER_CB + st).ravel()


def nstar_with_ci(Ns, arrs, tau):
    """Point estimate, 95% cluster-bootstrap CI, censoring flag. Bootstrap
    replicates whose threshold is below the grid are set to 1.0 (a placeholder
    below the smallest grid point); a lower CI end below 2 is returned as NaN
    (read: "<2")."""
    p = [a.mean() for a in arrs]
    val, cens = crossing(Ns, p, tau)
    X = np.stack(arrs, axis=0)  # (len(Ns), T)
    boots = []
    for _ in range(B):
        idx = cluster_indices(X.shape[1])
        v = crossing(Ns, X[:, idx].mean(axis=1), tau)[0]
        boots.append(1.0 if np.isnan(v) else v)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    if lo < 2:
        lo = np.nan
    if hi < 2:
        hi = np.nan
    return val, lo, hi, cens


def load_algorithmic():
    """The sweep writes results/algorithmic.csv; the repository stores it
    gzipped. Read whichever exists (pandas infers compression)."""
    for name in ("algorithmic.csv", "algorithmic.csv.gz"):
        p = os.path.join(RES, name)
        if os.path.exists(p):
            return pd.read_csv(p, compression="infer")
    raise FileNotFoundError("results/algorithmic.csv(.gz)")


def analyse_algorithmic():
    df = load_algorithmic()
    rows = []
    for (kind, d, M, dec), g in df.groupby(["kind", "d", "M", "decoder"]):
        Ns, arrs = full_curve(g, M)
        for tau in (0.5, 0.9):
            v, lo, hi, cens = nstar_with_ci(Ns, arrs, tau)
            rows.append(dict(kind=kind, d=d, M=M, decoder=dec, tau=tau, nstar=v,
                             ci_lo=lo, ci_hi=hi, censored=cens, below_grid=bool(np.isnan(v)),
                             trials=len(arrs[0])))
    ns = pd.DataFrame(rows)
    ns.to_csv(os.path.join(RES, "nstar.csv"), index=False, float_format="%.3f")
    return df, ns


def predict_nstar(d, M, c):
    """Solve d = c N log(M/N) for N on (1, M/e), where N log(M/N) increases."""
    f = lambda N: c * N * np.log(M / N) - d
    hi = M / np.e
    if f(hi) < 0:
        return np.nan
    if f(1.0 + 1e-9) > 0:
        return 1.0
    return brentq(f, 1.0 + 1e-9, hi)


def fit_scaling(ns):
    """For each (kind, decoder, tau): c = d / (N* log(M/N*)) over cells with
    d < M, uncensored, 2 < N* < M/2.

    Goodness of fit (non-circular): with the single fitted constant c_med,
    predict N* in every cell by solving d = c_med N log(M/N) for N, and report
    the median and max relative error |pred - N*| / N*. (The earlier R^2 of
    N* on d/log(M/N*) put N* on both sides and is dropped.)

    Donoho-Tanner comparison: N*/d against the small-delta asymptotic
    1/(2 log(1/delta)), delta = d/M, only for delta <= 1/8, where the
    asymptotic is a reasonable approximation; the full-range ratio is kept
    in separate columns, marked as outside the asymptotic's range."""
    rows = []
    for (kind, dec, tau), g in ns.groupby(["kind", "decoder", "tau"]):
        g = g[(g.d < g.M) & (~g.censored) & (~g.nstar.isna()) & (g.nstar > 2) & (g.nstar < g.M / 2)]
        if len(g) < 3:
            continue
        c = g.d / (g.nstar * np.log(g.M / g.nstar))
        cm = float(np.median(c))
        pred = np.array([predict_nstar(d, M, cm) for d, M in zip(g.d, g.M)])
        rel = np.abs(pred - g.nstar.to_numpy()) / g.nstar.to_numpy()
        dt_all = (g.nstar / g.d) / (1 / (2 * np.log(g.M / g.d)))
        small = (g.d / g.M) <= 1 / 8
        dt = dt_all[small]
        rows.append(dict(kind=kind, decoder=dec, tau=tau, n_cells=len(g),
                         c_median=cm, c_min=float(c.min()), c_max=float(c.max()),
                         relerr_median=float(np.nanmedian(rel)), relerr_max=float(np.nanmax(rel)),
                         dt_cells_delta_le_1_8=int(small.sum()),
                         dt_ratio_median=float(np.median(dt)) if len(dt) else np.nan,
                         dt_ratio_min=float(dt.min()) if len(dt) else np.nan,
                         dt_ratio_max=float(dt.max()) if len(dt) else np.nan,
                         dt_ratio_allrange_median=float(np.median(dt_all))))
    fits = pd.DataFrame(rows)
    fits.to_csv(os.path.join(RES, "fits.csv"), index=False, float_format="%.3f")
    return fits


def plot_success_curves(df, kind="gaussian", M=256):
    decs = [d for d in ["mf", "omp", "nnls", "nnls_simplex"] if d in df.decoder.unique()]
    fig, axes = plt.subplots(1, len(decs), figsize=(4 * len(decs), 3.4), sharey=True)
    for ax, dec in zip(axes, decs):
        g0 = df[(df.kind == kind) & (df.M == M) & (df.decoder == dec)]
        for d in sorted(g0.d.unique()):
            Ns, arrs = full_curve(g0[g0.d == d], M)
            ax.plot(Ns, [a.mean() for a in arrs], marker="o", ms=3, label=f"d={d}")
        ax.set_xscale("log")
        ax.set_title(DEC_LABEL[dec], fontsize=9)
        ax.set_xlabel("N (objects pooled)")
        ax.axhline(0.5, color="grey", lw=0.6, ls=":")
    axes[0].set_ylabel("exact set recovery rate")
    axes[-1].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{kind} codebook, M={M}, noiseless mean pooling", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"success_vs_N_{kind}_M{M}.png"), dpi=150)
    plt.close(fig)


def plot_nstar(ns, kind="gaussian", tau=0.5):
    Ms = sorted(ns.M.unique())
    fig, axes = plt.subplots(1, len(Ms), figsize=(4.2 * len(Ms), 3.6), sharey=True)
    dgrid = np.array([16, 32, 64, 128, 256])
    for ax, M in zip(axes, Ms):
        g0 = ns[(ns.kind == kind) & (ns.M == M) & (ns.tau == tau)]
        for dec in ["mf", "omp", "nnls_simplex", "mf_c", "nnls_simplex_c"]:
            g = g0[g0.decoder == dec].sort_values("d")
            if g.empty:
                continue
            lo = g.ci_lo.fillna(2.0).clip(upper=g.nstar)
            ax.errorbar(g.d, g.nstar, yerr=[(g.nstar - lo).fillna(0), (g.ci_hi - g.nstar).fillna(0).clip(lower=0)],
                        marker="o", ms=3, capsize=2, label=DEC_LABEL[dec])
        ax.plot(dgrid, [paper_nstar(d) for d in dgrid], "k--", lw=1,
                label="paper Cor. 1: d/(2(N-1)) = log N")
        ax.plot(dgrid, [min(M - 1, d) for d in dgrid], color="grey", lw=0.6, ls=":",
                label="N = min(d, M-1)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("d")
        ax.set_title(f"M = {M}", fontsize=10)
    axes[0].set_ylabel(f"N* (largest N with >= {int(tau*100)}% exact recovery)")
    axes[-1].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.suptitle(f"{kind} codebook: recovery threshold vs dimension (95% bootstrap CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"nstar_vs_d_{kind}_tau{int(tau*100)}.png"), dpi=150)
    plt.close(fig)


def plot_collapse(ns, tau=0.5):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, dec in zip(axes, ["nnls_simplex", "mf"]):
        for kind, mk in [("gaussian", "o"), ("rademacher", "s"), ("hash", "^")]:
            dd = dec if kind != "hash" else dec + "_c"
            g = ns[(ns.kind == kind) & (ns.decoder == dd) & (ns.tau == tau) & (ns.d < ns.M) & (~ns.censored)]
            for M, col in zip([64, 256, 1024], ["C0", "C1", "C2"]):
                h = g[g.M == M]
                ax.scatter(h.d, h.nstar * np.log(M / h.nstar), marker=mk, color=col, s=18,
                           label=f"{kind}, M={M}")
        x = np.array([16, 256])
        ax.plot(x, x, "k:", lw=0.8, label="slope 1")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xlabel("d")
        ax.set_ylabel("N* log(M/N*)")
        ax.set_title(DEC_LABEL[dec] + (" (hash: centred)"), fontsize=9)
    axes[1].legend(fontsize=6, frameon=False, ncol=1, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"collapse_tau{int(tau*100)}.png"), dpi=150)
    plt.close(fig)


def plot_centering(ns, tau=0.5):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, M in zip(axes, [64, 256, 1024]):
        g0 = ns[(ns.kind == "hash") & (ns.M == M) & (ns.tau == tau)]
        for dec, ls in [("mf", "--"), ("mf_c", "-"), ("omp", "--"), ("omp_c", "-"),
                        ("nnls_simplex", "--"), ("nnls_simplex_c", "-")]:
            g = g0[g0.decoder == dec].sort_values("d")
            ax.plot(g.d, g.nstar, ls=ls, marker="o", ms=3, label=DEC_LABEL[dec])
        gt = ns[(ns.kind == "hash_tiled") & (ns.M == M) & (ns.tau == tau) & (ns.decoder == "nnls_simplex_c")]
        if not gt.empty:
            ax.scatter(gt.d, gt.nstar, marker="x", color="k", s=40, zorder=5,
                       label="repo-style tiled hash (64 distinct coords), NNLS+sum, centred")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("d")
        ax.set_title(f"hash-like codebook, M={M}", fontsize=10)
    axes[0].set_ylabel("N* (50% exact recovery)")
    axes[-1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hash_centering.png"), dpi=150)
    plt.close(fig)


def log_binom(M, N):
    return gammaln(M + 1) - gammaln(N + 1) - gammaln(M - N + 1)


@lru_cache(maxsize=None)
def fano_nmax_set(d, M, ratio, eps=0.5):
    """Largest N with (d/2)log(1 + (M-N)/(N M ratio^2)) >= (1-eps) log C(M,N) - log 2."""
    best = 1
    for N in range(2, M):
        cap = 0.5 * d * np.log1p((M - N) / (N * M * ratio ** 2))
        if cap >= (1 - eps) * log_binom(M, N) - np.log(2):
            best = N
        else:
            break
    return best


@lru_cache(maxsize=None)
def ml_ach_set(d, M, ratio, target=0.5):
    """Largest N (scanning up) for which the union bound on the exhaustive
    ML decoder's error (derivations.md Prop. 6.4),
      0.5 * sum_k C(N,k) C(M-N,k) (1 + k/(2 N^2 ratio^2))^(-d/2),
    is <= target, for an iid N(0,1) codebook and absolute noise sd = ratio.
    A sufficient condition: ML's own N* is at least this."""
    best = 1
    for N in range(2, M):
        k = np.arange(1, min(N, M - N) + 1)
        lt = log_binom(N, k) + log_binom(M - N, k) - 0.5 * d * np.log1p(k / (2.0 * N * N * ratio ** 2))
        if 0.5 * np.exp(lt).sum() <= target:
            best = N
        else:
            break
    return best


@lru_cache(maxsize=None)
def H_rank_given_t(M, N):
    """E_t H(rank | t) when S uniform over N-subsets of [M] and t uniform in S."""
    # P(t = k) = 1/M by symmetry; rank | t=k ~ Hypergeom(M-1 total, k "below", N-1 draws)
    H = 0.0
    for k in range(M):
        pmf = hypergeom(M - 1, k, N - 1).pmf(np.arange(N))
        pmf = pmf[pmf > 0]
        H += -(pmf * np.log(pmf)).sum() / M
    return H


@lru_cache(maxsize=None)
def fano_nmax_pos(d, M, ratio, eps=0.5):
    best = 1
    for N in range(2, M):
        # Fano: P_e >= (H(r|t) - I - log 2)/log N, so P_e <= eps requires
        # I >= H(r|t) - log 2 - eps log N, with I <= (d/2) log(1 + sigma^2/(N sn^2)).
        cap = 0.5 * d * np.log1p(1.0 / (N * ratio ** 2))
        if cap >= H_rank_given_t(M, N) - np.log(2) - eps * np.log(N):
            best = N
        else:
            break
    return best


def analyse_noise():
    p = os.path.join(RES, "noise.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    rows = []
    noise_grid = [n for n in N_GRID if n <= 128]
    for (d, M, dec, r), g in df.groupby(["d", "M", "decoder", "noise_ratio"]):
        Ns, arrs = full_curve(g, M, noise_grid)
        posarr = []
        by = {n: grp.sort_values("trial")["pos_correct"].to_numpy() for n, grp in g.groupby("N")}
        T = len(arrs[0])
        for n in Ns:
            posarr.append(by.get(n, np.zeros(T, int)))
        v, lo, hi, c = nstar_with_ci(Ns, arrs, 0.5)
        vp, lop, hip, cp = nstar_with_ci(Ns, posarr, 0.5)
        rows.append(dict(d=d, M=M, decoder=dec, noise_ratio=r, nstar_set=v, set_lo=lo, set_hi=hi, censored=c,
                         nstar_pos=vp, pos_lo=lop, pos_hi=hip,
                         fano_set=fano_nmax_set(d, M, r) if r > 0 else np.nan,
                         ml_ach_set=ml_ach_set(d, M, r) if r > 0 else np.nan,
                         snr_at_fano=(1.0 / (fano_nmax_set(d, M, r) * r ** 2)) if r > 0 else np.nan,
                         fano_pos=fano_nmax_pos(d, M, r) if r > 0 else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "noise_nstar.csv"), index=False, float_format="%.3f")
    fig, axes = plt.subplots(1, len(out.d.unique()), figsize=(4.2 * len(out.d.unique()), 3.6), sharey=True)
    for ax, d in zip(np.atleast_1d(axes), sorted(out.d.unique())):
        g = out[(out.d == d) & (out.noise_ratio > 0)]
        for dec in ["nnls_simplex", "mf"]:
            h = g[g.decoder == dec].sort_values("noise_ratio")
            ax.errorbar(h.noise_ratio, h.nstar_set, yerr=[(h.nstar_set - h.set_lo.fillna(2.0)).fillna(0).clip(lower=0),
                                                         (h.set_hi - h.nstar_set).fillna(0).clip(lower=0)],
                        marker="o", ms=3, capsize=2, label=f"{DEC_LABEL[dec]}: set")
            if dec == "nnls_simplex":
                ax.plot(h.noise_ratio, h.nstar_pos, marker="s", ms=3, label=f"{DEC_LABEL[dec]}: target position")
        h = g[g.decoder == "nnls_simplex"].sort_values("noise_ratio")
        ax.plot(h.noise_ratio, h.fano_set, "k--", lw=1, label="Fano upper limit (set, P_e=0.5)")
        ax.plot(h.noise_ratio, h.ml_ach_set, "k:", lw=1, label="ML union-bound achievability (set, P_e=0.5)")
        ax.axhline(paper_nstar(d), color="r", lw=0.8, ls="-.", label="paper Cor. 1")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("noise sd / codebook entry sd")
        ax.set_title(f"Gaussian codebook, d={d}, M=256", fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("N* (50%)")
    np.atleast_1d(axes)[-1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "noise_floor.png"), dpi=150)
    plt.close(fig)
    return out


def analyse_mlp():
    fs = [f for f in os.listdir(RES) if f.startswith("mlp_") and f.endswith(".csv") and f != "mlp_summary.csv"]
    if not fs:
        return None
    df = pd.concat([pd.read_csv(os.path.join(RES, f)).assign(plan=f[4:-4]) for f in fs])
    df.to_csv(os.path.join(RES, "mlp_summary.csv"), index=False)
    alg = load_algorithmic()
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharey=True, sharex=True)
    for i, M in enumerate([64, 256]):
        for j, d in enumerate([32, 64, 128]):
            ax = axes[i, j]
            g = df[(df.d == d) & (df.M == M) & (df.plan.isin(["gauss", "hash"]))]  # seed-0 grid only
            for (kind, model), h in g.groupby(["kind", "model"]):
                h = h.sort_values("N")
                lab = {"support": "MLP(z) -> set", "goalcond": "MLP(z, goal) -> position",
                       "goalblind": "MLP(z) -> position (goal-blind)", "perobject": "per-object scorer (sees c_j)"}[model]
                col = {"support": "C0", "goalcond": "C1", "goalblind": "C3", "perobject": "C2"}[model]
                ls = "-" if kind == "gaussian" else "--"
                ax.plot(h.N, h.acc, marker="o" if kind == "gaussian" else "x", ms=3, color=col, ls=ls,
                        label=f"{lab} [{kind}]")
                if model == "support":
                    ax.plot(h.N, h.acc_pos_from_support, ls=":", lw=1, color="C4" if kind == "gaussian" else "C5",
                            label=f"position via MLP set [{kind}]")
            a = alg[(alg.kind == "gaussian") & (alg.d == d) & (alg.M == M) & (alg.decoder == "nnls_simplex")]
            if not a.empty:
                Ns, arrs = full_curve(a, M)
                ax.plot(Ns, [x.mean() for x in arrs], color="k", lw=1.2, label="NNLS+sum on z [gaussian]")
            a = alg[(alg.kind == "gaussian") & (alg.d == d) & (alg.M == M) & (alg.decoder == "mf")]
            if not a.empty:
                Ns, arrs = full_curve(a, M)
                ax.plot(Ns, [x.mean() for x in arrs], color="grey", lw=1.2, label="matched filter on z [gaussian]")
            Ns = np.array([2, 4, 8, 16, 32, 48])
            ax.plot(Ns, 1 / Ns, color="grey", ls="--", lw=0.8, label="1/N (goal-blind ceiling)")
            ax.set_xscale("log", base=2)
            ax.set_xlim(1.8, 70)
            ax.set_title(f"d={d}, M={M}", fontsize=9)
            if i == 1:
                ax.set_xlabel("N")
            if j == 0:
                ax.set_ylabel("accuracy")
    handles, labels = [], []
    for ax in axes.ravel():
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, fontsize=6.5, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(FIG, "mlp_decoders.png"), dpi=150)
    plt.close(fig)
    return df


def mf_theory(ns):
    """Compare measured matched-filter N* with (i) the Rademacher bound of
    Thm 7.1 (largest N with M exp(-d/(8N)) <= 1/2), which is a theorem only
    for the Rademacher rows (column thm71_applies), and (ii) the
    Gaussian-approximation heuristic d = 2N(sqrt(log(M-N)) + sqrt(log N))^2."""
    rows = []
    for (kind, d, M), g in ns[(ns.decoder.isin(["mf", "mf_c"])) & (ns.tau == 0.5)].groupby(["kind", "d", "M"]):
        g = g[g.decoder == ("mf_c" if kind.startswith("hash") else "mf")]
        if g.empty:
            continue
        rig = d / (8 * np.log(2 * M))
        heur = max([N for N in range(1, M) if 2 * N * (np.sqrt(np.log(M - N)) + np.sqrt(np.log(max(N, 1)))) ** 2 <= d] or [1])
        rows.append(dict(kind=kind, d=d, M=M, measured=float(g.nstar.iloc[0]), thm71_bound=rig,
                         thm71_applies=(kind == "rademacher"), heuristic=heur))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "mf_theory.csv"), index=False, float_format="%.2f")
    return out


def main():
    df, ns = analyse_algorithmic()
    print(mf_theory(ns).round(2).to_string())
    fits = fit_scaling(ns)
    for kind in ["gaussian", "rademacher", "hash"]:
        for M in [64, 256, 1024]:
            plot_success_curves(df, kind, M)
        for tau in (0.5, 0.9):
            plot_nstar(ns, kind, tau)
    for tau in (0.5, 0.9):
        plot_collapse(ns, tau)
    plot_centering(ns)
    noise = analyse_noise()
    mlp = analyse_mlp()
    pd.set_option("display.width", 200)
    print("paper N* (Cor.1):", {d: round(paper_nstar(d), 2) for d in [16, 32, 64, 128, 256]})
    print(fits.to_string())
    piv = ns[ns.tau == 0.5].pivot_table(index=["kind", "decoder", "M"], columns="d", values="nstar")
    print(piv.round(1).to_string())
    if noise is not None:
        print(noise.round(2).to_string())
    if mlp is not None:
        print(mlp.to_string())


if __name__ == "__main__":
    main()
