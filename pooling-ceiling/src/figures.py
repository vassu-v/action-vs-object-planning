"""Builds every figure, table and numeric macro in the paper from data/*.csv. Nothing is typed by hand."""
import os, sys, json, math, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t as tq           # Student-t 95% intervals over seeds
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import theory as th
D = H+"/../data/"; F = H+"/../figs/"; P = H+"/../paper/"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif", "mathtext.fontset": "cm",
    "legend.frameon": False, "axes.titlesize": 8, "pdf.fonttype": 42, "lines.linewidth": 1.3, "lines.markersize": 3.5})
C = dict(lin="#0072B2", joint="#D55E00", mlp="#999999", slot="#009E73", slot2="#66C2A5", add="#CC79A7", mx="#E69F00", bound="#000000")
M = {}
def ci(x): x = np.asarray(x, float); return tq.ppf(.975, len(x)-1)*x.std(ddof=1)/len(x)**.5 if len(x) > 1 else 0
def cross(N, a, lvl):                       # log-interpolated N at which accuracy first falls below lvl
    for i in range(1, len(N)):
        if a[i] < lvl <= a[i-1]: return math.exp(np.interp(-lvl, [-a[i-1], -a[i]], [math.log(N[i-1]), math.log(N[i])]))
    return float("nan")

q = pd.read_csv(D+"codes_vn.csv").groupby("N")[["mf", "amp"]].mean(); M.update({"VNmf"+w: f"{100*q.mf[n]:.0f}" for n, w in ((22, "a"), (36, "b"))} | {"VNamp"+w: f"{100*q.amp[n]:.0f}" for n, w in ((22, "a"), (36, "b"), (40, "c"))})
n70f = lambda d, rho, V=16, a=.7: d*np.log1p(rho)/2/(np.log(V)+a*np.log(a)+(1-a)*np.log(1-a)-(1-a)*np.log(V-1))   # largest N at which the converse allows accuracy a
# ---------- Fig 1: codes
A = pd.read_csv(D+"codes.csv"); g = A.groupby(["d", "V", "rho", "N"])[["mf", "amp", "mf_theory", "fano"]].mean().reset_index()
M["MFrms"] = f"{((g.mf-g.mf_theory)**2).mean()**.5:.3f}"; M["MFmax"] = f"{(g.mf-g.mf_theory).abs().max():.3f}"; M["CodesCells"] = len(g)
B = pd.read_csv(D+"codes_ml.csv").groupby(["d", "V", "rho", "N"]).mean().reset_index()
M["MLcells"] = len(B); M["MLviol"] = f"{(B.ml-B.fano).max():.3f}"; M["AMPviol"] = f"{(g.amp-g.fano).max():.3f}"; M["MLnoiselessMin"] = f"{100*B[np.isinf(B.rho)].ml.min():.0f}"
fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.5))
for d, mk in zip((256, 1024), "sD"):
    q = g[(g.V == 16) & (g.rho == 100) & (g.d == d)]; nl = th.n_lin(d, 16, 100)
    ax[0].plot(q.N/nl, q.mf, mk, color=C["lin"], mfc="none", label=f"matched filter, $d={d}$"); ax[0].plot(q.N/nl, q.amp, mk+"-", color=C["joint"], lw=.8, label=f"AMP, $d={d}$")
xs = np.geomspace(.1, 8, 80); ax[0].plot(xs, [th.mf_accuracy(256, x*th.n_lin(256, 16, 100), 16, 100) for x in xs], "-", color=C["lin"], lw=1)
LM = pd.read_csv(D+"lmmse.csv"); q = LM[(LM.V == 16) & (LM.d == 256)]; ax[0].plot(q.f, q.lmmse, "x-", color=C["slot"], lw=.8, label="LMMSE, $d=256$")
ax[0].axvline(1, color="k", lw=.6, ls=":"); ax[0].axvline(th.n_ch(1, 16, 100)/th.n_lin(1, 16, 100), color="k", lw=.8, ls="--")
ax[0].set_xscale("log"); ax[0].set(xlabel=r"objects $N/N_{\rm mf}$", ylabel="grounding accuracy", ylim=(0, 1.03), title=r"(a) Same state, three decoders"); ax[0].legend(fontsize=5.3, loc="lower left", handlelength=1.2, labelspacing=.2, borderaxespad=0); ax[0].set_xlim(.04, 9)
for n, c in (("mf", C["lin"]), ("amp", C["joint"])):
    for V, mk in zip((16,), "o"):
        z = [(d, cross(q.N.values, q[n].values, .7)) for d, q in g[(g.V == V) & (g.rho == 100)].groupby("d")]
        ax[1].plot(*zip(*z), mk+"-", color=c, lw=.8, mfc="none" if n == "mf" else c, label="matched filter" if n == "mf" else "AMP")
ds = np.array([16, 1024]); ax[1].plot(ds, [n70f(d, 100) for d in ds], "k--", lw=.8, label="information ceiling")
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set(xlabel="state width $d$", ylabel=r"$N$ at 70% accuracy", title="(b) Linear in $d$ ($V=16$)"); ax[1].legend(fontsize=5.8, labelspacing=.25, loc="upper left"); ax[1].set_ylim(1.5, 4000)
r = np.geomspace(.1, 1e4, 60); ax[2].plot(r, (1+1/r)*np.log1p(r), "k--", lw=1, label=r"$N_{\rm info}/N_{\rm mf}$")
for V, mk in zip((4, 16, 64), "^os"):
    e = []
    for rho in (1, 10, 100):
        R = [cross(q.N.values, q.amp.values, .7)/cross(q.N.values, q.mf.values, .7) for d, q in g[(g.V == V) & (g.rho == rho) & (g.d >= 128)].groupby("d")]; e.append(np.nanmean(R))
    ax[2].plot((1, 10, 100), e, mk+"-", color=C["joint"], lw=.8, label=f"AMP / matched filter, $V={V}$"); M[f"GapV{ {4:'four',16:'sixteen',64:'sixtyfour'}[V]}"] = f"{e[-1]:.1f}"
K_ = pd.read_csv(D+"sic.csv"); K_ = K_[K_.d == 512]
z = [(rho, cross(q.N.values, q.sic.values, .7)/(th.n_lin(512, 16, rho)*cross(g[(g.V==16)&(g.rho==100)&(g.d==512)].N.values, g[(g.V==16)&(g.rho==100)&(g.d==512)].mf.values, .7)/th.n_lin(512, 16, 100))) for rho, q in K_.groupby("rho")]
ax[2].plot(*zip(*z), "D-", color=C["slot"], lw=.8, label="graded norms + cancellation"); M["SICgainLo"], M["SICgainHi"] = f"{z[0][1]:.1f}", f"{z[-1][1]:.1f}"
SE = pd.read_csv(D+"se.csv").set_index("V"); M["SEfour"], M["SEsixteen"], M["SEbig"] = (f"{SE.amp[v]:.1f}" for v in (4, 16, 1024))
nb = th.n_lin(8192, 16, 100.); M["MFatN"] = f"{100*th.mf_accuracy(8192, round(nb), 16, 100.):.0f}"; M["MFninetyfive"] = f"{next(f for f in np.arange(1, .1, -.01) if th.mf_accuracy(8192, round(f*nb), 16, 100.) >= .95):.1f}"
rr = np.random.default_rng(1); M["EmaxSixteen"] = f"{np.mean([np.bincount(rr.integers(16, size=16), minlength=16).max()/16 for _ in range(20000)]):.2f}"
M["NGAP"] = f"{1.01*np.log(101):.1f}"; q = LM[(LM.V == 16) & (LM.d == 256) & (LM.f == 1)].iloc[0]; M["LMmf"], M["LMl"], M["LMa"] = (f"{100*q[c]:.0f}" for c in ("mf", "lmmse", "amp"))
q = LM[(LM.V == 64) & (LM.d == 256) & (LM.f == 1)].iloc[0]; M["LMmfb"], M["LMlb"] = (f"{100*q[c]:.0f}" for c in ("mf", "lmmse"))
ax[2].set_xscale("log"); ax[2].set(xlabel=r"state SNR $\rho$", ylabel="capacity ratio", title="(c) Gain over matched filter", ylim=(0, 16)); ax[2].legend(fontsize=5.8, loc="upper left")
fig.tight_layout(w_pad=1); fig.savefig(F+"codes.pdf"); plt.close(fig)
q = g[(g.d == 128) & (g.V == 16) & np.isinf(g.rho)]; q2 = q[q.N == 46]
if len(q2): M["ExMF"], M["ExAMP"] = f"{100*q2.mf.iloc[0]:.0f}", f"{100*q2.amp.iloc[0]:.0f}"

# ---------- Fig 2: trained
if os.path.exists(D+"trained.csv"):
    T = pd.read_csv(D+"trained.csv"); sa = D+"trained_sa.csv"
    if os.path.exists(sa): T = pd.concat([T, pd.read_csv(sa)])
    lab = dict(pool_linear=("pooled, linear readout", C["lin"], "o-"), pool_mlp=("pooled, MLP readout", C["mlp"], "x-"), pool_iter=("pooled, iterative readout", C["joint"], "s-"),
        add_mlp=("pooled, additive code", C["add"], "v-"), max_mlp=("max-pooled, MLP", C["mx"], "<-"), slots4=("4 slots, given routing", C["slot2"], "d-"), slots16=("16 slots, given routing", C["slot"], "D-"))
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 3.0)); S_ = T[(T.D == 64) & (T.rho == 100)]
    def line(a, ar, lb=None, **k):
        q = S_[S_.arch == ar].groupby("N").acc.agg(["mean", ci]).reset_index(); 
        if len(q): a.errorbar(q.N, q["mean"], q.ci, fmt=lab[ar][2], color=lab[ar][1], label=lb or lab[ar][0], lw=1, elinewidth=.6, **k)
    Ns = np.arange(1, 49)
    for ar in ("pool_iter", "pool_linear", "pool_mlp"): line(ax[0], ar)
    if os.path.exists(D+"frozen.csv"): q = pd.read_csv(D+"frozen.csv"); q = q[(q.D == 64) & (q.model == "frozen_iter")].groupby("N").acc.mean(); ax[0].plot(q.index, q.values, "s", ms=5.5, mfc="none", color=C["joint"], label="iterative, encoder frozen")
    ax[0].plot(Ns, [th.mf_accuracy(64, n, 16, 100) for n in Ns], ":", color=C["lin"], label="matched filter, eq. (6)"); ax[0].plot(Ns, [th.fano_accuracy(64, n, 16, 100) for n in Ns], "k--", lw=.8, label="information ceiling")
    for ar in ("slots16", "slots4", "pool_linear"): line(ax[1], ar)
    ax[1].plot(Ns, [th.fano_accuracy(64, n, 16, 100) for n in Ns], "k--", lw=.8)
    if (S_.arch == "sa16").any():
        for ar, lb, ls in (("sa4", "Slot Attention, 4 slots", ":"), ("sa16", "Slot Attention, 16 slots", "-"), ("saw16", r"Slot Attention, 16 slots, $16\times$ width", "--")):
            q = S_[S_.arch == ar].groupby("N").acc.mean(); ax[1].plot(q.index, q.values, ls, color="#56B4E9", marker=".", label=lb, lw=1)
    rg = np.random.default_rng(0); em = [np.mean([np.bincount(rg.integers(16, size=n), minlength=16).max()/n for _ in range(4000)]) for n in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48)]
    for ar in ("add_mlp", "max_mlp"): line(ax[2], ar)
    ax[2].plot((1, 2, 4, 6, 8, 12, 16, 24, 32, 48), em, "k--", lw=.8, label="binding cap"); ax[2].axhline(1/16, color="k", lw=.5, ls=":")
    for a, t in zip(ax, ("(a) Pooled state", "(b) Slots at equal total width", "(c) Other pooling codes")):
        a.set_xscale("log", base=2); a.set(xlabel="objects $N$", ylim=(0, 1.04), title=t); a.legend(fontsize=6, labelspacing=.25, loc="upper center", bbox_to_anchor=(.45, -.3))
    ax[0].set_ylabel("grounding accuracy"); fig.tight_layout(w_pad=1); fig.savefig(F+"trained.pdf"); plt.close(fig)
    rows = []
    for (ar, dd, rho), q in T.groupby(["arch", "D", "rho"]):
        cs = [cross(z.sort_values("N").N.values, z.sort_values("N").acc.values, .7) for _, z in q.groupby("seed")]; rows.append(dict(arch=ar, D=dd, rho=rho, N70=np.nanmean(cs), lo=np.nanmin(cs), hi=np.nanmax(cs), n=len(cs)))
    R = pd.DataFrame(rows); R.to_csv(D+"trained_N70.csv", index=False); pv = R.pivot_table(index="arch", columns=["rho", "D"], values="N70")
    CT = pd.read_csv(D+"controls.csv"); n70 = lambda ar, dd, lr=.01: [cross(z.N.values, z.acc.values, .7) for _, z in CT[(CT.arch == ar) & (CT.D == dd) & (CT.lr == lr)].groupby("seed")]
    for ar in ("iter_noN", "iterA", "slotiter4", "slotiter16", "slotiterA16"):
        for dd, w in ((64, "a"), (128, "b")): pv.loc[ar, (100., dd)] = 99. if CT[(CT.arch == ar) & (CT.D == dd) & (CT.N == 48)].acc.mean() >= .7 else np.mean(n70(ar, dd)); M[{"iter_noN": "NoN", "slotiter4": "SlItF", "slotiter16": "SlItS", "iterA": "ItA", "slotiterA16": "SlA"}[ar]+w] = f"{np.mean(n70(ar, dd)):.1f}"
    for ar, dd, n in (("slotiter16", 64, 32), ("slotiter16", 128, 16), ("slotiter16", 128, 32), ("slotiter16", 64, 16)): M["SI"+{64: "a", 128: "b"}[dd]+{16: "sixteen", 32: "thirtytwo"}[n]] = f"{100*CT[(CT.arch==ar)&(CT.D==dd)&(CT.N==n)&(CT.lr==.01)].acc.mean():.0f}"
    for ar, n in (("iterA", "IA"), ("slotiterA16", "SA")): M[n+"end"] = f"{100*CT[(CT.arch==ar)&(CT.D==128)&(CT.N==48)].acc.mean():.0f}"; M[n+"mid"] = f"{100*CT[(CT.arch==ar)&(CT.D==64)&(CT.N==24)].acc.mean():.0f}"
    lrn = dict(pool_mlp="Mlp", pool_linear="Lin", pool_iter="Iter")
    for ar, n in lrn.items():
        v = [n70(ar, 64, l_)[0] for l_ in sorted(CT[CT.arch == ar].lr.unique())]; M["Lr"+n] = ", ".join(f"{x:.1f}" for x in v)
    M["NsF"], M["NsI"] = (f"{pv.loc[a_, (100., 32)]:.1f}" for a_ in ("slots4", "pool_iter")); M["Plat"] = f"{100*T[(T.arch=='slots16')&(T.D==32)&(T.rho==100)&(T.N<=16)].acc.mean():.0f}"
    M["SeedSpread"] = f"{((R.hi-R.lo)/2/R.N70)[~R.arch.str.startswith('sa')].max()*100:.0f}"; M["SeedSpreadSA"] = f"{((R.hi-R.lo)/2/R.N70)[R.arch.str.startswith('sa')].max()*100:.0f}"
    lab |= dict(iter_noN=("pooled, iterative, not told $N$",), iterA=("pooled, iterative, told the set $A$",), slotiterA16=("16 slots, iterative, told the set",), slotiter4=("4 slots, given routing, iterative",), slotiter16=("16 slots, given routing, iterative",), sa4=("Slot Attention, 4 slots",), sa16=("Slot Attention, 16 slots",))
    lab["slots4"], lab["slots16"] = ("4 slots, given routing, linear",)+lab["slots4"][1:], ("16 slots, given routing, linear",)+lab["slots16"][1:]
    order = [a for a in ("pool_linear", "pool_mlp", "pool_iter", "iter_noN", "iterA", "slots4", "slotiter4", "slots16", "slotiter16", "slotiterA16", "sa4", "sa16", "max_mlp", "add_mlp") if a in pv.index]
    with open(P+"tab_trained.tex", "w") as f:
        cols = [(r_, d_) for r_ in (10., 100.) for d_ in (32, 64, 128)]
        f.write("\\begin{tabular}{l"+"r"*6+"}\\toprule & \\multicolumn{3}{c}{$\\rho=10$} & \\multicolumn{3}{c}{$\\rho=100$}\\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-7} Model & $D{=}32$ & 64 & 128 & 32 & 64 & 128\\\\\\midrule\n")
        for a in order: f.write(lab[a][0]+" & "+" & ".join("--" if c not in pv.columns or np.isnan(pv.loc[a, c]) else "$>48$" if pv.loc[a, c] > 48 else f"{pv.loc[a, c]:.1f}" for c in cols)+"\\\\\n")
        f.write("\\midrule $\\Nlin$ (random codes) & "+" & ".join(f"{th.n_lin(d_, 16, r_):.1f}" for r_, d_ in cols)+"\\\\\nceiling (Thm.~\\ref{thm:converse}) at 70\\% & "+" & ".join(f"{n70f(d_, r_):.1f}" for r_, d_ in cols)+"\\\\\\bottomrule\\end{tabular}\n")
    e = pv.loc["pool_iter"]/pv.loc["pool_linear"]; e = e[[c for c in e.index if c[0] == 100. and c[1] in (32, 64, 128)]]; M["IterGainMin"], M["IterGainMax"] = f"{np.nanmin(e):.1f}", f"{np.nanmax(e):.1f}"
    for a_ in ("pool_linear", "pool_iter", "slots16"): M["Nsev"+a_.replace("_", "").replace("16", "")] = f"{pv.loc[a_, (100., 128)]:.0f}"
    z = T.copy(); z.loc[z.arch == "saw16", "D"] *= 16; z["fano"] = [th.fano_accuracy(a_, b_, 16, c_) for a_, b_, c_ in zip(z.D, z.N, z.rho)]; M["TrainViol"] = f"{(z.acc-z.fano).max():.3f}"; M["TrainRuns"] = len(T.groupby(["arch", "D", "rho", "seed"]))
    for ar, nm in (("pool_linear", "Lin"), ("pool_iter", "Iter"), ("pool_mlp", "Mlp"), ("slots16", "SlotS"), ("slots4", "SlotF"), ("sa4", "SAf"), ("sa16", "SAs"), ("saw16", "SAw"), ("max_mlp", "Max"), ("add_mlp", "Add")):
        for n, w in ((2, "two"), (8, "eight"), (12, "twelve"), (16, "sixteen"), (24, "twentyfour"), (32, "thirtytwo")):
            q = S_[(S_.arch == ar) & (S_.N == n)].acc
            if len(q): M[f"T{nm}{w}"] = f"{100*q.mean():.0f}"
            q = T[(T.D == 128) & (T.rho == 100) & (T.arch == ar) & (T.N == n)].acc
            if len(q): M[f"TW{nm}{w}"] = f"{100*q.mean():.0f}"

# ---------- Fig 3: repair + agent
def have(f): return os.path.exists(D+f)
if have("repair.csv") and have("agent.csv"):
    R = pd.read_csv(D+"repair.csv"); G = pd.read_csv(D+"agent.csv"); fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.15))
    cs = ["released interface", "+file name from goal", "+goal to argument net", "both"]; s = R.groupby(["cond", "seed"]).success.mean().unstack()
    AB = pd.read_csv(D+"repair_ablate.csv"); ab = AB.groupby(["hard", "cond", "seed"]).success.mean().unstack(); s.loc["blind"] = ab.loc[(0, "state removed")]
    CO = pd.read_csv(D+"repair_counts.csv").groupby(["hard", "cond", "seed"]).success.mean().unstack(); s.loc["dirs"] = CO.loc[(0, "files per directory")]; cs += ["blind", "dirs"]
    for h_, w in ((0, "e"), (1, "h")): M["CtN"+w], M["CtD"+w] = (f"{100*CO.loc[(h_, c_)].mean():.0f}" for c_ in ("file count only", "files per directory"))
    for h_, w in ((0, "e"), (1, "h")):
        k_, r_ = ab.loc[(h_, "state kept")], ab.loc[(h_, "state removed")]; M["AbKept"+w], M["AbBlind"+w], M["AbDiff"+w], M["AbDiffCI"+w] = (f"{100*x:.0f}" for x in (k_.mean(), r_.mean(), (k_-r_).mean(), ci(k_-r_)))
    z_ = AB[(AB.hard == 0) & (AB.cond == "state removed")].groupby("task").success.mean(); M.update({"AbT"+t: f"{100*v:.0f}" for t, v in z_.items()}); M["AbNh"] = f"{AB[AB.hard == 1].N.mean():.0f}"
    ax[0].barh(range(6), [100*s.loc[c].mean() for c in cs], xerr=[100*ci(s.loc[c]) for c in cs], color=["#999999", "#999999", "#999999", C["joint"], "#56B4E9", "#56B4E9"], height=.6, error_kw=dict(lw=.7))
    ax[0].set_yticks(range(6), ["no repair", "+ file name", "+ goal input", "both", "no state", "dir. counts"]); ax[0].invert_yaxis(); ax[0].set(xlabel="task success (%)", title="(a) Interface repairs", xlim=(0, 100))
    for c, n in zip(cs, ("Rel", "Name", "Goal", "Both", "Blind")): M["Rep"+n] = f"{100*s.loc[c].mean():.0f}"; M["Rep"+n+"CI"] = f"{100*ci(s.loc[c]):.0f}"
    pt = R[R.cond == "both"].groupby("task").success.mean(); M["RepN"] = f"{R.N.mean():.0f}"
    for t, v in pt.items(): M["RepT"+t] = f"{100*v:.0f}"
    lb = dict(pool_linear=("linear", C["lin"], "o"), pool_iter=("iterative", C["joint"], "s"), slots16=("16 slots", C["slot"], "D"), add_mlp=("additive code", C["add"], "v"))
    for ar, (l, c, mk) in lb.items():
        q = G[G.arch == ar].groupby("N")[["plan", "ground", "success"]].mean()
        ax[1].plot(q.index, q.plan, mk+":", color=c, mfc="none", lw=.8); ax[1].plot(q.index, q.ground, mk+"-", color=c, label=l, lw=1); ax[2].plot(q.index, q.success, mk+"-", color=c, label=l, lw=1)
        for n, w in ((2, "two"), (8, "eight"), (12, "twelve"), (16, "sixteen"), (24, "twentyfour"), (32, "thirtytwo"), (48, "fortyeight")): 
            for m_ in ("plan", "ground", "success"): M[f"A{ar.replace('_','').replace('16','')}{m_}{w}"] = f"{100*q.loc[n, m_]:.0f}"
    MR = G.groupby("N").move_rate.mean(); mr = G.groupby(["arch", "N"]).move_rate.mean(); M["MRlo"], M["MRhi"] = f"{100*mr.min():.0f}", f"{100*mr.max():.0f}"; M.update({"MR"+w: f"{100*MR[n]:.0f}" for n, w in ((2, "two"), (8, "eight"), (16, "sixteen"), (48, "fortyeight"))}); PB = G.groupby(["arch", "N"]).plan_bal0.mean(); M["PlanBalMin"] = f"{100*PB.min():.0f}"
    ax[1].plot(MR.index, MR.values, "k--", lw=.8, label="always move")
    M["PlanMin"] = f"{100*G.groupby(['arch','N']).plan.mean().min():.0f}"
    ax[1].set(title="(b) Plan (dotted), ground (solid)", ylabel="step accuracy"); ax[2].set(title="(c) Closed-loop task success", ylabel="success"); 
    for a in ax[1:]: a.set_xscale("log", base=2); a.set(xlabel="objects $N$", ylim=(0, 1.04))
    fig.tight_layout(w_pad=1); fig.legend(*ax[2].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(.66, -.05)); fig.savefig(F+"agent.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig 4: words
if have("words.csv"):
    W = pd.read_csv(D+"words.csv"); W = W[W.rho == 100]; fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.15)); sty = dict(raw=C["add"], whitened=C["slot"], gaussian=C["lin"])
    for a, gr in zip(ax, ("siblings", "random")):
        for e, c in sty.items():
            q = W[(W.D == 128) & (W.groups == gr) & (W.emb == e)].groupby("N")[["mf", "amp"]].mean()
            a.plot(q.index, q.mf, "o--", color=c, lw=.8, mfc="none", label=e+", matched"); a.plot(q.index, q.amp, "s-", color=c, lw=1, label=e+", AMP")
        a.set_xscale("log", base=2); a.set(xlabel="objects $N$", ylim=(0, 1.04), title="(a) Categories of similar words" if gr == "siblings" else "(b) Categories of random words")
    ax[0].legend(fontsize=5, loc="lower left"); ax[0].set_ylabel("accuracy, $D=128$")
    for e, c in sty.items():
        for n, st in (("mf", "o--"), ("amp", "s-")):
            z = [(d, cross(q.index.values, q[n].values, .7)) for d, q in ((d, w.groupby("N")[["mf", "amp"]].mean()) for d, w in W[(W.groups == "siblings") & (W.emb == e)].groupby("D"))]
            ax[2].plot(*zip(*z), st, color=c, lw=1, mfc="none" if n == "mf" else c)
            for (d, v), w_ in zip(z, ("a", "b", "c", "d")): M[f"W{e}{n}{w_}"] = f"{v:.1f}"
    ax[2].plot([32, 64, 128, 300], [th.n_lin(d, 16, 100) for d in (32, 64, 128, 300)], "k:", lw=.8, label=r"$N_{\rm mf}$"); ax[2].legend(fontsize=5.5, loc="upper left")
    ax[2].set_xscale("log", base=2); ax[2].set_yscale("log"); ax[2].set(xlabel="dimension kept", ylabel="$N$ at 70% accuracy", title="(c) Similar words")
    M["Wcount"] = "10{,}079";   # from exp_words.py
    L = [1-float(M[f"Wwhitened{n}{w}"])/float(M[f"Wgaussian{n}{w}"]) for n in ("mf", "amp") for w in "abcd"]; M["WlossLo"], M["WlossHi"] = f"{100*min(L):.0f}", f"{100*max(L):.0f}"
    M["WrawLossD"], M["WrawLossC"] = (f"{100*(1-float(M['Wrawmf'+w])/float(M['Wwhitenedmf'+w])):.0f}" for w in "dc")
    M["WPR"] = f"{W[(W.emb=='raw')&(W.D==300)].pr.mean():.0f}"
    fig.tight_layout(w_pad=1); fig.savefig(F+"words.pdf"); plt.close(fig)

if have("frozen.csv"):
    Z = pd.read_csv(D+"frozen.csv")
    for d_, w in ((64, "a"), (128, "b")):
        for m_, n_ in (("frozen_linear", "Lin"), ("frozen_iter", "Iter"), ("frozen_iter_noN", "NoN")):
            q = [cross(z.N.values, z.acc.values, .7) for _, z in Z[(Z.D == d_) & (Z.model == m_)].groupby("seed")]; M[f"Fz{n_}{w}"] = f"{np.mean(q):.1f}"

# ---------- audit tables
if have("audit.json"):
    J = json.load(open(D+"audit.json")); 
    with open(P+"tab_nstar.tex", "w") as f:
        f.write("\\begin{tabular}{l"+"r"*8+"}\\toprule $d$ & "+" & ".join(str(q["d"]) for q in J["nstar"])+"\\\\\\midrule published $N^*$ & "+" & ".join(str(q["published"]) for q in J["nstar"])+"\\\\ solution of the published equation & "+" & ".join(f"{q['solved']:.1f}" for q in J["nstar"])+"\\\\\\bottomrule\\end{tabular}\n")
    E = pd.DataFrame(J["rerun"]); tk = ["log", "summary", "refactor", "deploy", "config", "test", "archive"]; reach = {(q["env"], q["task"]): q["reachable"] for q in J["reach"]}
    with open(P+"tab_audit.tex", "w") as f:
        f.write("\\begin{tabular}{lll"+"r"*7+"}\\toprule Env. & Training data & Var. & "+" & ".join(tk)+"\\\\\\midrule\n")
        for en in ("standard", "dense"):
            f.write(f"{en} & \\multicolumn{{2}}{{l}}{{\\emph{{solvable by B?}}}} & "+" & ".join("yes" if reach[en, t] else "\\textbf{no}" for t in tk)+"\\\\\n")
            for cf, l in (("std100", "100 std"), ("std300", "300 std"), ("std500", "500 std"), ("std700", "700 std"), ("mixed300", "100 std + 200 dense")):
                for v in "AB":
                    q = E[(E.env == en) & (E.config == cf) & (E.variant == v)].groupby("task").success.mean(); f.write(f"{en} & {l} & {v} & "+" & ".join(f"{100*q[t]:.0f}" for t in tk)+"\\\\\n")
            if en == "standard": f.write("\\midrule\n")
        f.write("\\bottomrule\\end{tabular}\n")
    M["AuditSeeds"] = E.seed.nunique()
    for cf, n in (("std100", "a"), ("std300", "b"), ("std500", "c"), ("std700", "d"), ("mixed300", "m")):
        for en, e2 in (("standard", "S"), ("dense", "D")):
            for t in ("archive", "log"): M[f"Au{t}{e2}{n}"] = f"{100*E[(E.env==en)&(E.config==cf)&(E.variant=='B')&(E.task==t)].success.mean():.0f}"
M = {k: v for k, v in M.items() if v != "nan"}
with open(P+"numbers.tex", "w") as f:
    for k, v in M.items(): f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
print(len(M), "macros"); print({k: v for k, v in M.items() if not k.startswith(("T", "A", "W"))})
