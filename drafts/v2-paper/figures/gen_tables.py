#!/usr/bin/env python3
"""Write the named-world LaTeX tables from stored results (no numbers typed by hand).
Inputs: experiments/fs/round3/summary.json (experiments/fs/round3/analyze.py) and
drafts/v2-paper/figures/extra_rows.json (drafts/v2-paper/figures/extra_rows.py).
Outputs: drafts/v2-paper/tab_main.tex, paper/tab_named.tex, paper/tab_perN.tex.
Run from the repository root:  python drafts/v2-paper/figures/gen_tables.py
"""
import json, math, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PAPER = os.path.join(ROOT, "drafts", "v2-paper")
S = json.load(open(os.path.join(ROOT, "experiments", "fs", "round3", "summary.json")))
X = json.load(open(os.path.join(PAPER, "figures", "extra_rows.json")))
R = {(r["method"], r["d"]): r for r in S["rows"]}
for r in X["rows"]:
    R[(r["method"], r["d"])] = r
SL = {r["method"]: r for r in S["slopes"]}


def ok(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def fmt(r, pm=True):
    if r is None:
        return "--"
    m = f"{r['pk']:.3f}".replace("-", "$-$")
    if pm and ok(r.get("lo")):
        return f"{m}$\\pm${(r['hi'] - r['lo']) / 2:.3f}"
    return m + ("$^\\dagger$" if r["n"] == 1 else "")


def nseeds(key, ds):
    """Largest seed count over the row; one-seed cells carry a dagger in the cell itself."""
    return str(max(R[(key, d)]["n"] for d in ds if (key, d) in R))


def slope(key):
    r = SL.get(key)
    if r is None or not ok(r.get("lo")):
        return "--"
    return f"{r['s']:+.3f}".replace("-", "$-$") + f"$\\pm${(r['hi'] - r['lo']) / 2:.3f}"


# ---- Table 1 (main text): d = 128, 256, 512, 20k episodes unless stated -------------------
MAIN = [
    ("\\multicolumn{6}{l}{\\emph{Explicit decoders (know the dictionary)}}", None),
    ("OMP, knows $N$", "OMP (dict + N)"),
    ("OMP, infers $N$", "OMP (dict, no N)"),
    ("\\multicolumn{6}{l}{\\emph{Learned set decoder, then a fixed rank step}}", None),
    ("width 512, $N$ given", "set dec. h512 b20k + fixed rank, N given"),
    ("width 512, $N$ inferred", "set dec. h512 b20k + fixed rank, N inferred"),
    ("width 256, $N$ given", "set dec. h256 b20k + fixed rank, N given"),
    ("\\multicolumn{6}{l}{\\emph{Set decoder, then a learned rank head (output: position)}}", None),
    ("two-stage", "set dec. h512 + learned rank, two-stage b20k, mask mN"),
    ("rank head trained on true sets", "learned rank trained on true set, input = decoded set b20k, mask mN"),
    ("end to end", "set dec. + learned rank, end-to-end (CE+BCE) b20k, mask mN"),
    ("rank head alone, on the true set (no $z$)", "learned rank trained on true set, input = true set b20k, mask mN"),
    ("\\multicolumn{6}{l}{\\emph{Slot heads (output: position)}}", None),
    ("width 256", "slot head h256 b20k, mask mN"),
    ("width 512", "slot head h512 b20k, mask mN"),
    ("width 512, plus 640-label set loss", "slot head h512 + aux set loss b20k, mask mN"),
    ("\\multicolumn{6}{l}{\\emph{Pointer heads (output: object; 3000 episodes)}}", None),
    ("query from $z$", "pointer, pooled-only query (ptr_p)"),
    ("constant learned query", "pointer, constant query only (ptr_g)"),
]
out = []
for lab, key in MAIN:
    if key is None:
        out.append(lab + "\\\\")
        continue
    ds = (128, 256, 512)
    cells = " & ".join(fmt(R.get((key, d))) for d in ds)
    out.append(f"\\quad {lab} & {nseeds(key, ds)} & {cells} & {slope(key)}\\\\")
open(os.path.join(PAPER, "tab_main.tex"), "w").write("\n".join(out) + "\n")

# ---- Appendix table: every readout, d = 32 .. 512 ----------------------------------------
FULL = [
    ("OMP, knows $N$", "OMP (dict + N)"),
    ("OMP, infers $N$", "OMP (dict, no N)"),
    ("set decoder w512 + fixed rank, $N$ given, 20k, run 1", "set dec. h512 20k + fixed rank, N given [r2]"),
    ("set decoder w512 + fixed rank, $N$ given, 20k, run 2", "set dec. h512 b20k + fixed rank, N given"),
    ("set decoder w512 + fixed rank, $N$ given, 100k, run 1", "set dec. h512 100k + fixed rank, N given [r2]"),
    ("set decoder w512 + fixed rank, $N$ inferred, 20k, run 1", "set dec. h512 20k + fixed rank, N inferred [r2]"),
    ("set decoder w512 + fixed rank, $N$ inferred, 20k, run 2", "set dec. h512 b20k + fixed rank, N inferred"),
    ("set decoder w512 + fixed rank, $N$ inferred, 100k, run 1", "set dec. h512 100k + fixed rank, N inferred [r2]"),
    ("set decoder w512 + fixed rank, $N$ given, 600, run 1", "set dec. h512 600 + fixed rank, N given [r2]"),
    ("slot head w256, 600$^\\ast$", "slot head h256 600 [r1]"),
    ("slot head w256, 20k$^\\ast$", "slot head h256 20k, mask N+2 [r1]"),
    ("goal-cond.\\ slot head w256, 20k$^\\ast$", "goal-cond. slot head h256 20k, mask N+2 [r1]"),
    ("slot head w256, 100k$^\\ast$", "slot head h256 100k, mask N+2 [r1]"),
    ("goal-cond.\\ slot head w256, 100k$^\\ast$", "goal-cond. slot head h256 100k, mask N+2 [r1]"),
    ("slot head w512, 100k", "slot head h512 b100k, mask mN"),
    ("slot head w512 + set loss, 100k", "slot head h512 + aux set loss b100k, mask mN"),
    ("set decoder w512 + fixed rank, $N$ given, 100k, run 2", "set dec. h512 b100k + fixed rank, N given"),
    ("set decoder + rank head (two-stage), 100k", "set dec. h512 + learned rank, two-stage b100k, mask mN"),
    ("pointer, query from $z$ and constant", "pointer, pooled+const query (ptr_pg)"),
    ("pointer, query from $z$", "pointer, pooled-only query (ptr_p)"),
    ("pointer, constant query", "pointer, constant query only (ptr_g)"),
    ("per-object scorer", "per-object scorer (perobj)"),
]
out = []
for lab, key in FULL:
    ds = (32, 64, 128, 256, 512)
    cells = " & ".join(fmt(R.get((key, d))) for d in ds)
    out.append(f"{lab} & {nseeds(key, ds)} & {cells}\\\\")
open(os.path.join(PAPER, "tab_named.tex"), "w").write("\n".join(out) + "\n")

# ---- Appendix table: kappa(N) at five N, d = 256 and 512 ---------------------------------
PERN = [
    ("OMP, knows $N$", "OMP (dict + N)"),
    ("set decoder + fixed rank, $N$ given", "set dec. h512 b20k + fixed rank, N given"),
    ("set decoder + rank head (two-stage)", "set dec. h512 + learned rank, two-stage b20k, mask mN"),
    ("rank head on the true set (no $z$)", "learned rank trained on true set, input = true set b20k, mask mN"),
    ("slot head w512", "slot head h512 b20k, mask mN"),
    ("pointer, query from $z$", "pointer, pooled-only query (ptr_p)"),
]
out = []
for lab, key in PERN:
    cells = []
    for d in (256, 512):
        c = R[(key, d)]["cells"]
        cells += [f"{c[str(N)]:.2f}".replace("-", "$-$") for N in (2, 4, 10, 20, 60)]
    out.append(f"{lab} & " + " & ".join(cells) + "\\\\")
open(os.path.join(PAPER, "tab_perN.tex"), "w").write("\n".join(out) + "\n")
print(open(os.path.join(PAPER, "tab_main.tex")).read())
