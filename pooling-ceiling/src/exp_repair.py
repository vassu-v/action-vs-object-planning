"""E3: causal repair. Released environment and released 128-d mean-pooled state, untouched. We change only the interface:
(i) the argument network sees the goal, (ii) CREATE receives its file name from the goal (as Variant A's resolver does).
Worlds are perturbed by 0-6 random legal actions so object indices shift. Conditions isolate each fix."""
import os, sys, json, random, tempfile, contextlib, io
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import time as _t; _t.sleep = lambda *_: None
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from Core import env, dataset, task
from Core.planning_utils import index_world_objects
sys.path.insert(0, str(Path(__file__).parent)); from audit import TASKS, quiet
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
ACTS = ["RUN", "CREATE", "MOVE"]; GK = ["logs", "docs", "maint", "deploy", "config", "refactor", "archive", "test"]
EXPERT = dict(log=("RUN", "scripts/sum.py", None), summary=("CREATE", None, "docs"), refactor=("MOVE", "src/main.py", "tests"),
              deploy=("MOVE", "bin/app.exe", "web"), config=("MOVE", "config/settings.yaml", "tmp"),
              test=("RUN", "tests/test_main.py", None), archive=("MOVE", "logs/error.log", "tmp"))
PROT = {v[1] for v in EXPERT.values() if v[1]}
def goalvec(t): return np.array([TASKS[t]["goal"].get(k, 0.) for k in GK], np.float32)
FEAT = lambda s: s["global"]          # what the policy sees in place of the scene
HARD = 0                                  # 1: up to 24 random actions instead of 6, so target indices move much more
def world(r):
    quiet(env.create_world, "dense")
    for _ in range(r.integers(0, 25 if HARD else 7)):
        s = dataset.snapshot_world(); fs, ds = index_world_objects(s); fs = [f for f in fs if f not in PROT]; ds = list(ds)
        if r.random() < .5: env.apply_action(env.Action("MOVE", (fs[r.integers(len(fs))], ds[r.integers(len(ds))])))
        else: env.apply_action(env.Action("CREATE", (ds[r.integers(len(ds))], f"f{r.integers(10**6)}.txt", dataset.random_text())))
    return dataset.snapshot_world()
def data(n, seed):
    r = np.random.default_rng(seed); random.seed(seed); Z, G, A, Fi, D = [], [], [], [], []
    for i in range(n):
        s = world(r); fi, di = index_world_objects(s)
        for t, (a, f, d) in EXPERT.items():
            Z.append(FEAT(s)); G.append(goalvec(t)); A.append(ACTS.index(a)); Fi.append(fi[f] if f else -100); D.append(di[d] if d else -100)
    return [torch.tensor(np.array(q)) for q in (Z, G, A, Fi, D)]
class Net(nn.Module):
    def __init__(s, usegoal):
        super().__init__(); s.ug = usegoal; s.n = nn.Sequential(nn.Linear(128+8, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        s.h = nn.ModuleList([nn.Linear(256, k) for k in (3, 100 if HARD else 60, 25)])
    def forward(s, z, g):
        full = s.n(torch.cat([z, g], 1)); blind = s.n(torch.cat([z, g*0], 1))
        return s.h[0](full), s.h[1](full if s.ug else blind), s.h[2](full if s.ug else blind)
def train(tr, usegoal, seed):
    torch.manual_seed(seed); m = Net(usegoal); Z, G, A, Fi, D = tr; Z = Z.float(); mu, sd = Z.mean(0), Z.std(0)+1e-6
    o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    for i in range(6000):
        ix = torch.randint(len(Z), (256,)); a, f, d = m((Z[ix]-mu)/sd, G[ix]); l = sum(F.cross_entropy(p, y[ix].long(), ignore_index=-100) for p, y in ((a, A), (f, Fi), (d, D)))
        o.zero_grad(); l.backward(); o.step()
    m.mu, m.sd = mu, sd; return m.eval()
def evaluate(m, name_from_goal, seed, n=60):
    r = np.random.default_rng(10**6+seed); random.seed(seed+99); rows = []
    for i in range(n):
        for t in TASKS:
            s = world(r)
            if TASKS[t]["success"](s): continue
            fi, di = index_world_objects(s); fs, ds = list(fi), list(di)
            with torch.no_grad(): a, f, d = [q[0].argmax().item() for q in m((torch.tensor(FEAT(s)).float()[None]-m.mu)/m.sd, torch.tensor(goalvec(t))[None])]
            F_ = fs[f] if f < len(fs) else ""; D_ = ds[d] if d < len(ds) else "tmp"; a = ACTS[a]
            args = {"RUN": (F_,), "MOVE": (F_, D_), "CREATE": (D_, "summary_day1.txt" if name_from_goal else "new_file.txt", "x")}[a]
            if F_ or a == "CREATE": env.apply_action(env.Action(a, args))
            rows.append(dict(task=t, N=len(s["objects"]), action_ok=a == EXPERT[t][0], success=bool(TASKS[t]["success"](dataset.snapshot_world()))))
    return rows
def ablate(a):   # both repairs, with and without the state; "removed" learns the commonest index per goal
    global HARD; HARD, seed = a; os.chdir(tempfile.mkdtemp()); out = []; tr = data(1500, seed)
    for name in ("state kept", "state removed"):
        if name == "state removed": tr[0] = tr[0]*0
        m = train(tr, 1, seed)
        if name == "state removed": m.mu, m.sd = m.mu*0, m.sd*0+1e9
        out += [dict(cond=name, hard=HARD, seed=seed, **q) for q in evaluate(m, 1, seed)]
    return out
DIRS = []   # filled on first use
def counts(s, per_dir):
    """aggregate statistics only: number of files (and, if per_dir, files in each top-level directory), padded to 128"""
    fi, di = index_world_objects(s); v = np.zeros(128, np.float32); v[0] = len(fi)
    if per_dir:
        if not DIRS: DIRS.extend(sorted(di))
        for f in fi:
            p = f.rsplit("/", 1)[0] if "/" in f else ""
            v[1+(DIRS.index(p) if p in DIRS else len(DIRS))] += 1
    return v
def count_ablate(a):   # both repairs; the state is replaced by counts
    global HARD, FEAT; HARD, seed = a; os.chdir(tempfile.mkdtemp()); out = []
    for name, pd_ in (("file count only", 0), ("files per directory", 1)):
        FEAT = lambda s, p=pd_: counts(s, p); m = train(data(1500, seed), 1, seed); out += [dict(cond=name, hard=HARD, seed=seed, **q) for q in evaluate(m, 1, seed)]
    return out
if __name__ == "__main__" and "--counts" in sys.argv:
    from multiprocessing import get_context
    out = []
    with get_context("spawn").Pool(int(os.environ.get("P", "3"))) as p:
        for q in p.imap_unordered(count_ablate, [(h, s) for s in range(5) for h in (0, 1)]):
            out += q; df = pd.DataFrame(out); df.to_csv(ROOT/"pooling-ceiling/data/repair_counts.csv", index=False); print(df.groupby(["hard", "cond"]).success.mean().round(3).to_dict(), flush=True)
    print(df.pivot_table(index=["hard", "cond"], columns="task", values="success").round(2).to_string())
elif __name__ == "__main__" and "--ablate" in sys.argv:
    from multiprocessing import get_context
    out = []
    with get_context("spawn").Pool(int(os.environ.get("P", "2"))) as p:
        for q in p.imap_unordered(ablate, [(h, s) for s in range(5) for h in (0, 1)]):
            out += q; df = pd.DataFrame(out); df.to_csv(ROOT/"pooling-ceiling/data/repair_ablate.csv", index=False); print(df.groupby(["hard", "cond"]).success.mean().round(3).to_dict(), df.groupby("hard").N.mean().to_dict(), flush=True)
    print(df.pivot_table(index=["hard", "cond"], columns="task", values="success").round(2).to_string())
elif __name__ == "__main__":
    os.chdir(tempfile.mkdtemp()); out = []
    for seed in range(5):
        tr = data(1500, seed)
        for name, ug, nm in (("released interface", 0, 0), ("+goal to argument net", 1, 0), ("+file name from goal", 0, 1), ("both", 1, 1)):
            m = train(tr, ug, seed); out += [dict(cond=name, seed=seed, **q) for q in evaluate(m, nm, seed)]
        df = pd.DataFrame(out); df.to_csv(ROOT/"pooling-ceiling/data/repair.csv", index=False); print(seed, df.groupby("cond").success.mean().to_dict(), df.N.mean(), flush=True)
    print(df.pivot_table(index="cond", columns="task", values="success").round(2).to_string())
