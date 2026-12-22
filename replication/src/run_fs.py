"""E1/E2: rebuilt filesystem agent. Training seed is the replicate (evaluation is deterministic)."""
import json, sys, itertools, torch, multiprocessing as mp
from fsagent import Agent, GOALS
torch.set_num_threads(1)
OUT = sys.argv[1]
def job(c):
    torch.set_num_threads(1)
    a = Agent(c["rep"], c["goal"], c["d"], c.get("width", 256), c.get("depth", 2), c.get("extra", 0), c.get("demo_content", False)).fit(c["n_std"], c["n_dense"], c.get("epochs", 700), c["seed"])
    r = dict(c)
    for env in ("std", "dense"):
        res = {g: a.run(g, env == "dense") for g in GOALS}
        r[env] = {g: int(v[0]) for g, v in res.items()}
        r[env + "_first"] = {g: (v[1][0] if v[1] else None) for g, v in res.items()}
    return r
S, J = range(10), []
def add(**k): J.append({**dict(rep="mean", goal=False, d=128, n_std=100, n_dense=200, seed=s), **k})
for s in S:
    for rep, goal in itertools.product(("mean", "full", "none"), (False, True)): add(exp="ablate", rep=rep, goal=goal)
    for goal in (False, True): add(exp="N", goal=goal, extra=-1)                   # 20 objects
    for rep in ("mean", "none"): add(exp="N", rep=rep, goal=True, extra=400)       # 441 objects
    add(exp="N", rep="none", goal=True, extra=-1)
    for rep in ("mean", "full"): add(exp="deployfix", rep=rep, goal=True, demo_content=True)
    for n in (100, 300, 500, 1000): add(exp="gravity", n_std=n, n_dense=0)
    for d in (64, 256): add(exp="d", d=d)
    if s < 3: add(exp="width", n_std=300, n_dense=0, width=1600)
if __name__ == "__main__":
    J.sort(key=lambda c: (c.get("width", 256), c["seed"]))
    with mp.Pool(4) as p, open(OUT, "w") as f:
        for r in p.imap_unordered(job, J): f.write(json.dumps(r) + "\n"); f.flush()
