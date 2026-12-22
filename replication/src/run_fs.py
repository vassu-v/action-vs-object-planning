"""E1/E2: rebuilt filesystem agent. Training seed is the replicate (evaluation is deterministic)."""
import json, sys, itertools, torch, multiprocessing as mp
from fsagent import Agent, GOALS
torch.set_num_threads(1)
OUT = sys.argv[1]
def job(c):
    torch.set_num_threads(1)
    a = Agent(c["rep"], c["goal"], c["d"], c.get("width", 256), c.get("depth", 2), c.get("extra", 0)).fit(c["n_std"], c["n_dense"], c.get("epochs", 700), c["seed"])
    r = dict(c)
    for env in ("std", "dense"):
        res = {g: a.run(g, env == "dense") for g in GOALS}
        r[env] = {g: int(v[0]) for g, v in res.items()}
        r[env + "_first"] = {g: (v[1][0] if v[1] else None) for g, v in res.items()}
    return r
J = []
SET = sys.argv[2] if len(sys.argv) > 2 else 'main'
S = range(10)
for s in S:
    for rep, goal in itertools.product(("mean", "full"), (False, True)):
        J.append(dict(exp="ablate", rep=rep, goal=goal, d=128, n_std=100, n_dense=200, seed=s))
    for n in (100, 300, 500, 1000): J.append(dict(exp="gravity", rep="mean", goal=False, d=128, n_std=n, n_dense=0, seed=s))
    for d in (64, 256): J.append(dict(exp="d", rep="mean", goal=False, d=d, n_std=100, n_dense=200, seed=s))
for s in range(3):
    J.append(dict(exp="width", rep="mean", goal=False, d=128, n_std=300, n_dense=0, seed=s, width=1600, depth=2))
if SET == "controls":
    J = [dict(exp="blind", rep="none", goal=g, d=128, n_std=100, n_dense=200, seed=s) for s in S for g in (False, True)]
    J += [dict(exp="bigN", rep="mean", goal=True, d=128, n_std=100, n_dense=200, seed=s, extra=e) for s in range(5) for e in (100, 400)]
if SET == "small":
    J = [dict(exp="smallN", rep="mean", goal=g, d=128, n_std=100, n_dense=200, seed=s, extra=-1) for s in S for g in (False, True)]
if __name__ == "__main__":
    J.sort(key=lambda c: c.get("width", 256))
    with mp.Pool(4) as p, open(OUT, "w") as f:
        for r in p.imap_unordered(job, J): f.write(json.dumps(r) + "\n"); f.flush()
