"""Follow-ups to the corrected ablation: (a) goal-blind unpooled agent at N=20; (b) traces of goal-blind agents on dense archive; (c) determinism."""
import json, sys, multiprocessing as mp, torch
from fsagent import Agent, GOALS
def job(a):
    torch.set_num_threads(1); rep, extra, s = a; m = Agent(rep, False, 128, extra=extra).fit(100, 200, 700, s)
    ok, tr = m.run("archive", True)
    return dict(exp="N", rep=rep, goal=False, d=128, n_std=100, n_dense=200, seed=s, extra=extra, archive=int(ok), trace=[f"{t} {x[0]}" for t, x in tr])
if __name__ == "__main__":
    J = [(r, e, s) for s in range(10) for r, e in (("full", -1), ("full", 0), ("mean", 0))]
    with mp.Pool(4) as p, open(sys.argv[1], "w") as f:
        for r in p.imap_unordered(job, J): f.write(json.dumps(r) + "\n"); f.flush()
