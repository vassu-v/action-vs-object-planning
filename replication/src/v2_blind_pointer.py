"""Control for branch claude/pooling-ceiling-v2: is its 'pooled-query pointer' head using the pooled vector at all?
Runs that branch's own data generator and head trainer (argv[1] = its experiments/fs/fsexp), then retrains the same heads with the
pooled vector replaced by zeros in training and test. Its target file is the same in every episode."""
import sys, json, random, os
sys.path.insert(0, sys.argv[1])
import numpy as np, torch, run as V
torch.set_num_threads(1); GRID = (2, 6, 10, 20, 40, 60)
for d in (32, 64, 128, 256):
    for seed in range(5):
        V.set_seed(1000 * d + seed); P = V.Perception(d, "gauss", "mean")
        data = V.gen_dataset(P, 600, random.Random(seed * 7919 + d)); rows = V.build_head_data(data)
        mf = max(r[3] for r in rows) + 1
        for arm in ("pooled", "zeros"):
            z = (lambda g: g) if arm == "pooled" else np.zeros_like
            V.set_seed(seed); h = V.train_heads([(z(r[0]),) + r[1:] for r in rows], d, mf, 700)
            for N in GRID:
                er = random.Random(10**6 + 997 * seed + 31 * N + d); hit = {"pointer": 0, "slot_goal": 0}
                for _ in range(30):
                    s = V.World.controlled(P, N, er).snapshot(); s["global"] = z(s["global"])
                    for k in hit: hit[k] += V.rank_files(None, h, k, s, "ident")[0] == V.TARGET
                print(json.dumps(dict(d=d, seed=seed, arm=arm, N=N, n=30, **hit)), flush=True)
