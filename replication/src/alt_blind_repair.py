"""Control for branch claude/pooling-ceiling-alt, exp_repair.py: its repaired agent (goal to argument net + file name from goal) with the
pooled state replaced by zeros in training and test. That script's own worlds, data, network, training and scoring.
argv[1] = a checkout of that branch; argv[2] = output; argv[3] = seed."""
import sys, os, json, tempfile
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/pooling-ceiling/src"]
import torch, exp_repair as R
out, seed = os.path.abspath(sys.argv[2]), int(sys.argv[3]); os.chdir(tempfile.mkdtemp()); tr = R.data(1500, seed)
for arm in ("pooled", "zeros"):
    m = R.train(tr if arm == "pooled" else [tr[0] * 0] + tr[1:], 1, seed)
    if arm == "zeros": m.sd = torch.full_like(m.sd, float("inf"))      # any test state maps to the zero input seen in training
    with open(out, "a") as f:
        for r in R.evaluate(m, 1, seed): f.write(json.dumps(dict(arm=arm, seed=seed, **r)) + "\n")
