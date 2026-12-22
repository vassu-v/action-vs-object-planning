"""Audit of the released code (repo root, main branch) behind the published preprint.
Run from anywhere:  python pooling-ceiling/src/audit.py [--seeds 10]
Writes pooling-ceiling/data/audit.json"""
import sys, os, json, math, argparse, tempfile, random, io, contextlib, itertools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from scipy.optimize import brentq
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
import time as _t; _t.sleep = lambda *_: None     # the env sleeps for Windows file locks
from Core import env, task, training, dataset, perception
from Models import VariantA, VariantB
OUT = ROOT / "pooling-ceiling/data/audit.json"
TASKS = dict(log=task.TASK_LOG, summary=task.TASK_SUMMARY, refactor=task.TASK_REFACTOR, deploy=task.TASK_DEPLOY,
             config=task.TASK_BACKUP_CONFIG, test=task.TASK_RUN_TESTS, archive=task.TASK_ARCHIVE_LOGS)
def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()): return f(*a, **k)

def nstar_table():
    pub = {32: 7, 64: 12, 128: 22, 256: 40, 512: 71, 1024: 94, 2048: 142, 4096: 228}
    return [dict(d=d, published=p, solved=brentq(lambda n: d/(2*(n-1)) - math.log(n), 1.01, 1e5)) for d, p in pub.items()]

def encoder_rank():
    out = []
    for base in (32, 64, 128, 256):      # BASE_DIM; one hash contributes `base` coordinates
        X = np.stack([perception.hash_to_vec(f"content {i}", base) for i in range(4000)])
        out.append(dict(coords_per_hash=base, rank=int(np.linalg.matrix_rank(X - X.mean(0), tol=1e-3))))
    for D in (64, 128, 256):             # OBJECT_DIM with released BASE_DIM=64 and random contents
        X = np.stack([perception.project(np.concatenate([perception.hash_to_vec(f"c{i}"), perception.hash_to_vec(f"m{i}")]), D) for i in range(4000)])
        out.append(dict(object_dim=D, rank=int(np.linalg.matrix_rank(X - X.mean(0), tol=1e-3))))
    return out

def reachability(cfg, tname, depth):
    """Exhaustive search over everything Variant B's action interface can do (perfect grounding allowed)."""
    t = TASKS[tname]
    def replay(seq):
        quiet(env.create_world, cfg)
        for a in seq: env.apply_action(a)
        return dataset.snapshot_world()
    frontier, seen, n = [()], set(), 0
    for dep in range(depth + 1):
        nxt = []
        for seq in frontier:
            s = replay(seq); n += 1
            if t["success"](s): return dict(task=tname, env=cfg, reachable=True, steps=len(seq), states=n)
            key = frozenset(s["objects"])
            if key in seen or dep == depth: continue
            seen.add(key)
            for at in ["READ", "WRITE", "REPLACE", "CREATE", "MOVE", "RUN"]:
                for o in s["objects"]:
                    pair = tuple(o.split(":", 1))
                    args = VariantB.bind_object_to_action(at, pair, s, {}, t["goal"])
                    if at in ("READ", "WRITE", "REPLACE"): continue   # never change the object set
                    nxt.append(seq + (env.Action(at, args),))
        frontier = nxt
    return dict(task=tname, env=cfg, reachable=False, depth=depth, states=n)

def evaluate(models, variant, cfg, tname):
    quiet(env.create_world, cfg)
    p, b = (VariantA.plan_one_step, None) if variant == "A" else (VariantB.plan_one_step, VariantB.bind_object_to_action)
    return bool(quiet(task.run_task_with_trace, TASKS[tname], models, p, b, 10, False)["success"])

def rerun(seeds):
    rows = []
    confs = [("std100", 100, 0), ("std300", 300, 0), ("std500", 500, 0), ("std700", 700, 0), ("mixed300", 100, 200)]
    for (name, ns, nd), seed in itertools.product(confs, range(seeds)):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        data = quiet(dataset.generate_dataset, ns, nd)
        m = quiet(training.train_models, data, epochs=700)
        for v, c, t in itertools.product("AB", ("standard", "dense"), TASKS):
            rows.append(dict(config=name, seed=seed, variant=v, env=c, task=t, success=evaluate(m, v, c, t)))
        print(name, seed, flush=True)
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=10); a = ap.parse_args()
    os.chdir(tempfile.mkdtemp())          # env writes ./creature_world and is destructive
    res = dict(nstar=nstar_table(), encoder=encoder_rank())
    quiet(env.create_world, "standard"); s = dataset.snapshot_world(); res["N_standard"] = len(s["objects"])
    quiet(env.create_world, "dense"); s = dataset.snapshot_world(); res["N_dense"] = len(s["objects"])
    res["reach"] = [reachability("standard", t, 2) for t in TASKS] + [reachability("dense", t, 1) for t in TASKS]
    print(json.dumps(res, indent=0, default=float), flush=True)
    res["rerun"] = rerun(a.seeds)
    OUT.write_text(json.dumps(res, default=float))
