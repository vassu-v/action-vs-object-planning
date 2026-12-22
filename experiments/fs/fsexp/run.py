"""Controlled-N, controlled-d sweep for Variant B (and argument-head ablations).

For each (d, seed): generate training trajectories in the controlled-N world (N drawn
uniformly from 2..60 per trajectory), train the original sub-models with the
original training code (Core/training.py, copied in ../orig), train three extra
argument heads on the same samples, then evaluate on held-out environment draws at
every N in the grid.

Outputs (JSONL, one row per evaluated episode):
  sel rows : one-step argument selection under MOVE (rank of the target).
  plan rows: full Variant B planner episodes (max 10 steps).
"""
import argparse, json, os, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "orig"))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import torch.nn as nn

from Core.env import Action
from Core import training
from Core.planning_utils import index_world_objects
from Core.inference import imagine_next, policy_priors, score_transition
from Models.VariantA import predict_object_effects, action_object_mask
from world import World, Perception, TARGET

GOALS = ["ident", "log", "none"]
SCORE_GOALS = {"ident": {"docs": 1.0}, "category": {"docs": 1.0}, "log": {"logs": 1.0}}
HEAD_GOAL = {"ident": "ident", "category": "ident", "log": "log"}  # goal fed to goal-conditioned heads
N_TRAIN_RANGE = (2, 60)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ---------------------------------------------------------------- data generation
def gen_dataset(P, n_traj, rng):
    data = []
    kinds = ["ident"] * 30 + ["log"] * 30 + ["nmove"] * 15 + ["nwrite"] * 15 + ["nread"] * 10
    for _ in range(n_traj):
        N = rng.randint(*N_TRAIN_RANGE)
        w = World.controlled(P, N, rng)
        k = rng.choice(kinds)
        distract = [f for f in w.files if f.startswith("docs/") and f != TARGET]
        if k == "ident":
            acts, g = [Action("MOVE", (TARGET, "tmp"))], "ident"
        elif k == "log":
            acts, g = [Action("RUN", ("scripts/sum.py",))], "log"
        elif k == "nmove":
            acts, g = [Action("MOVE", (rng.choice(distract), "data"))], "none"
        elif k == "nwrite":
            acts, g = [Action("WRITE", (rng.choice(distract), "\n" + "x" * 5))], "none"
        else:
            acts, g = [Action("READ", (rng.choice(distract),))], "none"
        if not distract and k.startswith("n"):
            continue
        for a in acts:
            before = w.snapshot(); w.apply(a); after = w.snapshot()
            data.append({"state_before": before, "action": a, "state_after": after, "goal": g, "N": N})
    return data


# ---------------------------------------------------------------- extra heads
class MLP(nn.Module):
    def __init__(self, i, o, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))

    def forward(self, x):
        return self.net(x)


def goal_vec(g):
    v = np.zeros(len(GOALS), dtype=np.float32); v[GOALS.index(g)] = 1.0; return v


def file_list(snap):
    f2i, _ = index_world_objects(snap)
    files = sorted(f2i, key=f2i.get)
    return files


def build_head_data(data):
    rows = []
    for s in data:
        a = s["action"]
        if a.type in ["READ", "WRITE", "REPLACE", "RUN", "MOVE"] and a.args:
            files = file_list(s["state_before"])
            if a.args[0] in files:
                E = np.stack([s["state_before"]["objects"]["file:" + f] for f in files])
                rows.append((s["state_before"]["global"], goal_vec(s["goal"]), E, files.index(a.args[0])))
    return rows


def train_heads(rows, d, max_files, epochs, lr=1e-3):
    G = np.stack([r[0] for r in rows]); Gl = np.stack([r[1] for r in rows])
    Y = torch.tensor([r[3] for r in rows], dtype=torch.long)
    F = max(len(r[2]) for r in rows)
    E = np.zeros((len(rows), F, d), dtype=np.float32); M = np.zeros((len(rows), F), dtype=bool)
    for i, r in enumerate(rows):
        E[i, :len(r[2])] = r[2]; M[i, :len(r[2])] = True
    Gt = torch.tensor(G); Glt = torch.tensor(Gl); Et = torch.tensor(E); Mt = torch.tensor(M)
    GG = torch.cat([Gt, Glt], 1)
    heads = {"slot_goal": MLP(d + len(GOALS), max_files), "pointer": MLP(d + len(GOALS), d),
             "perobj": MLP(d + len(GOALS), 1, h=64)}
    # packed (unpadded) per-object inputs for the per-object scorer
    bi = torch.tensor(np.concatenate([[i] * len(r[2]) for i, r in enumerate(rows)]), dtype=torch.long)
    fi = torch.tensor(np.concatenate([np.arange(len(r[2])) for r in rows]), dtype=torch.long)
    Xpk = torch.cat([torch.tensor(np.concatenate([r[2] for r in rows])), Glt[bi]], 1)
    ce = nn.CrossEntropyLoss()
    for name, net in heads.items():
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            if name == "slot_goal":
                logits = net(GG)
            elif name == "pointer":
                q = net(GG)                                   # (B,d) query from pooled state + goal
                logits = torch.einsum("bd,bfd->bf", q, Et) / np.sqrt(d)
                logits = logits.masked_fill(~Mt, -1e9)
            else:
                sc = net(Xpk).squeeze(-1)                     # each object's own embedding + goal
                logits = torch.full((len(rows), F), -1e9).index_put((bi, fi), sc)
            loss = ce(logits, Y); loss.backward(); opt.step()
        heads[name].final_loss = float(loss.detach())
    return heads


# ---------------------------------------------------------------- argument ranking
def rank_files(models, heads, head, snap, goal_name):
    """Return files ordered by the head's preference (best first)."""
    files = file_list(snap)
    g = torch.tensor(snap["global"])[None]
    gl = torch.tensor(goal_vec(goal_name))[None]
    with torch.no_grad():
        if head in ("slot", "slot_goal"):
            net = models["file_net"] if head == "slot" else heads["slot_goal"]
            x = g if head == "slot" else torch.cat([g, gl], 1)
            logits = net(x)[0].numpy()
            sc = np.array([logits[i] if i < len(logits) else -1e9 - i for i in range(len(files))])
        else:
            E = torch.tensor(np.stack([snap["objects"]["file:" + f] for f in files]))
            if head == "pointer":
                q = heads["pointer"](torch.cat([g, gl], 1))[0]
                sc = (E @ q).numpy()
            else:
                sc = heads["perobj"](torch.cat([E, gl.expand(len(files), -1)], 1)).squeeze(-1).numpy()
    order = np.argsort(-sc, kind="stable")
    return [files[i] for i in order]


def candidates(models, heads, head, action_type, snap, top_k, goal_name):
    """Variant B candidate slate (same rules as Models/VariantB.candidate_objects_for_action)."""
    out = []
    mask = action_object_mask(action_type, models["object_index"], snap)
    oi = models["object_index"]
    if action_type in ["READ", "WRITE", "REPLACE", "RUN", "MOVE"]:
        ranked = rank_files(models, heads, head, snap, goal_name)[:top_k]
        for f in ranked:
            gi = oi.get("file:" + f)
            if gi is not None and mask[gi] > 0:
                out.append(("file", f))
    if action_type in ["CREATE", "MOVE"]:
        _, d2i = index_world_objects(snap)
        with torch.no_grad():
            logits = models["dir_net"](torch.tensor(snap["global"])[None])[0].numpy()
        for i in logits.argsort()[::-1][:top_k]:
            for dname, did in d2i.items():
                if did == i:
                    out.append(("dir", dname))
    return out


def bind(action_type, obj, task):
    if obj is None:
        return ()
    t, name = obj
    if action_type in ["RUN", "READ"]:
        return (name,)
    if action_type in ["WRITE", "REPLACE"]:
        return (name, "content_placeholder")
    if action_type == "CREATE":
        return (name, "new_file.txt", "content") if t == "dir" else ("new_file.txt", "content")
    if action_type == "MOVE":
        if t != "file":
            return ("docs/notes.txt", name)          # original fallback; fails here
        if task == "ident":                          # task-aware oracle destination
            return (name, "tmp") if name == TARGET else (name, "data")
        if task == "category":
            return (name, "tmp") if name.startswith("docs/") else (name, "data")
        return (name, "tmp")
    return ()


def success(w, task):
    if task == "ident":
        return "tmp/summary_day1.txt" in w.files
    if task == "category":
        return any(f.startswith("tmp/") and f.endswith(".txt") and f != "tmp/numbers.txt" for f in w.files)
    return "logs/sum.log" in w.files


def plan_episode(models, heads, head, w, task, top_k, max_steps=10):
    goal = SCORE_GOALS[task]
    trace = []
    for step in range(max_steps):
        if success(w, task):
            return True, step, trace
        snap = w.snapshot()
        best = (-1e9, None, None)
        for action_type, prior in policy_priors(models, snap, top_k=6):
            cands = candidates(models, heads, head, action_type, snap, top_k, HEAD_GOAL[task])
            if not cands:
                continue
            eff = predict_object_effects(models, snap, action_type)
            pred = imagine_next(models, snap["global"], action_type)
            for obj in cands:
                s = score_transition(snap, pred, obj, action_type, goal, lambda sn, at: eff)
                s += 0.5 * np.log(prior + 1e-6)
                if s > best[0]:
                    best = (s, action_type, obj)
        if best[1] is None:
            trace.append(None); continue
        args = bind(best[1], best[2], task)
        w.apply(Action(best[1], args))
        trace.append((best[1], list(args)[:2]))
    return success(w, task), max_steps, trace


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, nargs="+", default=[32, 64, 128, 256])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--emb", default="gauss", choices=["gauss", "orig"])
    ap.add_argument("--pooling", default="mean", choices=["mean", "max"])
    ap.add_argument("--n_traj", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=700)
    ap.add_argument("--Ngrid", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60])
    ap.add_argument("--sel_eps", type=int, default=30)
    ap.add_argument("--plan_eps", type=int, default=10)
    ap.add_argument("--plan_configs", default="slot:10:ident,category,log;slot:all:ident,category,log;"
                                              "slot_goal:10:ident;pointer:10:ident;perobj:10:ident")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = open(a.out, "a")
    configs = []
    for c in a.plan_configs.split(";"):
        if c:
            h, k, ts = c.split(":"); configs.append((h, k, ts.split(",")))

    for seed in a.seeds:
        for d in a.d:
            t0 = time.time()
            set_seed(1000 * d + seed)
            P = Perception(d, a.emb, a.pooling)
            rng = random.Random(seed * 7919 + d)
            data = gen_dataset(P, a.n_traj, rng)
            t1 = time.time()
            models = training.train_models(data, epochs=a.epochs, verbose=False)
            for m in ["world_model", "policy", "file_net", "dir_net", "effect_model"]:
                models[m].eval()
            heads = train_heads(build_head_data(data), d, models["config"]["max_files"], a.epochs)
            t2 = time.time()
            meta = dict(d=d, seed=seed, emb=a.emb, pooling=a.pooling, n_traj=a.n_traj, epochs=a.epochs)
            out.write(json.dumps(dict(kind="train", **meta, n_samples=len(data),
                                      max_files=models["config"]["max_files"],
                                      head_loss={k: v.final_loss for k, v in heads.items()},
                                      t_data=t1 - t0, t_train=t2 - t1)) + "\n")
            for N in a.Ngrid:
                # --- one-step selection probe (held-out env draws) ---
                erng = random.Random(10**6 + 997 * seed + 31 * N + d)
                for ep in range(a.sel_eps):
                    w = World.controlled(P, N, erng)
                    snap = w.snapshot()
                    row = dict(kind="sel", **meta, N=N, ep=ep)
                    for head in ["slot", "slot_goal", "pointer", "perobj"]:
                        ranked = rank_files(models, heads, head, snap, "ident")
                        row[f"rank_{head}"] = ranked.index(TARGET) + 1
                        row[f"cat1_{head}"] = ranked[0].startswith("docs/")
                    out.write(json.dumps(row) + "\n")
                # --- full planner episodes ---
                prng = random.Random(2 * 10**6 + 997 * seed + 31 * N + d)
                worlds = [World.controlled(P, N, prng) for _ in range(a.plan_eps)]
                for head, k, tasks in configs:
                    top_k = 10**6 if k == "all" else int(k)
                    for task in tasks:
                        for ep, w0 in enumerate(worlds):
                            ok, steps, trace = plan_episode(models, heads, head, w0.copy(), task, top_k)
                            out.write(json.dumps(dict(kind="plan", **meta, N=N, ep=ep, head=head,
                                                      top_k=k, task=task, success=bool(ok),
                                                      steps=steps, trace=trace[:4])) + "\n")
                out.flush()
            print(f"d={d} seed={seed} data {t1-t0:.0f}s train {t2-t1:.0f}s eval {time.time()-t2:.0f}s",
                  flush=True)


if __name__ == "__main__":
    main()
