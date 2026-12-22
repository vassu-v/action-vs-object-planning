"""R5 (review round 1, item 10): full planner traces with per-step candidate scores.

Same training recipe, seeds and evaluation worlds as run.py (d=64 by default), but the
planner logs every step: chosen (action, args), whether the world changed (no-op),
the number of candidates tied at the best score, and whether the target was in the
step-1 slate. Rows: kind=plan with noop_loop (the episode ends in >= 3 identical
consecutive no-op steps), max_repeat (longest run of identical consecutive actions).
"""
import argparse, json, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "orig")); sys.path.insert(0, str(HERE))
import numpy as np
import torch
from Core.env import Action
from Core import training
from Core.inference import imagine_next, policy_priors, score_transition
from Models.VariantA import predict_object_effects
import run as R
from world import World, Perception, TARGET


def plan_full(models, heads, head, w, task, top_k, max_steps=10):
    goal = R.SCORE_GOALS[task]; steps = []; acts = []
    for step in range(max_steps):
        if R.success(w, task):
            break
        snap = w.snapshot(); cands = []
        for at, prior in policy_priors(models, snap, top_k=6):
            cs = R.candidates(models, heads, head, at, snap, top_k, R.HEAD_GOAL[task])
            if not cs:
                continue
            eff = predict_object_effects(models, snap, at)
            pred = imagine_next(models, snap["global"], at)
            for obj in cs:
                s = score_transition(snap, pred, obj, at, goal, lambda a, b: eff) + 0.5 * np.log(prior + 1e-6)
                cands.append((s, at, obj))
        if not cands:
            steps.append(dict(n_tied=0, noop=True)); acts.append(None); continue
        best = max(c[0] for c in cands)
        first = next(c for c in cands if c[0] == best)       # strict '>' keeps the first maximum
        n_tied = sum(1 for c in cands if abs(c[0] - best) < 1e-9)
        tgt_in = any(c[2] == ("file", TARGET) for c in cands)
        args = R.bind(first[1], first[2], task)
        before = (dict(w.files), set(w.dirs))
        w.apply(Action(first[1], args))
        noop = (dict(w.files), set(w.dirs)) == before
        steps.append(dict(n_tied=n_tied, noop=noop, target_in_slate=tgt_in, best=float(best)))
        acts.append((first[1], list(args)[:2]))
    ok = R.success(w, task)
    mr, cur = 0, 0
    for i, a in enumerate(acts):
        cur = cur + 1 if i > 0 and a == acts[i - 1] else 1; mr = max(mr, cur)
    tail = steps[-3:]
    loop = (not ok) and len(acts) >= 3 and acts[-1] == acts[-2] == acts[-3] and all(s["noop"] for s in tail)
    return ok, acts, steps, mr, loop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--Ngrid", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = open(a.out, "a"); d = a.d
    configs = [("slot", 10, "ident"), ("slot", 10, "category"), ("slot", 10, "log"),
               ("pointer", 10, "ident"), ("perobj", 10, "ident")]
    for seed in a.seeds:
        t0 = time.time()
        R.set_seed(1000 * d + seed)
        P = Perception(d)
        rng = random.Random(seed * 7919 + d)
        data = R.gen_dataset(P, 600, rng)
        models = training.train_models(data, epochs=700, verbose=False)
        for m in ["world_model", "policy", "file_net", "dir_net", "effect_model"]:
            models[m].eval()
        heads = R.train_heads(R.build_head_data(data), d, models["config"]["max_files"], 700)
        for N in a.Ngrid:
            prng = random.Random(2 * 10**6 + 997 * seed + 31 * N + d)
            worlds = [World.controlled(P, N, prng) for _ in range(10)]
            for head, k, task in configs:
                for ep, w0 in enumerate(worlds):
                    ok, acts, steps, mr, loop = plan_full(models, heads, head, w0.copy(), task, k)
                    out.write(json.dumps(dict(kind="plan", d=d, seed=seed, N=N, ep=ep, head=head, top_k=k,
                                              task=task, success=bool(ok), trace=acts, steps_info=steps,
                                              max_repeat=mr, noop_loop=bool(loop),
                                              n_distinct=len({json.dumps(x) for x in acts}),
                                              target_in_slate0=bool(steps and steps[0].get("target_in_slate"))))
                              + "\n")
            out.flush()
        print(f"seed {seed} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
