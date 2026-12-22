"""R1 (review round 1, items 3-4): step-1 dump of Variant B in the ORIGINAL envs.

Same recipe as baseline_topk.py (Mixed-300, 700 epochs, 1 torch thread, seeds 0-9).
For each seed x env x task, at the initial state, records every (action, object)
candidate Variant B considers (top_actions=6, top_objects=10), its total score, the
goal-dependent part of the score (score - score with an all-zero goal), the effect
probabilities on every key for MOVE/RUN, and the slate. Then re-runs the full B
episode (10 steps) to check that the models match baseline_topk.py.
Only change vs the original code path: time.sleep in env.create_world is a no-op
(it does not touch any RNG).
"""
import argparse, json, os, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "orig"))
import numpy as np
import torch
time.sleep = lambda s: None
from Core import env, dataset, training, task  # noqa
from Core.env import Action
from Core.inference import imagine_next, policy_priors, score_transition
from Core.planning_utils import encode_action
from Models import VariantA, VariantB  # noqa

TASKS = {"log": task.TASK_LOG, "summary": task.TASK_SUMMARY, "archive": task.TASK_ARCHIVE_LOGS,
         "refactor": task.TASK_REFACTOR, "deploy": task.TASK_DEPLOY,
         "config": task.TASK_BACKUP_CONFIG, "test": task.TASK_RUN_TESTS}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def effect_probs(models, snap, at):
    x = np.concatenate([snap["global"], encode_action(Action(at, ()))])
    with torch.no_grad():
        p = torch.sigmoid(models["effect_model"](torch.tensor(x, dtype=torch.float32)[None]))[0].numpy()
    mask = VariantA.action_object_mask(at, models["object_index"], snap)
    return {k: round(float(p[i] * mask[i]), 4) for k, i in models["object_index"].items() if mask[i] > 0}


def step1(models, snap, goal):
    zero = {k: 0.0 for k in goal}
    cands = []
    for at, prior in policy_priors(models, snap, top_k=6):
        objs = VariantB.candidate_objects_for_action(models, at, snap, top_k=10)
        eff = VariantA.predict_object_effects(models, snap, at)
        pred = imagine_next(models, snap["global"], at)
        for o in objs:
            s = score_transition(snap, pred, o, at, goal, lambda a, b: eff) + 0.5 * np.log(prior + 1e-6)
            s0 = score_transition(snap, pred, o, at, zero, lambda a, b: eff) + 0.5 * np.log(prior + 1e-6)
            cands.append(dict(action=at, obj=list(o), score=float(s), goal_part=float(s - s0),
                              prior=float(prior)))
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", required=True); ap.add_argument("--workdir", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    a.out = str(Path(a.out).resolve())
    Path(a.workdir).mkdir(parents=True, exist_ok=True); os.chdir(a.workdir)
    out = open(a.out, "a")
    for seed in a.seeds:
        set_seed(seed)
        data = dataset.generate_dataset(n_standard=100, n_dense=200)
        models = training.train_models(data, epochs=700, verbose=False)
        for envcfg in ["standard", "dense"]:
            env.create_world(config=envcfg)
            snap = dataset.snapshot_world()
            eff = {at: effect_probs(models, snap, at) for at in ["MOVE", "RUN", "WRITE", "REPLACE"]}
            slates = {at: VariantB.candidate_objects_for_action(models, at, snap, top_k=10)
                      for at in ["MOVE", "RUN", "WRITE", "REPLACE", "READ", "CREATE"]}
            out.write(json.dumps(dict(kind="state", seed=seed, env=envcfg, effect_probs=eff,
                                      slates=slates,
                                      priors=[(t, float(p)) for t, p in policy_priors(models, snap, top_k=6)])) + "\n")
            for tname, tdef in TASKS.items():
                cands = step1(models, snap, tdef["goal"])
                act, obj, sc = VariantB.plan_one_step(models, snap, tdef["goal"])
                env.create_world(config=envcfg)
                res = task.run_task_with_trace(tdef, models, VariantB.plan_one_step,
                                               VariantB.bind_object_to_action, max_steps=10, verbose=False)
                out.write(json.dumps(dict(kind="task", seed=seed, env=envcfg, task=tname, cands=cands,
                                          chosen=[act, list(obj) if obj else None, float(sc)],
                                          success=bool(res["success"]),
                                          trace=[(t["action"], list(t["args"])[:2]) for t in res["trace"]])) + "\n")
                env.create_world(config=envcfg); snap = dataset.snapshot_world()
            out.flush()
        print("seed", seed, "done", flush=True)


if __name__ == "__main__":
    main()
