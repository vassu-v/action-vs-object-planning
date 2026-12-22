"""Slate ablation on the ORIGINAL environments (unmodified models and planner code).

Trains Mixed-300 (100 standard + 200 dense, 700 epochs) per seed, then evaluates
Variant B with top_objects = 10 (paper default) and top_objects = all objects, and
records, for the initial state, which action types have an empty candidate slate
(an action whose slate is empty is skipped by Models/VariantB.plan_one_step).
"""
import argparse, json, os, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "orig"))
import numpy as np
import torch

from Core import env, dataset, training, task  # noqa: E402
from Models import VariantB  # noqa: E402
from Core.planning_utils import ACTION_TYPES  # noqa: E402

TASKS = {"log": task.TASK_LOG, "archive": task.TASK_ARCHIVE_LOGS, "refactor": task.TASK_REFACTOR,
         "deploy": task.TASK_DEPLOY, "config": task.TASK_BACKUP_CONFIG, "test": task.TASK_RUN_TESTS}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--epochs", type=int, default=700)
    ap.add_argument("--out", required=True); ap.add_argument("--workdir", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    a.out = str(Path(a.out).resolve())
    Path(a.workdir).mkdir(parents=True, exist_ok=True); os.chdir(a.workdir)
    out = open(a.out, "a")
    for seed in a.seeds:
        set_seed(seed)
        data = dataset.generate_dataset(n_standard=100, n_dense=200)
        models = training.train_models(data, epochs=a.epochs, verbose=False)
        for envcfg in ["standard", "dense"]:
            env.create_world(config=envcfg)
            snap = dataset.snapshot_world()
            for k in [10, 10**6]:
                empty = [t for t in ACTION_TYPES
                         if not VariantB.candidate_objects_for_action(models, t, snap, top_k=k)]
                run_slate = VariantB.candidate_objects_for_action(models, "RUN", snap, top_k=k)
                out.write(json.dumps(dict(kind="slate", train_seed=seed, env=envcfg,
                                          top_k=("10" if k == 10 else "all"), empty_actions=empty,
                                          run_slate=run_slate, n_files=sum(1 for o in snap["objects"] if o.startswith("file:")))) + "\n")
            for tname, tdef in TASKS.items():
                for k in [10, 10**6]:
                    env.create_world(config=envcfg)
                    planner = (lambda m, s, g, kk=k: VariantB.plan_one_step(m, s, g, top_objects=kk))
                    res = task.run_task_with_trace(tdef, models, planner, VariantB.bind_object_to_action,
                                                   max_steps=10, verbose=False)
                    out.write(json.dumps(dict(kind="plan", train_seed=seed, env=envcfg, task=tname,
                                              top_k=("10" if k == 10 else "all"), success=bool(res["success"]),
                                              steps=res["steps"],
                                              trace=[(t["action"], list(t["args"])[:2]) for t in res["trace"]])) + "\n")
            out.flush()
        print("seed", seed, "done", flush=True)


if __name__ == "__main__":
    main()
