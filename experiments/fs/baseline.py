"""Baseline reproduction of the original testbed (unmodified code copied to orig/).

For each training seed: generate Mixed data (n_standard + n_dense), train all
sub-models for `epochs`, then evaluate Variant A and B on the seven tasks in the
standard and dense environments. Results go to a JSONL file, one row per run.

Run from any directory; a private working directory is used for creature_world/.
"""
import argparse, json, os, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "orig"))

import numpy as np
import torch

torch.set_num_threads(2)

from Core import env, dataset, training, task  # noqa: E402
from Models import VariantA, VariantB  # noqa: E402

TASKS = {
    "log": task.TASK_LOG, "summary": task.TASK_SUMMARY, "refactor": task.TASK_REFACTOR,
    "archive": task.TASK_ARCHIVE_LOGS, "deploy": task.TASK_DEPLOY,
    "config": task.TASK_BACKUP_CONFIG, "test": task.TASK_RUN_TESTS,
}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--n_standard", type=int, default=100)
    ap.add_argument("--n_dense", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=700)
    ap.add_argument("--eval_runs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", required=True)
    a = ap.parse_args()

    a.out = str(Path(a.out).resolve())
    wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    os.chdir(wd)
    out = open(Path(a.out), "a")
    for seed in a.seeds:
        set_seed(seed)
        t0 = time.time()
        data = dataset.generate_dataset(n_standard=a.n_standard, n_dense=a.n_dense)
        t1 = time.time()
        models = training.train_models(data, epochs=a.epochs, verbose=False)
        t2 = time.time()
        print(f"seed {seed}: data {t1-t0:.1f}s ({len(data)} samples) train {t2-t1:.1f}s", flush=True)
        for envcfg in ["standard", "dense"]:
            for tname, tdef in TASKS.items():
                for var in ["A", "B"]:
                    for r in range(a.eval_runs):
                        set_seed(100 + r)
                        env.create_world(config=envcfg)
                        if var == "A":
                            res = task.run_task_with_trace(tdef, models, VariantA.plan_one_step, None,
                                                           max_steps=a.steps, verbose=False)
                        else:
                            res = task.run_task_with_trace(tdef, models, VariantB.plan_one_step,
                                                           VariantB.bind_object_to_action,
                                                           max_steps=a.steps, verbose=False)
                        trace = [(t["action"], list(t["args"])[:2]) for t in res["trace"]]
                        row = dict(exp="baseline", train_seed=seed, eval_seed=100 + r, env=envcfg,
                                   task=tname, variant=var, success=bool(res["success"]),
                                   steps=res["steps"], epochs=a.epochs, n_standard=a.n_standard,
                                   n_dense=a.n_dense, trace=trace)
                        out.write(json.dumps(row) + "\n"); out.flush()
        print(f"seed {seed}: eval done {time.time()-t2:.1f}s", flush=True)


if __name__ == "__main__":
    main()
