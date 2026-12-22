"""Quantitative checks of the three confounds, on the unmodified perception code.

Writes results/confounds.json and prints a short report.
"""
import json, os, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "orig"))
import numpy as np  # noqa: E402

wd = Path(tempfile.mkdtemp(dir=HERE / "work"))
os.chdir(wd)
from Core import env, perception  # noqa: E402

report = {}

# --- Confound 1: embedding dimension -------------------------------------------------
v = perception.hash_to_vec("hello")
report["hash_to_vec_len"] = int(len(v))
report["hash_to_vec_unique_values"] = int(len(np.unique(v)))
report["hash_to_vec_is_tiled_32"] = bool(np.allclose(v[:32], v[32:64]))
report["hash_value_range"] = [float(v.min()), float(v.max())]

for cfg in ["standard", "dense"]:
    env.create_world(cfg)
    for D in [32, 64, 128, 256]:
        perception.OBJECT_DIM = D
        # re-bind default argument of project()
        perception.project.__defaults__ = (D,)
        objs, g = perception.encode_world(env.ROOT)
        M = np.stack(list(objs.values()))
        files = np.stack([v for k, v in objs.items() if k.startswith("file:")])
        rank = int(np.linalg.matrix_rank(M))
        nonzero_dims = int((np.abs(M).sum(0) > 0).sum())
        # number of distinct (non-duplicated) columns = information-carrying dims
        distinct_cols = int(len(np.unique(np.round(M.T, 6), axis=0)))
        # per-object: how many distinct values
        uniq = float(np.mean([len(np.unique(r)) for r in M]))
        # cosine similarity between files (common-mode offset makes them all similar)
        Fn = files / np.linalg.norm(files, axis=1, keepdims=True)
        C = Fn @ Fn.T
        off = C[~np.eye(len(C), dtype=bool)]
        report[f"{cfg}_D{D}"] = dict(n_objects=len(M), matrix_rank=rank, nonzero_dims=nonzero_dims,
                                     distinct_dims=distinct_cols, mean_unique_values_per_obj=uniq,
                                     file_pair_cosine_mean=float(off.mean()),
                                     file_pair_cosine_min=float(off.min()))

# --- Confound 2: what the argument nets see ----------------------------------------
report["argnet_inputs"] = ("FileArgNet/DirArgNet input = snapshot['global'] only (Models/VariantB.py "
                           "candidate_objects_for_action); goal enters only in score_transition over "
                           "the top_objects slate (default 10). PolicyNet, WorldModel, "
                           "ObjectEffectModel are also goal-blind.")

# --- Structural reachability for Variant B -----------------------------------------
# Variant B binder: CREATE -> (dir, 'new_file.txt', ...) always; WRITE/REPLACE/READ/RUN/MOVE
# act on existing objects only. So a file whose *name* does not already exist can never be made.
reach = {}
for cfg in ["standard", "dense"]:
    env.create_world(cfg)
    names = {p.name for p in env.ROOT.rglob("*") if p.is_file()}
    reach[cfg] = {
        "summary(docs/summary_day1.txt)": "summary_day1.txt" in names,
        "log(logs/sum.log via RUN scripts/sum.py)": (env.ROOT / "scripts/sum.py").exists(),
        "archive(any .log -> tmp)": any(n.endswith(".log") for n in names) or (env.ROOT / "scripts/sum.py").exists(),
        "config(config/settings.yaml -> tmp)": (env.ROOT / "config/settings.yaml").exists(),
        "deploy(bin/app.exe -> web)": (env.ROOT / "bin/app.exe").exists() and (env.ROOT / "web").exists(),
        "refactor(src/main.py -> tests)": (env.ROOT / "src/main.py").exists() and (env.ROOT / "tests").exists(),
        "test(RUN tests/test_main.py)": (env.ROOT / "tests/test_main.py").exists(),
    }
report["variantB_reachable"] = reach

out = HERE / "results" / "confounds.json"
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
