# experiments/fs: reproduction and controlled-N / controlled-d sweep

Nothing in `Core/`, `Models/` or `run_*.py` at the repo root was modified. The
original code is copied unchanged into `orig/` and imported from there.

All scripts are CPU-only. Use one torch thread per process: with 2 threads on a
shared, loaded machine, training ran about 20x slower (OpenMP oversubscription).

```bash
cd experiments/fs
export OMP_NUM_THREADS=1

# 0. Confound checks on the unmodified perception code -> results/confounds.json
python confounds.py

# 1. Baseline reproduction (original filesystem env, original code)
#    Mixed-300 = 100 standard + 200 dense trajectories, 700 epochs, 10 training seeds
python baseline.py --seeds 0 1 2 3 4 5 6 7 8 9 --out logs/baseline_mixed300.jsonl --workdir work/bm1
#    Configuration A (Standard-100)
python baseline.py --seeds 0 1 2 3 4 5 6 7 8 9 --n_standard 100 --n_dense 0 --out logs/baseline_std100.jsonl --workdir work/bs1
#    Determinism check: seed 42, 3 evaluation seeds
python baseline.py --seeds 42 --eval_runs 3 --out logs/baseline_seed42_3runs.jsonl --workdir work/b42
#    Slate ablation in the original envs (top_objects 10 vs all) + empty-slate log
python baseline_topk.py --out logs/baseline_topk.jsonl --workdir work/btk

# 2-5. Controlled-N sweep with genuine d (in-memory world, see fsexp/world.py)
python fsexp/run.py --threads 1 --seeds 0 1 2 3 4 --out logs/fs_gauss_mean_a.jsonl
python fsexp/run.py --threads 1 --seeds 5 6 7 8 9 --out logs/fs_gauss_mean_b.jsonl
#    same sweep with the ORIGINAL tiled/padded embedding (d = OBJECT_DIM)
python fsexp/run.py --threads 1 --emb orig --d 64 128 256 --seeds 0 1 2 3 4 --out logs/fs_orig_mean.jsonl
#    max pooling instead of mean pooling
python fsexp/run.py --threads 1 --pooling max --d 64 256 --seeds 0 1 2 3 4 --out logs/fs_gauss_max.jsonl
python fsexp/run.py --threads 1 --pooling max --d 32 128 --seeds 0 1 2 3 4 --out logs/fs_gauss_max_b.jsonl

# Pure numerical probe of the bound d/(2(N-1)) = ln N (no agent)
python probe_superposition.py

# Tables and plots -> results/*.csv, plots/*.png
python analyze.py baseline main orig max probe
```

### Round-1 review runs (see RESULTS.md §7)
```bash
# R1: step-1 dump of Variant B in the original envs (scores, goal terms, effect probs, ties)
python r1_step1_dump.py --out logs/r1_step1_wd_bm1.jsonl --workdir work/bm1   # same dir as baseline_mixed300
python r1_step1_dump.py --out logs/r1_step1_wd_btk.jsonl --workdir work/btk   # same dir as baseline_topk
python r1_step1_dump.py --out logs/r1_step1.jsonl --workdir work/r1            # a third dir (path effect)
python r1_analyze.py logs/r1_step1_wd_bm1.jsonl logs/baseline_mixed300.jsonl
# R2: pointer-query ablation + template baseline in the original controlled world
python fsexp/r3.py r2 --eps 50 --out logs/r2_pointer.jsonl
# R3: named world (names embedded, target varies), selection probe only
python fsexp/r3.py r3 --seeds 0 1 2 --eps 40 --out logs/r3_named_a.jsonl
python fsexp/r3.py r3 --seeds 3 4 --eps 40 --out logs/r3_named_b.jsonl
python fsexp/r3.py r3 --d 512 --seeds 0 1 2 --eps 40 --out logs/r3_named_d512.jsonl
python fsexp/r3.py r3 --d 512 --seeds 3 4 --eps 40 --out logs/r3_named_d512b.jsonl
python fsexp/r3.py r3data --d 64 128 256 --seeds 0 1 2 --eps 40 --n_big 100000 --steps_big 15000 --out logs/r3_named_data.jsonl
# R5: full planner traces (d=64, seeds 0-2)
python fsexp/r5_traces.py --out logs/r5_traces.jsonl
# R2-R5 tables (seed-clustered bootstrap) -> results/r{2,3,4,5}_*.md
python analyze_r.py r4; python analyze_r.py r2; python analyze_r.py r3; python analyze_r.py r5
```
Note: results of the original code depend on the working directory, because
`Core/env.py::run_file` writes Python's "can't open file '<absolute path>'" error
into `logs/*.log`, and that text is embedded (RESULTS.md §1.3).

## What `fsexp/` changes, and why

* **Embedding (`fsexp/world.py`, `emb="gauss"`).** Every hashed string is mapped to
  `d` i.i.d. standard normals drawn from `numpy.random.default_rng(seed)` with the
  seed taken from the first 8 bytes of its SHA-256. A file is
  `(z(content) + z(meta)) / sqrt(2)` with the same metadata string as
  `Core/perception.py` (`FILE|suffix|parent|len`); a directory is
  `z(DIR|name|n_children)`. There is no tiling and no zero-padding, so all `d`
  coordinates carry independent information. The draws are nested (the d=64 vector
  is the prefix of the d=128 vector). `emb="orig"` reproduces the original encoder
  (32 hash bytes tiled to 64, scaled to [0,1], content and metadata concatenated,
  truncated or zero-padded to d).
* **Controlled-N world.** Directories `docs scripts logs tmp data`; files
  `scripts/sum.py`, `data/numbers.txt`, the target `docs/summary_day1.txt` (fixed
  content) and N-1 distractor `docs/<word>.txt` files with random content. The
  distractor names come from a fixed pool split around the target's name, and the
  number sorted before the target is drawn uniformly, so the target's
  snapshot-local slot is uniform over the N docs positions. File names are not part
  of the embedding (as in the original). Actions follow `Core/env.py`; RUN writes
  `logs/<stem>.log` without a subprocess.
* **Training data** (per d and seed, 600 one-step trajectories, N uniform in 2..60):
  30% `MOVE target -> tmp` (identity demo), 30% `RUN scripts/sum.py` (log demo),
  15% `MOVE random distractor -> data`, 15% `WRITE random distractor`, 10% `READ
  random distractor`. The original sub-models are trained with the original
  `Core/training.py` (700 epochs, full batch, Adam 1e-3).
* **Tasks.** `ident`: move exactly the target to tmp (task-aware oracle
  destination, as in `Models/VariantB.bind_object_to_action`); `category`: move any
  docs file to tmp; `log`: create `logs/sum.log`. Score goals: `{"docs":1}` for
  ident and category, `{"logs":1}` for log; scoring uses the original
  `score_transition`.
* **Argument heads** (same samples, same epochs):
  `slot` = original goal-blind `FileArgNet(global) -> slot logits`;
  `slot_goal` = `MLP(global ++ goal) -> slot logits`;
  `pointer` = `q = MLP(global ++ goal)`, score_i = <q, e_i>;
  `perobj` = `MLP(e_i ++ goal)` per object, no global vector (breaks the
  global-pooling property).
* **Evaluation.** At each N in {2,4,6,8,10,12,15,20,25,30,40,50,60}:
  30 held-out environment draws for the one-step selection probe (rank of the
  target among all files under each head), and 10 held-out draws for full Variant B
  planner episodes (max 10 steps). Seeds 0-9 are training seeds; each seed also has
  its own training-data draws and its own evaluation-environment draws.

## Files

* `fsexp/world_named.py`: R3 world (names embedded, target drawn per episode from a
  40-name pool disjoint from the distractor pool).

* `logs/*.jsonl`: raw per-run rows (baseline: per seed x env x task x variant;
  fsexp: `train`, `sel` (per episode, ranks for every head) and `plan` (per
  episode: seed, d, N, head, top_k, task, success, steps, first 4 actions)).
* `results/*.csv`: summaries with 95% Wilson intervals, N* tables.
* `plots/*.png`: success vs N per d, selection vs N, N* vs d with the paper's curve.
* `RESULTS.md`: findings.
