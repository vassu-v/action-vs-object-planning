# Commands

Python 3.13, `pip install torch numpy scipy`. Run from `replication/src` with `OMP_NUM_THREADS=1`. Sweeps use 4 processes. Set `PYTHONHASHSEED=0` for repeatable filesystem runs (the committed runs did not, see RESULTS R2). About 4 CPU-hours for the filesystem and decoder parts, and about 20 for the learned part.

```bash
python run_fs.py ../results/fs.jsonl                 && python analyze_fs.py ../results/fs.jsonl && python first_pick.py ../results/fs.jsonl
python pooled_vs_not_small.py ../results/fs_traces.jsonl
python v2_blind_pointer.py <v2 checkout>/experiments/fs/fsexp > ../results/v2_blind_pointer.jsonl
for s in 0 1 2; do python alt_blind_repair.py <alt checkout> ../results/alt_blind_repair.jsonl $s; done
python decoders.py ../results/decoders.jsonl         && python analyze_dec.py ../results/decoders.jsonl
RIDGE=0 python decoders.py ../results/decoders_ridge0.jsonl
python check_formulas.py ../results/decoders.jsonl
python nnls_peak.py ../results/nnls_peak.json
python known_fraction.py ../results/known_fraction.jsonl && python known_fraction.py ../results/known_fraction.jsonl show
python known_all_icm.py ../results/known_all_icm.json
python learned.py ../results/learned.jsonl 3 5000; python learned.py ../results/learned.jsonl 3 5000 split; python learned.py ../results/learned.jsonl 3 20000 long
python learned.py ../results/learned.jsonl 3 20000 longq; python learned.py ../results/learned.jsonl 3 20000 wide
python learned.py ../results/learned.jsonl 3 20000 w80; python learned.py ../results/learned.jsonl 3 20000 attn; python learned.py ../results/learned.jsonl 3 60000 slotlong
python analyze_learned.py ../results/learned.jsonl
```

`results/original_code/` holds runs of the unmodified code: `run_train.py --n_standard 100 --n_dense 200 --epochs 700 --seed 42` and `run_benchmark.py --runs 1` on `main`, and
`ScalingExperiment/run_experiment.py` followed by `src/scaling_why_zero.py` on the scaling branch.
`results/learned_v1_dropped.jsonl` is the abandoned first learned sweep (undertrained; see the docstring of `learned.py`).
