# Replication results

All code here was written from scratch, except the runs labelled "original code". The unit of replication is the **training seed**: the
environment and planner are deterministic, so repeated evaluation runs of one model add no information.
Regenerate the tables with `src/analyze_fs.py`, `src/analyze_dec.py`, `src/check_formulas.py` and `src/analyze_learned.py`.

## R1. The committed d-N scaling curves are not measurements

Branch `scaling-experiment-setup-7824869271247364182` commits a 17-cell table (100% falling to 0% as N grows, shifting right with d) and says it
"validates the theoretical prediction". In `ScalingExperiment/run_experiment.py` those 17 numbers are literals behind a `--synthetic` flag, and
the "observed collapse point" text is also hard-coded. The first commit message says the report was generated "based on theoretical
predictions and qualitative trends".

We ran the script without the flag (700 epochs, its own settings): **0% in all 17 cells** (`results/original_code/scaling_real_run.txt`).
It cannot score above 0, for two independent reasons (`scaling_why_zero.txt`): `docs/target.txt` is not in the trained object index, so the planner masks it out;
and if it were chosen, the binder sends every non-`.log` file to `docs`, never to `tmp`, which is where success is checked.

d was not a real variable there either. Object vectors are SHA-256 bytes (32 numbers) tiled to 64 and then truncated or zero-padded. d=256 is d=128
plus 128 zeros. d=64 drops the metadata half of every file vector. The 41 dense-world vectors have rank 32, 41 and 41 at d = 64, 128 and 256.

## R2. The original headline numbers, over 10 training seeds

Successes out of 10 seeds for Variant B (rebuild; embeddings match the original code to float32 on both worlds):

| Claim (README) | README | Here |
|---|---|---|
| Archive, standard world (9 objects), mixed-300 | 100% | 6/10 |
| Archive, dense world (41 objects), mixed-300 | 0% | 1/10 |
| Log task, 300 standard trajectories | ~100% | 4/10 |
| Log task, 500 standard trajectories ("collapse") | ~0% | 5/10 |
| Log task, 100 / 1000 trajectories | 100% / 0% | 7/10 / 4/10 |
| Archive, width 1600 at depth 2 | 0% | 1/3 |

- The archive gap replicates in direction. "Statistical gravity" does not (300 vs 500: Fisher p = 1.0; 100 vs 1000: p = 0.37, so a mild trend is not excluded).
- The width claim is not supported, but 3 seeds cannot refute it. The 75M depth+width run was not attempted.
- The original code at its own seed 42 gives archive 100% standard and 0% dense, and also **config 100% dense**.
- The README's "4 objects" standard world has 9 objects by the encoder's own count (4 files, 5 directories).

## R3. Why dense archive fails: the selection heads never see the goal

In the published agent the action, file, directory and effect networks take the state only. The goal enters through a hand-written score that rewards
"logs"/"tmp"/"docs" files whose predicted effect exceeds 0.5. In the dense world the agent makes the *same* first (action, object) pick for all 7 goals in every
seed (mean distinct picks 1.0). It "solves" config because that shared pick happens to be `config/settings.yaml`.

Dense world, successes over seeds. The only change to the agent between "no goal" and "goal" is that a goal one-hot is appended to those heads' input.

| State given to the heads | objects N | goal to heads | archive | config | refactor | test | deploy |
|---|---|---|---|---|---|---|---|
| mean-pooled, d=128 (published agent) | 41 | no | 1/10 | 8/10 | 0/10 | 0/10 | 0/10 |
| mean-pooled, d=128 | 41 | **yes** | **10/10** | 10/10 | 6/10 | 6/10 | 7/10 |
| no pooling, one slot per known object | 41 | no | 6/10 | 10/10 | 2/10 | 10/10 | 1/10 |
| no pooling, one slot per known object | 41 | yes | 10/10 | 10/10 | 9/10 | 9/10 | 0/10 |
| all zeros (**state-blind**) | 41 | no | 0/10 | 10/10 | 0/10 | 0/10 | 8/10 |
| all zeros (**state-blind**) | 41 | yes | **10/10** | 10/10 | 9/10 | 10/10 | 2/10 |
| mean-pooled, d=128 | 141 | yes | 5/5 | 5/5 | 4/5 | 4/5 | 0/5 |
| mean-pooled, d=128 | 441 | yes | 5/5 | 5/5 | 4/5 | 4/5 | 2/5 |
| mean-pooled, d=128 (published agent) | **20** | no | **0/10** | 8/10 | 1/10 | 0/10 | 0/10 |
| mean-pooled, d=128 | 20 | yes | 10/10 | 10/10 | 4/10 | 2/10 | 1/10 |

- Archive follows the goal input (N=41: Fisher p = 1e-4; N=20: p = 1e-5), not N: the published agent also fails at N=20, below the preprint's N* of 22 at d=128.
- A state-blind agent solves dense archive. The dense world always starts identical, so success there needs no information from the pooled vector and the
  benchmark cannot measure a pooling ceiling in either direction.
- The goal input is not a cure-all. In the standard world it drops archive from 6/10 to 0/10 (no archive demonstrations exist there), and
  refactor, test and deploy stay seed-dependent.

## R4. Same pooled vector, different readers

Scene: N of K=128 keys, V=4 values each, random Gaussian codes, z = mean in R^d. N* is the largest tested N with at least 90% per-query accuracy (5 x 20 scenes per cell).

| d | N* matched filter | matched-filter prediction | N* joint reader (non-negative ridge) |
|---|---|---|---|
| 8 | 1 | 1.2 | 1 |
| 16 | 2 | 2.4 | 2 |
| 32 | 6 | 4.8 | 6 |
| 64 | 8 | 9.5 | 12 |
| 128 | 16 | 19.0 | 32 |
| 256 | 32 | 38.1 | 128 (all keys) |

- At d=256 the joint reader gets 4x further on identical vectors, and is limited by K, not by failure. With noise at half the signal rms the gap shrinks to 48 against 32.
- For d <= 32 the joint reader has no advantage. That is a limit of this reader, not proof of a limit in the vector.
- A designed code decodes every one of 8,400 scenes exactly at **d=15 for N up to 128**, through a plain float32 mean (N given), including packed and extreme-value scenes. The preprint's threshold at d=15 is about 5.
- The exact matched-filter formula (derived in `src/check_formulas.py`) fits 252 simulated cells with mean error -0.0002.
- An early version without ridge dipped at d=256 under noise. That was an interpolation peak at 2 atoms per dimension (`src/nnls_peak.py`), not a grounding limit.
- The preprint's N* table (as quoted on branch `claude/pooling-ceiling-alt`; we could not open the PDF) does not solve its own equation d/(2(N-1)) = ln N: at d = 512, 1024, 2048, 4096
  it lists 71, 94, 142, 228 where the roots are 62.8, 109.9, 195.2, 350.5.

## R5. Learned encoders at equal memory

PENDING
