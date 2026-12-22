# Replication results

All code here was written from scratch, except the runs labelled "original code". The unit of replication is the **training seed**: the
environment and planner are deterministic, so repeated evaluation runs of one model add no information.
`REPRODUCE.md` has the commands.

## R1. The committed d-N scaling curves are not measurements

Branch `scaling-experiment-setup-7824869271247364182` commits a 17-cell table (100% falling to 0-40% as N grows, shifting right with d) and says it
"validates the theoretical prediction". In `ScalingExperiment/run_experiment.py` those 17 numbers are literals behind a `--synthetic` flag, and
the "observed collapse point" text is also hard-coded. The first commit message says the report was generated "based on theoretical
predictions and qualitative trends".

We ran the script without the flag (700 epochs, its own settings): **0% in all 17 cells** (`results/original_code/scaling_real_run.txt`).
It cannot score above 0, for two independent reasons (`scaling_why_zero.txt`): `docs/target.txt` is not in the trained object index, so the planner masks it out;
and if it were chosen, the binder sends every non-`.log` file to `docs`, never to `tmp`, which is where success is checked.

d was not a real variable there either. Object vectors are SHA-256 bytes (32 numbers) tiled to 64 and then truncated or zero-padded. d=256 is d=128
plus 128 zeros. d=64 drops the metadata half of every file vector. The 41 dense-world vectors have rank 32, 41 and 41 at d = 64, 128 and 256.

## R2. The original headline numbers, over 10 training seeds

Successes for Variant B. In the rebuild, embeddings match the original code to float32. A reviewer also ran the original planner, binder and
environment on the rebuilt networks: 42 of 42 task outcomes agreed (one rebuild bug found that way, overwriting on file collisions, is fixed here).

| Claim (README) | README | Rebuild |
|---|---|---|
| Archive, standard world (9 objects), mixed-300 | 100% | 8/10 |
| Archive, dense world (41 objects), mixed-300 | 0% | 2/10 |
| Log task, 300 standard trajectories | ~100% | 3/10 |
| Log task, 500 standard trajectories ("collapse") | ~0% | 6/10 |
| Log task, 100 / 1000 trajectories | 100% / 0% | 9/10 / 5/10 |
| Archive, width 1600 at depth 2 | 0% | 2/3 |

- The archive gap replicates (Fisher p = 0.02). A separate 10-seed run of the original code on branch `claude/pooling-ceiling-alt` gives the same picture (80% and 20%).
- "Statistical gravity" does not replicate: 300 vs 500 goes the wrong way (p = 0.37). 100 vs 1000 is p = 0.14, so a mild decline is not excluded.
- Training is not bit-reproducible between processes. Directory order in a Python set changes the order of a float sum, and training amplifies it. In 20 repeated goal-blind runs, 19 gave the same
  archive outcome; pooled seed 7 flipped, so the dense 2/10 was 1/10 on the repeat. Fixing `PYTHONHASHSEED` gave identical repeats (`repeat_seed7.txt`, one pair). Differences of one seed mean nothing here.
- The width claim cannot be judged from 3 seeds. The 75M-parameter run was not attempted.
- The original code at its own seed 42 gives archive 100% standard and 0% dense, and also **config 100% dense**.
- The README's "4 objects" standard world has 9 by the encoder's own count (4 files, 5 directories).

## R3. The dense-world failure is not evidence about pooling

Two problems, both visible in the published code:

1. **The selection heads never see the goal.** The action, file, directory and effect networks take the state only. The goal enters through a hand-written score
   and through the binder's destination rule. In the dense world the published agent's first (action, object) pick is the same for all 7 goals in all 10 seeds.
2. **The success test can be met without grounding.** Archive counts any `.log` in `tmp` within 10 steps. A goal-blind *unpooled* agent reaches it in 8/10 seeds, but its
   traces show it moving unrelated files one after another until a log comes up (`results/fs_traces.jsonl`).
   With a shorter list (N=20) the same agent scores 0/10, so its 8/10 is a matter of what precedes the logs in the list.

So we also score the **first pick**: does the agent's first action name the task's object, with an action the demonstrations use on it?
(`src/first_pick.py results/fs.jsonl`; 10 seeds x 5 tasks. The last column ignores the action type and credits, for example, MOVE on a file the task needs RUN on.)

| Selection heads see | N | goal given | archive, any success | archive, first pick | all 5 tasks, first pick | object only |
|---|---|---|---|---|---|---|
| mean-pooled, d=128 (published) | 41 | no | 2/10 | 0/10 | 8/50 | 18/50 |
| unpooled, one slot per object | 41 | no | 8/10 | 0/10 | 9/50 | 18/50 |
| mean-pooled (published) | **20** | no | 0/10 | 0/10 | 9/50 | 18/50 |
| all zeros (state-blind) | 41 | no | 0/10 | 0/10 | 10/50 | 12/50 |
| mean-pooled | 41 | **yes** | 10/10 | 10/10 | 43/50 | 43/50 |
| unpooled | 41 | yes | 10/10 | 10/10 | 50/50 | 50/50 |
| all zeros (**state-blind**) | 41 | yes | 10/10 | 10/10 | 41/50 | 45/50 |
| mean-pooled | 20 | yes | 10/10 | 10/10 | 34/50 | 34/50 |
| mean-pooled | **441** | yes | 10/10 | 10/10 | 39/50 | 45/50 |
| all zeros | 20 / 441 | yes | 10/10 / 10/10 | 10/10 / 10/10 | 29/50 / 38/50 | 34/50 / 41/50 |

- Giving the heads the goal is **sufficient** to fix dense archive with the pooling untouched (10/10 vs 2/10, p = 7e-4; at N=20, 10/10 vs 0/10, p = 1e-5).
  This also adds a per-trajectory task label in training, so it is extra supervision as well as extra input.
- Without the goal the score cannot tell pooled from unpooled: one fixed first pick can suit few of the five tasks. The published agent's first
  pick is usually `MOVE config/settings.yaml`, whatever the goal. That is why the *config* task succeeds in 8/10 seeds.
- The published agent already fails at N=20, below the preprint's N* of 22 for d=128, so the ceiling does not explain that failure. The goal-conditioned success at N=441
  does not test the ceiling, because a state-blind agent succeeds there too.
- With the goal, a state-blind agent scores close to the pooled one (41 vs 43, 29 vs 34, 38 vs 39). The dense world always starts identical, so this benchmark, as built, cannot
  detect a pooling ceiling. A valid test needs worlds that differ between episodes, a goal input, and a first-pick metric.
- With the goal, unpooled (50/50) does beat pooled (43/50). Seeing nothing gives 41/50, so this gap is not evidence of a ceiling either.
- Deploy is the only task whose demonstration edits one file and then moves another. State-reading agents loop on the first step because the binder writes `content_placeholder`, a file state
  never seen in training. Writing the demonstrated text instead lifts unpooled deploy from 2/10 to 10/10 and pooled from 8/10 to 10/10.
- Goal input is not a cure-all: in the standard world, which has no archive demonstrations, it drops archive from 8/10 to 0/10.

## R4. Same pooled vector, different readers

Scene: N of K=128 keys, V=4 values each, random Gaussian codes, z = mean in R^d. N* is the largest tested N with at least 90% per-query accuracy at it and below (5 seeds x 20 scenes per cell).

| d | N* matched filter | matched-filter prediction | N* joint reader, no ridge | N* joint reader, ridge | any reader, distractors unknown (Prop. 5, V=4) |
|---|---|---|---|---|---|
| 8 | 1 | 1.2 | 0 | 1 | 4.7 |
| 16 | 2 | 2.4 | 1 | 2 | 8.9 |
| 32 | 6 | 4.8 | 3 | 6 | 17.3 |
| 64 | 8 | 9.5 | 8 | 12 | 34.1 |
| 128 | 16 | 19.0 | 32 | 32 | 67.8 |
| 256 | 32 | 38.1 | 96 | 128 (all keys) | 135.0 |

- The matched-filter formula fits 252 simulated cells (RMSE 0.011, mean error -0.0002, worst 0.067). It is exact without noise and approximate with it.
- At d >= 128 a joint reader gets 2-4x further than the matched filter on identical vectors. With noise at half the signal rms the gap shrinks to none at d=128 and 48 vs 32 at d=256.
- For d <= 32 the joint reader is no better, and without ridge it is worse. That limits this reader, not necessarily the vector.
- Ridge was added after we saw a dip at d=256 under noise. The dip is an interpolation peak at 2 atoms per dimension: it moves with dictionary size and any ridge removes it (`src/nnls_peak.py`).
- A designed code decodes all 8,400 test scenes exactly at **d=15 for every tested N up to 128**, from the mean stored as float32, with N given.

**The preprint's threshold, tested on its own terms.** Codes are fresh Gaussians per scene. The reader knows the queried object's codes and a fraction f of the others'.

| d | N | bound at f=0 (Prop. 5) | ridge reader, f=0 | f=0.5 | f=1 | discrete joint reader, f=1 |
|---|---|---|---|---|---|---|
| 32 | 16 | 0.924 | 0.662 | 0.742 | 0.941 | 0.995 |
| 64 | 32 | 0.919 | 0.655 | 0.742 | 0.932 | 1.000 |
| 128 | 64 | 0.917 | 0.682 | 0.750 | 0.934 | 1.000 |
| 32 | 32 | 0.731 | 0.542 | 0.596 | 0.695 | 0.652 |
| 64 | 64 | 0.729 | 0.524 | 0.587 | 0.679 | 0.620 |

- Ridge is close to, but not, the best f=0 reader, and the bound is loose at V=4.
- No f=0 cell exceeds the bound in any of the 20 (d, N) pairs tested. Known codes break it: 0.995-1.000 where it allows 0.92.
- So the equation is a true limit when distractors are unknown to the reader, and false when the reader knows the dictionary. The published agent's dictionary is fixed, so it could be learned.
- Most published N* values do not solve the published equation. They agree with its roots within about 18% up to d=512, then fall below them by 14%, 27% and 35% at d = 1024, 2048, 4096 (94, 142, 228 against 109.9, 195.2, 350.5). (Values as quoted
  on branch `claude/pooling-ceiling-alt`; we could not open the PDF.)

## R5. Learned encoders at equal memory

**UNDER REVISION:** review found this section unfair to slots (readout, scope of the wide-pooling control). Fairness runs are in progress; do not cite yet.

Task: a scene of N distinct keys out of 32, each with one of 8 values. The encoder compresses the scene to d floats before the query is known; an MLP then answers "what value does key k have?". Chance is 12.5%.
All codes and networks are trained end to end. Mean accuracy over 3 seeds. Full tables: `src/analyze_learned.py`; every number is a lower bound, since longer training can raise it.

**Main grid, 5,000 steps** (mean pooling / slot attention with d/8 slots of 8 dims, so the same d floats):

| d | N=4 | N=8 | N=16 | N=32 (all keys present) |
|---|---|---|---|---|
| 8 | .57 / .74 | .39 / .42 | .28 / .29 | .23 / .25 |
| 16 | .82 / .89 | .58 / .63 | .40 / .42 | .30 / .45 |
| 32 | .98 / .98 | .81 / .83 | .60 / .61 | .43 / .65 |
| 64 | 1.00 / 1.00 | .97 / .96 | .85 / .85 | .66 / .82 |
| 128 | 1.00 / 1.00 | 1.00 / .99 | .99 / .97 | .95 / .94 |

**N=16, 20,000 steps:**

| Encoder (memory = d floats) | d=32 | d=64 |
|---|---|---|
| mean, frozen random codes | .57 | .82 |
| mean, learned codes | .60 | .90 |
| slot attention, d/8 slots | .82 | .92 |
| **mean pooling in 512 dims, then an MLP down to d** | **.91** | **1.00** |

- **At equal memory, slots fall with N and rise with d just as pooling does.** They do not escape. With memory that grows with N (one 8- or 16-dim slot per object) accuracy stays at .98-1.00 up to N=32.
- **Slots can still beat a plain d-dimensional mean at equal memory**, by up to 22 points. So "slots only win through memory" is also wrong.
- **That advantage is not specific to slots.** Mean pooling in a wide space followed by a nonlinear compression to the same d floats beats slot attention at both sizes tested, in every seed. What a plain mean lacks here is
  nonlinear compression, not object separation. This control was added after we saw the slot advantage. It has more parameters (432k against 129k) and was run at N=16 only, and slot attention may still be undertrained.
- One narrow slot per object (N slots of d/N dims) is no better: at N=16 and d = 32, 64, 128 it gets .30, .80, .97 at 5,000 steps.
- **Query before pooling.** A mean that sees the query first gets .95-1.00 up to N=16, even with d=8. At N=32 it was at or near chance after 5,000 steps (.13-.17 over 6 runs). That is a training failure: after 20,000 steps the six runs reach 0.79-1.00.
  It re-reads all objects for every query, so its storage is not d floats.
- An earlier version of this sweep was undertrained and was dropped (`results/learned_v1_dropped.jsonl`).

## R6. Controls run on the two partner branches

Commits checked: `fd0e8db` (v2) and `dc67283` (alt). Both infer from a repaired agent's success that the pooled vector is not what blocks grounding. Neither reran its repaired agent with that vector removed,
so we did, with their own code and zeros in its place in training and test. (`v2` also has a per-object scorer that never sees the pooled vector and scores at least 99%, which already points the same way.)

**`claude/pooling-ceiling-v2`: "a pooled-query pointer does not collapse"** (`src/v2_blind_pointer.py`, 5 seeds x 30 scenes per N). Target picked first, over N = 2 to 60:

| d | with the pooled vector | zeros instead |
|---|---|---|
| 32 | 894/900 | 900/900 |
| 64 | 894/900 | 900/900 |
| 128 | 879/900 | 900/900 |
| 256 | 851/900 | 900/900 |

The pointer does as well or better without the pooled vector. The target file is the same in every episode, so a constant query finds it, and the pointer sees every object vector
separately. The result shows that per-object access suffices. It says nothing about what the pooled vector holds. `v2` itself notes that its target is fixed and that a changing one
"would test something else". Its separate finding, that the collapse of the published list-index head does not depend on d, is unaffected.

**`claude/pooling-ceiling-alt`: interface repair** (`src/alt_blind_repair.py`, 3 seeds, 1,260 trials per arm). Its worlds are perturbed between episodes, so this is a fairer test.

| Agent | Success (range over seeds) |
|---|---|
| released interface (their number, 5 seeds) | 8% |
| repaired, pooled state (their number 79%) | 79% (77-82%) |
| repaired, state replaced by zeros | 59% (57-61%) |

About 50 of the 71 points gained come without any state. The pooled vector adds about 20, consistently in all three seeds. So "the pooled state had carried most of the needed information" does not follow,
but the pooled state does help here. Summary needs no file index and scores 100% in both arms; without it the figures are 75% pooled and 52% blind. The branch's narrower conclusion, that pooling did not cause the released
agent's failures, stands.

**`v2`: "dense failures are action-type failures, not object-selection failures".** True for its Log and Test tasks, which need RUN. Not for Archive: in its own traces all 10 seeds open with MOVE, the correct action type,
on a file that is not a log (`experiments/fs/logs/baseline_mixed300.jsonl`).

**`v2`: post-pool noise is "the one regime" with a decoder-independent cost of mean pooling.** Within its setting, where the reader knows the codebook, additive codes are a second one (THEORY 8). Outside it, unknown Gaussian distractors are another (THEORY 7).

**Where all three agree.** Three reruns of the published setup, all with training seeds 0-9, give similar archive rates (standard / dense): 80/20% here, 70/10% on `v2`, 80/20% on `alt`. All three find that the argument heads never see the goal, that the encoder's d is
not a real dimension, that several published N* values do not solve their equation, and that a finite dictionary can be decoded past the threshold. `v2` and `alt` also report that Summary, the preprint's main grounding task, cannot be solved by
Variant B at all: its binder can only create `new_file.txt`. We confirmed that by reading `bind_object_to_action`; our own runs always score 0 on it.
