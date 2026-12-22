# RESULTS: reproduction, confounds, controlled-N / controlled-d sweep

Date: 2026-12-22. Branch: claude/pooling-ceiling-v2. CPU only, 1 torch thread per
process. All numbers below are counts out of a stated total; intervals are 95%
Wilson intervals that treat episodes as independent (they ignore clustering by
training seed, so they are too narrow for between-seed claims). Raw rows are in
`logs/`, tables in `results/`, figures in `plots/`.

## 0. Bottom line

1. The headline "B: Log 100%, Summary 0%" is only partly reproduced. With the
   paper's Mixed-300 / 700-epoch recipe and 10 training seeds, Variant B solves Log
   in the standard env for 7/10 seeds (CI 0.40-0.89), not 10/10. Summary is 0/10,
   but this is **guaranteed by the code, for any model**: Variant B's binder can
   only CREATE a file called `new_file.txt`, so `docs/summary_day1.txt` can never
   be produced. Summary 0% is not evidence about pooling or grounding.
2. The "Archive dichotomy" partly reproduces (standard 7/10, dense 1/10 Mixed-300),
   but the dense failures are **action-type failures**, not object-selection
   failures: in the dense env Variant B never chooses RUN (0 of 100 steps on Log
   and Test across 10 seeds), and enlarging the candidate slate from 10 to all
   objects changes no trace at all.
3. The reported d-sweep could not be reproduced and is not supported. With a
   perception where d is a real variable and a controlled-N world, Variant B's
   object-identity success falls with N **at the same rate for d = 32, 64, 128 and
   256**. The original slot-indexed argument net is at chance at every d. N* does
   not track d/(2(N-1)) = ln N.
4. The collapse comes from how the argument head is parameterised (a goal-blind,
   slot-indexed softmax over snapshot-local sorted positions), not from the
   capacity of the mean vector. A pointer head whose query comes from the pooled
   vector plus the goal, or a per-object scorer, selects the target 92-100% of the
   time at every N up to 60 and every d.
5. The bound d/(2(N-1)) = ln N does describe an abstract superposition read-out:
   pick the pooled member out of N candidates from the mean of N Gaussian vectors.
   There, the 50% point scales with d (about 1.4-1.5 times the predicted N*). No
   component of this agent performs that computation.

## 1. Baseline reproduction (original code, original environments)

Recipe: `run_train.py`-equivalent, Mixed-300 = 100 standard + 200 dense
trajectories, 700 epochs (12-15 s per training on 1 thread uncontended, so no
cutting was needed), 10 training seeds (0-9). Evaluation is **deterministic given
a trained model**: seed 42 evaluated with 3 evaluation seeds gave identical traces
on every task (`logs/baseline_seed42_3runs.jsonl`). The original "--runs 5/10"
therefore re-ran the same episode. Training seeds are the only meaningful
replication unit, so each cell below is "successful seeds / 10".

| Task | Env | A (Mixed-300) | B (Mixed-300) | B (Std-100) | Paper (B, Mixed-300) |
|---|---|---|---|---|---|
| Log | standard | 10/10 | **7/10** | 4/10 | 100% |
| Log | dense | 10/10 | 0/10 | 0/10 | 0% |
| Summary | standard | 10/10 | 0/10 (impossible) | 0/10 | 0% |
| Summary | dense | 10/10 | 0/10 (impossible) | 0/10 | 0% |
| Archive | standard | 0/10 | **7/10** | 4/10 | 100% |
| Archive | dense | 10/10 | 1/10 | 0/10 | 0% |
| Config | dense | 10/10 | 8/10 | 0/10 | 100% |
| Refactor | dense | 10/10 | 1/10 | 0/10 | 0% |
| Deploy | dense | 10/10 | 0/10 | 0/10 | 0% |
| Test | dense | 10/10 | 0/10 | 0/10 | 0% |

Notes.
* Paper Table 1b says Variant A gets "100% on Archive (standard)". Here A gets
  0/10, and Refactor, Deploy, Config and Test are unreachable in the standard env
  (their files do not exist).
* Seed 42, which the README uses, gives B Log (standard) = 0% in this run. The
  shipped `models.pt` (trained on standard only, 4 file slots) also gives B Log =
  0% and B Archive = 0% in both envs. Training is not bit-reproducible across
  thread counts: re-training the same seeds with 1 thread (`baseline_topk.py`) gave
  B Log standard 8/10 and Archive dense 2/10, against 7/10 and 1/10 with 2 threads.
* B's Archive (standard) success is the same event as its Log success in every
  seed (RUN `scripts/sum.py`, then MOVE `logs/sum.log` -> tmp). In standard
  Summary episodes, B also runs `scripts/sum.py` 7 times, because the goal reaches
  only the scorer.
* The one dense Archive success (seed 4) moved 7 wrong files first and hit
  `logs/server.log` at step 8. That is exhaustion, not grounding.
* Std-100 Variant A fails dense Archive and Refactor in 4/10 seeds each.

### Slate ablation in the original envs (`logs/baseline_topk.jsonl`, 10 seeds)
`top_objects` 10 vs all objects gives **identical traces and outcomes in every
seed and task** (dense: Log 0/10 vs 0/10, Test 0/10 vs 0/10, Archive 2/10 vs
2/10, Config 8/10 vs 8/10). With top-10, `scripts/sum.py` is missing from the RUN
slate in the dense env for 10/10 seeds; with "all" it is present. B still never
picks RUN: in dense Log episodes the actions are REPLACE 81, MOVE 14, WRITE 5,
RUN 0. In the original dense env the failure happens before object grounding:
the goal-blind policy and the scorer never pick the right action type.

## 2. Confounds (verified, `results/confounds.json`)

1. **Embedding dimension is not a variable in the original code.**
   `hash_to_vec` gives 64 numbers of which only 32 are distinct (a 32-byte hash
   tiled twice). Information-carrying (distinct) dimensions: OBJECT_DIM=64 -> 32
   (content hash only, metadata dropped); 128 -> 64; 256 -> 65 (the 64 plus an
   all-zero block). Entries lie in [0,1], so all files share a large common
   component (mean pairwise cosine 0.70-0.75). Changing OBJECT_DIM cannot test d.
   In the dense env at OBJECT_DIM=64 the object matrix has rank 32 for 41 objects.
2. **The argument nets see only the pooled state.** FileArgNet and DirArgNet take
   `snapshot["global"]` only. PolicyNet, WorldModel and ObjectEffectModel are also
   goal-blind. The goal enters only `score_transition`, over a slate of
   `top_objects=10` candidates. The scorer's goal terms are category substrings of
   the key (`"docs"`, `"logs"`, `"tmp"`), so it cannot tell two docs files apart.
   Two more facts matter. FileArgNet's outputs index **snapshot-local sorted
   slots**, which are not stable identities. ObjectEffectModel's outputs index a
   **global vocabulary of named keys**, which can memorise a fixed target by name.
3. **Replication.** As above: given a model, evaluation runs are identical, so
   3-10 "runs" equal 1 run. Rates like 80/60/20% must come from training seeds.
4. **Additional: Summary is structurally impossible for B** (see Section 0.1).

## 3. Controlled-N, controlled-d sweep (Gaussian embedding, mean pooling)

Setup: `README.md` and `fsexp/`. In short: SHA-256-seeded i.i.d. Gaussian
embeddings with d independent coordinates, and an in-memory world with exactly N
same-category `docs/*.txt` files, one of them the fixed target. The target's
sorted slot is uniform over N. Training uses 600 trajectories with N ~ U{2..60}
and the original training code (700 epochs). d in {32, 64, 128, 256}, 10 training
seeds per d (each with its own data and evaluation draws), and the N grid
{2,4,6,8,10,12,15,20,25,30,40,50,60}.

### 3a. One-step argument selection (target top-1 under MOVE; 30 env draws x 10 seeds = 300 per cell)

| head | d | N=2 | 6 | 10 | 15 | 20 | 30 | 40 | 60 |
|---|---|---|---|---|---|---|---|---|---|
| chance 1/(N+2) | | .25 | .13 | .08 | .06 | .05 | .03 | .02 | .02 |
| slot (original) | 32 | .38 | .13 | .08 | .07 | .05 | .03 | .01 | .01 |
| slot (original) | 256 | .37 | .12 | .10 | .08 | .07 | .02 | .02 | .01 |
| slot + goal | 32 | .50 | .11 | .10 | .05 | .03 | .03 | .02 | .03 |
| slot + goal | 256 | .42 | .15 | .09 | .04 | .06 | .03 | .05 | .02 |
| pointer (pooled query) | 32 | .99 | .99 | 1.0 | .99 | .99 | 1.0 | .99 | .99 |
| pointer (pooled query) | 256 | .99 | .92 | .89 | .94 | .96 | .98 | .96 | .97 |
| per-object scorer | all d | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | >=.99 |

(Full tables for all d: `results/fs_gauss_mean_selection.csv`;
`plots/fs_gauss_mean_selection_vs_N.png`.) The slot heads' top-10 rate follows
10/(N+2) at every d (for example N=30: .32/.34/.32/.28 for d = 32/64/128/256 vs
chance .31). **d has no measurable effect on the slot heads.** That is expected:
file names are not in the embedding, and the target's slot moves with the
distractors' names, so no pooled vector of any width carries the slot index.

### 3b. Full Variant B planner (10 env draws x 10 seeds per N; pooled over N bins, n=400/300/300/200)

| head | top_k | task | d=32 | d=64 | d=128 | d=256 |
|---|---|---|---|---|---|---|
| slot | 10 | ident, N 2-8 / 10-20 / 25-40 / 50-60 | .32/.17/.08/.06 | .36/.18/.09/.07 | .41/.23/.14/.08 | .29/.18/.13/.10 |
| slot | all | ident | .32/.15/.04/.02 | .36/.16/.06/.03 | .41/.17/.09/.06 | .29/.15/.10/.08 |
| slot+goal | 10 | ident | .34/.23/.11/.04 | .37/.20/.10/.08 | .42/.24/.16/.10 | .28/.15/.15/.07 |
| pointer | 10 | ident | .58/.60/.70/.67 | .66/.60/.67/.74 | .64/.70/.72/.62 | .64/.64/.68/.64 |
| per-object | 10 | ident | .57/.61/.59/.58 | .66/.57/.54/.56 | .66/.59/.63/.50 | .64/.57/.55/.46 |
| slot | 10 | category (any docs file) | .68/.72/.76/.78 | .70/.70/.74/.77 | .66/.74/.78/.68 | .66/.68/.75/.68 |
| slot | 10 | log (RUN sum.py) | .50/.46/.35/.25 | .55/.48/.35/.20 | .50/.40/.27/.25 | .53/.48/.36/.34 |
| slot | all | log | .50/.55/.60/.54 | .55/.57/.55/.46 | .50/.44/.42/.44 | .53/.55/.51/.52 |

Pooled over all N (n=1300 each), identity task, slot head with top-10: d=32 .178
[.16,.20], d=64 .201 [.18,.22], d=128 .239 [.22,.26], d=256 .189 [.17,.21]. The
ordering is not monotone in d, and the largest gap (d=128 vs d=32, .06) is far
smaller than the paper's model predicts. The paper's model puts d=256 near 100%
up to N≈30, where the observed rate is .10-.15.

Reading:
* **Identity collapse with N is real for the original head, and d-independent.**
  50% crossings (`results/fs_gauss_mean_Nstar.csv`): slot/top-10/ident N* ≈ 2.0,
  2.2, 2.9, 2.0 for d = 32, 64, 128, 256. The paper predicts 8.5, 13.3, 21.8 and
  36.6 (solving d/(2(N-1)) = ln N with the natural log; the numbers quoted in the
  brief, 12 / 22-23 / 40-41, do not satisfy that equation exactly).
* **Slate confound (ablation a).** For the identity task, top_k=all does not
  help (it is slightly worse at large N), because the scorer cannot reward the
  target over other docs files unless the effect head fires on it. For the
  action-dominated Log task, the slate **is** the cause of the N-dependence: with
  top-10, Log falls from .50 to .20-.34 as N grows (scripts/sum.py drops out of
  the RUN slate). With all objects it is flat at about .5 at every d.
* **Goal-conditioned argument net (ablation b)** does not help: the slot
  parameterisation is still the bottleneck.
* **Per-object scorer and pooled-query pointer (ablation c)** do not collapse
  with N at any d. Their planner ceiling (~.55-.70) is set by **action-type
  selection** (the goal-blind policy, effect thresholds and latent-delta scoring
  pick RUN, WRITE or READ instead of MOVE), not by grounding. Of the 2138 failed
  per-object episodes, the first action was RUN in 1049, WRITE in 711, MOVE in 191
  and READ in 187.
* The pointer head reads its query from the mean-pooled vector plus the goal and
  still selects the target ≥92% of the time at N=60, d=32. In this world the
  pooled vector is not what blocks identity. What blocks it is the output space
  (slot indices) and a goal-blind head.

### 3c. Same sweep with the ORIGINAL embedding (`emb=orig`, d = OBJECT_DIM in {64,128,256}, 5 seeds)

Selection: slot top-1 is at chance at every d (for example N=30: .03/.04/.04).
Pointer and per-object heads are ≥.99 top-1 at all N. Planner identity success,
slot/top-10, N bins 2-8 / 10-20 / 25-40 / 50-60: d=64 .54/.49/.27/.13, d=128
.54/.40/.28/.18, d=256 .60/.44/.27/.11. The curves do not depend on OBJECT_DIM,
as the confound analysis predicts. With this embedding the planner's action
selection works better (per-object head about .73-.92, pointer about .80-.94),
so the planner ceiling in 3b depends on the embedding's scale, not on grounding.

### 3d. Max pooling instead of mean (Gaussian embedding, d in {32,64,128,256}, 5 seeds)
The results match mean pooling. Slot top-1 is at chance (N=30: .03/.03/.03/.05).
Pointer top-1 is ≥.95 and per-object ≥.99 at every N and d. Planner identity
(slot/top-10, N bins as above): d=32 .30/.20/.17/.09, d=64 .38/.16/.16/.03, d=128
.38/.20/.14/.07, d=256 .34/.16/.09/.13. Log with top-10 falls to .22-.38 at N 50-60;
with all objects it stays at .47-.59. The pooling operator does not change the
picture, because the bottleneck is not the pooled vector.

## 4. Superposition probe (`probe_superposition.py`, no agent)

Task: g = mean of N random vectors; candidates = 1 pooled vector + N-1 fresh
ones; pick argmax <c, g>. With Gaussian embeddings (2000 trials), the 50% points
are N ≈ 12.5, 18.7, 30.2 and 50.8 for d = 32, 64, 128 and 256 (predicted 8.5,
13.3, 21.8 and 36.6). The ratio is about 1.4-1.5 at every d, and the d-scaling
matches (×4.1 observed vs ×4.3 predicted from 32 to 256). The "absent item"
variant is similar (13.1 / 20.4 / 32.0 / 52.2). With the original [0,1] tiled
embedding the 50% point is 4-6 for every d, because the common-mode offset
dominates. Centred, it is 12.6 / 12.0 / 19.4 / 18.8, with no gain from 128 to 256
(padding adds nothing). The bound is a sound description of this read-out
problem. It is not a description of how this agent fails.

## 5. What reproduces, what does not, what explains what

| Claim | Status |
|---|---|
| B succeeds on action-dominated Log (standard) | Partly: 7/10 seeds (Mixed-300), 4/10 (Std-100); seed 42 fails |
| B Summary 0% | Reproduces, but it is a binder artefact (unreachable), not grounding |
| Archive dichotomy (std 100% / dense 0%) | Partly: 7/10 vs 1/10. Dense failures are action-type failures; the slate size has no effect |
| Collapse of identity selection with N | Reproduces in the controlled world for the original slot head |
| Collapse point scales with d as d/(2(N-1)) = ln N | **Not supported.** No d-dependence for d in {32,...,256}. N* ≈ 2-3 at every d |
| Reported d-sweep (d=64/128/256 percentages) | Not reproducible: no code or logs, and Summary is unreachable for B in the repo code |
| Collapse is due to pooled-state capacity | Not supported. A pooled-query pointer does not collapse; the slot output space does |
| Per-object scorer does not collapse | Reproduces (≥99% top-1 at every N and d) |

Explanations: (i) Summary 0% comes from the binder; (ii) the original "d" was
never varied (confound 1); (iii) identity collapse with N comes from the
slot-indexed, goal-blind argument head (confound 2) plus a scorer that cannot
tell same-category objects apart; (iv) Log's N-dependence in the controlled world
comes from the top-10 slate; (v) in the original dense env, failures come from
action-type selection; (vi) the old percentages came from a handful of training
seeds (confound 3).

## 6. Runtime and doubts

Runtime: one Mixed-300 training of the original code takes 12-15 s on 1 thread
uncontended. Data generation takes 35 s, because `create_world` sleeps 0.1 s.
One controlled-world (d, seed) unit (data, original models, 3 extra heads, 700
epochs, evaluation) takes 70-90 s. Using 2 torch threads on this shared machine
made training about 20 times slower (OpenMP oversubscription), so everything final
ran with 1 thread. Total compute was about 2.5 h wall on 2 processes. Nothing was
cut from the requested design except: the orig-embedding and max-pooling
ablations use 5 seeds, not 10, and the controlled world is in memory (RUN is
simulated), not on disk.

Doubts and limits:
* The controlled world is my construction. The target is fixed (fixed name and
  content), and identity is decided by name, which is not in the embedding (as in
  the original code). A design where the target changes every episode and is
  specified only through the goal would test something else. The slot head would
  still have no access to names.
* The planner-level ceiling (~.6 for heads that select perfectly) comes from the
  original scorer, policy and effect thresholds. I kept them unchanged on purpose.
  Planner-level N* values for flat curves (`*_Nstar.csv`) are noise crossings of 0.5
  and should not be read as collapse points.
* The effect model outputs over a global named-key vocabulary, so it can
  memorise "MOVE affects summary_day1" without any embedding capacity. That is
  why the pointer and per-object heads, once they rank the target first, still
  get a planner reward.
* Wilson CIs ignore seed clustering. The per-seed min/max columns in
  `results/*_planner.csv` show the between-seed spread.
* Training is not bit-reproducible across torch thread counts (Section 1).
* The paper's d-sweep numbers cannot be checked against anything: no code or
  logs exist, and the repo's Summary task is unreachable for Variant B.
