# RESULTS: reproduction, confounds, controlled-N / controlled-d sweep

Date: 2026-12-22. Branch: claude/pooling-ceiling-v2. CPU only, 1 torch thread per
process. **Revised after the round-1 adversarial review**
(`reviews/round1_experiments.md`); Section 7 maps every review item to a response.
New runs: R1 (step-1 dump, original envs), R2 (pointer-query ablation), R3 (named
world with a varying target), R4 (seed-clustered re-analysis), R5 (full planner
traces), R6 (synthetic MLP seeds, see `../synthetic/RESULTS.md` §2.6).

Statistics. Baseline cells are "successful training seeds / 10" (evaluation is
deterministic given a model). Every sweep interval in this revision is a 95%
percentile bootstrap **over training seeds** (2000 resamples; a resample keeps all
episodes of each drawn seed), not a Wilson interval over episodes; Wilson intervals
over episodes were about 2x too narrow. Raw rows are in `logs/`, tables in
`results/`, figures in `plots/`. Scripts for this revision: `r1_step1_dump.py`,
`r1_analyze.py`, `fsexp/r3.py` (R2, R3), `fsexp/world_named.py`,
`fsexp/r5_traces.py`, `analyze_r.py` (R2–R5 tables).

## 0. Bottom line

1. **Variant B's baseline cells are not grounding evidence.** In the original
   code the goal can reward B only when the committed object's key contains
   `logs`/`tmp`/`docs` *and* the effect model fires on it. At the first step this
   never happens: in all 10 Mixed-300 seeds, both envs and all 7 tasks, the
   goal-dependent part of every candidate's score is exactly 0 (R1). B's first
   (action, object) is therefore identical across all tasks within every seed
   (10/10 seeds, both envs). Standard Log succeeds exactly in the 7 seeds whose
   goal-blind first choice is `RUN scripts/sum.py`; dense Config succeeds exactly
   in the 8 seeds whose goal-blind first choice is `MOVE config/settings.yaml`.
2. Summary 0% is guaranteed by the binder (B can only CREATE `new_file.txt`).
   Variant A's standard Archive 0/10 is also structural (A's resolver runs the
   absent `tests/test_main.py`). Neither is evidence about pooling.
3. **Dense failures are not one kind.** Log/Test fail at action type (RUN is never
   rewardable for B; B never picks RUN in the dense env). Archive, Refactor,
   Deploy and Config pick the right action type (MOVE first in 10/10 seeds) and
   fail or succeed on the **object**, decided by a 20-way score tie broken by the
   goal-blind slot ranking. The `.log` files are in the MOVE slate, but the effect
   model gives them probability 0.0000 (R1). Slate size is irrelevant.
4. In the controlled world the original slot head is at chance at every d. That
   is guaranteed by construction (file names are not in the embedding, so the
   target's slot carries zero information in z). It is a structural result, not
   a test of the capacity bound.
5. **The fair d-scaling test (R3: names embedded, target varies per episode).**
   The target's slot is now recoverable from the mean-pooled vector, and an
   explicit decoder (orthogonal matching pursuit over known name vectors) shows
   the expected d-scaling: its 50% point is N ≈ 1.4 / 1.9 / 5.4 / 11.2 for
   d = 32 / 64 / 128 / 256 (21.9 at d = 512). The original slot head trained on the same
   pooled vector does **not** realise this: its 50% point stays at N ≈ 1.5–2.2 at
   every d (accuracy within about 0.1 of 1/N, the rate of guessing uniformly among
   the N docs files), with a small but consistent
   gain with d (+0.013 top-1 per doubling of d, 5/5 seeds positive). A
   goal-conditioned slot head (the goal names the target) behaves the same.
   At d = 512 the slot heads are still at N50 ≈ 1.7–2.2, and training on 5× more episodes (100 000, 15 000 steps) moves pooled top-1 by at most +0.023 (d = 256: .160 → .181). So the paper's d-scaling is
   achievable from z in principle, but the slot-indexed argument head does not
   learn it at this data scale.
6. In the original controlled world, the pointer head's query is a learned
   per-goal constant: goal-only query 100% top-1 at every d and N, pooled-only
   ~28%, and a zero-parameter template <e_i, e_target> 100% (R2). Its success
   says the output space and goal access matter; it says nothing about the
   pooled vector's capacity.
7. Planner-level "N* ≈ 2–3" was a floor artefact (fitted success at N = 2 is 0.39–0.56).
   A logistic fit in log N gives a relative collapse point (success halves from
   its N = 2 value) of 7.3 / 7.8 / 9.2 / 11.4 for d = 32 / 64 / 128 / 256
   (CIs 6.1–9.1 … 8.3–24.4): ×1.6 over d = 32 → 256, against ×4.3 for the
   paper's 8.5 / 13.4 / 21.8 / 36.6. Per seed, the planner's identity success has no significant d trend
   (slope +0.007 per doubling, CI −0.003 to +0.017, 6/10 seeds positive).
8. The superposition probe (no agent) does follow the bound's d-scaling
   (Section 4), and so does the explicit decoder in R3. The agent's learned
   argument head is what fails to follow it.

## 1. Baseline reproduction (original code, original environments)

Recipe: `run_train.py`-equivalent, Mixed-300 = 100 standard + 200 dense
trajectories, 700 epochs, 10 training seeds (0–9). Evaluation is **deterministic
given a trained model**: seed 42 evaluated with 3 evaluation seeds gave identical
traces on every task (`logs/baseline_seed42_3runs.jsonl`, 28 groups × 3). The only
RNG on the evaluation path is Variant A's `task_{randint}` CREATE filename.

| Task | Env | A (Mixed-300) | B (Mixed-300) | B (Std-100) | Paper (B, Mixed-300) |
|---|---|---|---|---|---|
| Log | standard | 10/10 | 7/10 | 4/10 | 100% |
| Log | dense | 10/10 | 0/10 | 0/10 | 0% |
| Summary | standard | 10/10 | 0/10 (impossible) | 0/10 | 0% |
| Summary | dense | 10/10 | 0/10 (impossible) | 0/10 | 0% |
| Archive | standard | 0/10 (structural) | 7/10 | 4/10 | 100% |
| Archive | dense | 10/10 | 1/10 | 0/10 | 0% |
| Config | dense | 10/10 | 8/10 | 0/10 | 100% |
| Refactor | dense | 10/10 | 1/10 | 0/10 | 0% |
| Deploy | dense | 10/10 | 0/10 | 0/10 | 0% |
| Test | dense | 10/10 | 0/10 | 0/10 | 0% |

**Read the B column as goal-blind outcomes (R1, below), not as grounding
results.** None of the B cells is evidence for or against object grounding.

### 1.1 Which cells can the goal influence at all? (code reading, `Core/inference.py::score_transition`)

For B the goal is paid only if the committed object's key is in the predicted
effect set, starts with `file:`, and contains `logs`/`tmp` (pays the `logs`,
`maint`, `archive` weights) or `docs` (pays `docs`). There is no `config`,
`deploy`, `refactor` or `test` term for a committed object.

| Task (goal keys) | Correct B choice | Can the goal reward the correct choice? |
|---|---|---|
| Log (`logs`) | RUN `scripts/sum.py` | No: the key contains neither `logs` nor `tmp` |
| Test (`maint`, `test`) | RUN `tests/test_main.py` | No (same reason) |
| Summary (`docs`) | CREATE `docs/summary_day1.txt` | No: unreachable for B's binder |
| Config (`deploy`, `config`) | MOVE `config/settings.yaml` | No: no term for these keys |
| Deploy (`deploy`) | MOVE `bin/app.exe` | No |
| Refactor (`maint`, `refactor`) | MOVE `src/main.py` | No |
| Archive (`maint`, `archive`) | MOVE a `logs/*.log` file | Yes, but only if the effect model fires on that file |

Variant A's standard Archive is unreachable too: with `maint = 1`, A's resolver maps
RUN to `tests/test_main.py` (absent in the standard env; all 10 seeds run it
repeatedly) and MOVE to `docs/notes.txt -> tmp`, so no `.log` reaches `tmp`. The
paper's "A: 100% on Archive (standard)" cannot come from this code. A's Summary
10/10 uses the privileged resolver, which hard-codes the target filename.

### 1.2 R1: step-1 dump in all 10 seeds (`r1_step1_dump.py`, `results/r1_r1_step1_wd_bm1_summary.json`)

Re-trained in the same working directory as `baseline_mixed300.jsonl`; the full B
traces are identical to that log in 140/140 (seed, env, task) cases. At the
initial state of every task:

* The goal-dependent part of the score (score minus the score with an all-zero
  goal) is **0 for every candidate**, in all 7 tasks × 2 envs × 10 seeds
  (242 standard and 530 dense candidates per task over the 10 seeds).
* B's first choice is the same for all tasks within a seed in **10/10 seeds in
  both envs**. Dense: `MOVE config/settings.yaml` (8 seeds), `tests/test_main.py`
  (seed 4), `src/main.py` (seed 9). Standard: `RUN scripts/sum.py` (seeds 2, 3,
  5–9), `WRITE docs/todo.txt` (0, 1), `WRITE docs/notes.txt` (4).
* Standard Log and Archive succeed in exactly the 7 RUN-first seeds (Archive
  success = RUN, then MOVE `logs/sum.log -> tmp`). Dense Config succeeds in
  exactly the 8 seeds whose first choice is `config/settings.yaml`; the one
  Refactor success is the seed whose first choice is `src/main.py`.
* **Ties decide the dense choice.** In 10/10 dense seeds the best score is shared
  by 20 candidates (all 10 MOVE file candidates and all 10 MOVE directory
  candidates), so the strict `>` in `plan_one_step` keeps the first file in the
  goal-blind slot ranking. In the standard env 3/10 seeds have a tie at the best
  score. Overall, 91 of 140 (seed, env, task) first steps are decided by a tie.
* Dense MOVE effect probabilities: the largest probability on any `.log` file is
  0.0000 in 10/10 seeds, although `logs/server.log` and `logs/error.log` are in
  the MOVE slate in 10/10 seeds. The top MOVE effects are `dir:bin`,
  `file:bin/app.exe` and `dir:web` (≥ 0.99). The dense top-10 RUN slate holds only
  `tests/test_main.py` in 10/10 seeds.
* Dense action counts (`baseline_mixed300.jsonl`, B, 10 seeds): Archive MOVE 56,
  WRITE 23, REPLACE 19, first action MOVE of a non-log file in 10/10 seeds;
  Log and Test MOVE 10, REPLACE 90, RUN 0.

### 1.3 Reproducibility: working directory, not thread count

Earlier I attributed the difference between `baseline_mixed300.jsonl` (B Log
standard 7/10, dense Archive 1/10) and the 1-thread rerun in `baseline_topk.py`
(8/10, 2/10) to the torch thread count. That was wrong. Re-training with 1 thread
in the working directory of the 2-thread run reproduces the 2-thread traces in
140/140 cases, and re-training with 1 thread in the working directory of
`baseline_topk.py` reproduces those traces in 120/120 cases, while two 1-thread
runs in different directories agree in only 90/140. Cause: `Core/env.py::run_file`
runs `python creature_world/scripts/x.py` with `cwd=creature_world`, so the
script is never found and the log file contains Python's "can't open file
'<absolute path>/creature_world/creature_world/scripts/x.py'" message. That text,
including the absolute working-directory path, is hashed into the training
embeddings. Two consequences: (i) results depend on where the code is run, so
the paper's protocol must fix the path (or fix the bug); (ii) in the original env
`RUN scripts/sum.py` never prints `10`; `logs/sum.log` is an error message. The
baseline table above uses `work/bm1`; the `baseline_topk.py` numbers come from a
different directory and should be read as a second, equally valid draw.

### 1.4 Slate ablation in the original envs (`logs/baseline_topk.jsonl`, 10 seeds)

`top_objects` 10 vs all objects gives **identical traces and outcomes in every
seed and task** (120/120 plan rows). R1 explains why: enlarging the slate only
adds candidates that tie or lose, because the goal never enters the score and the
effect model never fires on the `.log` files.

## 2. Confounds (verified, `results/confounds.json`)

1. **Embedding dimension is not a variable in the original code.** Each object
   has two 32-byte SHA-256 digests (content, metadata), each tiled to 64 numbers
   in [0,1]. Distinct columns: OBJECT_DIM = 64 → 32 (content only; metadata is
   truncated away); 128 → 64; 256 → 64 informative coordinates plus one all-zero
   block (128 zero columns), i.e. 65 distinct column values. **64 informative
   coordinates is the hard maximum under any setting**, including raising
   `BASE_DIM`. Entries share a large common component (mean pairwise cosine
   0.70–0.75). In the dense env at OBJECT_DIM = 64 the object matrix has rank 32
   for 41 objects. `project`'s default argument is bound at definition time, so
   changing OBJECT_DIM needs a source edit (`confounds.py` rebinds `__defaults__`).
2. **The argument nets see only the pooled state**, and PolicyNet, WorldModel and
   ObjectEffectModel are goal-blind. The goal enters only `score_transition`,
   through category substrings of the key (Section 1.1). FileArgNet's outputs
   index snapshot-local sorted slots; ObjectEffectModel's outputs index a global
   vocabulary of named keys.
3. **Replication.** Given a model, evaluation runs are identical; training seeds
   are the replication unit, and results also depend on the working directory
   (Section 1.3).
4. **Summary is structurally impossible for B**; Archive (standard) is
   structurally impossible for A (Section 1.1).

## 3. Controlled-N, controlled-d sweep (Gaussian embedding, mean pooling)

Setup: `README.md` and `fsexp/`. SHA-256-seeded i.i.d. Gaussian embeddings with d
independent coordinates, an in-memory world with exactly N same-category
`docs/*.txt` files, one of them the fixed target. The target's sorted slot is
uniform over N (checked: N = 10 slot counts are flat over 1..10, never 0 or N+1).
Training: 600 trajectories, N ~ U{2..60}, original training code, 700 epochs.
d ∈ {32, 64, 128, 256}, 10 training seeds per d, N grid {2,4,6,8,10,12,15,20,25,
30,40,50,60}. Distractor keys are all in the effect/mask vocabulary; distractors
moved to `data/` can fall outside it and then drop out of later slates (harmless).

**What this world can and cannot test.** The target's name, content and metadata
are fixed, so its embedding is one constant vector in every episode, and its
metadata (`FILE|.txt|docs|51`) is unique: distractor lengths are 11–41, so
distractors share metadata within a length class (pairwise cosine 0.5) and only
the target has length 51. File names are not in the embedding, so the target's
slot carries no information in z. The slot heads must sit at chance by
construction, and a template matcher solves identity trivially.

### 3a. One-step argument selection (target top-1 under MOVE; 30 draws × 10 seeds per cell; `results/r4_reanalysis.md`)

| head | d | N=2 | N=10 | N=30 | N=60 | pooled over N |
|---|---|---|---|---|---|---|
| chance 1/(N+2) | | .25 | .083 | .031 | .016 | |
| slot (original) | 32 | .39 [.31,.46] | .087 [.07,.11] | .030 [.01,.05] | .010 [0,.03] | .089 [.081,.098] |
| slot (original) | 256 | .33 [.23,.42] | .090 [.07,.11] | .027 [.01,.05] | .020 [.01,.03] | .088 [.081,.095] |
| slot + goal | 32 | .53 [.47,.58] | .097 [.06,.13] | .033 [.01,.05] | .030 [.02,.04] | .106 [.100,.114] |
| slot + goal | 256 | .39 [.31,.47] | .083 [.06,.11] | .040 [.02,.06] | .017 [.01,.03] | .095 [.087,.103] |
| goal-conditioned pointer | 32 | .99 | .99 | .99 | .99 | .990 |
| goal-conditioned pointer | 256 | .94 | .89 | .99 | .97 | .935 |
| per-object scorer | all d | 1.0 | 1.0 | ≥.997 | ≥.997 | ≥.999 |

The slot heads are at chance at every d, as they must be. Per seed, the slot
head's top-1 has no d trend (slope −0.0015 per doubling, CI −0.006 to +0.002).
This is a structural result: an argument head that indexes sorted slots cannot use
extra capacity when the slot is not a function of what it sees. It is **not** a
test of the paper's bound (that test is R3, Section 3e).

### 3b. R2: what the pointer head actually uses (`fsexp/r3.py r2`, `results/r2_pointer.md`; d ∈ {32,64,128,256}, seeds 0–4, 50 draws per N, same data and recipe as `run.py`)

| query of the pointer head | d=32 | d=64 | d=128 | d=256 |
|---|---|---|---|---|
| pooled + goal (the head in 3a) | .989 | .989 | .973 | .936 |
| goal only (a learned constant per goal) | 1.000 | 1.000 | 1.000 | 1.000 |
| pooled only | .290 | .288 | .284 | .282 |
| zero-parameter template <e_i, e_target> | 1.000 | 1.000 | 1.000 | 1.000 |

(Top-1 pooled over N ∈ {2..60}; every N cell of the goal-only head and the
template is 1.00, CI [1.00, 1.00].) The pointer's query is a per-goal constant
that matches the fixed target embedding; the pooled vector adds nothing (goal-only
beats pooled + goal at every d) and, without the goal, the pooled vector alone
gives about 28%. I renamed the head "goal-conditioned pointer". Its success shows
that the output space (scores over the present objects) and goal access matter.
It shows nothing about the pooled vector's capacity. The per-object scorer's 100%
is the same kind of result.

### 3c. Full Variant B planner (10 draws × 10 seeds per N; seed-clustered CIs; `results/r4_reanalysis.md`)

| head / top_k / task | d=32 | d=64 | d=128 | d=256 |
|---|---|---|---|---|
| slot / 10 / ident, pooled over N | .178 [.148,.206] | .201 [.160,.247] | .239 [.199,.274] | .189 [.162,.215] |
| slot / 10 / ident, at N = 10 | .25 [.14,.36] | .25 [.14,.37] | .22 [.15,.29] | .14 [.08,.21] |
| slot / 10 / ident, at N = 30 | .07 [.03,.11] | .08 [.03,.15] | .13 [.06,.22] | .15 [.10,.20] |
| slot / all / ident, pooled | .155 [.128,.181] | .182 [.140,.234] | .208 [.165,.247] | .172 [.140,.203] |
| slot+goal / 10 / ident, pooled | .205 [.161,.251] | .213 [.161,.275] | .255 [.220,.291] | .179 [.148,.210] |
| goal-cond. pointer / 10 / ident, pooled | .629 [.583,.681] | .655 [.614,.699] | .674 [.627,.711] | .648 [.598,.702] |
| per-object / 10 / ident, pooled | .589 [.538,.645] | .587 [.522,.655] | .607 [.552,.670] | .572 [.505,.632] |
| slot / 10 / category, pooled | .727 [.652,.795] | .720 [.648,.792] | .715 [.659,.762] | .691 [.628,.746] |
| slot / 10 / log, pooled | .415 [.368,.465] | .429 [.386,.479] | .375 [.336,.418] | .445 [.398,.491] |
| slot / all / log, pooled | .545 [.502,.588] | .541 [.491,.595] | .455 [.416,.498] | .531 [.477,.590] |

N-binned values (2–8 / 10–20 / 25–40 / 50–60) are in `results/r4_reanalysis.md`.

**Collapse point (replaces the old "N* ≈ 2–3").** The old 50% crossing returned
the first grid point whenever success at N = 2 was already below 0.5, which it is
(fitted p(2) = 0.48 / 0.52 / 0.56 / 0.39). A logistic fit of success on log N
(episode-level, bootstrap over seeds), slot / 10 / ident:

| d | fitted p(N=2) | N where p = 0.5 | N where p falls to p(2)/2 | paper's N* |
|---|---|---|---|---|
| 32 | 0.48 | 1.8 [1.3, 2.5] | 7.3 [6.1, 9.1] | 8.5 |
| 64 | 0.52 | 2.2 [1.0, 3.7] | 7.8 [6.5, 11.1] | 13.4 |
| 128 | 0.56 | 2.7 [1.6, 3.8] | 9.2 [8.2, 10.6] | 21.8 |
| 256 | 0.39 | 0.9 [0.2, 1.9] | 11.4 [8.3, 24.4] | 36.6 |

The absolute 50% point is meaningless here (the curve starts near 0.5, capped by
action selection and no-op loops, 3d). The relative point grows from 7.3 to 11.4
over an 8× range of d (×1.6, with overlapping CIs from d = 64 on); the paper's
curve grows ×4.3. Since slot selection is at chance at every d (3a), whatever d
does here acts through action selection or the effect model, not argument
selection.

**Per-seed d trend.** Slope of pooled success on log2 d, OLS per seed:
slot / 10 / ident +0.0073 per doubling [−0.0027, +0.0174], 6/10 seeds positive;
pointer +0.0076 [−0.0093, +0.0218], 8/10; per-object −0.0031 [−0.028, +0.018],
6/10. The paired difference d = 128 − d = 32 for slot / 10 / ident is positive in
8/10 seed ids (mean +0.062; seed ids are not truly paired, since data draws use
`seed*7919+d`), but d = 256 falls back to d = 32's level. Correct wording: **a
small, non-monotone effect of d on planner success, not significant across the
full d range, and not via argument selection.** The old "d has no measurable
effect" was too strong for the planner metric.

**Slate.** For identity, top_k = all does not help (pooled .155–.208 vs
.178–.239), because the scorer cannot reward the target over other docs files
unless the effect head fires on it. For Log, the top-10 slate causes the
N-dependence (sum.py drops out of the RUN slate): top-10 falls from about .50 at
N 2–8 to .20–.34 at N 50–60, while with all objects Log stays at .42–.60 at every N and d.

### 3d. R5: no-op loops and ties (`fsexp/r5_traces.py`, `results/r5_traces.md`; d = 64, seeds 0–2, same models and worlds as the sweep, 1950/1950 rows match the sweep log)

| head / task | success | failures | failures ending in ≥3 identical no-op steps | failures with ≥3 identical consecutive actions |
|---|---|---|---|---|
| slot / ident | 104/390 | 286 | 137 (48%) | 209 (73%) |
| goal-cond. pointer / ident | 268/390 | 122 | 99 (81%) | 100 (82%) |
| per-object / ident | 244/390 | 146 | 120 (82%) | 124 (85%) |
| slot / category | 308/390 | 82 | 57 (70%) | 82 (100%) |
| slot / log | 175/390 | 215 | 71 (33%) | 108 (50%) |

The most common terminal loop for the identity task is `RUN scripts/sum.py`
repeated on an unchanged state (slot 61, pointer 68, per-object 94 episodes),
then `MOVE data/numbers.txt -> data` (slot 24) and `READ` of the target (pointer
15, per-object 9). Across all planner steps, 68% have a tie at the best score and
36% are no-ops. For N ≤ 8 the target is in the step-1 slate in 100% of episodes for
every head, so head differences at small N come from tie-breaking order among
equal-score candidates, not from slate coverage. The planner ceiling of the
pointer and per-object heads (~.6) is set by these absorbing loops and by action
selection, which is why the selection probe (3a, 3b, 3e) is the primary identity
metric and the planner a secondary one. Pointer and per-object planner rewards
also depend on `file:docs/summary_day1.txt` being a fixed key in the effect
model's vocabulary (it memorises "MOVE affects summary_day1" by name).

### 3e. R3: the fair test, names in the embedding and a varying target (`fsexp/world_named.py`, `fsexp/r3.py r3`, `results/r3_named.md`)

**Design.** Same world and actions as 3a–3d, with three changes.
(1) A file's vector is (z(content) + z(meta) + z(path)) / √3, so names enter the
embedding and the target's sorted slot is a deterministic function of the set of
objects, hence in principle recoverable from the mean-pooled vector.
(2) The target varies across episodes: its name is drawn from a pool T of 40
names that is disjoint from the 600-name distractor pool D, and its content is
random with the same length distribution as the distractors (so metadata carries
no target information). What makes a file the target is only membership of its
name in T. No component of the target's embedding is shared across episodes
except through the 40 names, so a zero-parameter template built from one training
target is near chance (`tmpl_ex` below).
(3) I avoided a "marker" attribute on the target on purpose: after summation, a
marker cannot be re-bound to a name, so the slot would again be unrecoverable from
z. With disjoint pools, decoding the set of names present is enough.
The target's slot is uniform over 1..N as before (k ~ U{0..N−1} distractors from
D-names sorted before the target's name; every target name has ≥ 60 D-names on
each side).

Heads, all trained on mean-pooled snapshots of this world (N ~ U{2..60}):
`slot_orig` = original FileArgNet(pooled) → 62 slot logits, original recipe (600
identity episodes, 700 full-batch epochs); `slot_big` = same net, 20 000 episodes,
6000 minibatch steps of 256; `slotg_big` = FileArgNet([pooled, z(target path)]),
i.e. a goal-conditioned slot head whose goal names the target; pointer heads with
query from pooled+goal / goal / pooled (goal is a constant task code here);
per-object scorer; templates `tmpl_ex` (one training target's embedding) and
`tmpl_mean` (mean training-target embedding, no trained weights). Two explicit
decoders read the slot from the pooled vector alone, as a test of recoverability:
`mf` (score every known name vector against the pooled vector) and `omp`
(orthogonal matching pursuit over the dictionary of all known name, metadata,
directory and base-file vectors, 2N+7 atoms); each takes the best T-name as the
target and the best N−1 D-names as distractors and outputs
1 + #(distractors sorted before the target). Contents are random and unknown, so
they act as noise for the decoders. d ∈ {32, 64, 128, 256}, 5 seeds each
 (plus d = 512, 5 seeds), 40 evaluation draws per N per seed.

**Top-1 slot / target selection** (bootstrap over seeds; full table with CIs in
`results/r3_named.md`):

| head | d | N=2 | N=4 | N=8 | N=10 | N=20 | N=30 | N=60 |
|---|---|---|---|---|---|---|---|---|
| chance 1/(N+2) | | .25 | .17 | .10 | .08 | .05 | .03 | .02 |
| 1/N (uniform among docs files) | | .50 | .25 | .13 | .10 | .05 | .03 | .02 |
| slot_orig | 32 | .45 | .28 | .10 | .07 | .04 | .05 | .01 |
| slot_orig | 256 | .49 | .33 | .16 | .12 | .04 | .07 | .01 |
| slot_big | 32 | .54 | .28 | .12 | .09 | .06 | .05 | .01 |
| slot_big | 256 | .58 | .30 | .21 | .12 | .09 | .06 | .03 |
| slotg_big (goal names target) | 32 | .46 | .29 | .10 | .05 | .05 | .05 | .03 |
| slotg_big (goal names target) | 256 | .59 | .34 | .15 | .17 | .09 | .07 | .03 |
| **omp decoder (pooled only)** | 32 | .45 | .24 | .12 | .10 | .06 | .02 | .03 |
| **omp decoder** | 64 | .56 | .21 | .14 | .15 | .05 | .03 | .01 |
| **omp decoder** | 128 | 1.00 | .80 | .16 | .10 | .06 | .04 | .04 |
| **omp decoder** | 256 | 1.00 | 1.00 | .84 | .52 | .06 | .04 | .02 |
| mf decoder | 256 | .64 | .35 | .21 | .14 | .06 | .02 | .03 |
| pointer, pooled+goal | 32 | .67 | .40 | .27 | .21 | .10 | .09 | .04 |
| pointer, pooled+goal | 256 | .96 | .91 | .89 | .78 | .66 | .55 | .47 |
| pointer, goal only | 256 | .92 | .81 | .74 | .62 | .55 | .51 | .37 |
| pointer, pooled only | 256 | .95 | .89 | .82 | .78 | .66 | .54 | .48 |
| per-object | 32 | .88 | .70 | .67 | .53 | .43 | .43 | .28 |
| per-object | 64 | .96 | .91 | .85 | .80 | .70 | .65 | .55 |
| per-object | 128 | .99 | .98 | .99 | .98 | .95 | .95 | .89 |
| per-object | 256 | 1.00 | 1.00 | 1.00 | .99 | 1.00 | .99 | .99 |
| tmpl_ex (zero-param, one exemplar) | 256 | .33 | .23 | .14 | .12 | .06 | .06 | .03 |
| tmpl_mean (zero trained weights) | 256 | .61 | .43 | .42 | .34 | .23 | .14 | .10 |
| slot_orig | 512 | .52 | .28 | .14 | .15 | .09 | .06 | .04 |
| slot_big | 512 | .53 | .38 | .20 | .14 | .07 | .06 | .04 |
| slotg_big | 512 | .57 | .35 | .23 | .15 | .11 | .14 | .04 |
| **omp decoder** | 512 | 1.00 | 1.00 | 1.00 | 1.00 | .53 | .17 | .02 |
| pointer, pooled+goal | 512 | .97 | .94 | .91 | .92 | .89 | .84 | .70 |

**Collapse points** (logistic fit in log N, bootstrap over seeds):

| | d=32 | d=64 | d=128 | d=256 | d=512 |
|---|---|---|---|---|---|
| omp decoder, N50 | 1.4 [0.9, 1.9] | 1.9 [1.8, 2.1] | 5.4 [5.3, 5.5] | 11.2 [10.9, 11.4] | 21.9 [21.3, 22.5] |
| slot_orig, N50 | 1.6 [1.0, 2.1] | 1.5 [1.4, 1.6] | 1.9 [1.5, 2.1] | 1.7 [1.4, 2.0] | 1.7 [1.5, 1.8] |
| slot_big, N50 | 2.0 [1.5, 2.5] | 1.9 [1.8, 2.1] | 1.7 [1.4, 2.1] | 2.2 [2.0, 2.3] | 2.2 [1.8, 2.6] |
| slotg_big, N50 | 1.6 [1.4, 1.9] | 1.9 [1.5, 2.1] | 1.7 [1.4, 2.0] | 2.2 [1.9, 2.5] | 2.1 [2.0, 2.4] |
| pointer pooled+goal, N50 | 3.0 [2.4, 3.6] | 5.3 [5.0, 5.7] | 12.3 [10.3, 14.1] | 43.1 [38.7, 48.1] | 188 [124, 534] |
| paper's N* | 8.5 | 13.4 | 21.8 | 36.6 | 62.8 |

**Reading.**
* **The information is in z, and it scales with d.** The OMP decoder, which sees
  only the mean-pooled vector, recovers the target's slot perfectly at N ≤ 4
  (d = 256; N ≤ 10 at d = 512) and its 50% point roughly doubles per doubling
  of d from d = 64 on (1.9 → 5.4 → 11.2 → 21.9). It is below the paper's N* because the random contents act
  as noise of the same energy as the names. Its target-identity rate (best T-name
  correct) at d = 256 is 1.00 / 1.00 / .99 / .95 at N = 2 / 4 / 6 / 8.
* **The original argument head does not use it.** slot_orig and slot_big stay
  within about 0.1 of 1/N (uniform guessing among the docs files) at every d; their 50% points are 1.5–2.2 at every
  d. There is a small, consistent d effect (top-1 slope per doubling of d: slot_orig
  +0.008, slot_big +0.013, slotg_big +0.016, each positive in 5/5 seeds; at N ≤ 10
  +0.013 / +0.014 / +0.022), but it is an order of magnitude below the decoder's
  (+0.095 over all N, +0.22 at N ≤ 10). Telling the head which file is the target
  (slotg_big) does not help: the hard part is the rank among the other names.
* **The head is data-limited, not capacity-limited.** slot_big's training top-1
  rises with d (0.29 / 0.44 / 0.61 / 0.92 for d = 32 … 256) while its test top-1
  stays near chance: it memorises the 20 000 training sets instead of learning the
  rank function. slot_orig (600 episodes) fits its training set perfectly at every
  d. At d = 512, slot_big fits its training set perfectly (top-1 1.00) and is
  still at N50 ≈ 2.2 on held-out sets. **Data-scaling check** (`fsexp/r3.py r3data`,
  d ∈ {64, 128, 256}, seeds 0–2, 100 000 training episodes, 15 000 steps): with 5×
  more data the memorisation disappears (training top-1 drops to 0.20 / 0.25 /
  0.34) and held-out top-1 pooled over N rises only slightly (slot head .112 →
  .129, .130 → .142, .160 → .181 at d = 64 / 128 / 256; goal-conditioned .131 →
  .133, .147 → .149, .167 → .190), against .128 / .213 / .398 for the OMP decoder
  on the same pooled vectors. So within this budget the slot-indexed head neither
  memorises nor learns the rank function; whether a much larger budget would
  close the gap is open (the synthetic MLP decoders were training-limited in the
  same way, `../synthetic/RESULTS.md` §2.6).
* **Pointer heads scale with d here, and the pooled vector still adds nothing to
  them**: pooled-only, goal-only and pooled+goal queries agree within a few points
  at every d. Each learns a fixed direction that responds to the 40 target names
  (a learned template, cf. `tmpl_mean`); its N50 grows 3.0 → 43.1. This is
  per-object matched filtering, not decoding of z. The per-object scorer (a small
  MLP on each file's own embedding) also improves with d: top-1 at N = 60 is
  .28 / .55 / .89 / .99 for d = 32 / 64 / 128 / 256.
* **What this means for the paper.** The d-scaling the paper predicts is real for
  a decoder of z (this section and Section 4), and absent for the argument head
  the paper's agent uses. The agent's collapse with N is therefore not explained by
  a capacity bound on the pooled vector at these d. It is explained by the
  slot-indexed, goal-blind output parameterisation and its learning problem.

## 4. Superposition probe (`probe_superposition.py`, no agent)

Task: g = mean of N random vectors; candidates = 1 pooled vector + N−1 fresh
ones; pick argmax <c, g>. With Gaussian embeddings (2000 trials per cell), the 50%
points are N ≈ 12.5, 18.7, 30.2 and 50.8 for d = 32, 64, 128 and 256 (predicted
8.5, 13.4, 21.8, 36.6). The ratio is about 1.4–1.5 at every d, and the d-scaling
matches (×4.1 observed vs ×4.3 predicted from 32 to 256). The "absent item"
variant is similar (13.1 / 20.4 / 32.0 / 52.2). With the original [0,1] tiled
embedding (**200 trials per cell, so wider error**) the 50% point is 4–6 at every
d, because the common-mode offset dominates; centred, it is 12.6 / 12.0 / 19.4 /
18.8, with no gain from 128 to 256 (padding adds nothing).

## 5. What reproduces, what does not, what explains what

| Claim | Status |
|---|---|
| B succeeds on Log (standard) | 7/10 seeds (Mixed-300), 4/10 (Std-100), and only in seeds whose goal-blind first choice is RUN; not goal-directed planning |
| B Summary 0% | Reproduces; a binder artefact (unreachable) |
| A Archive (standard) 100% | Not reproducible: unreachable for A's resolver (0/10) |
| Archive dichotomy (std / dense) | 7/10 vs 1/10. Standard successes are the RUN-first seeds; dense failures pick MOVE (right type) and the wrong object via a 20-way tie broken by the goal-blind slot order; the effect model never fires on `.log` files. Slate size has no effect |
| Dense Config 8/10, Refactor 1/10 | Coincidences of a goal-blind argmax (R1), not grounding outcomes |
| Collapse of identity selection with N (controlled world) | Reproduces for the original slot head; at chance by construction when names are not embedded |
| Collapse point scales with d as d/(2(N−1)) = ln N | **Not supported for the agent.** Original world: slot head at chance at every d. Named world (R3): an explicit decoder of z shows d-scaling (OMP N50 1.4 → 21.9 for d = 32 → 512), the original slot head does not (N50 1.5–2.2 at every d up to 512, also with 5× more training data) |
| Planner identity success vs d | Small, non-monotone, not significant per seed over d = 32–256 (slope +0.007 per doubling, CI −0.003 to +0.017); relative collapse point 7.3 → 11.4 (paper: 8.5 → 36.6) |
| Reported d-sweep (d = 64/128/256 percentages) | Not reproducible: no code or logs; the repo's encoder cannot vary d (Section 2) |
| Collapse is due to pooled-state capacity | Not supported. In the named world the slot is decodable from z where the head still fails; in the original world the goal-only pointer and a template solve identity without z |
| Per-object scorer does not collapse | Original world: ≥ .99 top-1 at every N and d (trivial, fixed target). Named world: degrades with N at small d (N = 60: .28 at d = 32), ≥ .99 at d = 256 |

## 6. Runtime, cuts and doubts

Runtime (1 thread per process, at most 3 processes): R1 about 5 min per 10-seed
dump (×3 dumps, for the working-directory check); R2 about 5 min; R3 92–192 s per
(d, seed) unit at d = 32–256 (20 units) and about 330 s at d = 512 (5 units);
R3 data-scaling check 165–265 s per unit (9 units); R5 about 3 min; R6 about
45 min. Total about 1 h 15 min wall on at most 3 processes.
Cuts: R3 uses 5 seeds (not 10) and 40 evaluation draws per N; the original
recipe's non-identity training samples are not included in the R3 slot heads
(identity episodes only); R5 covers one d (64) and 3 seeds;
the optional fresh-target variant R3b was folded into R3 (the R3 target is fresh
per episode, but its effect-model / planner path was not run: R3 is
selection-probe only). The R3 data-scaling check uses 3 seeds and d ≤ 256; d = 512 was added to R3 because time allowed.

Doubts and limits:
* Both controlled worlds are my construction. In the named world the target is
  defined by pool membership; other definitions (e.g. target given only through
  the goal) would test the goal path rather than the pooled path.
* The R3 decoders know the name dictionary and N; they bound recoverability from
  below, not from above. A better decoder (one that also models the content
  noise) would do better.
* The learned slot heads are data-limited (training vs test gap); a larger
  training budget could change the R3 conclusion for the learned head. The
  synthetic MLP results (`../synthetic/RESULTS.md` §2.6) show the same pattern:
  6× more steps raised set recovery at d = 128, N = 16 from 0.25 to 0.99.
* The planner-level ceiling comes from the original scorer, policy and effect
  thresholds, kept unchanged on purpose.
* The paper's d-sweep numbers cannot be checked against anything.

## 7. Round-1 review: issue → response

| # | Review item | Label | Response | Where |
|---|---|---|---|---|
| 1 | "65 distinct coordinates" wording | OK-note | Reworded: 64 informative coordinates plus an all-zero block; 64 is the hard maximum under any setting; `__defaults__` binding noted | §2.1 |
| 2 | Determinism; thread-count non-reproducibility | OK-note | Determinism kept. Thread-count claim **retracted**: 1 vs 2 threads give identical traces (140/140) in the same working directory; the difference comes from the absolute path in the RUN error log, which is hashed into the embeddings | §1, §1.3 |
| 3 | Goal cannot influence most B cells | MAJOR | Confirmed and quantified (R1): goal term 0 for every step-1 candidate in all 140 (seed, env, task) cases; identical first choice across tasks in 10/10 seeds; reachability table; A's standard Archive structural | §0.1–0.2, §1.1, §1.2 |
| 4 | "Dense failures are action-type" wrong for Archive/Refactor/Deploy | MAJOR | Rewritten: Log/Test fail at action type; Archive/Refactor/Deploy/Config choose MOVE and the object via a 20-way tie broken by the slot order; effect model gives `.log` files 0.0000; slate size irrelevant | §0.3, §1.2, §1.4, §5 |
| 5 | Summary unreachable for B | OK | Kept; added that A's Summary uses the privileged resolver | §1.1 |
| 6 | Pointer/per-object solve a template problem; pooled vector unused | MAJOR | R2: goal-only query 100%, pooled-only ~28%, zero-parameter template 100% at every d, N. Head renamed "goal-conditioned pointer"; claim "pooled vector not the bottleneck" removed for this world; R3 adds a varying target | §3b, §3e |
| 7 | Slot-head chance level guaranteed by construction | MAJOR | Reframed as structural (§3a). Ran the fair test R3: slot decodable from z (OMP shows d-scaling), original and goal-conditioned slot heads do not realise it | §3a, §3e |
| 8 | "N* ≈ 2–3 at all d" is a floor artefact | MAJOR | Dropped. Replaced by logistic fits in log N with seed bootstrap: absolute N50 reported as uninformative, relative collapse point 7.3/7.8/9.2/11.4; success at fixed N = 10 and 30 reported | §3c |
| 9 | "No d effect" overstates a null; Wilson CIs too narrow | MINOR→MAJOR | All sweep numbers now have seed-clustered bootstrap CIs; per-seed slopes reported; wording changed to "small, non-monotone, not significant over d = 32–256, not via argument selection" | §3a, §3c |
| 10 | No-op loops and tie-breaking contaminate planner metrics | MINOR | R5 full traces: 48% (slot) to 82% (per-object) of identity failures end in a repeated no-op loop; 68% of steps tie at the best score; target in slate at N ≤ 8 in 100%. Selection probe made the primary metric | §3d |
| 11 | Effect model memorises the target key | OK-note | Stated next to every pointer/per-object planner number; R3 uses a fresh target per episode (selection probe only) | §3d, §3e |
| 12 | Correlated distractors; target separable by metadata | OK-note | Reported (length classes, cosine 0.5, unique length 51); R3 removes the metadata shortcut | §3 intro, §3e |
| 13 | Controlled world does what it claims | OK | Kept; added the vocabulary note for moved distractors and the slot-uniformity check | §3 intro |
| 14 | Goal-blind 1/N true by definition; does not transfer to B | OK-note | Synthetic RESULTS states Prop. 3 in conditional-max form; B's failure is attributed to shared states across tasks (R1) | `../synthetic/RESULTS.md` §2.6, §4; §1.2 here |
| 15 | Synthetic per-object scorer given sorted order and c_t | OK-note | Framed as "P4 removed ⇒ trivial" in synthetic RESULTS | `../synthetic/RESULTS.md` §2.6 |
| 16 | NNLS scaling constant | OK-note | Synthetic RESULTS reports c median 1.11 with its range (1.06–1.40) and compares it with the Donoho–Tanner form; the claim-by-claim table calls the curve "not supported as a law" | `../synthetic/RESULTS.md` §2.2 |
| 17 | Training-limited claim rests on one seed/cell | MINOR | R6: seeds 1–3 for 8 cells (seed SD ≤ 0.015 at 2000 steps); 12k steps at d = 128 (set recovery 0.25 → 0.99 at N = 16) and a second 12k seed at d = 64 (0.857 vs 0.862) | `../synthetic/RESULTS.md` §2.6 |
| 18 | Superposition probe; orig variants use 200 trials | OK | Trial counts stated | §4 |
