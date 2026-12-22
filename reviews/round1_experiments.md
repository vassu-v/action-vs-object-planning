# Round 1 adversarial review: experiments and code

Reviewer scope: `Core/`, `Models/`, `experiments/fs/`, `experiments/synthetic/`, on branch
`claude/pooling-ceiling-v2`. Nothing in the repo was modified. Scratch scripts are in
`/tmp/critic_exp/` (`probe_dense.py`, `ctrl_checks.py`, `pointer_ablation.py`).
I confirmed `experiments/fs/orig/{Core,Models}` is byte-identical to the root copies (`diff -r` clean).

Labels: **MAJOR** = a claim as worded is wrong or unsupported, and the paper would be
exposed. **MINOR** = wording, statistics or reporting fix. **OK-but-note** = the claim
holds, but say so carefully.

---

## A. Original-code claims (claims 1–4)

### 1. OK-but-note. Claim 1 (hash embedding has only 32/64/65 distinct coordinates)
*Location:* `Core/perception.py` `hash_to_vec`, `project`, `encode_file`.
*Evidence:* I re-derived it independently of `confounds.py`, using 50 synthetic files:
```
D=64  distinct columns 32, all-zero 0, rank 32
D=128 distinct columns 64, all-zero 0, rank 50
D=256 distinct columns 65, all-zero 1, rank 50
```
*Note:* "65 distinct coordinates" should read "64 informative coordinates plus one
all-zero block (128 zero columns)". At D=64 the metadata hash is truncated away, and directories
are zero-padded from 64. The same ceiling holds if someone raised `BASE_DIM` instead: each
object has only two 32-byte digests, so 64 informative coordinates is the hard maximum
under any setting. Also note that `project`'s default argument is bound at definition time,
so changing `OBJECT_DIM` takes a source edit (as `confounds.py` does by rebinding
`__defaults__`). *Fix:* reword. No rerun needed.

### 2. OK-but-note. Claim 2 (evaluation deterministic; training seed is the only replication unit)
*Evidence:* `logs/baseline_seed42_3runs.jsonl`: 28 (env, task, variant) groups × 3 eval
seeds, all traces identical. In code, Variant B has no sampling (argsort, strict `>`),
and the only RNG on the eval path is Variant A's `task_{randint}` filename for CREATE.
*Note:* training is not bit-reproducible across torch thread counts (2 threads: B Log
7/10, dense Archive 1/10; 1 thread in `baseline_topk.py`: 8/10 and 2/10). *Fix:* pin
threads in the paper's protocol and report both numbers, or report the 1-thread rerun
as primary. No new compute is needed (both logs exist).

### 3. MAJOR. Claim 3/4 framing: for Variant B, the goal cannot influence any task except docs/logs-keyed ones. Most of the "baseline" table measures a goal-blind argmax.
*Location:* `Core/inference.py::score_transition` (the B branch) and `Models/VariantB.py`.
For B, goal reward is paid only when the **committed object's key** is in the effect
set **and** the key string contains `logs`/`tmp` (logs/maint/archive goals) or `docs`
(docs goal). So:
* RUN is **never** rewardable for B, in any env: its committed object is
  `scripts/sum.py` or `tests/test_main.py`, which RUN does not change, and neither key
  contains logs/tmp/docs. Log and Test success for B can come only from the goal-blind
  policy prior and latent-delta terms.
* MOVE for Config (`config/settings.yaml`), Refactor (`src/main.py`) and Deploy
  (`bin/app.exe`) is never rewardable either. There is no `config`/`deploy`/`refactor`
  term for committed objects.

*Evidence 1 (logs):* B's first action is identical across all tasks within a seed.
```
dense, first MOVE source per seed (0..9), same for config/archive/refactor/deploy/log:
settings.yaml x8, tests/test_main.py (seed 4), src/main.py (seed 9)
config successes = exactly the 8 seeds whose goal-blind argmax is settings.yaml
refactor's single success = seed 9 (argmax src/main.py)
standard: log/summary traces have identical prefixes in 10/10 seeds; Log successes are a
one-step RUN that also appears in the Summary episodes
```
*Evidence 2 (rerun, seed 0, `probe_dense.py`, about 60 s):* in the dense initial state, B's
best (action, object, score) is `('MOVE', config/settings.yaml, -0.00756)` for the
archive, config **and** log goals. That is bitwise the same score, so the goal never entered. MOVE
effect probabilities: `bin/app.exe 1.0, dir:bin 1.0, dir:web 0.998`, every `.log` = 0.0.
`logs/server.log` and `logs/error.log` **are in the top-10 MOVE slate** (positions 4–5),
yet they are not chosen, because the effect model never fires on them. All MOVE candidates
then tie, and the slot head's order breaks the tie.

*Consequences for the claims:*
* "Config dense 8/10", "Refactor 1/10" and "Archive dense 1/10" are coincidences of a
  goal-blind ranking, not grounding outcomes. They must not be reported as evidence
  for or against anything.
* "B Log 7/10 (standard)" measures whether the goal-blind prior/latent term picks RUN.
  It is not goal-directed planning (the paper reads it as "planning competence intact").
* Variant A's Archive (standard) 0/10 is also **structural**. With the archive goal,
  maint = 1, so A's resolver maps RUN to `tests/test_main.py` (absent in standard) and
  MOVE to `docs/notes.txt -> tmp`. A can never produce a `.log` in tmp. Say this next to
  the "Summary unreachable for B" point. The paper's "A: 100% Archive (standard)" is
  impossible under this code.

*Fix:* add a "reachability / rewardability" table per (variant, task, env): can the goal
change the choice at all? Report goal-sensitive tasks separately. Run R1 below to show
the step-1 score tie for all 10 seeds.

### 4. MAJOR. Claim 4 ("dense failures are wrong action type") is false for Archive, Refactor and Deploy
*Location:* `experiments/fs/RESULTS.md` §0.2, §1 slate ablation, §5 table row "Archive dichotomy".
*Evidence (`logs/baseline_mixed300.jsonl`, B dense):*
```
archive: MOVE 56, WRITE 23, REPLACE 19; first action MOVE in 10/10 seeds, always a non-log file
log/test: MOVE 10, REPLACE 90 (RUN 0), as claimed
```
In the Archive task, the headline dichotomy task, B picks the right action type (MOVE)
and the wrong **object** every time. The mechanism is not slate size. The `.log` files are in
the top-10 slate (item 3). The cause is (i) the effect model, which outputs over named keys and is
trained goal-blind on a one-to-many mapping (identical dense init state → MOVE of
notes/todo/assets/main.py/error|server.log/settings.yaml), so it fires on no log, plus
(ii) tie-breaking by the goal-blind slot ranking. "top_objects=all gives identical
traces" is confirmed (120/120 plan rows identical), and this explains it: enlarging the slate
adds only candidates that tie or lose.
*Fix:* rewrite §0.2/§1/§5: "dense Log/Test fail at action type (RUN is structurally
unrewardable for B); dense Archive/Refactor/Deploy fail at object choice, because the
effect model and argument head are goal-blind and the training data map one state to
several targets. Slate size is irrelevant." The ambiguity is the data-ambiguity that the
`dataset.py` comment says it eliminated.

### 5. OK. Summary is structurally unreachable for B
*Location:* `Models/VariantB.py::bind_object_to_action`, `Core/task.py::TASK_SUMMARY`,
`Core/env.py`.
*Check:* success = `file:docs/summary_day1.txt` exists, and it is not in `FILES_STANDARD`/`FILES_DENSE`.
B's binder: CREATE → `new_file.txt` only (and the 2-arg file fallback fails `len(a) > 2`);
WRITE/REPLACE/READ/RUN act on an existing candidate file; MOVE sends a file to
tmp (generic fallback) or moves `docs/notes.txt` into a directory; RUN writes only
`logs/<stem>.log`. There is no path to the target name. Safe as stated. Add that Variant A's
Summary 10/10 uses the privileged resolver, which hard-codes the exact filename.

---

## B. Controlled-N sweep (claim 5)

### 6. MAJOR. The pointer and per-object heads solve a trivial template-matching problem; "pointer with query from pooled+goal" does not use the pooled vector
*Location:* `experiments/fs/fsexp/world.py` (`TARGET`, `TARGET_CONTENT`), `run.py::train_heads`.
The target's name, content and metadata are fixed, so its embedding is **one constant
vector in every episode**. Its metadata is also unique: content length 51, while distractor
lengths are 11–41, so `FILE|.txt|docs|51` is never shared.
*Evidence (`ctrl_checks.py`):*
```
d 32  target emb identical across episodes: True ; template-matcher top1 {10: 1.0, 30: 1.0, 60: 1.0}
d 256 target emb identical across episodes: True ; template-matcher top1 {10: 1.0, 30: 1.0, 60: 1.0}
```
A zero-parameter scorer, `<e_i, e_target>`, gets 100%. Pointer-query ablation (`pointer_ablation.py`,
d = 64, seed 0, same data and recipe as `run.py`, 60 eval draws per N):
```
N=10 {'pooled+goal': 0.983, 'goal_only': 1.0, 'pooled_only': 0.233}
N=30 {'pooled+goal': 1.0,   'goal_only': 1.0, 'pooled_only': 0.283}
N=60 {'pooled+goal': 1.0,   'goal_only': 1.0, 'pooled_only': 0.333}
```
The query is a learned per-goal constant. The pooled vector adds nothing: goal-only
matches or beats it. So RESULTS §3b ("The pointer head reads its query from the
mean-pooled vector … In this world the pooled vector is not what blocks identity") is an
over-reading. The experiment never requires the pooled vector to carry identity.
*Fix:* (a) rename the head "goal-conditioned pointer". Add goal-only and template baselines to
the tables (R2). (b) State plainly that pointer/per-object success here shows that the
output space and goal access matter. It shows nothing about pooled capacity. (c) If the paper
wants to claim "pooling is not the bottleneck", it needs a world where the target varies per
episode and must be identified from information that exists only in z (R3).

### 7. MAJOR. The slot head's chance-level result, and hence "no d-dependence", is guaranteed by construction (zero mutual information). It is not an empirical test of the capacity bound
*Location:* `world.py::World.controlled`. Distractor names are not in the embedding, and the
target's slot (1 + k, with k ~ U{0..N−1}) depends only on distractor names.
*Evidence:* slot distribution is uniform over 1..N (`ctrl_checks.py`: N = 10 counts
`[0,16,20,21,16,20,…,23,20,24,0]`). Index 0 = `data/numbers.txt` and index N+1 =
`scripts/sum.py`, as designed. So I(slot; z, goal) = 0 at every d, and the slot and
slot+goal heads must sit at 1/(N+2) whatever d, capacity or training. RESULTS does say
"that is expected", but Bottom line 3 and the §5 table present "no d-dependence" as
evidence against the paper's bound. A referee will call that a strawman: the bound
concerns decoding from z, and here there is nothing in z to decode.
*Fix:* reframe as a structural result (the original head cannot use extra capacity when the
slot is not a function of the set), or run the fair version R3. In R3, names enter the embedding,
so the slot is a deterministic function of S and recoverable from z for small N/large d
(NNLS regime). That is the only run in which the paper's d-scaling prediction for the
original architecture can succeed or fail.

### 8. MAJOR. "N* ≈ 2–3 at all d" is a floor artefact of the 50% criterion
*Location:* `analyze.py::crossing`: `if ps[0] < level: return Ns[0]`.
*Evidence (`results/fs_gauss_mean_Nstar.csv`, slot/10/ident):* success at N = 2 is
0.47 / 0.52 / 0.56 / 0.42 for d = 32/64/128/256, so the curves never sit meaningfully above
0.5. "N* = 2.0" at d = 32 and 256 is the floor return, and 2.2/2.9 are crossings of a curve
whose maximum is about 0.5. The planner ceiling (action-type selection, no-op loops, item 10)
sets it, not identity decoding. Comparing these values with 8.5–36.6 is not meaningful.
*Fix:* drop planner N* for identity, or normalise by each head's N = 2 ceiling, or report
N* on the selection probe. Mark floor and censored values explicitly (as for `inf`).

### 9. MINOR→MAJOR wording. "Variant B's identity success does not improve with d" overstates a null; seed-level analysis shows a small, consistent d = 32→128 gain in the planner
*Evidence (my seed-clustered bootstrap over the 10 training seeds, slot/10/ident, pooled over N):*
```
d=32  .178 [.147,.207]   d=64 .201 [.158,.245]   d=128 .239 [.200,.275]   d=256 .189 [.163,.216]
paired (same seed id) d128 - d32: [.162 -.023 .115 -.008 .131 .115 .008 .038 .069 .008]  -> 8/10 positive, mean +.061
```
The effect is non-monotone (d = 256 falls back) and cannot come from the argument head (its
selection is at chance), so it lives in action selection or the effect model. Seed ids are not truly
paired: data draws use `seed*7919+d`. Either way, "d has no measurable effect" is wrong for the
planner metric. Wilson CIs over episodes (n = 1300) are about 2× too narrow.
*Fix:* report seed-clustered CIs (cluster bootstrap or a seed-level t-interval) for every
sweep number. Say "small, non-monotone, not via argument selection". For "no effect" claims,
use the selection probe (where it is structural, item 7) or an equivalence margin.

### 10. MINOR. Planner metrics are contaminated by absorbing no-op loops and by tie-breaking order
*Location:* `run.py::bind` (wrong ident file → `data`), `World.apply` (MOVE to its own
directory returns False with no state change), deterministic planner.
*Evidence:* failing ident traces such as `MOVE data/numbers.txt -> data` ×3 and
`MOVE data/oobfke.txt -> data` ×3; RUN×4 (276 of slot N ≤ 8 failures) repeats an identical-state
RUN. Only the first 4 actions are logged, so loop counts cannot be computed. At N ≤ 8 the target
is always in the top-10 slate for every head, so the head differences there (slot .25 vs per-object
.62 at N = 8) come from tie-breaking order among equal-score candidates, not from slate coverage.
*Fix:* log full traces and the per-step candidate scores. Report the loop rate. Make the selection probe
the primary identity metric and the planner a secondary one.

### 11. OK-but-note. Effect model memorises the target by key
Acknowledged in RESULTS §6. Make it explicit wherever pointer/per-object planner numbers appear:
their planner reward depends on `file:docs/summary_day1.txt` being a fixed vocabulary key.
A fresh-target design (R3b) would remove this.

### 12. OK-but-note. Distractors are correlated and the target is separable by metadata alone
In the Gaussian embedding, a file = (z(content) + z(meta))/√2. Distractors with the same length share
z(meta) (31 lengths for up to 59 distractors → pairwise cosine 0.5 within a length class),
and only the target has length 51. Report this. It is part of why item 6 is trivial.

### 13. OK. The controlled world does what it claims
N same-category `docs/*.txt` files, the target's sorted slot uniform over N, pools of
437/163 names before/after the target (enough for N − 1 ≤ 59), and names are not in the embedding.
Distractor keys are all in the effect/mask vocabulary (600 names × about 18k draws), so the slate is not
silently shrunk. Moved distractors (`data/<name>`) may fall outside the vocabulary and get dropped from slates.
That is harmless, but worth a sentence.

---

## C. Synthetic claims (claim 6)

### 14. OK-but-note. "Goal-blind MLP accuracy = 1/N" is true by definition
`run_mlp.py::draw` picks the target index uniformly in S, so no function of z can beat
1/N. The 0.504→0.024 curve is a sanity check, not a finding. It also does **not** transfer to
Variant B as stated in RESULTS §4.1 ("this ceiling applies to it whatever its embedding
dimension"). The goal-blind ceiling is max_k P(slot = k | z). It equals 1/N only when the target is
uniform given z. In the original envs the target per task is fixed, so a goal-blind net trained
on one task can be perfect. B fails because several tasks share an identical state (item 3).
*Fix:* state Prop. 3 with the conditional-max form and cite item 3 for B.

### 15. OK-but-note. The synthetic per-object scorer is given the sorted order and c_t
`PerObject` receives `Ct[S]` in sorted-slot order plus `Ct[t]`. The task reduces to equality
detection, so 100% is expected and says only that "P4 removed ⇒ trivial". Fine if framed that way.

### 16. OK-but-note. NNLS scaling d ≈ 1.1 N log(M/N)
`results/fits.csv`: nnls_simplex, 11 uncensored cells, c median 1.11 (range 1.06–1.40),
R² 0.98. The Σw = 1 constraint is a weight-10 penalty row, and there are 40 trials per cell. The fit is a
one-parameter fit over 11 cells chosen by a filter (d < M, 2 < N* < M/2). Report the range, not
just "1.1", and call it consistent with Donoho–Tanner. Do not present it as a measured law.

### 17. MINOR. "Trained MLP on z is training-limited" rests on one seed and one cell
The 6× longer run (d = 64, M = 256) raises N* 6.8→11.5. That supports the claim directionally. But there is one
training seed per cell and no check at d = 128. *Fix:* R6.

### 18. OK. Superposition probe (`probe_superposition.py`)
The code matches the description. The "orig" variants use 200 trials versus 2000 for Gaussian, so their
N* values (4–6, 12–19) carry wider error. Say so.

---

## D. Verdict

**Safe for the paper as-is (with the wording fixes above):**
* Claim 1 (embedding has at most 64 informative coordinates; d was never a variable). Reword "65".
* Claim 2 (deterministic eval; seeds are the replication unit), plus the thread-count caveat.
* Summary is unreachable for B (and add: A's standard Archive is unreachable too).
* Raw baseline counts (7/10, 0/10, 7/10, 1/10, A 0/10): they match the logs exactly.
* Superposition probe; synthetic NNLS/OMP/MF thresholds and the d ≥ M "no ceiling" result;
  noise-floor √d scaling; goal-blind 1/N as a definitional proposition.

**Need rewording or reruns before use:**
* Claim 4 / RESULTS §0.2, §5 ("dense failures are action-type"): wrong for Archive, Refactor and Deploy (item 4).
* Every interpretation of B's baseline cells as grounding or planning evidence (item 3).
* Claim 5's "pointer with pooled query", "pooled vector not the bottleneck", "N* ≈ 2–3 at all
  d", "no d-dependence" (items 6–9).
* Sweep CIs (item 9).

**Minimal extra runs** (2 CPU threads, 1 torch thread per process; times measured or scaled
from the logged 70–90 s per (d, seed) unit and about 50 s per Mixed-300 training):

| id | run | purpose | est. CPU |
|---|---|---|---|
| R1 | Re-train Mixed-300 seeds 0–9 and dump, for step 1 of each task/env: B's per-candidate scores, effect probabilities on all keys, slate contents (extend `/tmp/critic_exp/probe_dense.py`) | items 3–4: show the goal-independent tie in all seeds | about 10 min |
| R2 | Pointer variants {pooled+goal, goal-only, pooled-only} plus template scorer, selection probe only, d ∈ {32, 256}, seeds 0–4 | item 6 | about 15 min |
| R3 | **Name-aware controlled world**: file vec += z("P\|"+path), so the slot is a function of S; slot, slot+goal, pointer, per-object heads; selection probe only (`--plan_configs ""`); d ∈ {32, 64, 128, 256}, 5 seeds | item 7: the only fair test of d-scaling for the original head | about 25–30 min |
| R3b | (optional) Fresh-target world: target name and content random per episode, given to the heads only via goal = z(target content); d ∈ {32, 256}, 3 seeds | items 6 and 11: removes key memorisation | about 10 min |
| R4 | Re-analysis only: seed-cluster bootstrap CIs for all sweep tables; replace planner N* with normalised or selection N* | items 8–9 | under 2 min |
| R5 | Re-run one planner config (slot/10/ident, d = 64, 3 seeds) with full traces and per-step scores | item 10: loop rate | about 5 min |
| R6 | Synthetic MLP: 3 training seeds for support/goalcond at d ∈ {64, 128}, M = 256, N ∈ {8, 16}, plus 12k steps at d = 128 | item 17 | about 30 min |

Total about 1.5 h of single-thread CPU, or about 50 min wall on 2 processes. R1, R3 and R4 are the must-haves.
