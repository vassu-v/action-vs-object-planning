# Round 3: what explains the set-decoder vs slot-head gap in the named world?

Answers reviews/round3_full.md M2 (and the M4 pointer numbers), round3_blind.md MAJOR 1, 5, 6,
and the width point of round3_second_opinion.md.

Files: `ctl.py` (all new runs), `analyze.py` (all numbers; `tables.md` has every method × d,
including both masks and per-N κ), `summary.json`, `coherence.py` / `coherence.txt` (the
filesystem-vs-synthetic measurement), `curate.py` + `build_results.sh` (this file),
raw rows in `logs/ctl*.jsonl`.

## Setup

Same named world, same training pool (same rng as `r3.py` and `round2/setdec.py`, so the first
20k episodes are the slot heads' pool), same 520 eval worlds per (d, seed) (13 N values × 40),
same budgets: **20k** = first 20 000 episodes, 6 000 Adam steps of 256; **100k** = 100 000
episodes, 15 000 steps. All MLPs are 2 hidden layers with ReLU. d ∈ {128, 256, 512}.

| arm | what it is | separates |
|---|---|---|
| slot h256 | d→256→256→62, CE on the slot (replicates `slot_big` / FileArgNet) | baseline |
| slot h512 | same, hidden 512 | **A** width |
| set h256 + fixed rank | d→256→256→640, BCE on the name set, then the round-2 parameter-free rank step | **A** width |
| set h512 + fixed rank | d→512→512→640 (replicates round-2 `set20k`) | baseline |
| two-stage learned rank | set h512 frozen; a rank MLP (640 sigmoid probabilities → 256 → 256 → 62, CE) trained on the set decoder's outputs on the training pool | **B** |
| learned rank, oracle-trained | the same rank MLP trained on the *true* set indicator; scored (i) on the true set (no z at all: is the rank function learnable from 20k episodes?) and (ii) on set h512's decoded probabilities | **B** |
| end-to-end learned rank | set h512 → sigmoid → rank MLP, trained jointly with CE + BCE | **B** |
| slot + aux set loss h256 / h512 | shared trunk, two linear heads: 62 slot logits (CE) and 640 set logits (BCE, the same 640 labels), loss CE + BCE | **C** label richness |

The learned rank heads get the decoded set only. The target's identity is in that set (it is
the one present target-pool name), so no separate goal input is needed; this matches the
ungoal-conditioned slot head. They do **not** get the name order or N as an input; N enters
only through the output mask, as for the slot heads.

**Seeds.** 20k arms: 5 seeds (0–4) at every d **unless a cell says otherwise** (n is printed in
every cell). 100k arms: **1 seed** (seed 0), d = 256 and 512 only (cut for time; see end).
Reference rows reuse earlier logs: OMP (dict + N) and the r1 slot/pointer heads have 5 seeds,
OMP without N and the round-2 set decoder have 3, the r1 100k slot heads have 3 (d 64–256).

**Statistics.** The seed is the unit. Pooled κ (mean of κ(N) over the 13 N values) is computed
per seed, and the interval is mean ± t(n−1) · sd/√n (95%). Slopes are fitted per seed on
log2 d over d = 128, 256, 512 and given the same t-interval. With n = 3 these intervals are wide
and should be read as rough; with n = 1 none is given. κ(N) = (top-1 − 1/N)/(1 − 1/N).

## D. Output masking (made consistent)

* What the earlier runs did: `r3.py` restricted the slot heads' argmax to the N + 2 present
  files (`[:len(files)]`, slots 0..N+1). The two base files sit at slots 0 and N+1, so the slot
  heads were given N at the output, but could still pick a base-file slot. The pointer heads
  scored the N + 2 present files. The set decoder's "N given" rank step outputs a slot in 1..N
  by construction; its "N inferred" variant gets no N at all.
* What changed: every new slot-output arm (slot heads, aux heads, learned-rank heads) is scored
  with the argmax restricted to the **N docs slots 1..N**, the same N the fixed rank step gets.
  The old mask (0..N+1) is also logged for each.
* Effect: negligible for the slot heads. Switching from 0..N+1 to 1..N changes pooled κ by at
  most 0.003 (rows below), because the trained heads almost never put mass on the base-file
  slots. The old r1 logs store only correctness, so they cannot be re-masked; the h256 replicate
  stands in for them. For the two-stage learned rank the 1..N mask adds 0.015–0.021.

{{tmask}}

## Main table: pooled κ at the 20k budget (95% t-CI over seeds, n = seeds)

{{t20}}

## 100k budget (key arms, 1 seed, d = 256 / 512)

{{t100}}

## A, B, C: what each control shows

**A. Width does not explain the gap.**
* Doubling the slot head to hidden 512 changes nothing: pooled κ 0.023 / 0.061 / 0.056 (h256) vs 0.015 / 0.056 / 0.068 (h512) at d = 128 / 256 / 512, 5 seeds.
* Halving the set decoder to hidden 256 costs it 0.004 / 0.024 / 0.054 (0.140 → 0.136, 0.260 → 0.236,
  0.364 → 0.310 at d = 128 / 256 / 512),
  and it still beats every slot head (0.136 / 0.236 / 0.310 against at most 0.023 / 0.061 / 0.068 for the slot heads, 4–6×).
* The slot heads are not capacity-limited on the training set. h512 reaches ≈ 1.00 training
  top-1 on the first 4 000 episodes at d = 128 while held-out κ stays ≤ 0.06, so wider heads
  memorise more and generalise no better.

**C. Label richness alone does not explain the gap.**
* Adding the same 640-label set loss on a shared trunk leaves the slot head where it was: 0.021 / 0.049 / 0.068 (h256) and 0.016 / 0.051 / 0.076 (h512), against 0.023 / 0.061 / 0.056 and 0.015 / 0.056 / 0.068 without it.
* The trunk is trained to encode the name set, but the 62-way slot head on top of it does not
  turn that into the slot. (Only the summed CE + BCE loss was logged, so how well the aux set
  head itself decodes the set was not measured separately.)

**B. The learned rank step, i.e. the output format, explains most of the gap.**
* With the true name set as input, and no z, a rank MLP learns the rank function only partly
  from 20k episodes: κ 0.36 / 0.34 / 0.34 (constant in d, as it should be). It is good at small N and weak at large N (κ ≈ 0.1 at N = 60), so
  the rank function is itself a hard target for an MLP at this budget.
* Replace the fixed rank step by a learned one and the set decoder loses about half of its κ:
  0.060 / 0.132 / 0.169, against 0.140 / 0.260 / 0.364 with the fixed rank (43–51% kept). A rank head trained on true sets and applied to decoded sets does about the same:
  0.087 / 0.143 / 0.190. The two-stage head overfits the set decoder's in-sample probabilities (train top-1
  ≈ 1.0 at 20k).
* Train set decoder and rank head jointly (CE + BCE) and the result falls back to the slot
  heads' level: 0.034 / 0.059 / 0.071.
* At 100k (1 seed) the ordering is the same: fixed rank 0.316 / 0.464 (d = 256 / 512), two-stage learned rank
  0.191 / 0.286, slot h512 0.084 / 0.109, slot h512 + aux 0.098 / 0.123.

**Conclusion.** Width and label richness each account for little: at most ~0.05 of a gap of
0.12 / 0.20 / 0.30 in pooled κ (set h512 minus slot h256 at d = 128 / 256 / 512) for width, and nothing measurable for labels.
The z-only bound also holds without N: the set decoder with N inferred (0.077 / 0.196 / 0.290,
5 seeds) is 3–5× every slot head at d ≥ 256. The gap comes from the
output format. The set decoder is strong because a parameter-free step that knows the
lexicographic order of all 640 names and N turns a noisy decoded set into a slot. When that step
has to be learned, part of the loss is the rank function itself (κ ≈ 0.35 even from the true
set), and the rest is the composition of a learned rank with a noisy decoded set. So the
accurate statement is: "z → name set is learnable; z → sorted-slot index is not, at these
budgets, whether the rank is learned end to end, in two stages, or with set supervision on a
shared trunk. The set decoder's advantage depends on the hand-coded rank step (order + N)."
The paper should not say that a set decoder "reads" the slot. It reads the names, and a
fixed program computes the slot.

## E. Pointer heads in the named world (r1 logs, 5 seeds, 3 000 training episodes)

The pointer's "goal" input is a constant (`Gl = torch.ones`), so "goal-only" is a **constant
learned query** and should be called that. All pointers score the N + 2 present files; κ uses
1/N. The per-object scorer sees each object's embedding and a constant.

{{tptr}}

* Pooled-only and pooled + constant agree within 0.02 at every d. The constant query is
  lower at d = 128 (0.331 vs 0.434 pooled-only, 0.419 pooled + constant) and d = 256 (0.570 vs 0.675 / 0.677), and equal at
  d = 512 and at d ≤ 64. So a z-dependent query adds about 0.09–0.11 κ at d = 128–256 and
  nothing at d = 512. The round-3 appendix sentence "do not decode z" is wrong at d = 128–256.
* All pointers are far above every readout of z alone (κ 0.42–0.85 at d = 128–512), and the
  per-object scorer is near perfect from d = 128 (0.96–1.00). Picking the target among objects is
  easy in this world. The hard part, for readouts of z, is the sorted-slot index.

## Older methods with all available seeds (seed-clustered t-CIs)

{{told}}

## Why the filesystem world is harder than the matched synthetic setup

Measured with `coherence.py`:

```
{{coh}}
```

The name dictionary is not the problem. Its coherence equals that of an iid Gaussian matrix of
the same shape (e.g. mean |cos| 0.0499 vs 0.0498 at d = 256), and the full OMP dictionary
(741 atoms: 640 names, 31 length-metadata atoms, base files, 64 dir atoms) has the same maximum
coherence as the names alone. Three features of the world's construction do matter.

1. **Unknown per-object content acts as post-pooling noise of the same energy as the names.**
   Each file vector is (content + metadata + name)/√3, and content is a fresh Gaussian per
   episode. In the synthetic `run_noise.py` convention (z = mean of N unit-variance codewords
   + noise), this is noise at σ_n/σ = 1/√N: 0.71 at N = 2, 0.32 at N = 10, 0.13 at N = 60. The
   synthetic noise grid stops at 0.3, and at 0.3 NNLS has N* = 7.6 / 11.6 at d = 128 / 256 for
   *set* recovery. The filesystem world sits at or beyond the noisiest synthetic row at every
   N ≤ 10, which is where the κ = 0.5 points of OMP lie (4.8 / 10.0 / 19.8).
2. **Names are a minority of the pooled energy.** Present-name components carry only 7–21% of
   ||z||². The rest is content (7–21%), shared length-metadata atoms (7–55%, growing with N
   because 31 length values are reused) and the constant base-file and directory vectors
   (79% at N = 2, 7% at N = 60).
3. **More atoms to resolve.** OMP must recover about N + (distinct lengths) + 7 atoms
   (11 at N = 2, 26 at N = 10, 94 at N = 60) from M = 741, against N from M = 64–256 in the
   synthetic grid. The target-position task also needs the exact set of distractors around the
   target, not just the target.

So the d ≥ 128 boundary reflects the world's construction (content noise, metadata and
constants pooled with the names), not pooling itself. The ablation the blind reviewer asks for
(no contents; centred metadata) was **not run** here.

## Cut for time, and caveats

* 100k arms: 1 seed, d = 256 and 512 only; no 100k width-matched set decoder (h256), no 100k
  oracle or end-to-end rank heads. The 100k row is a consistency check, not a result.
* The two-stage learned rank was trained on the set decoder's in-sample probabilities. A rank
  head trained on held-out or noise-augmented decoded sets might do better; this was not tried.
  The oracle-trained head applied to decoded sets is the cleaner version of B and gives the
  same answer.
* The learned rank heads get the 640-dim set (probabilities), not the name order. Giving them
  the order (e.g. a rank-sorted input layout) would be another form of side information and was
  not tried.
* The contents-free and centred-metadata ablations (blind MAJOR 6) were not run.
* OMP without N and the round-2 set decoders still have 3 seeds.
