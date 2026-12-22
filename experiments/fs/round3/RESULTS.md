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

| A | slot head h256 b20k, mask mN | 128 | 5 | 0.023 [-0.002, 0.048] | -0.03 | 0.11 | 0.04 | 0.04 | 0.00 |
| A | slot head h256 b20k, mask mN | 256 | 5 | 0.061 [0.030, 0.092] | 0.25 | 0.07 | 0.03 | 0.07 | 0.01 |
| A | slot head h256 b20k, mask mN | 512 | 5 | 0.056 [0.034, 0.078] | 0.07 | 0.09 | 0.08 | 0.08 | 0.01 |
| A | slot head h512 b20k, mask mN | 128 | 5 | 0.015 [0.003, 0.027] | 0.01 | 0.02 | 0.05 | 0.04 | 0.00 |
| A | slot head h512 b20k, mask mN | 256 | 5 | 0.056 [0.036, 0.075] | 0.10 | 0.11 | 0.03 | 0.04 | 0.00 |
| A | slot head h512 b20k, mask mN | 512 | 5 | 0.068 [0.035, 0.102] | 0.20 | 0.12 | 0.01 | 0.05 | 0.01 |
| A | slot head h256 b20k, mask mF | 128 | 5 | 0.021 [-0.004, 0.046] | -0.03 | 0.11 | 0.04 | 0.04 | 0.00 |
| A | slot head h256 b20k, mask mF | 256 | 5 | 0.058 [0.027, 0.090] | 0.25 | 0.07 | 0.03 | 0.07 | 0.01 |
| A | slot head h256 b20k, mask mF | 512 | 5 | 0.054 [0.031, 0.077] | 0.07 | 0.08 | 0.08 | 0.08 | 0.01 |
| A | slot head h512 b20k, mask mF | 128 | 5 | 0.012 [-0.001, 0.024] | 0.01 | 0.01 | 0.05 | 0.03 | 0.00 |
| A | slot head h512 b20k, mask mF | 256 | 5 | 0.054 [0.037, 0.072] | 0.10 | 0.11 | 0.03 | 0.04 | 0.00 |
| A | slot head h512 b20k, mask mF | 512 | 5 | 0.067 [0.033, 0.101] | 0.20 | 0.12 | 0.01 | 0.05 | 0.01 |

## Main table: pooled κ at the 20k budget (95% t-CI over seeds, n = seeds)

| method | d=128 | d=256 | d=512 | slope/doubling 128-512 |
|---|---|---|---|---|
| OMP (dict + N) [r1 logs] | 0.159 [0.150, 0.168] (n=5) | 0.366 [0.352, 0.380] (n=5) | 0.603 [0.588, 0.618] (n=5) | +0.222 [+0.214, +0.231] (n=5) |
| OMP (dict, no N) [r2 logs] | 0.062 [0.039, 0.086] (n=3) | 0.271 [0.201, 0.341] (n=3) | 0.495 [0.474, 0.516] (n=3) | +0.216 [+0.194, +0.239] (n=3) |
| set dec. h512 + fixed rank, N given | 0.140 [0.126, 0.154] (n=5) | 0.260 [0.250, 0.269] (n=5) | 0.364 [0.347, 0.382] (n=5) | +0.112 [+0.097, +0.127] (n=5) |
| A: set dec. h256 + fixed rank, N given | 0.136 [0.117, 0.154] (n=5) | 0.236 [0.210, 0.262] (n=5) | 0.310 [0.290, 0.329] (n=5) | +0.087 [+0.071, +0.103] (n=5) |
| set dec. h512 + fixed rank, N inferred | 0.077 [0.055, 0.099] (n=5) | 0.196 [0.188, 0.205] (n=5) | 0.290 [0.272, 0.309] (n=5) | +0.107 [+0.089, +0.124] (n=5) |
| A: set dec. h256 + fixed rank, N inferred | 0.052 [0.024, 0.080] (n=5) | 0.147 [0.131, 0.163] (n=5) | 0.219 [0.192, 0.247] (n=5) | +0.084 [+0.060, +0.107] (n=5) |
| slot head h256, mask 1..N | 0.023 [-0.002, 0.048] (n=5) | 0.061 [0.030, 0.092] (n=5) | 0.056 [0.034, 0.078] (n=5) | +0.016 [-0.001, +0.034] (n=5) |
| A: slot head h512, mask 1..N | 0.015 [0.003, 0.027] (n=5) | 0.056 [0.036, 0.075] (n=5) | 0.068 [0.035, 0.102] (n=5) | +0.027 [+0.012, +0.042] (n=5) |
| C: slot h256 + aux 640-label set loss | 0.021 [-0.003, 0.044] (n=5) | 0.049 [0.021, 0.078] (n=5) | 0.068 [0.038, 0.097] (n=5) | +0.024 [+0.012, +0.035] (n=5) |
| C: slot h512 + aux 640-label set loss | 0.016 [-0.004, 0.037] (n=5) | 0.051 [0.016, 0.087] (n=5) | 0.076 [0.058, 0.095] (n=5) | +0.030 [+0.014, +0.046] (n=5) |
| B: set dec. + learned rank, two-stage | 0.060 [0.048, 0.073] (n=5) | 0.132 [0.097, 0.166] (n=5) | 0.169 [0.146, 0.192] (n=5) | +0.054 [+0.039, +0.069] (n=5) |
| B: set dec. + learned rank, end-to-end | 0.034 [0.009, 0.058] (n=5) | 0.059 [0.035, 0.084] (n=5) | 0.071 [0.036, 0.106] (n=5) | +0.019 [+0.004, +0.033] (n=5) |
| B: learned rank (trained on true sets) on decoded set | 0.087 [0.060, 0.114] (n=5) | 0.143 [0.115, 0.172] (n=5) | 0.190 [0.168, 0.212] (n=5) | +0.051 [+0.039, +0.064] (n=5) |
| B (oracle): learned rank on the TRUE set, no z | 0.356 [0.322, 0.391] (n=5) | 0.340 [0.308, 0.372] (n=5) | 0.340 [0.317, 0.362] (n=5) | -0.008 [-0.017, -0.000] (n=5) |

## 100k budget (key arms, 1 seed, d = 256 / 512)

| method | d=128 | d=256 | d=512 | slope/doubling 128-512 |
|---|---|---|---|---|
| OMP (dict + N) [r1 logs] | 0.159 [0.150, 0.168] (n=5) | 0.366 [0.352, 0.380] (n=5) | 0.603 [0.588, 0.618] (n=5) | +0.222 [+0.214, +0.231] (n=5) |
| OMP (dict, no N) [r2 logs] | 0.062 [0.039, 0.086] (n=3) | 0.271 [0.201, 0.341] (n=3) | 0.495 [0.474, 0.516] (n=3) | +0.216 [+0.194, +0.239] (n=3) |
| set dec. h512 + fixed rank, N given | – | 0.316 (n=1) | 0.464 (n=1) | +0.148 (n=1) |
| set dec. h512 + fixed rank, N inferred | – | 0.216 (n=1) | 0.387 (n=1) | +0.171 (n=1) |
| A: slot head h512, mask 1..N | – | 0.084 (n=1) | 0.109 (n=1) | +0.025 (n=1) |
| C: slot h512 + aux 640-label set loss | – | 0.098 (n=1) | 0.123 (n=1) | +0.025 (n=1) |
| B: set dec. + learned rank, two-stage | – | 0.191 (n=1) | 0.286 (n=1) | +0.096 (n=1) |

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

| ptr | pointer, pooled+const query (ptr_pg) | 32 | 5 | 0.097 [0.050, 0.144] | 0.33 | 0.20 | 0.12 | 0.05 | 0.02 |
| ptr | pointer, pooled+const query (ptr_pg) | 64 | 5 | 0.213 [0.189, 0.237] | 0.58 | 0.38 | 0.24 | 0.13 | 0.07 |
| ptr | pointer, pooled+const query (ptr_pg) | 128 | 5 | 0.419 [0.369, 0.470] | 0.74 | 0.61 | 0.47 | 0.36 | 0.24 |
| ptr | pointer, pooled+const query (ptr_pg) | 256 | 5 | 0.677 [0.644, 0.710] | 0.92 | 0.87 | 0.76 | 0.64 | 0.46 |
| ptr | pointer, pooled+const query (ptr_pg) | 512 | 5 | 0.852 [0.833, 0.871] | 0.95 | 0.92 | 0.91 | 0.88 | 0.69 |
| ptr | pointer, constant query only (ptr_g) | 32 | 5 | 0.132 [0.100, 0.164] | 0.41 | 0.24 | 0.17 | 0.09 | 0.04 |
| ptr | pointer, constant query only (ptr_g) | 64 | 5 | 0.203 [0.176, 0.230] | 0.46 | 0.30 | 0.23 | 0.17 | 0.08 |
| ptr | pointer, constant query only (ptr_g) | 128 | 5 | 0.331 [0.295, 0.368] | 0.54 | 0.57 | 0.36 | 0.25 | 0.17 |
| ptr | pointer, constant query only (ptr_g) | 256 | 5 | 0.570 [0.535, 0.606] | 0.83 | 0.74 | 0.58 | 0.53 | 0.36 |
| ptr | pointer, constant query only (ptr_g) | 512 | 5 | 0.837 [0.819, 0.856] | 0.95 | 0.94 | 0.88 | 0.88 | 0.70 |
| ptr | pointer, pooled-only query (ptr_p) | 32 | 5 | 0.096 [0.057, 0.135] | 0.38 | 0.17 | 0.11 | 0.03 | 0.04 |
| ptr | pointer, pooled-only query (ptr_p) | 64 | 5 | 0.210 [0.202, 0.217] | 0.57 | 0.34 | 0.23 | 0.15 | 0.08 |
| ptr | pointer, pooled-only query (ptr_p) | 128 | 5 | 0.434 [0.401, 0.466] | 0.75 | 0.71 | 0.48 | 0.35 | 0.25 |
| ptr | pointer, pooled-only query (ptr_p) | 256 | 5 | 0.675 [0.633, 0.717] | 0.91 | 0.85 | 0.75 | 0.64 | 0.48 |
| ptr | pointer, pooled-only query (ptr_p) | 512 | 5 | 0.856 [0.843, 0.869] | 0.93 | 0.92 | 0.92 | 0.89 | 0.72 |
| ptr | per-object scorer (perobj) | 32 | 5 | 0.470 [0.415, 0.525] | 0.75 | 0.61 | 0.48 | 0.40 | 0.27 |
| ptr | per-object scorer (perobj) | 64 | 5 | 0.732 [0.711, 0.754] | 0.92 | 0.87 | 0.78 | 0.69 | 0.54 |
| ptr | per-object scorer (perobj) | 128 | 5 | 0.957 [0.941, 0.974] | 0.98 | 0.97 | 0.98 | 0.95 | 0.88 |
| ptr | per-object scorer (perobj) | 256 | 5 | 0.997 [0.994, 1.000] | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 |
| ptr | per-object scorer (perobj) | 512 | 5 | 0.993 [0.989, 0.997] | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 |

* Pooled-only and pooled + constant agree within 0.02 at every d. The constant query is
  lower at d = 128 (0.331 vs 0.434 pooled-only, 0.419 pooled + constant) and d = 256 (0.570 vs 0.675 / 0.677), and equal at
  d = 512 and at d ≤ 64. So a z-dependent query adds about 0.09–0.11 κ at d = 128–256 and
  nothing at d = 512. The round-3 appendix sentence "do not decode z" is wrong at d = 128–256.
* All pointers are far above every readout of z alone (κ 0.42–0.85 at d = 128–512), and the
  per-object scorer is near perfect from d = 128 (0.96–1.00). Picking the target among objects is
  easy in this world. The hard part, for readouts of z, is the sorted-slot index.

## Older methods with all available seeds (seed-clustered t-CIs)

| ref | OMP (dict + N) | 32 | 5 | -0.010 [-0.042, 0.022] | -0.10 | -0.01 | -0.00 | 0.01 | 0.01 |
| ref | OMP (dict + N) | 64 | 5 | 0.017 [0.000, 0.033] | 0.11 | -0.05 | 0.06 | -0.00 | -0.01 |
| ref | OMP (dict + N) | 128 | 5 | 0.159 [0.150, 0.168] | 1.00 | 0.73 | 0.01 | 0.01 | 0.02 |
| ref | OMP (dict + N) | 256 | 5 | 0.366 [0.352, 0.380] | 1.00 | 1.00 | 0.47 | 0.01 | 0.00 |
| ref | OMP (dict + N) | 512 | 5 | 0.603 [0.588, 0.618] | 1.00 | 1.00 | 1.00 | 0.50 | 0.00 |
| ref | OMP (dict, no N) | 32 | 3 | -0.069 [-0.088, -0.050] | -0.63 | -0.13 | 0.02 | 0.02 | 0.01 |
| ref | OMP (dict, no N) | 64 | 3 | -0.056 [-0.081, -0.030] | -0.47 | -0.18 | -0.01 | -0.01 | 0.01 |
| ref | OMP (dict, no N) | 128 | 3 | 0.062 [0.039, 0.086] | 0.75 | 0.24 | -0.05 | -0.01 | -0.02 |
| ref | OMP (dict, no N) | 256 | 3 | 0.271 [0.201, 0.341] | 0.98 | 0.89 | 0.20 | -0.03 | -0.01 |
| ref | OMP (dict, no N) | 512 | 3 | 0.495 [0.474, 0.516] | 1.00 | 1.00 | 0.85 | 0.32 | 0.02 |
| r2 | set dec. h512 20k + fixed rank, N given [r2] | 32 | 3 | -0.002 [-0.025, 0.021] | -0.00 | -0.01 | 0.01 | -0.00 | 0.02 |
| r2 | set dec. h512 20k + fixed rank, N given [r2] | 64 | 3 | 0.053 [0.010, 0.097] | 0.08 | 0.12 | 0.12 | 0.04 | 0.00 |
| r2 | set dec. h512 20k + fixed rank, N given [r2] | 128 | 3 | 0.125 [0.090, 0.159] | 0.88 | 0.26 | 0.06 | 0.01 | 0.03 |
| r2 | set dec. h512 20k + fixed rank, N given [r2] | 256 | 3 | 0.254 [0.183, 0.325] | 0.97 | 0.77 | 0.22 | 0.09 | 0.03 |
| r2 | set dec. h512 20k + fixed rank, N given [r2] | 512 | 3 | 0.401 [0.389, 0.413] | 1.00 | 1.00 | 0.44 | 0.16 | 0.03 |
| r2 | set dec. h512 100k + fixed rank, N given [r2] | 32 | 3 | 0.025 [0.009, 0.041] | 0.12 | 0.04 | -0.02 | 0.01 | -0.01 |
| r2 | set dec. h512 100k + fixed rank, N given [r2] | 64 | 3 | 0.073 [0.030, 0.117] | 0.57 | 0.12 | 0.01 | 0.03 | 0.01 |
| r2 | set dec. h512 100k + fixed rank, N given [r2] | 128 | 3 | 0.163 [0.100, 0.227] | 0.87 | 0.46 | 0.10 | 0.01 | 0.02 |
| r2 | set dec. h512 100k + fixed rank, N given [r2] | 256 | 3 | 0.310 [0.268, 0.352] | 1.00 | 0.87 | 0.28 | 0.11 | 0.03 |
| r2 | set dec. h512 100k + fixed rank, N given [r2] | 512 | 1 | 0.468 | 1.00 | 1.00 | 0.69 | 0.18 | 0.06 |
| r2 | set dec. h512 20k + fixed rank, N inferred [r2] | 32 | 3 | 0.008 [-0.044, 0.059] | 0.05 | 0.01 | -0.00 | -0.00 | 0.00 |
| r2 | set dec. h512 20k + fixed rank, N inferred [r2] | 64 | 3 | 0.005 [-0.038, 0.048] | -0.02 | 0.06 | -0.04 | -0.01 | 0.00 |
| r2 | set dec. h512 20k + fixed rank, N inferred [r2] | 128 | 3 | 0.066 [0.040, 0.091] | 0.58 | 0.10 | 0.04 | -0.00 | 0.02 |
| r2 | set dec. h512 20k + fixed rank, N inferred [r2] | 256 | 3 | 0.205 [0.176, 0.235] | 0.85 | 0.67 | 0.08 | 0.07 | 0.00 |
| r2 | set dec. h512 20k + fixed rank, N inferred [r2] | 512 | 3 | 0.300 [0.282, 0.318] | 0.98 | 0.89 | 0.31 | 0.11 | 0.00 |
| r2 | set dec. h512 100k + fixed rank, N inferred [r2] | 32 | 3 | 0.008 [-0.046, 0.062] | 0.05 | 0.01 | -0.00 | -0.00 | 0.00 |
| r2 | set dec. h512 100k + fixed rank, N inferred [r2] | 64 | 3 | 0.016 [-0.058, 0.090] | 0.03 | 0.01 | 0.02 | 0.00 | 0.01 |
| r2 | set dec. h512 100k + fixed rank, N inferred [r2] | 128 | 3 | 0.095 [0.044, 0.146] | 0.70 | 0.28 | 0.08 | -0.03 | 0.00 |
| r2 | set dec. h512 100k + fixed rank, N inferred [r2] | 256 | 3 | 0.239 [0.226, 0.251] | 0.93 | 0.77 | 0.15 | 0.05 | 0.01 |
| r2 | set dec. h512 100k + fixed rank, N inferred [r2] | 512 | 1 | 0.372 | 1.00 | 0.97 | 0.39 | 0.13 | 0.01 |
| old | slot head h256 20k, mask N+2 [r1] | 32 | 5 | 0.012 [-0.018, 0.042] | 0.07 | 0.05 | -0.02 | 0.01 | -0.01 |
| old | slot head h256 20k, mask N+2 [r1] | 64 | 5 | 0.006 [-0.002, 0.014] | 0.11 | -0.02 | -0.01 | -0.02 | -0.00 |
| old | slot head h256 20k, mask N+2 [r1] | 128 | 5 | 0.031 [0.001, 0.062] | 0.05 | 0.05 | 0.05 | 0.06 | 0.02 |
| old | slot head h256 20k, mask N+2 [r1] | 256 | 5 | 0.053 [0.040, 0.066] | 0.16 | 0.07 | 0.03 | 0.04 | 0.01 |
| old | slot head h256 20k, mask N+2 [r1] | 512 | 5 | 0.052 [0.016, 0.088] | 0.06 | 0.17 | 0.04 | 0.03 | 0.02 |
| old | goal-cond. slot head h256 20k, mask N+2 [r1] | 32 | 5 | -0.005 [-0.030, 0.021] | -0.08 | 0.05 | -0.06 | 0.00 | 0.01 |
| old | goal-cond. slot head h256 20k, mask N+2 [r1] | 64 | 5 | 0.021 [0.010, 0.032] | -0.05 | 0.13 | 0.07 | -0.04 | -0.00 |
| old | goal-cond. slot head h256 20k, mask N+2 [r1] | 128 | 5 | 0.042 [0.020, 0.063] | 0.06 | 0.03 | 0.03 | 0.07 | 0.03 |
| old | goal-cond. slot head h256 20k, mask N+2 [r1] | 256 | 5 | 0.056 [0.028, 0.083] | 0.18 | 0.13 | 0.07 | 0.04 | 0.01 |
| old | goal-cond. slot head h256 20k, mask N+2 [r1] | 512 | 5 | 0.088 [0.058, 0.117] | 0.15 | 0.13 | 0.06 | 0.06 | 0.02 |
| old | slot head h256 100k, mask N+2 [r1] | 64 | 3 | 0.021 [-0.016, 0.059] | 0.08 | 0.04 | 0.03 | 0.04 | 0.01 |
| old | slot head h256 100k, mask N+2 [r1] | 128 | 3 | 0.032 [0.009, 0.055] | 0.00 | 0.09 | -0.00 | -0.01 | 0.01 |
| old | slot head h256 100k, mask N+2 [r1] | 256 | 3 | 0.087 [0.045, 0.129] | 0.30 | 0.17 | 0.16 | 0.07 | -0.01 |
| old | goal-cond. slot head h256 100k, mask N+2 [r1] | 64 | 3 | 0.023 [-0.028, 0.073] | -0.02 | 0.10 | 0.03 | -0.01 | 0.03 |
| old | goal-cond. slot head h256 100k, mask N+2 [r1] | 128 | 3 | 0.044 [0.015, 0.074] | 0.12 | 0.16 | 0.01 | 0.02 | 0.02 |
| old | goal-cond. slot head h256 100k, mask N+2 [r1] | 256 | 3 | 0.098 [0.054, 0.141] | 0.35 | 0.13 | 0.06 | 0.07 | -0.01 |
| old | slot head h256 100k, mask N+2 [r1] | 128-256 | 3 | +0.055 [-0.009, +0.119] |
| old | goal-cond. slot head h256 100k, mask N+2 [r1] | 128-256 | 3 | +0.054 [-0.007, +0.115] |

## Why the filesystem world is harder than the matched synthetic setup

Measured with `coherence.py`:

```
d | names max|cos| mean|cos| | iid Gauss same shape | full dict M, max|cos| | dir-atom max|cos|
64 | 0.527 0.1004 | 0.550 0.1003 | 741 0.533 | 0.462 | sqrt(2lnM/d)=0.454
128 | 0.426 0.0705 | 0.386 0.0707 | 741 0.426 | 0.284 | sqrt(2lnM/d)=0.321
256 | 0.310 0.0499 | 0.282 0.0498 | 741 0.310 | 0.226 | sqrt(2lnM/d)=0.227
512 | 0.195 0.0352 | 0.217 0.0353 | 741 0.195 | 0.136 | sqrt(2lnM/d)=0.161

energy shares of the pooled vector (d=256, 200 worlds per N) and effective sigma_n/sigma
N= 2: names 0.07 content 0.07 meta 0.07 base+dirs 0.79 | effective sigma_n/sigma (content only) = 0.70 (1/sqrt(N) = 0.71) | distinct meta atoms 2.0 | sparsity OMP must resolve ~ 11
N= 4: names 0.12 content 0.12 meta 0.13 base+dirs 0.64 | effective sigma_n/sigma (content only) = 0.50 (1/sqrt(N) = 0.50) | distinct meta atoms 3.8 | sparsity OMP must resolve ~ 15
N=10: names 0.19 content 0.18 meta 0.23 base+dirs 0.40 | effective sigma_n/sigma (content only) = 0.31 (1/sqrt(N) = 0.32) | distinct meta atoms 8.7 | sparsity OMP must resolve ~ 26
N=20: names 0.21 content 0.21 meta 0.33 base+dirs 0.24 | effective sigma_n/sigma (content only) = 0.22 (1/sqrt(N) = 0.22) | distinct meta atoms 15.0 | sparsity OMP must resolve ~ 42
N=40: names 0.21 content 0.21 meta 0.47 base+dirs 0.11 | effective sigma_n/sigma (content only) = 0.16 (1/sqrt(N) = 0.16) | distinct meta atoms 22.7 | sparsity OMP must resolve ~ 70
N=60: names 0.19 content 0.19 meta 0.55 base+dirs 0.07 | effective sigma_n/sigma (content only) = 0.13 (1/sqrt(N) = 0.13) | distinct meta atoms 26.7 | sparsity OMP must resolve ~ 94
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
