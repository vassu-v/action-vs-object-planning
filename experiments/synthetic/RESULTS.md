# Synthetic set-decoding experiments: results

Companion to `theory/derivations.md` (proofs) and `theory/theorems.tex`
(paper-ready statements). Everything here is synthetic; nothing in this file
re-runs the filesystem agent. Revised after the round-1 review
(`reviews/round1_theory.md`; list of changes at the end of
`theory/derivations.md`).

## 1. What was run

**Model.** Known codebook C (M vectors in R^d); a uniformly random set S of N
codebook indices; pooled vector z = mean of the N vectors (noiseless unless
stated). Tasks: recover S exactly (T1); recover the target's position in the
sorted order given the target (T2); recover the position without the target
(T3, goal-blind). Definitions in `theory/derivations.md` §2.

**Side information (applies to every algorithmic table below).** All
algorithmic decoders are given the codebook C exactly and the set size N
(they output the top-N indices). `nnls_simplex` also uses non-negativity and
Σw = 1, which hold for every mean-pooled vector whatever N is. The learned
decoders (MLPs) are given neither C explicitly nor these constraints, so a
gap between an MLP and NNLS measures this side information as well as
training budget.

**Success criteria.** "Exact recovery" = the decoded index set equals S
(`array_equal` of sorted sets in every script; `(Sh == S_te).all(1)` for the
MLP). "Position correct" (T2) = the target is in Ŝ and has the same rank in
Ŝ as in S; this can hold when Ŝ ≠ S, which is why position thresholds can
exceed set thresholds.

**Codebooks** (`common.py::make_codebook`):
* `gaussian`: iid N(0,1).
* `rademacher`: iid ±1.
* `hash`: mimics `Core/perception.py::hash_to_vec` (SHA-256 bytes / 255,
  values in [0,1], mean ≈ 0.5) but with d genuine bytes per vector
  (counter-mode SHA-256, no tiling).
* `hash_tiled`: the repo's exact layout (32-byte content digest and 32-byte
  meta digest, each tiled), at d = 64 and 128. At d = 128 only 64 coordinates
  are distinct.

**Grid.** d ∈ {16, 32, 64, 128, 256}; M ∈ {64, 256, 1024} (M = 64 is the
filesystem scale: regenerating the repo's training set with its defaults gives
65 distinct object keys); N on a 30-point grid from 2 to 256 (N < M).
40 trials per cell (5 independent codebooks × 8 random sets; the same 5
codebooks are used at every N of a curve). A curve is stopped after 3
consecutive grid points with zero exact recoveries; later points count as 0.
Seeds are CRC32 hashes of the cell parameters and are written on every CSV
row.

**Decoders** (`decoders.py`):
* `mf`: matched filter, top-N of ⟨c_j, z⟩ (the "treat other objects as noise"
  decoder).
* `omp`: orthogonal matching pursuit (scikit-learn), N atoms.
* `nnls`: non-negative least squares (SciPy), top-N weights.
* `nnls_simplex`: NNLS with the known constraint Σw = 1 as a heavily weighted
  extra row (a penalty, not an exact equality; see §5 for a check).
* `*_c`: the same after subtracting the codebook's empirical mean from C and z.
* Learned (`run_mlp.py`, one fixed codebook per cell, fresh random sets every
  step, 2-hidden-layer MLP width 512, Adam, 2000 steps × batch 512, 2000 test
  sets; inputs standardised with training statistics):
  `support` = MLP(z) → M logits, top-N; `goalcond` = MLP(z, c_t) → position;
  `goalblind` = MLP(z) → position; `perobject` = shared MLP on
  (c_j, c_t, c_j⊙c_t) for each present object, softmax over objects (sees the
  individual vectors, so it violates the paper's pooling premise P4).
  A longer-training check (12 000 steps) at d = 64, M = 256.

**Noise floor** (`run_noise.py`): Gaussian codebook, M = 256, d ∈ {64, 128,
256}, additive N(0, σ_n²) noise with σ_n/σ ∈ {0, 0.001, …, 0.3}, absolute
(not scaled with N) and added after pooling.

**Threshold.** N*_τ = largest N such that the exact-recovery rate is ≥ τ at
every grid point up to N, linearly interpolated to the first failing grid
point. If the rate is already below τ at N = 2 the threshold is reported as
"<2" (no extrapolation towards N = 1, since p(1) = 1 is not guaranteed).
95% CIs: **cluster bootstrap** (1000 resamples): resample the 5 codebooks with
replacement, then the 8 sets within each drawn codebook, using the same
resampled indices at every N of the curve. A CI end below 2 is shown as
"<2". "+" marks values censored at the top of the grid (success never fell
below τ).

Reproduce: `python run_algorithmic.py; python run_noise.py;
python run_mlp.py gauss; python run_mlp.py hash; MLP_STEPS=12000 python
run_mlp.py long; python analyze.py; python check_exact_simplex.py`;
seed checks: `python run_mlp_seeds.py short; python run_mlp_seeds.py long;
python run_mlp_seeds.py summary` (about 45 min on 1 thread)
(≈ 2 h on 2 CPU threads; `analyze.py` reads `results/algorithmic.csv` or the
stored `results/algorithmic.csv.gz`, and takes about a minute).

## 2. Main numbers

### 2.1 N* (50% exact set recovery), Gaussian codebook, noiseless (decoders know C and N)

Paper's Corollary 1, root of d/(2(N−1)) = log N: **5.6, 8.5, 13.4, 21.8, 36.6**
for d = 16, 32, 64, 128, 256. (The paper prints ≈12, 22–23, 40–41; its own
equation gives 13.4 and 36.6 at d = 64 and 256.)

| decoder | M | d=16 | d=32 | d=64 | d=128 | d=256 |
|---|---|---|---|---|---|---|
| matched filter | 64 | <2 | 3.3 [2.9,3.5] | 5.0 [4.6,5.7] | 9.2 [7.8,10.7] | 16.5 [13.5,17.0] |
| | 256 | <2 | 2.6 [2.3,2.9] | 4.3 [3.8,5.2] | 7.5 [6.7,8.1] | 12.7 [11.4,13.9] |
| | 1024 | <2 | 2.2 [<2,2.4] | 4.0 [3.6,4.4] | 6.4 [5.8,7.2] | 10.7 [9.6,12.0] |
| OMP | 64 | 3.3 [2.8,4.0] | 6.7 [6.0,7.3] | 15.7 [13.8,16.9] | 35.0 [26.8,39.4] | 56+ |
| | 256 | 2.5 [2.4,2.8] | 5.3 [4.8,5.6] | 10.7 [9.8,11.3] | 22.0 [17.8,24.9] | 44.4 [42.2,47.5] |
| | 1024 | 2.4 [2.1,2.6] | 3.9 [3.6,4.4] | 8.5 [7.7,9.6] | 17.3 [16.4,18.7] | 33.6 [30.8,36.3] |
| NNLS + Σw=1 | 64 | 6.7 [5.8,7.3] | 18.4 [16.8,20.7] | 56+ (all N < M) | 56+ | 56+ |
| | 256 | 3.4 [3.0,3.7] | 9.0 [8.4,9.9] | 24.5 [22.8,25.6] | 72.8 [70.3,74.7] | 224+ (all N) |
| | 1024 | 2.5 [2.3,2.6] | 5.5 [4.9,6.1] | 13.3 [11.9,14.4] | 33.6 [31.8,34.5] | 91.7 [89.2,96.0] |
| MLP(z) → set, 2k steps (no C, no constraints) | 64 | – | 10.8 | 48+ | 48+ | – |
| | 256 | – | 3.8 | 6.8 (11.5 at 12k steps) | 12.8 (training-limited: 0.25 → 0.99 exact at N = 16 with 12k steps) | – |

Rademacher and centred hash-like codebooks give a similar picture: NNLS + Σw=1
is within −3% to +16% of the Gaussian value (Rademacher) and −3% to +8%
(centred hash); the matched filter is within −3% to +19% (Rademacher) and
−4% to +58% (centred hash; most cells within 25%) (`results/nstar.csv`).
The 90% thresholds are roughly 0.6–0.9× the 50% ones (`results/nstar.csv`,
`figures/nstar_vs_d_*_tau90.png`).

Same table for the target-position task (T2) from the recovered set, M = 256:
matched filter 3.8 / 5.6 / 9.8 / 18.7, OMP 5.6 / 11.8 / 26.5 / 60.4,
NNLS + Σw=1 9.4 / 25.5 / 74.3 / 224+ (d = 32 / 64 / 128 / 256).

### 2.2 Scaling fits (`results/fits.csv`)

Fitting d = c · N* · log(M/N*) over uncensored cells with d < M and
2 < N* < M/2. Goodness of fit is measured without circularity: with the single
fitted constant c (median over cells), N* is predicted in each cell by solving
d = c N log(M/N) for N, and the relative error |pred − N*|/N* is reported.
(The earlier R² regressed N* on a regressor containing N* and is dropped.)

| decoder (Gaussian) | c (median, range) | relative error of prediction: median (max) |
|---|---|---|
| NNLS + Σw=1 | 1.11 (1.06–1.40) | 0.03 (0.08) |
| NNLS | 1.41 (1.29–1.53) | 0.09 (0.29) |
| OMP | 1.64 (1.10–2.37) | 0.21 (1.05) |
| matched filter | 3.46 (2.37–5.26) | 0.23 (0.73) |

NNLS + Σw=1 is consistent with the Donoho–Tanner small-δ form
N* ≈ d/(2 log(M/d)) where that asymptotic applies (δ = d/M ≤ 1/8; 6 cells):
measured/predicted median 1.17 (range 1.09–1.28). At larger δ the asymptotic
overstates ρ_W (ρ_W(½) is well below 1/(2 log 2)), so no comparison is made
there; an exact finite-δ comparison would need the Donoho–Tanner curve itself.
The matched filter fits d/(c log(M/N)) poorly because its threshold is closer
to d/(c' log M) with a large constant. For d ≥ 64 its measured N* is 1.5–2.6×
the Gaussian-approximation heuristic d ≈ 2N(√log(M−N) + √log N)² (Gaussian,
Rademacher and hash codebooks). Theorem 7.1 is a theorem only for Rademacher
codebooks; on those rows, for d ≥ 64, measured N* is 2.4–4.1× the bound
d = 8N log(2M) (e.g. 11.5 against 4.2 at d = 256, M = 1024;
`results/mf_theory.csv`, column `thm71_applies`), so the bound is valid but
conservative. These are for-each (random S) thresholds; a guarantee for all S
simultaneously needs d ≳ N² log M for the matched filter
(`theory/derivations.md` Prop. 7.2).

### 2.3 Codebook mean (hash-like, `figures/hash_centering.png`)

N* at 50%, M = 256, d = 16 → 256:
* matched filter, uncentred: <2 at d = 16–128 and 2.4 at d = 256 (fails for
  essentially every d, as expected from the N²-scaling of the mean-offset
  term);
* matched filter, centred: <2, 2.9, 5.2, 7.4, 14.5 (similar to Gaussian);
* OMP uncentred vs centred: 11.5 vs 38.2 at d = 256;
* NNLS + Σw=1: unaffected (24.4 vs 24.4 at d = 64; 74.1 vs 74.1 at d = 128),
  because non-negativity plus a positive row already makes the solution unique.
* Without the Σw=1 row, uncentred NNLS (92.3 at d = 256, M = 1024) beats
  centred NNLS (70.3), because the mean coordinate encodes Σw = 1 for free.

So mean-centring matters a lot for correlation-type readouts (and plausibly
for an MLP without input normalisation), and not at all for a decoder that
exploits non-negativity. The MLP runs standardise inputs, and hash vs
Gaussian MLP results agree to within 0.01–0.02.

### 2.4 Repo-style tiled hash

With the repo's tiling, d = 128 behaves like d = 64 (NNLS + Σw=1, centred,
M = 256: 23.5 vs 22.7; M = 1024: 13.6 vs 14.1; matched filter, centred,
M = 256: 4.5 vs 4.4). Duplicated coordinates add nothing.

### 2.5 Noise floor (`results/noise_nstar.csv`, `figures/noise_floor.png`)

Gaussian, M = 256, absolute post-pooling noise, NNLS + Σw=1 (knows C and N),
N* (50%, set) by σ_n/σ, with two information-theoretic reference values for
an exhaustive decoder (`theory/derivations.md` §6):
the **Fano upper limit** (6.1) at ε = ½ (no decoder can do better) and the
**ML achievability** value from the union bound (6.3) (the exhaustive ML
decoder does at least this well).

| d | 0 | 0.01 | 0.03 | 0.1 | 0.3 |
|---|---|---|---|---|---|
| 64 | 23.8 [22.3,25.2] | 22.7 [21.9,24.0] | 19.3 [18.7,20.2] | 11.6 [10.8,12.4] | 5.3 [4.9,5.5] |
| 128 | 73.2 [69.6,76.9] | 63.6 [61.0,66.3] | 42.9 [41.3,44.0] | 18.4 [17.1,19.3] | 7.6 [7.4,8.3] |
| 256 | 128+ | 128+ | 75.0 [72.0,77.9] | 27.8 [26.5,29.7] | 11.6 [10.7,12.4] |
| Fano upper limit, ε=½ (d = 64/128/256) | | vacuous (≥ M−1) | 77 / 159 / 250 | 29 / 50 / 81 | 11 / 17 / 26 |
| ML achievability (union bound) | | 57 / 138 / 255 | 29 / 54 / 82 | 12 / 18 / 26 | 4 / 6 / 9 |
| per-object SNR σ²/(Nσ_n²) at the Fano limit | | – | 14.4 / 7.0 / 4.4 | 3.4 / 2.0 / 1.2 | 1.0 / 0.65 / 0.43 |

Reading:
* The Fano bound is an upper limit on N*, not a prediction. The NNLS
  thresholds sit below it by a factor 2.1–4.0.
* The √d regime of the theory requires N ≫ σ²/σ_n², i.e. a per-object SNR at
  the limit well below 1. Only the σ_n/σ = 0.3 row is near that regime; there
  measured N* grows ×1.43 and ×1.53 per doubling of d, close to √2 plus a log
  factor. At 0.1 the growth is ×1.59 and ×1.51, and at 0.03 it is ×2.22 and
  ×1.75, i.e. faster than √d, as expected below the crossover. The agreement
  with √d in the 0.3 row is empirical for NNLS; the theory establishes the
  √d scaling (two-sided, up to logs) only for the exhaustive ML decoder.
* At σ_n/σ = 0.1 and 0.3, NNLS reaches or slightly exceeds the ML
  union-bound value (the union bound is conservative); at 0.01 and 0.03 it
  falls short of it (e.g. 42.9 vs 54 at d = 128, 0.03), so there NNLS leaves
  information in z unused.
* The matched filter is nearly noise-insensitive in this range (its limit is
  interference from the other objects, not noise).
* The Fano bound for the position task (Prop. 6.3) is vacuous here (≥ M−1 for
  every σ_n). This is a property of the bound at ε = ½, not of the grid
  (`theory/derivations.md` §6, Prop. 6.3), so the position results are not
  bounded by anything stronger than the set results.

### 2.6 Learned decoders (`results/mlp_*.csv`, `figures/mlp_decoders.png`)

* **Goal-blind position, MLP(z) → position** (d = 128, M = 256):
  0.504, 0.250, 0.120, 0.079, 0.067, 0.034, 0.028, 0.024 for N = 2, 4, 8, 12,
  16, 24, 32, 48, i.e. the 1/N value of Proposition 3. **This is a sanity
  check of the training code, not evidence for the proposition:** in
  `run_mlp.py::draw` the target index is drawn uniformly and independently of
  z, so (A1) and (A2) hold by construction and 1/N is the Bayes rate.
* **Per-object scorer** (sees each c_j and the goal): 1.000 at every tested
  cell (d ∈ {32, 128}, N ∈ {8, 32, 48}, Gaussian and hash). **This is
  guaranteed by construction up to optimisation:** the scorer receives the
  present objects already in canonical order plus the goal vector c_t, which
  is literally one of those inputs, so selection is an equality test. It
  shows only that an ordered per-object list with an exact copy of the goal
  makes selection trivial. A test with weight would use a noisy or separately
  encoded goal and unordered slots with the canonical position as a feature;
  that has not been run.
* **MLP(z) → set** reaches 50% at N ≈ 3.8 / 6.8 / 12.8 (d = 32 / 64 / 128,
  M = 256), between the matched filter and OMP, and below what a
  codebook-aware convex decoder extracts from the same z (NNLS + Σw=1:
  9.0 / 24.5 / 72.8; NNLS also knows C and the constraints). Training 6×
  longer at d = 64 raised N* from 6.8 to 11.5 (at N = 8: 31% → 86% exact), so
  these MLP numbers are training-limited lower bounds, not properties of the
  representation. At M = 64, d ≥ 64 (the filesystem scale) the MLP recovers
  the full set for every N tested (≥ 98%).
* **MLP(z, goal) → position** degrades slowly rather than collapsing: at
  d = 128, M = 256 it is 0.70 / 0.47 / 0.26 at N = 8 / 16 / 48 (vs 1/N =
  0.13 / 0.06 / 0.02 for the goal-blind net); 50% thresholds 7.2 / 9.3 / 14.9
  for d = 32 / 64 / 128 (12.4 at d = 64 with 12k steps). Reading the position
  off the MLP's own set estimate is usually better (10.5 / 21.8 at d = 64 / 128),
  i.e. the direct goal-conditioned classifier is the harder learning problem.
* **Training seeds (round-1 review R6, `run_mlp_seeds.py`,
  `results/mlp_seed_summary.csv`).** The tables above use seed 0. For the cells
  d ∈ {64, 128}, M = 256, N ∈ {8, 16} (support and goalcond) seeds 1–3 were
  added at 2000 steps (each seed = new codebook, new training draws, new test
  sets). Across the 4 seeds the spread is small: SD ≤ 0.015 in every cell
  (e.g. support, d = 128, N = 16: 0.246 ± 0.014, range 0.234–0.267; goalcond,
  d = 64, N = 8: 0.530 ± 0.008). So the seed-0 numbers are representative at
  this budget, and differences above ~0.03 between cells are not seed noise.
* **Longer training (12 000 steps)**, now with a second seed at d = 64 and one
  seed at d = 128: support at d = 64 goes 0.30 → 0.86 at N = 8 (seeds 0 and 1:
  0.862, 0.857) and 0.0003 → 0.033 at N = 16; at d = 128 it goes 0.89 → 1.00
  at N = 8 and 0.25 → 0.99 at N = 16 (seed 0 only). goalcond: d = 64, N = 8
  0.53 → 0.61 (2 seeds); d = 128, N = 8 0.69 → 0.87 and N = 16 0.47 → 0.58
  (1 seed). The 2000-step MLP numbers are therefore training-limited lower
  bounds at both d, and the gap grows with d (at d = 128, N = 16 the set is
  recovered almost always with 6× more steps). The 12k-step d = 128 cells have a
  single seed; given the 2k-step seed spread this is unlikely to change the
  conclusion, but it is one run.

## 3. Claim-by-claim

| Original claim | Evidence here | Verdict |
|---|---|---|
| Thm 1 eq. (1) | Algebra: correct SNR is σ²/((N−1)σ² + N²σ_n²) | Wrong as printed; corrected in Prop. 1 |
| Thm 1 eq. (2), I ≈ d/(2(N−1)) | Exact value (d/2)log(N/(N−1)) nats | Correct as an upper bound |
| Ceiling depends only on d and N | N* at d = 128 ranges from 6.4 (matched filter, M = 1024) to no ceiling at all (least-squares-type decoders when d ≥ M = 64; the matched filter still stops at 9.2); varies ×1.25–3.4 with M (64 → 1024) at fixed decoder and d (matched filter ×1.25–1.55, OMP ×1.4–2.0, NNLS + Σw=1 ×2.7–3.4) and ≈×10 across decoders at fixed M | **Contradicted** |
| Cor. 1 values N* ≈ 12, 22, 40 | Its own equation gives 13.4, 21.8, 36.6. No decoder family reproduces them across M: the curve lies between the matched filter and NNLS, and crosses OMP at M = 256 | Not supported as a law; agreement with any single cell is coincidental |
| Information-theoretic ceiling | Noiseless, exact arithmetic, continuous codebook: S is a.s. identifiable from z for all N (Prop. 5a, folklore), and NNLS recovers it up to ~d/(2 log(M/d)); with d ≥ M there is no ceiling. Under an absolute post-pooling noise floor a real ceiling exists; it scales like √d only when N ≫ σ²/σ_n² (Fano and ML bounds), is linear in d below that, and depends on σ_n/σ and M | Not supported in the noiseless setting the paper uses; a different, noise-model-dependent ceiling is supported |
| Thm 2 (grounding debt) | Proof conflates a continuous vector with a discrete index; no experiment can test it as stated | Unsupported; replace with Prop. 3 (with its assumptions) and the Fano bound (Prop. 6.2) |
| Thms 3/4 (capacity/depth can't help) | MLP: 6× more training changes N* from 6.8 to 11.5 at fixed d, N (2 seeds agree at N = 8: 0.857/0.862); at d = 128, N = 16 exact set recovery goes 0.25 (4 seeds, SD 0.014) → 0.99 (1 seed); NNLS on the same z reaches 24.5 | DPI is true but only bounds by the Bayes accuracy of z, which is 1 here (exact arithmetic, continuous codebook); what a trained network achieves is a learning question |
| Lemma 1 / need for per-object access | Per-object scorer: 100% (trivial by construction, see §2.6). Goal-blind: 1/N (sanity check, uniform targets by construction). Goal-conditioned MLP on z: in between | Where the goal enters matters; the per-object result needs a harder test before it carries weight |

## 4. What the corrected main claim should be

Supported by this evidence:

1. **A goal-blind selector is capped by the task distribution, not by d.**
   Under (A1) t ⊥ z | S its accuracy is at most E_S[max_r P(r | S)]
   (Prop. 3); this equals 1/N (top-k: min(1, k/N)) only if targets are
   uniform among present objects. The synthetic goal-blind MLP reaches 1/N,
   but that is a sanity check (uniform targets by construction). Variant B's
   argument network is goal-blind, so it is bounded by the per-state
   task-frequency ceiling of its own task distribution, independent of d.
   Under uniformly drawn targets this would be min(1, 10/N) for its top-10
   shortlist (vacuous for N ≤ 10). The agent's tasks target fixed named files,
   so that ceiling has to be measured on the agent's task distribution before
   it can be said to explain the collapse.
2. **Mean pooling over a finite vocabulary is not information-limited in d
   and N alone.** Noiseless (exact arithmetic, continuous codebook), the set
   is identifiable for every N; the achievable N* depends on the decoder and
   on M, roughly N* ≈ d / (c · log(M/N*)), with c ≈ 1.1 (NNLS with the sum
   constraint, near the Donoho–Tanner small-δ limit where that applies),
   ≈ 1.6 (OMP) and ≈ 3.5 (matched filter, also worse in M). These are known
   compressed-sensing and superposition thresholds (Donoho–Tanner; Plate;
   Frady et al.; Clarkson et al.), measured here on the agent's setting. The
   paper's d/(2(N−1)) = log N is the per-object information of a
   matched-filter-type decoder with log N where log M belongs; it is not a
   ceiling.
3. **Averaging before a fixed-scale noisy channel costs something real:**
   under an absolute noise floor added after pooling, each object is
   attenuated by 1/N, and the information limit becomes Θ̃(√d) when
   N ≫ σ²/σ_n² (Fano upper bound and ML union-bound achievability), while it
   stays linear in d (up to log-SNR) below that. In our grid only the
   σ_n/σ = 0.3 row is in the √d regime, and the best decoder tested (NNLS)
   follows √d there empirically. The cost vanishes for per-object or relative
   noise, and the agent's code adds no noise to the pooled vector, so this is
   a statement about a deployment channel, not about the agent as written.
4. **Trained MLPs on z land below what a codebook-aware convex decoder
   extracts from the same z** (e.g. 12.8 vs 72.8 at d = 128, M = 256) and
   improve with more training; a collapse of a learned selector is evidence
   about the decoder, its side information and its training, not about z.

## 5. Doubts and limitations

* Exact equal weights 1/N and exact knowledge of C and N are assumed; the repo
  pools directories and files together with different effective dimensions,
  and file contents change after writes, so its vocabulary is not a fixed
  codebook. M = 64 is the right order of magnitude, not an exact model.
* The `nnls_simplex` constraint row is a penalty (weight 10), not an exact
  equality. A paired check against an exact equality-constrained LP
  (min ‖Cᵀw − z‖₁ s.t. Σw = 1, w ≥ 0; `check_exact_simplex.py`,
  `results/exact_simplex_check.csv`) on the same codebooks and sets gives equal
  or slightly higher success (by 0 to 0.15 per grid point), moving N* from
  24.5 to 24.7 (d = 64, M = 256) and from 5.5 to 6.0 (d = 32, M = 1024). So the
  penalty version slightly underestimates the exact-constraint threshold.
* N* values at d ≥ M are censored (everything recovered); fits exclude them.
  Values reported as "<2" are below the grid and are not used in fits.
* The cluster bootstrap has only 5 codebooks per cell, so the CIs are
  themselves rough; they are wider than the earlier binomial CIs, which
  ignored between-codebook variance.
* The MLP grid uses one training seed and a modest budget; MLP numbers are
  lower bounds on learnability. Seeds 1–3 were added for 8 cells (seed SD
  ≤ 0.015 at 2000 steps); the 12 000-step runs have 2 seeds at d = 64 and 1
  seed at d = 128.
* Donoho–Tanner asymptotics are cited, not re-derived; the agreement (ratio
  1.09–1.28 for δ ≤ 1/8) is a finite-size check, not a proof, and no
  comparison is made at larger δ.
* The paper's d-sweep numbers (100/100/80/60/20/0 …) have no surviving code;
  with the repo's encoder, d > 64 only duplicates coordinates (§2.4), so those
  numbers could not have come from this encoder unless it was changed.
  Whether the filesystem collapse is caused by the goal-blind argument net,
  the `MAX_FILES` output size, index shifts when files are added, or the
  hand-written reward in `score_transition` is for the filesystem re-run to
  establish.

## 6. Files

* `common.py`, `decoders.py`: codebooks, pooling, decoders.
* `run_algorithmic.py` → `results/algorithmic.csv` (144 560 trials; stored as
  `results/algorithmic.csv.gz`).
* `run_noise.py` → `results/noise.csv`.
* `run_mlp.py` → `results/mlp_gauss.csv`, `results/mlp_hash.csv`,
  `results/mlp_long.csv` (merged in `results/mlp_summary.csv`).
* `run_mlp_seeds.py short|long|summary` (round-1 review R6) →
  `results/mlp_seeds.csv` (seeds 1–3, 2000 steps), `results/mlp_long_seeds.csv`
  (12 000 steps), `results/mlp_seed_summary.csv`; log `results_mlp_seeds.log`.
* `analyze.py` → `results/nstar.csv` (with `below_grid` flag),
  `fits.csv` (with non-circular relative errors and δ ≤ 1/8 Donoho–Tanner
  ratios), `mf_theory.csv` (with `thm71_applies`), `noise_nstar.csv` (with
  `ml_ach_set` and `snr_at_fano`), `analyze_stdout.txt`, and all
  `figures/*.png`.
* `check_exact_simplex.py` → `results/exact_simplex_check.csv`.
* Key figures: `figures/nstar_vs_d_gaussian_tau50.png` (thresholds vs the
  paper's curve), `figures/collapse_tau50.png`, `figures/hash_centering.png`,
  `figures/noise_floor.png`, `figures/mlp_decoders.png`,
  `figures/success_vs_N_*.png`.
