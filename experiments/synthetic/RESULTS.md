# Synthetic set-decoding experiments: results

Companion to `theory/derivations.md` (proofs) and `theory/theorems.tex`
(paper-ready statements). Everything here is synthetic; nothing in this file
re-runs the filesystem agent.

## 1. What was run

**Model.** Known codebook C (M vectors in R^d); a uniformly random set S of N
codebook indices; pooled vector z = mean of the N vectors (noiseless unless
stated). Tasks: recover S exactly (T1); recover the target's position in the
sorted order given the target (T2); recover the position without the target
(T3, goal-blind). Definitions in `theory/derivations.md` §2.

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
40 trials per cell (5 independent codebooks × 8 random sets). A curve is
stopped after 3 consecutive grid points with zero exact recoveries; later
points count as 0. Seeds are CRC32 hashes of the cell parameters and are
written on every CSV row.

**Decoders** (`decoders.py`):
* `mf`: matched filter, top-N of ⟨c_j, z⟩ (the "treat other objects as noise"
  decoder).
* `omp`: orthogonal matching pursuit (scikit-learn), N atoms.
* `nnls`: non-negative least squares (SciPy), top-N weights.
* `nnls_simplex`: NNLS with the known constraint Σw = 1 as a heavily weighted
  extra row.
* `*_c`: the same after subtracting the known codebook mean from C and z.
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
(not scaled with N).

**Threshold.** N*_τ = largest N such that the exact-recovery rate is ≥ τ at
every grid point up to N, linearly interpolated to the first failing grid
point. 95% CIs: bootstrap over trials (1000 resamples, binomial
resampling per cell). "+" marks values censored at the top of the grid
(success never fell below τ).

Reproduce: `python run_algorithmic.py; python run_noise.py;
python run_mlp.py gauss; python run_mlp.py hash; MLP_STEPS=12000 python
run_mlp.py long; python analyze.py` (≈ 2 h on 2 CPU threads).

## 2. Main numbers

### 2.1 N* (50% exact set recovery), Gaussian codebook, noiseless

Paper's Corollary 1, root of d/(2(N−1)) = log N: **5.6, 8.5, 13.4, 21.8, 36.6**
for d = 16, 32, 64, 128, 256. (The paper prints ≈12, 22–23, 40–41; its own
equation gives 13.4 and 36.6 at d = 64 and 256.)

| decoder | M | d=16 | d=32 | d=64 | d=128 | d=256 |
|---|---|---|---|---|---|---|
| matched filter | 64 | 2.0 [1.7,2.2] | 3.3 [2.9,3.5] | 5.0 [4.6,5.6] | 9.2 [8.2,10.3] | 16.5 [13.7,17.0] |
| | 256 | 1.6 | 2.6 [2.4,2.9] | 4.3 [3.8,5.1] | 7.5 [6.9,8.0] | 12.7 [11.7,14.0] |
| | 1024 | 1.6 | 2.2 [2.0,2.4] | 4.0 [3.7,4.4] | 6.4 [5.8,7.0] | 10.7 [9.7,12.0] |
| OMP | 64 | 3.3 | 6.7 | 15.7 [14.3,16.9] | 35.0 [27.5,37.5] | 56+ |
| | 256 | 2.5 | 5.3 | 10.7 [9.9,11.2] | 22.0 [17.9,24.0] | 44.4 [42.7,46.5] |
| | 1024 | 2.4 | 3.9 | 8.5 [7.8,9.4] | 17.3 [16.6,18.5] | 33.6 [31.6,36.0] |
| NNLS + Σw=1 | 64 | 6.7 [6.0,7.2] | 18.4 [17.2,20.2] | 56+ (all N < M) | 56+ | 56+ |
| | 256 | 3.4 [3.1,3.6] | 9.0 [8.4,9.6] | 24.5 [23.2,25.4] | 72.8 [70.5,74.6] | 224+ (all N) |
| | 1024 | 2.5 [2.3,2.6] | 5.5 [5.0,6.0] | 13.3 [12.0,14.3] | 33.6 [32.3,34.4] | 91.7 [89.6,95.2] |
| MLP(z) → set, 2k steps | 64 | – | 10.8 | 48+ | 48+ | – |
| | 256 | – | 3.8 | 6.8 (11.5 at 12k steps) | 12.8 | – |

Rademacher and centred hash-like codebooks give the same picture (NNLS within ~3%, matched filter
within ~10%) (see `results/nstar.csv`). The 90% thresholds are roughly
0.6–0.9× the 50% ones (`results/nstar.csv`, `figures/nstar_vs_d_*_tau90.png`).

Same table for the target-position task (T2) from the recovered set, M = 256:
matched filter 3.8 / 5.6 / 9.8 / 18.7, OMP 5.6 / 11.8 / 26.5 / 60.4,
NNLS + Σw=1 9.4 / 25.5 / 74.3 / 224+ (d = 32 / 64 / 128 / 256).

### 2.2 Scaling fits (`results/fits.csv`)

Fitting d = c · N* · log(M/N*) over uncensored cells with d < M:

| decoder (Gaussian) | c (median, range) | R² of N* ≈ a·d/log(M/N*) |
|---|---|---|
| NNLS + Σw=1 | 1.11 (1.06–1.40) | 0.98 |
| NNLS | 1.41 (1.29–1.53) | 0.99 |
| OMP | 1.64 (1.10–2.37) | 0.97 |
| matched filter | 3.46 (2.37–5.26) | 0.84 |

NNLS + Σw=1 also matches the Donoho–Tanner small-δ form N* ≈ d/(2 log(M/d)):
measured/predicted median 1.16 (range 0.79–1.28). The matched filter fits
d/(c log(M/N)) poorly because its threshold is closer to d/(c' log M) with
a large constant; for d ≥ 64 measured N* is 1.5–2.6× the Gaussian-approximation
heuristic d ≈ 2N(√log(M−N) + √log N)² and 2.5–6× the rigorous Rademacher
bound d = 8N log(2M) of Theorem 7.1 (`results/mf_theory.csv`), so both
are valid but conservative.

### 2.3 Codebook mean (hash-like, `figures/hash_centering.png`)

N* at 50%, M = 256, d = 16 → 256:
* matched filter, uncentred: 1.5, 1.5, 1.5, 1.8, 2.4 (essentially fails
  for every d, as predicted by the N²-scaling of the mean-offset term);
* matched filter, centred: 1.8, 2.9, 5.2, 7.4, 14.5 (same as Gaussian);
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

With the repo's tiling, d = 128 behaves exactly like d = 64 (NNLS + Σw=1,
M = 256: 23.5 vs 22.8; M = 1024: 13.6–13.8 vs 14.1; matched filter, centred:
4.5 vs 4.4). Duplicated coordinates add nothing.

### 2.5 Noise floor (`results/noise_nstar.csv`, `figures/noise_floor.png`)

Gaussian, M = 256, NNLS + Σw=1, N* (50%, set) by σ_n/σ:

| d | 0 | 0.01 | 0.03 | 0.1 | 0.3 |
|---|---|---|---|---|---|
| 64 | 23.8 | 22.7 | 19.3 | 11.6 [11.1,12.3] | 5.3 |
| 128 | 73.2 | 63.6 | 42.9 | 18.4 [17.4,19.2] | 7.6 |
| 256 | 128+ | 128+ | 75.0 | 27.8 [26.7,29.2] | 11.6 |
| Fano upper limit (6.1), ε=0.5 | | | 77 / 159 / 250 | 29 / 50 / 81 | 11 / 17 / 26 |

Under an absolute noise floor N* grows by ×1.45–1.6 per doubling of d (√2 ≈
1.41 plus a log factor), as Theorem 6.2 predicts, and stays below the Fano
limit by a factor 2.5–3. The matched filter is nearly noise-insensitive in this
range (its limit is interference from the other objects, not noise). The Fano
bound for the position task (6.3) is vacuous here (≥ M−1 for every σ_n), so
the position results are not bounded by anything stronger than the set
results.

### 2.6 Learned decoders (`results/mlp_*.csv`, `figures/mlp_decoders.png`)

* **Goal-blind position, MLP(z) → position** (d = 128, M = 256):
  0.504, 0.250, 0.120, 0.079, 0.067, 0.034, 0.028, 0.024 for N = 2, 4, 8, 12,
  16, 24, 32, 48: exactly the 1/N ceiling of Proposition 3, independent of how
  well z encodes S.
* **Per-object scorer** (sees each c_j and the goal): 1.000 at every tested
  cell (d ∈ {32, 128}, N ∈ {8, 32, 48}, Gaussian and hash).
* **MLP(z) → set** reaches 50% at N ≈ 3.8 / 6.8 / 12.8 (d = 32 / 64 / 128,
  M = 256), between the matched filter and OMP, far below NNLS on the same z
  (9.0 / 24.5 / 72.8). Training 6× longer at d = 64 raised N* from 6.8 to
  11.5 (at N = 8: 31% → 86% exact), so these MLP numbers are training-limited
  lower bounds, not properties of the representation. At M = 64, d ≥ 64 (the
  filesystem scale) the MLP recovers the full set for every N tested (≥ 98%).
* **MLP(z, goal) → position** degrades slowly rather than collapsing: at
  d = 128, M = 256 it is 0.70 / 0.47 / 0.26 at N = 8 / 16 / 48 (vs 1/N =
  0.13 / 0.06 / 0.02 for the goal-blind net); 50% thresholds 7.2 / 9.3 / 14.9
  for d = 32 / 64 / 128 (12.4 at d = 64 with 12k steps). Reading the position
  off the MLP's own set estimate is usually better (10.5 / 21.8 at d = 64 / 128),
  i.e. the direct goal-conditioned classifier is the harder learning problem.
* Training seeds: one per cell (seed 0); variance across training seeds was
  not measured. Treat differences under ~0.05 as noise.

## 3. Claim-by-claim

| Original claim | Evidence here | Verdict |
|---|---|---|
| Thm 1 eq. (1) | Algebra: correct SNR is σ²/((N−1)σ² + N²σ_n²) | Wrong as printed; corrected in Prop. 1 |
| Thm 1 eq. (2), I ≈ d/(2(N−1)) | Exact value (d/2)log(N/(N−1)) | Correct as an upper bound |
| Ceiling depends only on d and N | N* at d = 128 ranges from 6.4 (matched filter, M = 1024) to no ceiling at all (least-squares-type decoders when d ≥ M = 64; the matched filter still stops at 9.2); varies ×1.4–2.4 with M (64 → 1024) at fixed decoder and ≈×10 across decoders at fixed M | **Contradicted** |
| Cor. 1 values N* ≈ 12, 22, 40 | Its own equation gives 13.4, 21.8, 36.6. No decoder family reproduces them across M: the curve lies between the matched filter and NNLS, and crosses OMP at M = 256 | Not supported as a law; agreement with any single cell is coincidental |
| Information-theoretic ceiling | Noiseless: S is a.s. identifiable from z for all N (Prop. 5a) and NNLS recovers it up to ~d/(2 log(M/d)); with d ≥ M there is no ceiling. With an absolute noise floor a real ceiling exists but scales like √d and depends on σ_n/σ and M | Not supported in the noiseless setting the paper uses; a different, noise-dependent ceiling is supported |
| Thm 2 (grounding debt) | Proof conflates a continuous vector with a discrete index; no experiment can test it as stated | Unsupported; replace with Prop. 3 and Thm 6.2/6.3 |
| Thms 3/4 (capacity/depth can't help) | MLP: 6× more training changes N* from 6.8 to 11.5 at fixed d, N; NNLS on the same z reaches 24.5 | DPI is true but only bounds by the Bayes accuracy of z, which is 1 here; what a trained network achieves is a learning question |
| Lemma 1 / need for per-object access | Per-object scorer: 100%. Goal-blind: 1/N. Goal-conditioned MLP on z: in between | The decisive factor is where the goal enters and whether objects are scored individually |

## 4. What the corrected main claim should be

Supported by this evidence:

1. **Goal-blind selection has a hard 1/N (top-k: k/N) ceiling,** for any d,
   any network, any amount of training (Prop. 3; measured 0.504 → 0.024 for
   N = 2 → 48, matching 1/N). Variant B's argument network is goal-blind, so
   this ceiling applies to it whatever its embedding dimension. This is an
   architectural statement, not an information-theoretic property of pooling.
2. **Mean pooling over a finite vocabulary is not information-limited in d
   and N alone.** Noiseless, the set is identifiable for every N; the
   achievable N* depends on the decoder and on M, roughly
   N* ≈ d / (c · log(M/N*)), with c ≈ 1.1 (NNLS with the sum constraint, near
   the Donoho–Tanner limit), ≈ 1.6 (OMP) and ≈ 3.5 (matched filter, also
   worse in M). The paper's d/(2(N−1)) = log N is the per-object information
   of a matched-filter-type decoder with log N where log M belongs; it is not
   a ceiling.
3. **Mean pooling does cost something real under an absolute noise floor:**
   each object is attenuated by 1/N, so N* ≲ √(dσ²/(2σ_n² log(M/N)))
   (Fano, Thm 6.2) and the best decoder tested tracks this √d scaling.
4. **Trained MLPs on z land far below what z supports** (e.g. 12.8 vs 72.8 at
   d = 128, M = 256) and improve with more training; a collapse of a learned
   selector is evidence about the decoder/training, not about z.

## 5. Doubts and limitations

* Exact equal weights 1/N and exact knowledge of N are assumed; the repo
  pools directories and files together with different effective dimensions,
  and file contents change after writes, so its vocabulary is not a fixed
  codebook. M = 64 is the right order of magnitude, not an exact model.
* The `nnls_simplex` constraint row is a penalty (weight 10), not an exact
  equality.
* N* values at d ≥ M are censored (everything recovered); fits exclude them.
* The MLP grid uses one training seed and a modest budget; MLP numbers are
  lower bounds on learnability.
* Donoho–Tanner asymptotics are cited, not re-derived; the agreement (ratio
  0.79–1.28) is a finite-size check, not a proof.
* The paper's d-sweep numbers (100/100/80/60/20/0 …) have no surviving code;
  with the repo's encoder, d > 64 only duplicates coordinates (§2.4), so those
  numbers could not have come from this encoder unless it was changed.
  Whether the filesystem collapse is caused by the goal-blind argument net,
  the `MAX_FILES` output size, index shifts when files are added, or the
  hand-written reward in `score_transition` is for the filesystem re-run to
  establish.

## 6. Files

* `common.py`, `decoders.py`: codebooks, pooling, decoders.
* `run_algorithmic.py` → `results/algorithmic.csv` (144 560 trials).
* `run_noise.py` → `results/noise.csv`.
* `run_mlp.py` → `results/mlp_gauss.csv`, `results/mlp_hash.csv`,
  `results/mlp_long.csv` (merged in `results/mlp_summary.csv`).
* `analyze.py` → `results/nstar.csv`, `fits.csv`, `mf_theory.csv`,
  `noise_nstar.csv`, `analyze_stdout.txt`, and all `figures/*.png`.
* Key figures: `figures/nstar_vs_d_gaussian_tau50.png` (thresholds vs the
  paper's curve), `figures/collapse_tau50.png`, `figures/hash_centering.png`,
  `figures/noise_floor.png`, `figures/mlp_decoders.png`,
  `figures/success_vs_N_*.png`.
