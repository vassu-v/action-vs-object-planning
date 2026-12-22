# Theory notes: what mean pooling does and does not cost for object grounding

Status labels used below:
**[proved; standard]** = known result (citation given), with a self-contained
proof included for completeness; **[proved]** = proof given here, an
elementary consequence of standard tools, not claimed as a new theorem;
**[cited]** = standard result, reference given, not re-proved;
**[heuristic]** = Gaussian approximation or scaling argument, not a theorem.

All logarithms are natural, so every information quantity is in **nats**
(1 bit = log 2 ≈ 0.693 nats). "log N" in a comparison means log N nats.

Standing assumption for every decoder statement and every experiment table:
the decoder **knows the codebook C exactly and knows N**, unless stated
otherwise.

---

## 0. Summary of verdicts on the original results

| Original result | Verdict |
|---|---|
| Lemma 1 (permutation invariance blocks index output) | True only when the "index" is the arbitrary *input slot*. In the paper's own setup the index is the position in a canonical sorted order, and then the swap argument fails: a permutation-invariant summary can name that position *provided the canonical order is a function of the object vectors* (Sec. 4). In the repo the order is by path name, which the vectors do not encode (Sec. 11), so this proviso fails there. |
| Theorem 1, eq. (1) | Algebra error. The correct expression is eq. (1.1) below. Eq. (1) as printed tends to (d/2) log 2 as noise vanishes, contradicting eq. (2). |
| Theorem 1, eq. (2) | Correct only as an upper bound: exact value is (d/2) log(N/(N-1)) ∈ [d/(2N), d/(2(N-1))] nats. |
| Interpretation of Thm 1 as a grounding ceiling | Not supported. I(e_i; z) treats the other N-1 objects as unknown Gaussian noise. With a finite vocabulary (the agent's actual situation) the other objects are decodable; in exact arithmetic, for almost every continuous codebook (which has distinct rows), the set S is identifiable from z for every N (Sec. 5). |
| Corollary 1 (N* from d/(2(N-1)) = log N) | Arithmetic also off: roots are 5.6, 8.5, 13.4, 21.8, 36.6 for d = 16, 32, 64, 128, 256, not 12, 22-23, 40-41. More importantly the equation has no derivation as a recovery threshold. |
| Theorem 2 (grounding debt ≥ log N - d/(2(N-1))) | Unsupported: it equates I(e_i; z) for a continuous vector with log N - H(x_i \| z) for a discrete index, and calls a Fano-type quantity a KL divergence. Replacement: the goal-blind ceiling (Prop. 3) plus the Fano bound for set recovery (Prop. 6.2). |
| Theorems 3/4 (capacity/depth after pooling cannot help) | True as data processing, but only says "no decoder beats the Bayes decoder of z". It is vacuous as a ceiling unless the Bayes accuracy of z is itself low, which it is not in the noiseless regime (exact arithmetic, continuous codebook). Restated in Sec. 9. |
| "Ceiling depends only on d and N" | False. Recovery thresholds depend on the vocabulary size M, the decoder class, the codebook geometry (e.g. mean offset), and any noise floor or precision limit. When d ≥ M and the codebook has full rank, there is no N-ceiling at all. |

### What is new here, and what is not

None of the bounds below is a new sparse-recovery or superposition theorem.
Generic identifiability in exact arithmetic (Prop. 5a) is folklore (cf. Amir
et al. 2023; Wang et al. 2026, "R^{2k} is large enough"); the Fano bound and
the ML union bound (Props. 6.2, 6.4) are the standard information-theoretic
limits for support recovery (Wainwright 2009b; Aldridge, Johnson & Scarlett
2019; Scarlett & Cevher 2017) with the codebook as the design matrix; the
matched-filter guarantee (Thm 7.1) is the classical capacity of superposition
with dot-product clean-up (Plate 1995; Frady, Kleyko & Sommer 2018; Clarkson,
Ubaru & Yang 2026); the for-each versus for-all split for linear readout is
Garg, Kleinberg & Peng (2026); margin versions are Bangachev et al. (2026);
convex-decoder thresholds are Donoho–Tanner and Bruckstein–Elad–Zibulevsky.
Arora et al. (2018) and Summers-Stay et al. (2018) already treat sums of
embeddings as compressed-sensing measurements.

What this note adds is narrower: (i) it applies these results to the
pooled-state grounding problem of the agent and shows that the earlier
"d-and-N-only" ceiling and its N* formula are not information-theoretic laws
(with corrected arithmetic for that formula); (ii) it separates three
selector architectures, goal-blind, goal-conditioned on the pooled vector, and
per-object, and shows that only the first has a d-independent ceiling, whose
value is set by the task distribution (Prop. 3); (iii) it identifies the
noise model under which mean pooling has a genuine cost (an absolute noise
floor after pooling) and notes that the cost vanishes for per-object or
relative noise (Sec. 6.4); (iv) it measures the decoder-dependent thresholds
on the same pooled vectors.

---

## 1. Corrected Theorem 1 (Gaussian object model)

**Model.** e_1, ..., e_N iid N(μ, σ² I_d); η ~ N(0, σ_n² I_d) independent;
z = (1/N) Σ_j e_j + η.

**Proposition 1 [proved].** In nats, and independent of μ,

    I(e_i; z) = (d/2) · log( 1 + σ² / ((N-1) σ² + N² σ_n²) )        (1.1)

In particular, with no noise floor (σ_n = 0),

    I(e_i; z) = (d/2) · log( N / (N-1) ),   and   d/(2N) ≤ I(e_i; z) ≤ d/(2(N-1)).   (1.2)

*Proof.* Given e_i, z = e_i/N + (1/N)Σ_{j≠i} e_j + η is Gaussian with mean
e_i/N + (N-1)μ/N and covariance ((N-1)σ²/N² + σ_n²) I_d. Marginally
z ~ N(μ, (σ²/N + σ_n²) I_d). Differential entropies do not depend on the
means, so μ drops out and

    I = h(z) - h(z | e_i) = (d/2) log[ (σ²/N + σ_n²) / ((N-1)σ²/N² + σ_n²) ]
      = (d/2) log[ (Nσ² + N²σ_n²) / ((N-1)σ² + N²σ_n²) ],

which is (1.1). For σ_n = 0 this is (d/2) log(N/(N-1)); the sandwich follows
from x/(1+x) ≤ log(1+x) ≤ x with x = 1/(N-1). ∎

**The printed eq. (1)** is (d/2) log(1 + σ²/(σ_n² + (N-1)σ²/N)). It uses signal
variance σ² instead of σ²/N² and interference (N-1)σ²/N instead of
(N-1)σ²/N². At σ_n = 0 it equals (d/2) log(1 + N/(N-1)) → (d/2) log 2 per
object, i.e. roughly 0.35 d nats regardless of N, which contradicts the paper's
own eq. (2). Numerically (nats per dimension, σ_n = 0):

| N | exact (1.2) | paper eq. (2) d/(2(N-1)) | paper eq. (1) |
|---|---|---|---|
| 2 | 0.347 | 0.500 | 0.549 |
| 5 | 0.112 | 0.125 | 0.405 |
| 12 | 0.0435 | 0.0455 | 0.369 |
| 40 | 0.0127 | 0.0128 | 0.353 |

**What Proposition 1 does say.**
(a) The MMSE estimate of an individual object vector from the pool is poor:
by exchangeability E[e_i | z] = E[z̄ | z] and with σ_n = 0 this is z itself,
with per-coordinate MMSE σ²(N-1)/N. So z cannot reconstruct a *continuous,
never-seen-before* object vector.
(b) The smallness of I(e_i; z) comes entirely from the *other objects being
unknown*, not from z having little capacity: with σ_n = 0 the joint
information I(e_1,...,e_N; z) is infinite (z is a deterministic function of
continuous inputs). Proposition 1 measures what a decoder that treats the other
objects as noise can learn about one of them.

**What it does not say.** It says nothing about choosing among a finite set of
known objects (which is what grounding is). In the Gaussian model all objects
are exchangeable and freshly drawn, so "output the index of the goal object" is
not even defined unless candidates are supplied; once candidates are supplied
we are in the codebook model of Sec. 2, where Proposition 1 is not the binding
quantity.

---

## 2. Precise formulation of grounding from a pooled vector

* Codebook (vocabulary) C = {c_1, ..., c_M} ⊂ R^d, known to the decoder (it is
  fixed by the encoder and the set of objects the agent has seen). Write C also
  for the M×d matrix with rows c_j.
* Present set S ⊂ [M], |S| = N, uniform over N-subsets. N is known to the
  decoder unless stated otherwise (Sec. 5, part (a′), treats unknown N).
* Observation z = (1/N) Σ_{j∈S} c_j + η = Cᵀ w_S + η, with w_S = 1_S / N and
  η ~ N(0, σ_n² I_d) (σ_n = 0 allowed).
* Canonical order: increasing codebook index. The position of t ∈ S is
  r(t, S) = |{k ∈ S : k < t}|. (In the repo the order is by sorted path name,
  `Core/planning_utils.py::index_world_objects`; path names are not encoded in
  the vectors, see Sec. 11.)

Tasks:
* **T1 (set recovery):** output Ŝ(z) = S.
* **T2 (goal-conditioned position):** given z and the goal's target t ∈ S,
  output r(t, S).
* **T3 (goal-blind position):** given z only, output r(t, S). This is what
  the repo's `FileArgNet` is trained to do: input = pooled "global" vector,
  output = logits over snapshot-local sorted file indices, label = the file
  used by whichever task generated the trajectory.

T1 ⇒ T2 (recover S, then count). T3 is not implied by anything that looks at z
alone.

Three questions must be kept apart:
(a) **representational:** is S (or r) a function of z, and how robustly?
(b) **decoder/learning:** does a particular decoder (matched filter, OMP,
    NNLS, a trained MLP of given size and data) compute it?
(c) **architectural:** does the component that must choose the object receive
    the goal at all, and does it see per-object information?

---

## 3. Architectural ceiling: goal-blind selection (question c)

Assumptions, stated separately:

* **(A1)** t ⊥ z | S: given the present set, the observation carries no
  further information about the target. This holds automatically when
  z = f(S) + η with η independent of (S, t) and the goal is not an input to
  the selector, which is the goal-blind architecture.
* **(A2)** Given S, the target is uniform on S.

**Proposition 3 [proved].** Under (A1), every decoder g (any architecture,
any training, any d, M, σ_n; randomised decoders included) satisfies

    P( g(z) = r(t, S) ) ≤ E_S[ max_r P( r(t,S) = r | S ) ],
    P( r(t,S) ∈ g_k(z) ) ≤ E_S[ max_{|A| = k} P( r(t,S) ∈ A | S ) ]      (3.1)

for a list decoder g_k returning k positions. If moreover (A2) holds, the
right-hand sides equal E[1/N] and E[min(1, k/N)]; for fixed N, 1/N and
min(1, k/N).

*Proof.* P(g(z) = r(t,S)) = E_{S,z}[ P(r(t,S) = g(z) | S, z) ]. By (A1) the
conditional law of t, hence of r(t,S), given (S, z) equals its law given S,
and g(z) is fixed given z (or independent of t given z, if randomised), so
the inner probability is at most max_r P(r(t,S) = r | S). Average over S. The
list case is identical with sets A of size k. Under (A2), r(t,S) is uniform on
{0, ..., N−1} given S, so the maxima are 1/N and min(1, k/N). ∎

**When the bound says nothing.** (i) For k ≥ N the list bound is 1. (ii) If the
task distribution concentrates the target given the state (for example, a
fixed task list, or "edit the most recently created file"), then
max_r P(r | S) can be close to 1 and (3.1) is no ceiling at all. The bound is
a property of the task distribution and of where the goal enters the
architecture; it does not depend on d, and it is not a property of pooling.
The uniform 1/N law needs (A2).

**Relation to the agent's Variant B (illustration, not proof).** From the code:
`FileArgNet` (`Core/training.py`) sees only `snapshot["global"]`, so (A1)
holds for it; the goal enters only afterwards, when the hand-written
`score_transition` (`Core/inference.py`) re-scores the top-10 candidates.
But (A2) does not hold. Training trajectories come from a fixed list of
generators (`Core/dataset.py::generate_dataset`), and the evaluation tasks
(`Core/task.py`, `run_eval.py::TASK_MAP`) target fixed named files
(e.g. `src/main.py`, `bin/app.exe`, a config file). So the relevant ceiling is
the per-state task-frequency term E_S[max_r P(r | S)] of (3.1), which we have
not measured and which may be close to 1 for states that reveal the
generating task. For the top-10 shortlist the uniform-target value would be
min(1, 10/N), which is vacuous for N ≤ 10 (snapshots in the regenerated data
have 9–42 objects). In one regeneration (seed 0) the pooled vector took only
11 distinct values across 189 training transitions, so the network can at
best learn per-state label frequencies. Prop. 3 therefore describes a
mechanism by which a goal-blind selector can fail as N grows; it does not
establish that this is why the agent fails. That requires measuring the task
distribution's ceiling.

---

## 4. Status of Lemma 1

Lemma 1 swaps two objects in the input and concludes that a permutation-
invariant f cannot output "the index i". This is correct when the index means
the input slot, because slots are not a function of the multiset. It is
irrelevant when the index is a position in a canonical order determined by
the object vectors: swapping two input slots changes neither object's
canonical position, and r(t, S) is then a permutation-invariant function of
the multiset. So a symmetric summary can carry it, provided the summary
determines S (Sec. 5).

Caveat for the repo: the canonical order is by path name, which is **not**
encoded in the object vectors, and two files can have identical vectors
(Sec. 11). Then r(t, S) is not a function of the multiset of vectors at all,
and no function of the vectors, pooled or not, can recover it reliably.

The standard way to make per-object selection easy is per-object scoring
s_j = φ(c_j, goal) followed by a softmax over present objects; that requires
access to the individual c_j's (violating the paper's premise P4), which is
exactly what attention/pointer heads do.

---

## 5. Representational question, noiseless: identifiability (question a)

**Proposition 5a [proved; standard, folklore].** If C has a joint density on
R^{M×d} (e.g. iid Gaussian entries; independence of rows is not needed), then
for every d ≥ 1 and every N ≤ M, with probability 1 over C the map
S ↦ Cᵀ 1_S / N is injective on N-subsets. Hence, with σ_n = 0 and in exact
arithmetic, S (and hence r(t,S)) is a deterministic function of z.

**(a′) Unknown N.** The same holds jointly over all nonempty subsets of all
sizes: with probability 1, S ↦ Cᵀ 1_S/|S| is injective on nonempty subsets.

*Proof.* Two subsets S ≠ S' (sizes N, N') collide iff Cᵀ v = 0 for
v = 1_S/N − 1_{S'}/N'. This v is nonzero: any index in the symmetric
difference S Δ S' gives a coordinate 1/N or −1/N'. For fixed v ≠ 0, the map
C ↦ Cᵀ v is a surjective linear map R^{M×d} → R^d, and the pushforward of an
absolutely continuous law under a surjective linear map is absolutely
continuous; so P(Cᵀ v = 0) = 0. There are finitely many v (fewer than
(2^M)²), and a finite union of null sets is null. Restricting to |S| = |S'|
gives Prop. 5a. ∎

**Caveats (these must accompany any use of Prop. 5a).**
1. **Zero robustness.** Prop. 5a is a statement about exact arithmetic. At
   d = 1 the C(M, N) pooled values lie on a line, so some pair is within
   (range)/C(M, N) of each other; for M = 1024, N = 80, C(M, N) = e^{277.7},
   and float64 cannot separate them. "Information is not the binding
   constraint" holds only in exact arithmetic; with any noise, precision or
   margin requirement, Props. 5c, 6.2 and 6.4 are the relevant statements.
2. **Distinct rows are required.** A continuous codebook has distinct rows
   almost surely, but the repo's encoder does not: two files with equal
   content, suffix and parent directory get identical vectors (Sec. 11). Then
   S is not identifiable; with unknown N even |S| is not, because the mean of
   {v} equals the mean of {v, v} (cf. Xu et al. 2019 on mean versus sum
   aggregation).
3. **Prior art.** This is the generic-injectivity point made by Amir et al.
   (2023) and Wang et al. (2026); it is included only to show that no ceiling
   on mean pooling can be information-theoretic without a noise, precision or
   margin assumption.

**Proposition 5b [proved]. Discrete codebooks (counting).** If entries of C take
values in a set of L equally spaced levels (Rademacher: L = 2; the repo's SHA-256
bytes: L = 256), then Nz has coordinates on an arithmetic progression with at
most N(L−1)+1 values, so z takes at most (N(L−1)+1)^d values and injectivity
requires

    d ≥ log C(M, N) / log(N(L-1) + 1).                                  (5.1)

Example: M = 1024, N = 80 gives log C(M,N) = 277.7 nats = 400.6 bits; (5.1)
requires d ≥ 277.7/log 81 = 63.2, i.e. **d ≥ 64** (Rademacher), or
d ≥ 277.7/log 20401 = 28.0, i.e. **d ≥ 28** (bytes). Similarly, a vector of d
b-bit floats has at most 2^{bd} representable values (floats are not equally
spaced, so this is a counting necessary condition only), so injectivity needs
d·b ≥ 400.6, i.e. d ≥ 13 for float32. Neither is close to binding in the
paper's ranges.

**Proposition 5c [proved; standard argument] (minimum separation, uniform
over all sets).** Let C have iid N(0, σ²) entries and N be known. For ε > 0,

    P( min_{S ≠ S'} ‖Cᵀ(w_S − w_{S'})‖ ≤ ε ) ≤ ½ C(M,N)² · ( e ε² N² / (2 σ² d) )^{d/2}.   (5.2)

Hence the minimum separation exceeds ε with probability ≥ 1 − δ whenever

    (d/2) · log( 2σ² d / (e ε² N²) ) ≥ 2 log C(M,N) + log(1/(2δ)),

and then nearest-codeword (exhaustive) decoding recovers every S exactly
under any perturbation with ‖η‖ < ε/2.

*Proof.* For S ≠ S' with |S \ S'| = k ≥ 1, v = w_S − w_{S'} has
‖v‖² = 2k/N², and Cᵀ v ~ N(0, (2kσ²/N²) I_d), so
‖Cᵀ v‖² = (2kσ²/N²) χ²_d. The Chernoff bound for the χ² lower tail gives
P(χ²_d ≤ s d) ≤ (s e^{1−s})^{d/2} ≤ (s e)^{d/2} for 0 < s < 1, and
(s e)^{d/2} ≥ 1 for s ≥ 1/e, so P(χ²_d ≤ s d) ≤ (s e)^{d/2} for every s > 0.
With s = ε²N²/(2kσ²d) ≤ ε²N²/(2σ²d), each pair fails with probability
≤ (eε²N²/(2σ²d))^{d/2}; there are fewer than C(M,N)²/2 unordered pairs. The
decoding claim is the triangle inequality. ∎

Remarks. (i) The k-refined union bound (pairs with |S \ S'| = k number
C(M,N)C(N,k)C(M−N,k)) improves constants; the sharp margin version,
d = Θ(k log(n/k)) for margin Θ(k^{−1/2}), is Bangachev et al. (2026).
(ii) Typical ‖z‖ is about σ√(d/N), so in relative terms the guaranteed
separation is ρ = ε/(σ√(d/N)) and the condition reads
(d/2) log(2/(e ρ² N)) ≥ 2 log C(M,N) + log(1/(2δ)): relative separation of
order 1/√N with d linear in log C(M,N) ≈ N log(eM/N).

---

## 6. Representational question with a noise floor: Fano bounds and achievability

Let the codebook entries be iid with variance σ² (any distribution) and
η ~ N(0, σ_n² I_d) **Gaussian** with σ_n fixed and added **after pooling** (an
**absolute** noise floor: it does not shrink when N grows). Sec. 6.4 discusses
other noise models.

**Lemma 6.1 [proved; standard].** With Gaussian η,

    I(S; z | C) ≤ (d/2) · log( 1 + σ² (M−N) / (N M σ_n²) ) ≤ (d/2) · log( 1 + σ² / (N σ_n²) ).

*Proof.* Given C, z = Cᵀ w_S + η with η independent of S, so
h(z | S, C) = (d/2) log(2πe σ_n²) (Gaussian noise is used here).
h(z | C) ≤ ½ log((2πe)^d det(Σ_C + σ_n² I)) where Σ_C = Cov(Cᵀ w_S | C)
(Gaussian maximum entropy); by AM-GM on the eigenvalues
det(Σ_C + σ_n² I) ≤ (tr Σ_C / d + σ_n²)^d. Averaging over C and using
concavity of log (Jensen), I(S; z | C) ≤ (d/2) log(1 + E tr Σ_C /(d σ_n²)).
For sampling N of M fixed values without replacement, each coordinate of the
sample mean has variance (σ_pop²/N)(M−N)/(M−1), with E σ_pop² = σ²(M−1)/M, so
E tr Σ_C = d σ² (M−N)/(N M). Only second moments of C are used. ∎

**Proposition 6.2 [proved; standard: Fano, cf. Wainwright 2009b; Aldridge,
Johnson & Scarlett 2019; Scarlett & Cevher 2017] (set recovery, necessary
condition).** Any decoder, however computationally unbounded, with
P(Ŝ ≠ S) ≤ ε must satisfy

    (d/2) · log(1 + σ²(M−N)/(N M σ_n²)) ≥ (1−ε) · log C(M,N) − log 2.        (6.1)

This is an **upper bound on the N achievable with error ≤ ε**. It is not a
prediction of the achievable scaling; for that see Prop. 6.4.

*Two regimes.* Write x = σ²/(Nσ_n²) for the per-object SNR. Using
log C(M,N) ≥ N log(M/N):

* **High noise, N ≫ σ²/σ_n² (x ≪ 1).** log(1+x) ≈ x and (6.1) becomes

      (1−ε) N² log(M/N) ≲ d σ² / (2σ_n²) + N log 2,
      i.e.  N* ≲ sqrt( d σ² / (2(1−ε) σ_n² log(M/N*)) )                (6.2)

  (an implicit inequality in N*, ignoring the N log 2 term). Here
  N* = O(√d) up to the log. (Since log(1+x) ≤ x always, the first line of
  (6.2) is a valid necessary condition in every regime, but it is much weaker
  than (6.1) when x ≳ 1.)
* **Low noise, N ≲ σ²/σ_n² (x ≳ 1).** (6.1) reads
  (1−ε) N log(M/N) ≲ (d/2) log(1 + σ²/(Nσ_n²)): **linear in d up to a
  log-SNR factor.**

The crossover is at N ≈ σ²/σ_n².

*Which regime are the experiments in?* At the Fano limit (ε = ½, M = 256),
x = σ²/(Nσ_n²) is:

| σ_n/σ | d = 64 | d = 128 | d = 256 |
|---|---|---|---|
| 0.03 | 14.4 | 7.0 | 4.4 |
| 0.1 | 3.4 | 2.0 | 1.2 |
| 0.3 | 1.0 | 0.65 | 0.43 |

Only the σ_n/σ = 0.3 row is near the √d regime. In the other rows the Fano
limit itself grows faster than √d per doubling of d (×2.06 and ×1.57 at 0.03;
×1.72 and ×1.62 at 0.1).

**Proposition 6.4 [proved; standard union-bound argument, cf. Wainwright
2009b] (achievability, exhaustive ML decoder, for each fixed S).** Let C have
iid N(0, σ²) entries, η ~ N(0, σ_n² I_d) with σ_n > 0, and Ŝ_ML the N-subset
whose pooled codeword is nearest to z. For every fixed S, over C and η,

    P(Ŝ_ML ≠ S) ≤ ½ Σ_{k=1}^{min(N, M−N)} C(N,k) C(M−N,k) (1 + kσ²/(2N²σ_n²))^{−d/2}.   (6.3)

Consequently P(Ŝ_ML ≠ S) ≤ δ ≤ ½ whenever

    (d / (2N)) · log( 1 + σ²/(2Nσ_n²) ) ≥ log(N M / δ).                     (6.4)

*Proof.* ML errs only if some S' ≠ S has ‖z − Cᵀw_{S'}‖ ≤ ‖z − Cᵀw_S‖. With
Δ = Cᵀ(w_{S'} − w_S) and z = Cᵀw_S + η this is ⟨η, Δ⟩ ≥ ‖Δ‖²/2; given C,
⟨η, Δ⟩/‖Δ‖ ~ N(0, σ_n²), so the pairwise probability is
Q(‖Δ‖/(2σ_n)) ≤ ½ exp(−‖Δ‖²/(8σ_n²)). If |S' \ S| = k then
‖Δ‖² = (2kσ²/N²) χ²_d and E exp(−a χ²_d) = (1+2a)^{−d/2}; with
a = kσ²/(4N²σ_n²) this gives the factor (1 + kσ²/(2N²σ_n²))^{−d/2}. There are
C(N,k)C(M−N,k) sets at distance k; the union bound gives (6.3). For (6.4):
k ↦ log(1 + ky) is concave and vanishes at 0, so log(1+ky)/k ≥ log(1+Ny)/N
for k ≤ N; with y = σ²/(2N²σ_n²) and C(N,k)C(M−N,k) ≤ (NM)^k, each term is at
most q^k with q = NM (1 + σ²/(2Nσ_n²))^{−d/(2N)}, and ½ Σ_k q^k ≤ q/(2(1−q))
≤ q when q ≤ ½. (6.4) says q ≤ δ. ∎

Reading (6.4) against (6.1): in the high-noise regime log(1+y) ≈ y and (6.4)
becomes d ≳ 4N²(σ_n²/σ²) log(NM/δ), so N*_ML = Ω(√(dσ²/(σ_n² log(NM)))),
matching (6.2) up to the constant and log(NM) versus log(M/N). In the low-noise
regime both are linear in d with a log-SNR factor. So the **information
limit is Θ̃(√d) exactly when N ≫ σ²/σ_n²**, and linear in d (up to logs)
below the crossover. The ML decoder is exhaustive over C(M,N) sets and not
computationally feasible. For the Lasso, Wainwright (2009a) gives sufficient
conditions under a Gaussian design with additive Gaussian noise and known
sparsity: a sample-size condition and a minimum-coefficient condition on
β_min, the smallest nonzero coefficient. Reading the latter as
β_min ≳ (σ_n/σ) sqrt(log M / d) with β_min = 1/N suggests d ≳ N²(σ_n²/σ²) log M
for convex decoders as well **[heuristic reading, not checked against the
paper's exact constants]**.

**Proposition 6.3 [proved; demoted, not used] (Fano, goal-conditioned
position).** For T2, with H(r | t) the conditional entropy of the target's
rank given the target (hypergeometric, ≤ log N),

    P_e ≥ ( H(r | t) − I(r; z | t, C) − log 2 ) / log N,
    I(r; z | t, C) ≤ I(S; z | t, C) ≤ (d/2) log(1 + σ²/(N σ_n²)),             (6.5)

using |range(r)| = N, log(N−1) ≤ log N, and data processing (r = f(S, t)).
(The conditional variance of z given t is σ²(N−1)(M−N)/(N²(M−1)) ≤ σ²/N.)
So P_e ≤ ε requires (d/2) log(1 + σ²/(Nσ_n²)) ≥ H(r | t) − log 2 − ε log N,
which **bites only when ε < (H(r | t) − log 2)/log N ≈ ½ − O(1/log N)**.
For M = 256: H(r | t) = 1.35, 2.06, 2.49 nats at N = 8, 32, 128, against
½ log N = 1.04, 1.73, 2.43, so the bound is vacuous at ε = ½ for every N and
every noise level. This is why the experiments find it vacuous; it is a
property of the bound, not of the grid. Prop. 6.3 adds nothing measurable at
the error levels we report and should not appear as a result.

### 6.4 When does mean pooling cost anything? (noise models)

The 1/N attenuation of each object's contribution is a cost **only relative
to an absolute noise floor added after pooling** (equivalently, finite
absolute precision of the pooled vector). With N known, mean and sum pooling
differ by the known scalar N, so nothing is lost in exact arithmetic. Under
other noise models the attenuation disappears:

* **Absolute post-pooling noise** (Lemma 6.1): per-object SNR σ²/(Nσ_n²),
  decaying like 1/N. This is the only model with the √d regime. Sum pooling
  with the same absolute noise has SNR growing like N.
* **Per-object noise before pooling,** z = (1/N) Σ_{j∈S}(c_j + η_j): the noise
  variance is σ_n²/N, the same 1/N as the signal, so the analogue of Lemma 6.1
  is I ≤ (d/2) log(1 + σ²(M−N)/(Mσ_n²)) with no 1/N, and Fano gives
  N log(M/N) ≲ (d/2) log(1 + σ²/σ_n²) (up to the (1−ε) and log 2 terms):
  linear in d.
* **Relative noise** (rounding error proportional to magnitude, or a
  normalisation such as LayerNorm after pooling followed by a fixed-precision
  channel): scale-invariant, so mean and sum behave identically and there is
  no 1/N attenuation.

For the agent: the code (`Core/perception.py`) mean-pools float32 vectors and
adds no noise. Float32 rounding is relative; because the uncentred hash
coordinates stay near 0.5, it acts like an absolute floor of order 10⁻⁷σ,
which puts the agent deep in the low-noise (linear-in-d) regime. The absolute
post-pooling model is therefore a **modelling assumption** (e.g. fixed-point
quantisation or fixed-scale perturbations), not a property of the agent's
code. The accurate phrase is "cost of averaging before a fixed-scale noisy
channel", not "cost of mean pooling".

---

## 7. Decoder question: a fully elementary sufficient condition (matched filter)

Decoder ("correlate and take top-N"): s_j = ⟨c_j, N z⟩, Ŝ = top-N indices.

**Theorem 7.1 [proved; standard: superposition capacity, Plate 1995; Frady,
Kleyko & Sommer 2018; Clarkson, Ubaru & Yang 2026] (Rademacher codebook,
noiseless, for each fixed S).** Let c_j be iid uniform on {−1, +1}^d and fix
S (or draw it independently of C). Then, over C,

    P(Ŝ ≠ S) ≤ (M − N) e^{−d/(8N)} + N e^{−d/(8(N−1))} ≤ M e^{−d/(8N)}

(for N = 1 read e^{−d/0} as 0). Hence d ≥ 8 N log(M/δ) suffices for exact
recovery of that S with probability ≥ 1 − δ. This is **not** a guarantee that
holds simultaneously for all N-subsets.

*Proof.* Let y = Nz = Σ_{k∈S} c_k. For j ∉ S, s_j = Σ_{m,k∈S} c_{jm} c_{km}.
Conditional on c_j the dN products c_{jm}c_{km} are iid uniform ±1 (each
c_{km} is an independent uniform sign), so by Hoeffding
P(s_j ≥ d/2) ≤ exp(−(d/2)²/(2dN)) = e^{−d/(8N)}. For j ∈ S,
s_j = d + Σ_{m, k∈S\{j}} c_{jm}c_{km} (since c_{jm}² = 1); the same argument
with d(N−1) products gives P(s_j ≤ d/2) ≤ e^{−d/(8(N−1))}. If no j ∉ S has
s_j ≥ d/2 and no j ∈ S has s_j ≤ d/2 (strict inequalities handle ties), the
top-N set is exactly S. Union bound over the M events. ∎

**Proposition 7.2 [proved; standard coherence argument] (uniform over all
S).** Under the same codebook, if d ≥ 8N² log(M²/δ), then with probability
≥ 1 − δ the matched filter recovers **every** N-subset exactly.

*Proof.* For i ≠ j, ⟨c_i, c_j⟩ is a sum of d iid signs, so
P(|⟨c_i, c_j⟩| ≥ d/(2N)) ≤ 2 exp(−d/(8N²)); a union bound over M(M−1)/2 pairs
gives max_{i≠j} |⟨c_i, c_j⟩| < d/(2N) with probability ≥ 1 − M² e^{−d/(8N²)}.
On that event, for every S: s_j < N·d/(2N) = d/2 for j ∉ S and
s_j > d − (N−1)d/(2N) > d/2 for j ∈ S. ∎

**Why this does not contradict Garg, Kleinberg & Peng (2026).** They show
that when linear readouts must decode every k-sparse input, Θ̃(k² log m)
dimensions are needed (and suffice), against about k log(m/k) for nonlinear
decoding. The matched filter is a linear-score decoder, and Thm 7.1 gives
d ~ N log M. The difference is the quantifier: Thm 7.1 is a for-each
(average-case over S) guarantee, where the N interferers add with random signs
and their sum grows like √N; a for-all guarantee must survive the worst S,
where the interferers can align, which needs coherence below about 1/(2N) and
hence d ≳ N² log M (sufficient: Prop. 7.2; necessary for linear readout:
Garg et al.). The same for-each versus for-all split separates the
Donoho–Tanner weak and strong thresholds (Sec. 8). The measured matched-filter
thresholds (random S) are for-each thresholds.

**Extensions [remark, not proved here].** For general bounded centred iid
entries the signal Σ_m c_{jm}² is random and needs its own concentration step
(introducing the entry variance σ² and the range), so constants change; we do
not state them. The experiments centre the hash codebook by its *empirical*
mean m = C.mean(0), which makes the rows of C − m dependent at order 1/M, so
Hoeffding does not apply verbatim; centring by the population mean (½ for
bytes) would avoid this. Thm 7.1 is a theorem for the Rademacher rows only.

**Sharper Gaussian approximation [heuristic].** Scores are approximately
N(d, dN) on S and N(0, dN) off S; the top-N set is correct when the minimum of N
of the former exceeds the maximum of M−N of the latter, giving the 50%-level
threshold

    d ≈ 2N ( sqrt(log(M−N)) + sqrt(log N) )².                                 (7.1)

So the matched filter has N* ~ d / (2 c_M log M): linear in d, with a log M (not
log N) denominator. Note the structural similarity to the paper's
d = 2(N−1) log N: the paper's eq. (2) is exactly the per-object information
of a "treat the other objects as noise" decoder, which is what the matched
filter is. With M = N the formula would contain log N; with a vocabulary
M ≫ N it contains log M, and the constant is larger.

**Uncentred codebooks [heuristic].** If c_j = μ1 + u_j (hash bytes: μ = 1/2,
Var u = 1/12, μ²/σ² ≈ 3), then
s_j = const + Nμ⟨u_j, 1⟩ + ⟨u_j, Σ_{k∈S} u_k⟩. The middle term varies with j
with standard deviation Nμσ√d and swamps the signal σ²d unless
d ≳ 2 (μ²/σ²) N² (sqrt(log(M−N)) + sqrt(log N))². So without centring, the
matched filter's N* scales like √d, not d. Centring (subtracting the known
codebook mean from both C and z, an exact operation since z − m = mean of
(c_j − m)) removes this term.

---

## 8. Decoder question: convex / greedy decoders [cited]

z = Cᵀ w with w = 1_S/N a nonnegative N-sparse vector on the simplex
(Σ w = 1). Known results for random C (iid Gaussian, with universality
extensions):

* **ℓ1 / basis pursuit, RIP-based:** exact recovery of all N-sparse w when
  d ≥ C₀ N log(eM/N) (Candès & Tao 2005, 2006; Donoho 2006; Baraniuk et al.
  2008). This is a for-all (strong) guarantee.
* **Nonnegative / simplex-constrained recovery:** when the row space of the
  measurement matrix contains a positive vector (true here once the constraint
  Σw = 1 is appended, or automatically for an uncentred nonnegative codebook),
  a sufficiently sparse nonnegative solution is the *unique* feasible
  nonnegative solution, so any feasibility solver, NNLS included, returns it
  (Donoho & Tanner 2005, PNAS; Bruckstein, Elad & Zibulevsky 2008, IEEE TIT).
  For Gaussian C the uniqueness holds for most supports when N/d < ρ_W(d/M)
  (weak simplex threshold; Donoho & Tanner 2005, 2009). "Most supports" is the
  weak threshold, a for-each guarantee; the strong (all-supports) threshold
  is smaller. As δ = d/M → 0, ρ_W(δ) ~ 1/(2 log(1/δ)). This predicts

      N*_NNLS ≈ d / (2 log(M/d))   (asymptotically, for d ≪ M),                (8.1)

  and no ceiling at all when d ≥ M (C full rank ⇒ w = (Cᵀ)⁺ z exactly). The
  small-δ asymptotic is inaccurate at moderate δ (ρ_W(½) is noticeably below
  1/(2 log 2) ≈ 0.72), so the empirical comparison is restricted to
  δ ≤ 1/8.
* **OMP:** d ≥ K N log(M/δ) with K ≈ 4 for Gaussian C suffices with
  probability 1 − δ (Tropp & Gilbert 2007), for each fixed support.
* **With noise [heuristic reading]:** for support recovery with equal weights
  1/N, the minimum nonzero weight is 1/N, so reading the Lasso conditions
  (Wainwright 2009a) and the information-theoretic ones (Wainwright 2009b; see
  Prop. 6.4) with β_min = 1/N gives the N² behaviour of (6.2) under an
  absolute post-pooling noise floor.

In all noiseless cases N* ∝ d / log(M/·): linear in d, with an explicit
vocabulary dependence that the original paper lacks, and constants that depend
on the decoder by an order of magnitude (experiments/synthetic/RESULTS.md).

---

## 9. Restated "capacity/depth after pooling" results

**Proposition 9 [proved, trivial].** Let A*(z) = max_g P(g(z) = target) be the
Bayes accuracy of the pooled vector for a given task. For any post-pooling
network g of any width or depth, trained in any way, P(g(z) = target) ≤ A*(z).

This is all the data-processing argument gives. It becomes a ceiling only
together with an upper bound on A*(z), and the only such bounds we have are:
Prop. 3 (goal-blind: A* ≤ E_S[max_r P(r | S)], which is 1/N under uniform
targets), Prop. 6.2 (absolute post-pooling noise floor), and (5.1) (discrete
codebooks, very weak). In the noiseless goal-conditioned case, in exact
arithmetic with a continuous codebook (distinct rows), A*(z) = 1 for every N
(Prop. 5a). For Rademacher or hash codebooks (L-level entries) Prop. 5a does
not apply and A* < 1 once (5.1) fails. In the low-noise regime A* is close to
1 for N far beyond the paper's N* (Prop. 6.4), and the gap between A* and what
a trained MLP achieves is a *learning* question (experiments, MLP section),
not a representational one. "Training cannot change d or N" is true but
beside the point: training the *pre-pooling* encoder changes the codebook
geometry (e.g. its mean offset and coherence) and hence A*(z) under noise and
the achievable accuracy of simple decoders.

---

## 10. Theorem 2 ("grounding debt")

The proof writes I(e_i; z) = log N − H(x_i | z), where x_i is a discrete index.
The left side is the information about a continuous vector (Prop. 1); the right
side is the information about a uniformly distributed label in [N]. They are
different random variables and the identity has no justification. Moreover, in
the exchangeable Gaussian model a slot index that is uniform and independent of
the multiset has I(x_i; z) = 0 (the argument of Prop. 3), not
log N − d/(2(N−1)). Finally, Fano lower-bounds an error probability, not a KL
divergence between "P" and "Q" (which the paper does not define as
distributions over the same space). Replacement: Prop. 3 (goal-blind, with its
assumptions) and Prop. 6.2 (set recovery under an absolute noise floor).

---

## 11. Observations about the repository's encoder that matter for any d-sweep

* `Core/perception.py::hash_to_vec` tiles the 32-byte SHA-256 digest to fill
  `BASE_DIM` coordinates. A file vector is [hash(content), hash(meta)] → at most
  64 distinct coordinates; a directory vector has 32 distinct coordinates and
  zeros. This holds for any BASE_DIM/OBJECT_DIM ≥ 64: raising d only adds exact
  copies of existing coordinates. So with this encoder the pooled vector's
  effective dimension is ≤ 64 for every nominal d ≥ 64; a reported improvement
  from d = 128 to d = 256 cannot come from added information unless the encoder
  was changed (no such code survives).
* File vectors encode content, suffix, parent directory name and content length
  but not the file name. Two files with equal content in the same directory
  with the same suffix have identical vectors, yet different sorted indices.
  So (i) Prop. 5a's distinct-rows condition fails, (ii) the canonical order
  (by path name) is not a function of the vectors, and r(t, S) is not a
  function of the multiset of vectors (Sec. 4), and (iii) with unknown N even
  the number of duplicates is not identifiable from a mean.
* `FileArgNet` has `MAX_FILES = max training index + 1` outputs
  (`Core/training.py`). If at test time the target's sorted position is
  ≥ MAX_FILES, it can never be selected, for any d. Adding files that sort
  before the target also shifts its index, so a goal-blind net trained on a
  fixed layout points at the wrong file. Both produce an N-dependent collapse
  with no information-theoretic content. These are hypotheses for the
  filesystem re-run to check, not established facts.
* The vocabulary seen in training is small: regenerating the dataset with the
  default 50/50 trajectories (seed 0) gives M = 65 distinct object keys
  (52 files, 13 dirs), 56 distinct object vectors, and 9-42 objects per
  snapshot.

---

## References

Keys in brackets are the BibTeX keys in `related/references.bib` (used in
`theorems.tex`); entries marked (not in references.bib) are given as BibTeX
comments at the end of `theorems.tex`.

* Aldridge, Johnson, Scarlett (2019). Group Testing: An Information Theory Perspective. FnT Comm. Inf. Theory 15(3–4). [aldridge2019group]
* Amir, Gortler, Avni, Ravina, Dym (2023). Neural injective functions for multisets, measures and graphs via a finite witness theorem. NeurIPS 36. [amir2023neural]
* Arora, Khodak, Saunshi, Vodrahalli (2018). A compressed sensing view of unsupervised text embeddings, bag-of-n-grams, and LSTMs. ICLR. [arora2018compressed]
* Bangachev, Bresler, Kogan, Polyanskiy (2026). Is dimensionality a barrier for retrieval models? arXiv:2605.23556. [bangachev2026dimensionality]
* Baraniuk, Davenport, DeVore, Wakin (2008). A simple proof of the restricted isometry property for random matrices. Constructive Approximation 28. (not in references.bib)
* Bruckstein, Elad, Zibulevsky (2008). On the uniqueness of nonnegative sparse solutions to underdetermined systems of equations. IEEE Trans. Inf. Theory 54(11). (not in references.bib)
* Candès, Tao (2005). Decoding by linear programming. IEEE Trans. Inf. Theory 51(12). [candes2005decoding]
* Candès, Romberg, Tao (2006). Robust uncertainty principles. IEEE Trans. Inf. Theory 52(2). (not in references.bib)
* Clarkson, Ubaru, Yang (2026). Capacity analysis of vector symbolic architectures. JAIR 86. [clarkson2026capacity]
* Donoho (2006). Compressed sensing. IEEE Trans. Inf. Theory 52(4). [donoho2006compressed]
* Donoho, Tanner (2005). Sparse nonnegative solution of underdetermined linear equations by linear programming. PNAS 102(27). (not in references.bib)
* Donoho, Tanner (2009). Counting faces of randomly projected polytopes when the projection radically lowers dimension. J. AMS 22(1). (not in references.bib)
* Frady, Kleyko, Sommer (2018). A theory of sequence indexing and working memory in recurrent neural networks. Neural Computation 30(6). [frady2018theory]
* Garg, Kleinberg, Peng (2026). How many features can a language model store under the linear representation hypothesis? COLT, PMLR 336. [garg2026linear]
* Plate (1995). Holographic reduced representations. IEEE Trans. Neural Networks 6(3). [plate1995hrr]
* Scarlett, Cevher (2017). Phase transitions in the pooled data problem. NeurIPS 30. [scarlett2017pooled]
* Summers-Stay, Sutor, Li (2018). Representing sets as summed semantic vectors. arXiv:1809.08823. [summersstay2018sets]
* Tropp, Gilbert (2007). Signal recovery from random measurements via orthogonal matching pursuit. IEEE Trans. Inf. Theory 53(12). [tropp2007omp]
* Wainwright (2009a). Sharp thresholds for high-dimensional and noisy sparsity recovery using ℓ1-constrained quadratic programming (Lasso). IEEE Trans. Inf. Theory 55(5). [wainwright2009lasso]
* Wainwright (2009b). Information-theoretic limits on sparsity recovery in the high-dimensional and noisy setting. IEEE Trans. Inf. Theory 55(12). [wainwright2009info]
* Wang, Yin, Liu, Tong, Song, Wong, See (2026). R^{2k} is theoretically large enough for embedding-based top-k retrieval. arXiv:2601.20844. [wang2026r2k]
* Xu, Hu, Leskovec, Jegelka (2019). How powerful are graph neural networks? ICLR. [xu2019gin]
* Zaheer et al. (2017). Deep Sets. NeurIPS. [zaheer2017deepsets] Wagstaff et al. (2019). On the limitations of representing functions on sets. ICML. [wagstaff2019limitations] (Continuous sum-decomposition of size-N sets of reals needs latent dimension ≥ N; with a finite vocabulary the relevant limit is combinatorial instead.)

---

## Round 1 changes

Response to `reviews/round1_theory.md` (issue numbers are the reviewer's).

1. **Prop. 1.** Added "in nats; independent of μ" to the statement, a note on
   units at the top, and the reason μ drops out in the proof. No maths changed.
2. **Goal-blind ceiling (Prop. 3).** Split the assumptions into (A1) t ⊥ z | S
   and (A2) uniform target; gave the general bound E_S[max_r P(r | S)] and its
   top-k form; uniform special case E[1/N], E[min(1, k/N)]; said when it is
   vacuous (k ≥ N, or concentrated task distributions). Checked the code:
   (A1) holds for `FileArgNet`, (A2) does not (fixed task generators and
   evaluation tasks that target named files), so the Variant B link is now
   labelled an illustration, not a proof; the per-state ceiling is unmeasured.
   In RESULTS the goal-blind MLP result is called a sanity check (targets are
   drawn uniformly and independently of z by construction).
3. **Identifiability (Prop. 5a).** Replaced the "independent vectors" proof by
   the surjective-linear-map argument; added (a′) for unknown N; added the
   zero-robustness, duplicate-rows and prior-art caveats; restated the
   conclusion as "no information-theoretic ceiling without a noise, precision
   or margin assumption". Added Prop. 5c, a proved minimum-separation bound
   uniform over all sets (χ² lower tail plus union bound), citing Bangachev
   et al. for the sharp margin version.
4. **Counting bound (Prop. 5b).** Numbers corrected: log C(1024, 80) = 277.7
   nats = 400.6 bits; d ≥ 64 (Rademacher), d ≥ 28 (bytes), d ≥ 13 (float32);
   float count phrased as "at most 2^{bd} representable vectors".
5. **Lemma 6.1.** Stated explicitly that the noise must be Gaussian (used in
   h(z | S, C)) and that only second moments of C are used.
6. **Fano and √d.** Prop. 6.2 is now labelled an upper bound on achievable N
   (necessary condition), standard and cited. The (1−ε) factor is restored
   in (6.2), which is written as an implicit inequality. Added the two-regime
   reading (√d only for N ≫ σ²/σ_n²; linear in d up to log-SNR below) and the
   table of σ²/(Nσ_n²) at the Fano limit showing that only the σ_n/σ = 0.3 row
   is in the √d regime. Added Prop. 6.4, a proved for-each achievability bound
   for the exhaustive ML decoder (Wainwright-style union bound), which matches
   Fano up to constants and logs in both regimes, so the Θ̃(√d) information
   limit is two-sided where it holds; the Lasso link is labelled a heuristic
   reading of Wainwright (2009a) with its conditions named. RESULTS: Fano/N*
   ratio corrected to 2.1–4.0; the √d agreement is called empirical and
   restricted to the 0.3 row; an ML-achievability column is added.
   (6d) "Cost of mean pooling" reframed in the new Sec. 6.4: it exists only
   under absolute post-pooling noise, vanishes for per-object or relative
   noise, and mean and sum differ by the known scalar N; the agent's code adds
   no noise, so the absolute model is an assumption. (6e) Attribution added.
7. **Position Fano (Prop. 6.3).** Added the condition
   ε < (H(r | t) − log 2)/log N and the H(r | t) numbers showing it is vacuous
   at ε = ½; demoted it to "not used" (removed from theorems.tex).
8. **Thm 7.1.** Made "for each fixed S" explicit; added Prop. 7.2 (uniform over
   all S at d ≥ 8N² log(M²/δ), coherence argument) and a remark explaining why
   this does not contradict Garg, Kleinberg & Peng (for-each versus for-all);
   marked as standard (Plate; Frady et al.; Clarkson et al.); replaced the
   "same proof works for any bounded codebook" claim by a remark (the signal
   needs its own concentration; empirical centring makes rows dependent at
   O(1/M)); the RESULTS comparison with the bound is restricted to Rademacher
   rows.
9. **Mean offset.** Marked "(heuristic)" in theorems.tex.
10. **Convex decoders.** Added the weak (for-each) versus strong (for-all)
    threshold note, labelled the noise bullet a heuristic reading, noted the
    small-δ asymptotic's inaccuracy at moderate δ; the bibliography comment in
    theorems.tex now says which entries are in references.bib and which still
    need verification.
11. **Status table / Lemma 1.** Kept the corrected Corollary 1 roots; added the
    caveat that the repo's canonical order (path name) is not encoded in the
    vectors and that with duplicate vectors r(t, S) is not a function of the
    multiset (Secs. 0, 4, 11).
12. **Prop. 9.** Added "(exact arithmetic, continuous codebook)" and the note
    that A* < 1 for L-level codebooks once (5.1) fails.
13. **Experiments: assumptions and fairness.** RESULTS now states in Sec. 1 and
    at every table that decoders know C and N; defines "position correct"
    (it can hold when Ŝ ≠ S); notes that the MLP lacks this side information;
    adds a paired check of the penalty constraint against an exact
    equality-constrained LP (`check_exact_simplex.py`,
    `results/exact_simplex_check.csv`): the exact version is equal or slightly
    better, moving N* from 24.5 to 24.7 (d = 64, M = 256) and from 5.5 to 6.0
    (d = 32, M = 1024). `analyze.py` reads `results/algorithmic.csv.gz`
    directly.
14. **CIs and estimators.** `analyze.py` now uses a cluster bootstrap
    (codebooks, then sets within codebook, paired across N); thresholds below
    the grid are reported as "<2" instead of extrapolated values; the circular
    R² is replaced by the relative error of the one-constant prediction; the
    Donoho–Tanner comparison is restricted to δ ≤ 1/8; the M-dependence range
    is corrected to ×1.25–3.4. All tables in RESULTS regenerated.
15. **Per-object scorer.** RESULTS now says that 100% is guaranteed by
    construction (ordered slots plus an exact copy of the goal), and lists the
    stronger test (noisy goal, unordered slots) as not yet run.
16. **MLP claims.** Rephrased to "below what a codebook-aware convex decoder
    extracts from the same z".
17. **Attribution.** Every result is labelled [proved; standard] / [cited] /
    [heuristic] with citations; new "What is new here, and what is not"
    paragraph (Sec. 0); theorems.tex cites prior art for every proposition
    using references.bib keys.
