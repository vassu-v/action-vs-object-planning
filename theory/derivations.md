# Theory notes: what mean pooling does and does not cost for object grounding

Status labels used below: **[proved]** = full proof given here; **[cited]** =
standard result, reference given, not re-proved; **[heuristic]** = Gaussian
approximation or scaling argument, not a theorem.

All logarithms are natural (nats) unless stated.

---

## 0. Summary of verdicts on the original results

| Original result | Verdict |
|---|---|
| Lemma 1 (permutation invariance blocks index output) | True only when the "index" is the arbitrary *input slot*. In the paper's own setup the index is the position in a canonical sorted order (a function of object identity), and then the lemma's swap argument fails: a permutation-invariant summary can name that position (Sec. 4). |
| Theorem 1, eq. (1) | Algebra error. The correct expression is eq. (1.1) below. Eq. (1) as printed tends to (d/2) log 2 as noise vanishes, contradicting eq. (2). |
| Theorem 1, eq. (2) | Correct only as an upper bound: exact value is (d/2) log(N/(N-1)) ∈ [d/(2N), d/(2(N-1))]. |
| Interpretation of Thm 1 as a grounding ceiling | Not supported. I(e_i; z) treats the other N-1 objects as unknown Gaussian noise. With a finite vocabulary (the agent's actual situation) the other objects are decodable, and the set S is exactly identifiable from z in the noiseless case for every N (Sec. 5). |
| Corollary 1 (N* from d/(2(N-1)) = log N) | Arithmetic also off: roots are 13.4 (d=64), 21.8 (d=128), 36.6 (d=256), not 12, 22-23, 40-41. More importantly the equation has no derivation as a recovery threshold. |
| Theorem 2 (grounding debt ≥ log N - d/(2(N-1))) | Unsupported: it equates I(e_i; z) for a continuous vector with log N - H(x_i | z) for a discrete index, and calls a Fano-type quantity a KL divergence. A correct replacement is the goal-blind ceiling (Prop. 3) plus Fano bounds (Prop. 6). |
| Theorems 3/4 (capacity/depth after pooling cannot help) | True as data processing, but only says "no decoder beats the Bayes decoder of z". It is vacuous as a ceiling unless the Bayes accuracy of z is itself low, which it is not in the noiseless finite-vocabulary regime. Restated in Sec. 9. |
| "Ceiling depends only on d and N" | False. Recovery thresholds depend on the vocabulary size M, the decoder class, the codebook geometry (e.g. mean offset), and any noise floor. When d ≥ M and the codebook has full rank, there is no N-ceiling at all. |

---

## 1. Corrected Theorem 1 (Gaussian object model)

**Model.** e_1, ..., e_N iid N(μ, σ² I_d); η ~ N(0, σ_n² I_d) independent;
z = (1/N) Σ_j e_j + η.

**Proposition 1 [proved].**

    I(e_i; z) = (d/2) · log( 1 + σ² / ((N-1) σ² + N² σ_n²) )        (1.1)

In particular, with no noise floor (σ_n = 0),

    I(e_i; z) = (d/2) · log( N / (N-1) ),   and   d/(2N) ≤ I(e_i; z) ≤ d/(2(N-1)).   (1.2)

*Proof.* Given e_i, z = e_i/N + (1/N)Σ_{j≠i} e_j + η is Gaussian with mean
e_i/N + (N-1)μ/N and covariance ((N-1)σ²/N² + σ_n²) I_d. Marginally
z ~ N(μ, (σ²/N + σ_n²) I_d). Hence

    I = h(z) - h(z | e_i) = (d/2) log[ (σ²/N + σ_n²) / ((N-1)σ²/N² + σ_n²) ]
      = (d/2) log[ (Nσ² + N²σ_n²) / ((N-1)σ² + N²σ_n²) ],

which is (1.1). For σ_n = 0 this is (d/2) log(N/(N-1)); the sandwich follows
from x/(1+x) ≤ log(1+x) ≤ x with x = 1/(N-1). ∎

**The printed eq. (1)** is (d/2) log(1 + σ²/(σ_n² + (N-1)σ²/N)). It uses signal
variance σ² instead of σ²/N² and interference (N-1)σ²/N instead of
(N-1)σ²/N². At σ_n = 0 it equals (d/2) log(1 + N/(N-1)) → (d/2) log 2 per
object, i.e. roughly 0.35 d nats regardless of N, which contradicts the paper's
own eq. (2). Numerically (per dimension, σ_n = 0):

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
* Present set S ⊂ [M], |S| = N, uniform over N-subsets.
* Observation z = (1/N) Σ_{j∈S} c_j + η = Cᵀ w_S + η, with w_S = 1_S / N and
  η ~ N(0, σ_n² I_d) (σ_n = 0 allowed).
* Canonical order: increasing codebook index (in the repo: sorted path names,
  `Core/planning_utils.py::index_world_objects`). The position of t ∈ S is
  r(t, S) = |{k ∈ S : k < t}|.

Tasks:
* **T1 (set recovery):** output Ŝ(z) = S.
* **T2 (goal-conditioned position):** given z and the goal's target t ∈ S
  (t uniform in S), output r(t, S).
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

**Proposition 3 [proved].** Suppose the target t is chosen by a task variable
that is conditionally independent of z given S (e.g. the task is not
encoded in the observation), and given S the target is uniform on S. Then for
every decoder g (any architecture, any amount of training, any d, M, σ_n):

    P( g(z) = r(t, S) ) ≤ 1/N,     and for a top-k list,  P( r(t,S) ∈ g_k(z) ) ≤ k/N.

*Proof.* Conditional on (S, z), r(t, S) is uniform on {0, ..., N-1} and
independent of z, so any fixed guess (or list of k guesses) is correct with
probability 1/N (k/N). Average over (S, z). ∎

More generally, a goal-blind decoder can do no better than
E_S[ max_r P(r(t,S) = r | S) ]: it can at best predict the most frequent target
for that state. This is the ceiling actually built into Variant B: `FileArgNet`
sees only `snapshot["global"]`; the goal enters only afterwards when the
hand-written `score_transition` re-scores the top-10 candidates. In the
generated training data the pooled vector takes very few distinct values (in
one regeneration with seed 0: 11 distinct global vectors across 189 training
transitions), so the network can only learn the per-state label frequencies.

The 1/N (or k/N) ceiling depends on N but **not on d**. It is the cleanest
honest statement of "grounding fails as N grows" available for this
architecture, and it is about the missing goal input, not about pooling.

---

## 4. Status of Lemma 1

Lemma 1 swaps two objects in the input and concludes that a permutation-
invariant f cannot output "the index i". This is correct when the index means
the input slot, because slots are not a function of the multiset. It is
irrelevant when the index is a position in a canonical order determined by
object identity (as in the repo, where indices are sorted paths): swapping two
input slots changes neither object's canonical position, and
r(t, S) is a permutation-invariant function of the multiset. So a symmetric
summary can carry it, provided the summary determines S (Sec. 5). The standard
way to make per-object selection easy is per-object scoring
s_j = φ(c_j, goal) followed by a softmax over present objects; that requires
access to the individual c_j's (violating the paper's premise P4), which is
exactly what attention/pointer heads do.

---

## 5. Representational question, noiseless: identifiability (question a)

**Proposition 5a [proved]. Continuous codebooks.** If the rows of C are drawn
from any distribution with a density on R^{M×d} (e.g. iid Gaussian), then for
every d ≥ 1 and every N, with probability 1 over C the map S ↦ Cᵀ 1_S / N is
injective on N-subsets. Hence, with σ_n = 0, S (and hence r(t,S)) is a
deterministic function of z.

*Proof.* S ≠ S' collide iff Cᵀ v = 0 for v = 1_S − 1_{S'} ≠ 0. For fixed v,
Cᵀ v = Σ_j v_j c_j has a density on R^d (it is a nonzero linear combination of
independent vectors with densities), so P(Cᵀ v = 0) = 0. There are finitely
many v. ∎

So in the paper's own real-valued noiseless setting, information is not the
binding constraint for any (d, N). What binds is (i) numerical precision /
noise floor and (ii) the decoder class.

**Proposition 5b [proved]. Discrete codebooks (counting).** If entries of C take
values in a set of L equally spaced levels (Rademacher: L = 2; the repo's SHA-256
bytes: L = 256), then z lies on a grid with at most (N(L-1)+1)^d points, so
injectivity requires

    d ≥ log C(M, N) / log(N(L-1) + 1).                                  (5.1)

Example: M = 1024, N = 80 gives log C(M,N) ≈ 284 nats; (5.1) requires d ≥ 56
(Rademacher) or d ≥ 29 (bytes). Similarly, storing z in b-bit floats requires
d·b ≥ log₂ C(M,N) ≈ 410 bits here, i.e. d ≥ 13 for float32. Neither is close to
binding in the paper's ranges.

---

## 6. Representational question with a noise floor: Fano bounds

Let the codebook entries be iid with variance σ² (any distribution) and
η ~ N(0, σ_n² I_d) with σ_n fixed (an **absolute** noise floor: it does not
shrink when N grows).

**Lemma 6.1 [proved].**

    I(S; z | C) ≤ (d/2) · log( 1 + σ² (M−N) / (N M σ_n²) ) ≤ (d/2) · log( 1 + σ² / (N σ_n²) ).

*Proof.* Given C, z = Cᵀ w_S + η with η independent of S. h(z | S, C) =
(d/2) log(2πe σ_n²). h(z | C) ≤ ½ log((2πe)^d det(Σ_C + σ_n² I)) where
Σ_C = Cov(Cᵀ w_S | C); by AM-GM det(Σ_C + σ_n² I) ≤ (tr Σ_C / d + σ_n²)^d.
Averaging over C and using concavity of log (Jensen),
I(S; z | C) ≤ (d/2) log(1 + E tr Σ_C /(d σ_n²)). For sampling N of M fixed
values without replacement, each coordinate of the sample mean has variance
(σ_pop²/N)(M−N)/(M−1), with E σ_pop² = σ²(M−1)/M, so
E tr Σ_C = d σ² (M−N)/(N M). ∎

**Proposition 6.2 [proved] (Fano, set recovery).** Any decoder with
P(Ŝ ≠ S) ≤ ε must satisfy

    (d/2) · log(1 + σ²(M−N)/(N M σ_n²)) ≥ (1−ε) · log C(M,N) − log 2.        (6.1)

For σ²/(Nσ_n²) ≪ 1, using log C(M,N) ≥ N log(M/N), this gives the necessary
condition [scaling, from the proved bound]

    N² · log(M/N) ≲ d σ² / (2(1−ε) σ_n²),   i.e.   N* ≲ sqrt( d σ² / (2 σ_n² log(M/N)) ).   (6.2)

This is a genuine cost of *mean* pooling: each object's contribution is
attenuated by 1/N while the noise floor is not, so the per-object SNR decays
like 1/N. (Sum pooling with the same absolute noise would not have this 1/N
attenuation.)

**Proposition 6.3 [proved] (Fano, goal-conditioned position).** For T2, with
H(r | t) the conditional entropy of the target's rank given the target
(hypergeometric, ≈ ½ log N + O(1), and always ≤ log N),

    P_e ≥ ( H(r | t) − I(r; z | t, C) − log 2 ) / log N,
    I(r; z | t, C) ≤ I(S; z | t, C) ≤ (d/2) log(1 + σ²/(N σ_n²)).            (6.3)

(The conditional variance of z given t is σ²(N−1)(M−N)/(N²(M−1)) ≤ σ²/N.)
Position is informationally much cheaper than the full set: for small
σ²/(Nσ_n²) the necessary condition reads roughly N log N ≲ d σ²/σ_n². This is
the only place where a d/(N log N)-type law appears, and only as a *necessary*
condition under an absolute noise floor of the same order as the embedding
spread; it is not the paper's derivation and does not support its constants.

---

## 7. Decoder question: a fully elementary sufficient condition (matched filter)

Decoder ("correlate and take top-N"): s_j = ⟨c_j, N z⟩, Ŝ = top-N indices.

**Theorem 7.1 [proved] (Rademacher codebook, noiseless).** Let c_j be iid
uniform on {−1, +1}^d. Then

    P(Ŝ ≠ S) ≤ (M − N) e^{−d/(8N)} + N e^{−d/(8(N−1))} ≤ M e^{−d/(8N)}.

Hence d ≥ 8 N log(M/δ) suffices for exact recovery with probability ≥ 1 − δ.

*Proof.* Let y = Nz = Σ_{k∈S} c_k. For j ∉ S, s_j = Σ_{m,k∈S} c_{jm} c_{km}.
Conditional on c_j the dN products c_{jm}c_{km} are iid uniform ±1 (each
c_{km} is an independent uniform sign), so by Hoeffding
P(s_j ≥ d/2) ≤ exp(−(d/2)²/(2dN)) = e^{−d/(8N)}. For j ∈ S,
s_j = d + Σ_{m, k∈S\{j}} c_{jm}c_{km}; the same argument with d(N−1) products
gives P(s_j ≤ d/2) ≤ e^{−d/(8(N−1))}. If no j ∉ S has s_j ≥ d/2 and no j ∈ S
has s_j ≤ d/2, the top-N set is exactly S. Union bound over the M events. ∎

The same proof works for any centred codebook with bounded entries
(Hoeffding with ranges |c_{jm}|), e.g. the hash-like codebook after
subtracting its mean 1/2, with constants changed by the entry variance.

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
  2008).
* **Nonnegative / simplex-constrained recovery:** when the row space of the
  measurement matrix contains a positive vector (true here once the constraint
  Σw = 1 is appended, or automatically for an uncentred nonnegative codebook),
  a sufficiently sparse nonnegative solution is the *unique* feasible
  nonnegative solution, so any feasibility solver, NNLS included, returns it
  (Donoho & Tanner 2005, PNAS; Bruckstein, Elad & Zibulevsky 2008, IEEE TIT).
  For Gaussian C the uniqueness holds for most supports when N/d < ρ_W(d/M)
  (weak simplex threshold; Donoho & Tanner 2005, 2009), with
  ρ_W(δ) ~ 1/(2 log(1/δ)) as δ = d/M → 0. This predicts

      N*_NNLS ≈ d / (2 log(M/d))   (asymptotically, for d ≪ M),                (8.1)

  and no ceiling at all when d ≥ M (C full rank ⇒ w = (Cᵀ)⁺ z exactly).
* **OMP:** d ≥ K N log(M/δ) with K ≈ 4 for Gaussian C suffices with
  probability 1 − δ (Tropp & Gilbert 2007).
* **With noise:** for support recovery with equal weights 1/N, the minimum
  nonzero weight is 1/N, so lasso/optimal-decoder sample complexity
  (Wainwright 2009a,b) inherits the N² behaviour of (6.2) under an absolute
  noise floor.

In all cases N* ∝ d / log(M/·): linear in d, with an explicit vocabulary
dependence that the original paper lacks, and constants that depend on the
decoder by an order of magnitude (Sec. RESULTS).

---

## 9. Restated "capacity/depth after pooling" results

**Proposition 9 [proved, trivial].** Let A*(z) = max_g P(g(z) = target) be the
Bayes accuracy of the pooled vector for a given task. For any post-pooling
network g of any width or depth, trained in any way, P(g(z) = target) ≤ A*(z).

This is all the data-processing argument gives. It becomes a ceiling only
together with an upper bound on A*(z), and the only such bounds we have are:
Prop. 3 (goal-blind: A* ≤ 1/N), Prop. 6.2/6.3 (absolute noise floor), and
(5.1) (discrete codebooks, very weak). In the noiseless or low-noise
goal-conditioned case A*(z) = 1 for N far beyond the paper's N*, and the gap
between A* and what a trained MLP achieves is a *learning* question (Sec.
RESULTS, MLP experiments), not a representational one. "Training cannot
change d or N" is true but beside the point: training the *pre-pooling*
encoder changes the codebook geometry (e.g. its mean offset and coherence) and
hence A*(z) under noise and the achievable accuracy of simple decoders.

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
distributions over the same space). Replacement: Prop. 3 (goal-blind) and
Prop. 6.3 (goal-conditioned, with noise).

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

* Baraniuk, Davenport, DeVore, Wakin (2008). A simple proof of the restricted isometry property for random matrices. Constructive Approximation 28.
* Bruckstein, Elad, Zibulevsky (2008). On the uniqueness of nonnegative sparse solutions to underdetermined systems of equations. IEEE Trans. Inf. Theory 54(11).
* Candès, Tao (2005). Decoding by linear programming. IEEE Trans. Inf. Theory 51(12).
* Candès, Romberg, Tao (2006). Robust uncertainty principles. IEEE Trans. Inf. Theory 52(2).
* Donoho (2006). Compressed sensing. IEEE Trans. Inf. Theory 52(4).
* Donoho, Tanner (2005). Sparse nonnegative solution of underdetermined linear equations by linear programming. PNAS 102(27).
* Donoho, Tanner (2009). Counting faces of randomly projected polytopes when the projection radically lowers dimension. J. AMS 22(1).
* Tropp, Gilbert (2007). Signal recovery from random measurements via orthogonal matching pursuit. IEEE Trans. Inf. Theory 53(12).
* Wainwright (2009a). Sharp thresholds for high-dimensional and noisy sparsity recovery using ℓ1-constrained quadratic programming (Lasso). IEEE Trans. Inf. Theory 55(5).
* Wainwright (2009b). Information-theoretic limits on sparsity recovery in the high-dimensional and noisy setting. IEEE Trans. Inf. Theory 55(12).
* Zaheer et al. (2017). Deep Sets. NeurIPS. Wagstaff et al. (2019). On the limitations of representing functions on sets. ICML. (Related: continuous sum-decomposition of size-N sets of reals needs latent dimension ≥ N; with a finite vocabulary the relevant limit is combinatorial instead.)
* Plate (2003). Holographic Reduced Representation. CSLI. Frady, Kleyko, Sommer (2018). A theory of sequence indexing and working memory in recurrent neural networks. Neural Computation 30. (Capacity of superposition + dot-product clean-up: linear in d, inverse in log M — the matched-filter regime of Sec. 7.)
