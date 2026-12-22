# Attack on the pooling ceiling

Target claim, as stated in the task brief: *identity-agnostic pooling has an information-theoretic
grounding ceiling set by embedding dimension d and object count N; slot attention escapes it.*
The preprint PDF was not reachable from the sandbox. Its threshold, d/(2(N-1)) = ln N, and the phrase "any downstream network"
are taken from how branch `claude/pooling-ceiling-alt` quotes it. Check both against the PDF before citing this file.

Setup. Objects come from a finite set X, |X| = M. An encoder phi: X -> R^d is pooled as
z(S) = (1/|S|) sum_{x in S} phi(x). A *grounding query* asks for an attribute of one object in S.

## 1. No ceiling in (d, N) alone

**Prop. 1.** For every d >= 1 and Lebesgue-almost every phi in (R^d)^M, z is injective on the
nonempty subsets of X.

*Proof.* It is enough to take d = 1 (apply it to the first coordinate). For subsets A != B, a collision means
sum_x c_x phi(x) = 0 with c_x = 1[x in A]/|A| - 1[x in B]/|B|. If c = 0 then A and B have the same
support, so A = B. Hence c != 0, and the collision set is a hyperplane of measure zero. There are
finitely many pairs (A, B), so the union is also null. []

So d = 1 real number is enough for any N. The result extends to multisets of bounded size, except
that mean pooling (unlike sum) cannot separate multisets with the same proportions, e.g. {a} and {a,a}.
This is the finite-domain case of the known Deep Sets injectivity results.
Over a finite object dictionary, which is what the published agent has, it kills any theorem whose hypotheses
mention only d and N. A bit budget, noise level, Lipschitz constant or decoder class has to appear as an assumption.
For a *continuous* object space (X open in R^m) and continuous phi, injectivity does fail when d < N*m (invariance of
domain, cf. Wagstaff et al. 2019), but that holds for any continuous fixed-size memory, not only for pooling.

**Constructive version at float32.** With K keys and V values per key, use base-(V+1) digits: phi(k,v)
puts (v+1)(V+1)^(k mod p) in coordinate floor(k/p), with p = floor(23 / log2(V+1)). For K = 128, V = 4 this is
d = 15 and it decodes every scene for every N <= 128 through an ordinary mean, **with N given**: the digit sum is
below 2^23 and rounding z to float32 moves N*z by less than 1/2, so rounding recovers the sum exactly. N cannot be
dropped: {(k0,v0),(k1,v0)} and {(k0,v2)} both have mean 3 (this code sits in Prop. 1's null set). Sum pooling plus a count works too.

*What Prop. 1 does not say.* The map is badly conditioned: the separation between scenes shrinks as M grows,
so it needs precision, and nothing here says gradient descent finds it.

## 2. The ceiling that does exist covers every fixed-size memory, slots included

**Prop. 2.** Fix N keys, with values v_1..v_N independent and uniform on V symbols. Let Z be *any* encoding of the scene
computed without seeing the query, with I(v;Z) <= B bits. If each query is answered from Z with error at
most eps <= 1 - 1/V, then N (log2 V - h(eps) - eps log2(V-1)) <= B.

*Proof.* The v_i are independent, so sum_i I(v_i;Z) <= I(v;Z) <= B. Fano gives
I(v_i;Z) >= log2 V - h(eps_i) - eps_i log2(V-1), and the right side is decreasing in eps_i on [0, 1-1/V]. []

- d coordinates at b bits: B = d*b. K slots of D coordinates: B = K*D*b. Same bound at equal memory.
- The proof never uses pooling, permutation invariance or "identity-agnostic". An identity-tagged or
  concatenated memory of the same size has the same ceiling.
- Equal upper bounds do not imply equal performance. The matched-memory runs in RESULTS.md test that separately.
- With slots, the bound moves only because the memory K*D is larger. One slot per object means memory
  linear in N, which is not an escape but the cost the bound demands.
- Size check: 128 float32 coordinates is 4096 bits of raw storage (usable capacity is lower). Which members of a *known,
  fixed* 41-object dictionary are present is at most 41 bits. New paths or attributes would cost more, but the published
  dense world has none. A failure at 30-40 files is nowhere near this bound.
- If eps is an average over queries, the same bound holds by concavity of h(e) + e log2(V-1).

## 3. Query before pooling: no ceiling, with plain mean pooling

**Prop. 3.** Let phi(x,q) = 1[key(x) = q] e_{val(x)} in R^V. Then argmax of (1/N) sum phi(x_i,q) is the right
value for every N (distinct keys, q present, no fixed post-pool noise). []

This is not free either: all N raw objects are re-read for each query, so storage is linear in N, the same cost charged to
slots in section 2.

The pooling is still a mean and still blind to identity and order. So what matters is whether the
bottleneck is applied *before the query is known*, not whether it pools.

## 4. Where an N* proportional to d comes from

Read z with the matched filter <e(k,v), z>, using random codes with variance 1/d per coordinate. N*(true score) has mean 1, a wrong value has mean 0,
and the difference has variance about 2N/d. A union bound gives error <= (V-1) Q(sqrt(d/(2N))), so

    N*_MF >~ d / (2 Qinv(eps/(V-1))^2)      (Gaussian approximation, key known, per query, N large).

Linearity in d does not by itself identify the cause: Prop. 2 is also linear in d at fixed precision. The slope does, and so does
beating this reader on the same z. The formula describes a reader that treats the other objects as noise. They are
not noise: they are other codewords from a known dictionary, and a joint decoder can use that. Calling
this expression an information-theoretic limit is the central error to look for in the paper's proof.

## 5. A true (d, N) limit for affine readers

**Prop. 4.** Fix N keys, V >= 2. Let *any* encoder map scenes to z in R^d and let each key's value be read as an argmax of affine
functions of z. Zero error on all V^N scenes requires d >= N.

*Proof.* Restrict each key to two values. Each key's answer is then the side of one affine hyperplane; the 2^N scene codes are
finitely many points, so thresholds can be shifted slightly to make every inequality strict. N hyperplanes cut R^d into at most
sum_{i<=d} C(N,i) cells, which is less than 2^N when d < N. []

This is the cleanest version of the paper's claim we found: no noise, no precision, no distributional assumption. It is still
a fact about the *reader*. The d = 15, N = 128 code above escapes it with a nonlinear reader, and a flattened slot memory is bound
by it too (K*D >= N).

## 6. A limit that is specific to the mean

Let the values be independent and uniform, let independent Gaussian noise N(0, s^2 I_d) with fixed s be added *after* the mean, and let P be the variance of phi
given the key, averaged over keys and coordinates. Then I(v;Z) <= (d/2) log2(1 + P/(N s^2)). With Prop. 2 and ln(1+x) <= x, N^2 <= d P / (2 s^2 ln V) as eps -> 0. So N* grows at
most like sqrt(d) once d >> P ln V / s^2, provided P stays bounded as d grows. A sum gives (d/2) log2(1 + N P/s^2): the 1/N loss goes, but a ceiling of order d log d stays.
Normalising before the noise removes the 1/N loss too, but leaves an O(d) ceiling. This is a true (d, N) ceiling, but its hypothesis has to be stated and
justified for the agent. The published agent is deterministic and has no such noise.

## 7. The preprint's threshold is true for unknown distractors

**Prop. 5.** Let N >= 2, with values uniform and independent of the codes. Let every scene draw fresh codes phi(a,v) ~ N(0, s^2 I_d), all independent, and let the reader know the V codes of the
queried object but not those of the other N-1. Then any reader of z has error eps with

    ln V - h(eps) - eps ln(V-1) <= (d/2) ln(1 + 1/(N-1)) <= d / (2(N-1)).

*Proof.* Given the queried object's codes, N*z is its code plus an independent N(0, (N-1)s^2 I_d) term. The input is discrete with
expected power d s^2 over the codebook, so the Gaussian-channel bound and concavity of log give the first inequality; Fano gives the
left side. []

At V = N and eps -> 0 this is the preprint's equation. So the equation is right, and its scope is wrong. It binds every reader
when the other objects are *unknown to the reader and Gaussian*. It does not bind a reader that knows the codebook, and the
published agent's object dictionary is fixed. `src/known_fraction.py` and `src/known_all_icm.py` test both sides. Structured
(non-Gaussian) codes for unseen objects are also outside the theorem.

## 8. A ceiling that really is about pooling: additive codes

If phi(name, value) = alpha(name) + beta(value), including plain concatenation of the two, the pooled vector holds only the *counts*
of values. No d and no reader can say which object has which value (proved on branch `claude/pooling-ceiling-alt`; our reviewer found
no error in it). These codes are in the null set of Prop. 1. One slot per object is immune. This and section 7 are the two regimes we know of where slots
can beat pooling for a reason other than memory or reader cost. It does not describe the published encoder, which hashes a file's metadata jointly.

## 9. Strongest claims that survive

1. For independent uniform values, a fixed-size memory written before the query is known has a grounding ceiling in bits, for any reader. Pooling and slots have the same upper bound at equal memory.
2. Affine readers with zero error on all V^N scenes need d >= N.
3. For N >= 2, uniform values and fresh independent Gaussian codes, with the distractors' codes unknown to the reader, every reader of the pooled vector needs
   (d/2) ln(1+1/(N-1)) >= ln V - h(eps) - eps ln(V-1). As eps -> 0 this requires d/(2(N-1)) >= ln V.
4. With additive codes, pooling loses binding at every d.
5. With independent Gaussian post-pool noise of fixed variance, independent uniform values and bounded average code power, a mean's ceiling grows at most like sqrt(d) for large d.

Slots help in case 3 by keeping distractors out of the target's slot, in case 4 by keeping pairs together, and for cheap readers by
removing interference. In the constructions here that takes about one slot per object. In trained models (RESULTS R5: N=16, d=32 and 64) slot attention beats mean pooling at equal
memory and matched parameter count. Pooling at width 512 and then compressing matches it, so slots are useful but not necessary. An unconditional (d, N) ceiling, "pooling as such", and
"slots escape" without a memory condition do not survive.
