# Attack on the pooling ceiling

Target claim, as stated in the task brief: *identity-agnostic pooling has an information-theoretic
grounding ceiling set by embedding dimension d and object count N; slot attention escapes it.*
No theorem statement exists in this repository, and the Zenodo record was not reachable from the
sandbox. So this file attacks the claim as worded, not a specific proof.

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
It kills any theorem whose hypotheses mention only d and N. A bit budget, noise level, Lipschitz
constant or decoder class has to appear as an assumption.

**Constructive version at float32.** With K keys and V values per key, use base-(V+1) digits: phi(k,v)
puts (v+1)(V+1)^(k mod p) in coordinate floor(k/p), with p = floor(23 / log2(V+1)). For K = 128, V = 4 this is
d = 15 and it decodes every scene for every N <= 128, through an ordinary mean, with N not given
(`src/decoders.py`, `code_decode`).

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
- With slots, the bound moves only because the memory K*D is larger. One slot per object means memory
  linear in N, which is not an escape but the cost the bound demands.
- Size check: 128 float32 coordinates is up to 4096 bits. Which of the 41 dense-world objects are present
  is at most 41 bits. Whatever fails at 30-40 files is about two orders of magnitude below this bound.

## 3. Query before pooling: no ceiling, with plain mean pooling

**Prop. 3.** Let phi(x,q) = 1[key(x) = q] e_{val(x)} in R^V. Then argmax of (1/N) sum phi(x_i,q) is the right
value for every N. []

The pooling is still a mean and still blind to identity and order. So what matters is whether the
bottleneck is applied *before the query is known*, not whether it pools.

## 4. Where an N* proportional to d comes from

Read z with the matched filter <e(k,v), z>, using random codes with variance 1/d per coordinate. N*(true score) has mean 1, a wrong value has mean 0,
and the difference has variance about 2N/d. A union bound gives error <= (V-1) Q(sqrt(d/(2N))), so

    N*_MF ~ d / (2 Qinv(eps/(V-1))^2).

This is linear in d, but it is a property of a reader that treats the other objects as noise. They are
not noise: they are other codewords from a known dictionary, and a joint decoder can use that. Calling
this expression an information-theoretic limit is the central error to look for in the paper's proof.

## 5. A limit that is specific to the mean

If noise of fixed absolute variance s^2 per coordinate is added *after* the mean, the signal power falls as 1/N,
so B = (d/2) log2(1 + P/(N s^2)). Combined with Prop. 2, N^2 is at most of order d*P/(s^2 log V) at low SNR, so
N* grows like sqrt(d), not d. With a sum instead of a mean, the 1/N loss disappears. This is a true
(d, N) ceiling, but its hypothesis (absolute post-pool noise) has to be stated and justified for the agent.
The published agent is deterministic and has no such noise.
