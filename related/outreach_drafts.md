# Outreach drafts

**Drafts only. Nothing has been sent.**

Notes before sending:
- Send only after the revised draft is posted. The July 2026 Research Square version (https://www.researchsquare.com/article/rs-10086987) has the citation errors listed in related_work.md and the old threshold formula. Replace `[DRAFT LINK]` with the revised version.
- Use the address listed on each person's own page (see people.md).
- One email per person. Don't send all five on the same day, and don't follow up more than once.
- Each draft is under 150 words.

---

## 1. Kenny Peng (Cornell)

Subject: Pooled object embeddings and your linear-accessibility bound

Hi Kenny,

I'm working on a short theory paper about agents that mean-pool N object embeddings (from M known objects) into one vector and then have to pick an object from it. I reduced this to recovering an N-sparse indicator from d linear measurements, which puts it right next to your COLT paper with Garg and Kleinberg.

One question: if the readout is linear but conditioned on a goal vector, does your Ω̃(k² log(m/k)) lower bound still hold, or does goal-conditioning move it toward the k log(m/k) nonlinear rate? My draft currently assumes the former, and I'd rather find out now if that's wrong.

Draft (4 pages + appendix): [DRAFT LINK]

If you have ten minutes for this, I'd be grateful. If not, no reply needed.

Shoryavardhaan Gupta

---

## 2. Kiril Bangachev (MIT)

Subject: k log(n/k) with margin — does it already cover pooled object sets?

Hi Kiril,

Your paper with Bresler, Kogan and Polyanskiy shows d = O(k log(n/k)) is necessary and sufficient for margin Θ(k^{-1/2}) with k-sparse relevance. I have a related setting: an agent averages the embeddings of the N objects in its scene (out of M) and must later identify one of them from that average. I argue identification fails below d ≈ N log(M/N) under a noise assumption.

I suspect your margin lower bound already gives mine as a corollary, with the query being the mean of the positives. If so, I'd rather cite it as such than re-prove it. Could you tell me whether that reading is right?

Draft: [DRAFT LINK] (the argument is Section 3)

Thanks for considering it.

Shoryavardhaan Gupta

---

## 3. Jonathan W. Siegel (Texas A&M)

Subject: Finite-dictionary counterpart to your Deep Sets d(n−1) bound

Dear Professor Siegel,

I read your 2026 paper with Sved and Nambiar on embedding-dimension lower bounds for Deep Sets. I'm writing a short note on a different regime: the elements come from a known finite dictionary of M items, the pooled vector is observed with noise, and the task is to identify which N items are present. There the requirement becomes d ≳ N log(M/N), not d(n−1).

I want to state clearly how the two regimes relate, so a reader doesn't think one result contradicts the other. Would you look at the one paragraph in Section 2 that does this ([DRAFT LINK]) and tell me if it's accurate? That's the only thing I'm asking.

Thank you,
Shoryavardhaan Gupta

---

## 4. Anthea Monod (Imperial)

Subject: Readout bottleneck: a dimension threshold for identity recovery

Dear Dr Monod,

Your paper with Mouad Talhi and Arne Wolf argues that linear invariant readouts discard information however good the encoder is. I've been working on a quantitative version for one task: after mean pooling N of M object embeddings in R^d, identifying a specific object fails below d ≈ N log(M/N). Keeping per-object tokens, as slot attention does, removes this limit.

Since your group also works on slot attention theory, I'd value your view on one point: do your projector-based readouts lift this threshold, or do they only recover symmetry information that isn't about object identity? Section 4 of my draft guesses the latter ([DRAFT LINK]).

I'd be glad to hear from you or from Mouad, whichever is easier.

Best regards,
Shoryavardhaan Gupta

---

## 5. Priyam Dey (IISc)

Subject: Lost in the Slots and a single-vector pooling limit

Hi Priyam,

I read Lost in the Slots. Your result that dense patch tokens beat learned slots fits what I'm finding from the theory side. The real limit seems to be collapsing a scene into one vector, not whether the tokens are slots or patches. My draft shows that after mean-pooling N of M object embeddings into R^d, identifying one object needs about d ≥ N log(M/N).

Your patch-average baseline (patches mean-pooled per slot mask) is close to the case I analyse. Did you try pooling the whole image into one vector as a reference point? If so, I'd like to check my threshold against that number.

Draft: [DRAFT LINK]. I'm based in Kolkata, in case a call is easier.

Thanks,
Shoryavardhaan Gupta

---

## arXiv endorsement request (cs.LG) — one paragraph, send to one person only

Dear [Name],

I'm an independent researcher preparing my first arXiv submission, in cs.LG: "[revised title]", a short theory paper showing that agents which mean-pool object embeddings into one vector cannot identify individual objects once the number of objects exceeds roughly d / log(M/N), with experiments on a small planning agent. arXiv requires an endorsement for first-time submitters. Because you have seen the draft ([DRAFT LINK]), I'm asking whether you'd be willing to endorse it. You'd only be confirming that it's appropriate for cs.LG; arXiv is clear that this is not peer review. I used AI assistance (Claude) for literature search, drafting and checking proofs and code. I've checked every claim and reference myself, and the paper includes an AI-use statement. If you'd prefer not to, I completely understand and won't ask again.

Shoryavardhaan Gupta
