# People active now (2025–2026) close to this paper

Ranked by fit. Affiliations are as shown on the page linked (opened 2026-12-21/22). Contact routes: the homepage or profile page is given, not addresses. Every person below lists a contact route on their own page unless noted.

General guidance on asks:
- Ask for **feedback on one specific question**, not for co-authorship, in the first message.
- arXiv endorsement: ask **one** person at a time and only someone who has seen the draft (see venue_rules.md).
- Co-authorship is realistic only with #1 or #2, and only after they've engaged with the math.

---

### 1. Kenny (Kenneth) Peng — Cornell University, PhD student in Computer Science
- Page: https://www.cs.cornell.edu/index.php/people/kenneth-peng (email listed)
- Relevant paper: Garg, Kleinberg & Peng, "How Many Features Can a Language Model Store Under the Linear Representation Hypothesis?", COLT 2026 — https://proceedings.mlr.press/v336/garg26a.html
- Why they'd care: their k log(m/k) (nonlinear decode) vs Θ̃(k²) (linear decode) separation is exactly the representation-vs-decoder split our rebuild relies on. A pooled set of N object embeddings is a linear representation of an N-sparse feature vector. Goal-conditioned decoding is a natural extension that their paper does not cover.
- Realistic ask: whether the pooled-object grounding threshold is a direct corollary of their bounds or needs new work, and specifically whether goal-conditioned linear readout changes the k² rate. If they engage, co-authorship on the theory section is a plausible fit.
- Early-career, so more likely to reply.

### 2. Kiril Bangachev — MIT, final-year PhD student (advisor Guy Bresler)
- Homepage: https://bangachevkiril.github.io (contact listed; the page says they are on the job market)
- Relevant paper: Bangachev, Bresler, Kogan, Polyanskiy, "Is Dimensionality a Barrier for Retrieval Models?" (NeurIPS 2026 spotlight per homepage) — https://arxiv.org/html/2605.23556v1
- Why they'd care: they prove d = O(k log(n/k)) is necessary and sufficient for margin Θ(k^{-1/2}) in k-sparse retrieval via compressed sensing/RIP. That is our bound, with the margin standing in for the noise assumption. Pooled-object grounding is a new application of the same machinery.
- Realistic ask: check whether our noise/margin assumption is the right one, and whether their margin result already implies our lower bound. Senior co-authors (Bresler, Polyanskiy) are likely out of reach for a cold ask.

### 3. Jonathan W. Siegel — Texas A&M University, Associate Professor of Mathematics
- Homepage: https://jwsiegel2510.github.io (email and office listed; interests include approximation theory and compressed sensing)
- Relevant paper: Sved, Nambiar & Siegel, "Embedding Dimension Lower Bounds for Universality of Deep Sets and Janossy Pooling" (2026) — https://arxiv.org/html/2605.08377v1
- Why they'd care: they just proved the tight d(n−1) continuous-universality bound for Deep Sets. Our result is the finite-dictionary, noisy-identification counterpart, d ≳ N log(M/N), and Siegel works on both sides (approximation theory and compressed sensing).
- Realistic ask: feedback on how to state the relation between the two regimes so it doesn't look like a contradiction. A senior theory person, so they could plausibly endorse in cs.LG if they have publications there (check before asking).

### 4. Anthea Monod — Imperial College London, Reader (Associate Professor) in Mathematics and Machine Learning
- Homepage: https://sites.google.com/view/antheamonod/home (email listed in obfuscated form; Imperial profile linked)
- Relevant papers: Talhi, Wolf & Monod, "Breaking Symmetry Bottlenecks in GNN Readouts" (2026) — https://www.arxiv.org/abs/2602.05950. The homepage also lists "Understanding Clustering in Slot Attention via Particle Dynamics" (arXiv 2610.04493; NeurIPS 2026 workshop) and "Slot Attention and k-Means".
- Why they'd care: the group works on both halves of our argument. Readout-not-encoder bottlenecks under sum/mean pooling are the problem, and slot attention is the proposed escape.
- Realistic ask: feedback on the framing "linear invariant readout discards identity; per-object tokens keep it", and whether their projector readouts lift our threshold. Mouad Talhi, the first author, may be the better first contact, but no personal page was found; the homepage does not list them, so their status is unverified.

### 5. Priyam Dey — IISc Bangalore, PhD student, Vision and AI Lab (co-supervised with S. P. Arun)
- Lab people page: https://val.cds.iisc.ac.in/people.html (links to Google Scholar and LinkedIn; no personal homepage). Project page: https://val-iisc.github.io/lost-in-the-slots/
- Relevant paper: Dey, Sahdev, Kashyap & Babu, "Lost in the Slots" (NeurIPS 2026) — https://neurips.cc/virtual/2026/poster/151025
- Why they'd care: they show slots lose information compared with dense patch tokens. Our theory says what matters is keeping *a set of tokens* rather than one pooled vector, and it predicts where single-vector pooling (as in CLS-style summaries) must fail. Their finding and ours are complementary, not opposed.
- Realistic ask: a short exchange on whether their patch-average baseline (mean of patches per slot) fits our model, and feedback on the draft. India-based, same country as the author.

### 6. R. Venkatesh Babu — IISc Bangalore, Professor and Chair, Department of Computational and Data Sciences; convenor, Vision and AI Lab
- Page: https://cds.iisc.ac.in/faculty/venky/ (contact listed); lab: http://val.cds.iisc.ac.in/index.html
- Relevant paper: senior author on "Lost in the Slots" (NeurIPS 2026).
- Realistic ask: low. Contact through Priyam Dey first. Any route to a visit or talk at IISc would go through the student.

### 7. Jonathan Scarlett — National University of Singapore, Associate Professor (Computer Science and Mathematics)
- Homepage: https://comp.nus.edu.sg/~scarlett (email listed)
- Relevant papers: Scarlett & Cevher, "Phase Transitions in the Pooled Data Problem" (NeurIPS 2017); Aldridge, Johnson & Scarlett, *Group Testing: An Information Theory Perspective* (2nd ed. May 2026, https://arxiv.org/abs/1902.06002); recent "Group Testing with Selectable Thresholds" (July 2026, per homepage).
- Why they'd care: our problem is a "single pool, d real-valued readouts" variant of pooled data / quantitative group testing. They are the person to confirm whether the threshold is already known in that literature.
- Realistic ask: one-paragraph question — "is this setting covered by X?" A senior person who is busy; keep it short.

### 8. Nadav Dym — Technion, Senior Lecturer (Assistant Professor), Faculty of Mathematics
- Homepage: https://nadavdym.github.io/ (email listed)
- Relevant papers: Amir et al., "Neural Injective Functions for Multisets…" (NeurIPS 2023); Davidson & Dym, "On the Hölder Stability of Multiset and Graph Neural Networks" (ICLR 2025 oral, listed on homepage).
- Why they'd care: injectivity (they show O(N·D) moments suffice) and stability are the two properties our "exact vs noisy" caveat turns on. Hölder stability is the natural bridge to a noise-robust identification bound.
- Realistic ask: feedback on whether to phrase our bound as a lower bound on bi-Lipschitz/Hölder constants of mean pooling.

### 9. Denis Kleyko — vector-symbolic architectures
- Affiliation on the 2023 paper: Redwood Center (UC Berkeley) and RISE Research Institutes of Sweden. Current affiliation **not verified**; no homepage opened.
- Relevant papers: Kleyko et al., "Efficient Decoding of Compositional Structure in Holistic Representations" (2023) — https://ar5iv.labs.arxiv.org/html/2305.16873; Frady, Kleyko & Sommer (2018), Neural Computation.
- Why they'd care: their decoder comparison (codebook readout vs LASSO vs explaining-away) is the empirical version of our goal-blind vs informed decoder split.
- Realistic ask: pointers to the capacity results we should cite. Find a current homepage before contacting.

### 10. Lianghuan Huang (first author) / Konrad Kording (senior) — "Formalizing the Binding Problem", ICML 2026
- Paper: https://proceedings.mlr.press/v306/huang26y.html (affiliations not shown on the PMLR page; Kording is widely known to be at the University of Pennsylvania — **not verified here**).
- Why they'd care: they compare information in the ViT [CLS] summary token vs spatial tokens. That is our pooled-vs-set contrast in vision.
- Realistic ask: feedback, after finding the first author's page.

### 11. Arnas Uselis — University of Tübingen, PhD student (advisor Seong Joon Oh), IMPRS-IS
- Page: https://scalabletrustworthyai.github.io/member/arnas (page invites contact through the group site; no address shown)
- Relevant paper: Uselis, Koishigarina & Oh, "How can embedding models bind concepts?" (2026) — https://arxiv.org/html/2605.31503v1
- Why they'd care: they find CLIP scene embeddings decompose additively into object vectors, so the "sum of object embeddings" model we analyse applies to a real model. Our threshold predicts when such a sum stops being decodable.
- Realistic ask: whether they've measured decodability vs number of objects; possible shared experiment.

### 12. Chandra R. Murthy — IISc Bangalore, Professor, Department of Electrical Communication Engineering
- Homepage: https://ece.iisc.ac.in/~cmurthy/ (contact page at /contact/)
- Relevance: long-standing sparse signal recovery work, and a 2025 talk "A Probably Approximately Correct Analysis of Group Testing Algorithms" (BIRS, Jan 2025, per homepage). No 2025–26 paper on this exact topic was found.
- Realistic ask: low. A local (India) theory reader for the sparse-recovery proof. Lower fit than 1–8.

---

Also relevant, not ranked (no page opened for contact):
- Orion Weller — now at Google DeepMind, per https://orionweller.github.io (PhD done at JHU). LIMIT / embedding-retrieval limits. Industry role, so lower reply odds.
- David Emukpere, Romain Deffayet, Jean-Michel Renders — "Robust Skills, Brittle Grounding" (arXiv 2602.24143). Affiliations not verified.
- Andrew F. Luo and co-authors — "Encoded but Not in Control" (arXiv 2610.06235). Affiliations not shown on the arXiv page.
- Kenneth L. Clarkson, Shashanka Ubaru (IBM Research), Elizabeth Yang — VSA capacity (JAIR 2026).
