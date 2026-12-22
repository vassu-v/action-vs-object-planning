# Review: "What Limits Naming an Object from a Mean-Pooled Agent State?" (F3ML workshop, ICLR 2027)

Reviewer read only the submitted PDF (15 pages, 4 pages of main text). Cited prior results were spot-checked online (see "Citation checks" below).

## Summary

The paper asks what limits an agent whose state is the mean of N object embeddings from naming one object as an action argument. It sorts the possible limits into three groups, all from prior work: (i) a goal-blind Bayes ceiling (Prop. 1); (ii) support-recovery thresholds over a known finite vocabulary, with a Fano/sqrt(d) regime only under absolute noise added after pooling (Thm. 3, Prop. 8, Remark 9); (iii) learnability. The empirical core (Sec. 4.1) uses a modified filesystem agent in which file names are embedded and the target name changes per episode. On the same pooled vectors, OMP (which knows the dictionary and N) and a learned multi-label set decoder followed by a parameter-free rank step both improve with d (pooled kappa 0.60 and 0.40 at d = 512). Slot heads that output the sorted position directly stay near chance (kappa <= 0.10). The authors call this a "learnability gap" for d >= 128. Sec. 4.2 replicates known decoder dependence on synthetic codebooks. Sec. 4.3 and Appendices C and D audit an earlier preprint (Gupta, 2026) and its agent: its ceiling formula, a goal term that is identically zero at the first step, and a script-runner bug.

## Strengths

1. Honest sizing on the theory side. The paper says plainly that every result in Sec. 3 and Appendix A is known, and it attributes them. The proofs I checked are correct: Prop. 2, Prop. 5, Lemma 6, Thm. 3, Remark 7, Prop. 8, Thm. 10, Prop. 11 and Prop. 16, including constants.
2. The conceptual point is right and useful: a ceiling on mean pooling needs a noise, precision or margin assumption, and recovery thresholds depend on M and on the decoder. Remark 9, which separates absolute post-pooling noise from per-object or relative noise, is a clean way to state when the 1/N attenuation matters.
3. A careful control design in Sec. 4.1: every readout is evaluated on the same pooled vectors, the scores are chance-corrected, there are several training budgets (600, 20k, 100k), and the paper reports where things fail (d <= 64, kappa(2) < 0.5 for slot heads).
4. The limitations are stated frankly: the known C and N, the worlds being the authors' own construction, few seeds, the confound between width and output parameterisation, and the bug in the original environments.
5. Appendix D is a precise, claim-by-claim correction of an earlier formula (Remark 17 checks out), and it acknowledges where that formula's d-scaling is roughly right (the superposition probe).

## Weaknesses (overview)

The main empirical claim is mostly an output-parameterisation effect, and the paper's own appendix nearly says so. The theoretical content is entirely prior work. The setting is a single toy agent built to make naming possible. Much of the paper reads as a rebuttal and reproduction report of one non-peer-reviewed preprint. The writing is accurate but very dense: numbers are packed into the prose and the abstract.

## Numbered issues

### MAJOR

**M1. The "learnability gap" is confounded with what each readout is given (Sec. 4.1, p. 3–4; Appendix C, "Readouts").**
The set decoder gets the lexicographic name order and N for free through the parameter-free rank step. The slot heads must learn that rank function themselves: in the authors' words, "how many of 600 hashed distractor names sort before each of 40 hashed target names". The name embeddings are hash-seeded Gaussians and carry no order information, so a slot head has to memorise roughly 24,000 pairwise order relations from at most 100k episodes. Its failure tells us little about whether pooled states are hard to read. It says that sorted-slot outputs over hashed names are a poor target. Appendix C (first controlled world) already shows pointer heads at 0.94–0.99 and a zero-parameter template at 1.00. The 100% of training top-1 at d = 512 alongside held-out kappa <= 0.053 points to memorisation of the output map, not of z. As stated in the abstract ("For d >= 128 the gap is one of learnability"), the claim is stronger than the evidence.
*Fix:* Add matched controls that separate reading z from learning the rank. Options: (a) a set decoder followed by a *learned* rank head; (b) a slot head trained on a world where the canonical order is a known function of the embeddings, for example order by a fixed projection; (c) a slot head with the same width as the set decoder (512), since the confound is already acknowledged on p. 4; (d) a learned head that outputs the target's *name identity* plus present-set membership, which is the set decoder without the rank step. Then restate the claim as "sorted-slot parameterisation fails; set-valued readout succeeds", if that is what the controls show.

**M2. The contribution beyond prior work is small, and the closest prior conclusion is not discussed (Sec. 1, 3, 5).**
Sec. 3 and Appendix A are, by the authors' own account, known results. Sec. 4.2 "replicat[es] the decoder dependence of Kleyko et al. (2023)". The remaining novelty is the empirical result in M1, on one constructed world. Wang et al. (2026), cited only for generic injectivity, explicitly conclude that embedding-based retrieval limits "stem primarily from learnability challenges" rather than dimension. That is essentially the paper's main message in a neighbouring setting, and it should be discussed as such. Weller et al. (2026) and Bangachev et al. (2026) frame the same dimension-versus-learnability question for single-vector retrieval.
*Fix:* Add a paragraph that positions the learnability finding against Wang et al. (2026) and Bangachev et al. (2026), and state what is new: the agent setting, the per-episode target, and the set-decoder-versus-slot comparison.

**M3. Relevance to object-centric RL is not established (Sec. 1, 2 "Scope", 4.1).**
The original agent does not embed names, so the authors add a path term to make naming possible, then construct a 40/600 name split. Real object-centric agents (slot-based or transformer policies over object tokens) select arguments by attention or pointers over object tokens. They do not regress a sorted index from a single pooled vector. The paper's own pointer-head results show that the problem disappears with that standard design. A reader may conclude that the practical answer to the title question is "don't read the argument from the pooled vector". The paper should either say so or show a setting where a single pooled vector is genuinely forced on the agent: a communication channel, a memory bottleneck, or a retrieval embedding.
*Fix:* Add a short paragraph on when a pooled-state argument readout is a realistic constraint. Move the pointer-head result from Appendix C into Sec. 4.1 as the positive control.

**M4. The framing is centred on one non-peer-reviewed preprint (Sec. 1 para 2; Sec. 4.3; Appendices C and D).**
Page 1 introduces the problem through "Gupta (2026) gave a sharp candidate answer". Sec. 4.3, Table 3, Table 5 and most of Appendix C are a reproduction audit of that preprint's codebase: a zero goal term, a script-runner bug, missing sweep logs. This material may be valuable to that preprint's authors, but it is not of general interest to a workshop audience, and it takes main-text space from M1's controls. Two further points. The AI disclosure refers to "The author" (singular). The paper also has detailed knowledge of "the released repository". The PC may want to check that the anonymity and self-citation policy is respected. If the preprint is the authors' own, the rebuttal framing ("gave a sharp candidate answer") should be stated as a self-correction in the camera-ready version.
*Fix:* Open Sec. 1 with the general question and the related single-vector-limit literature. Put the comparison with the preprint in one sentence plus Appendix D. Move Sec. 4.3 to the appendix.

**M5. The statistical reporting is too thin for the precision claimed (Fig. 1a; Sec. 4.1; Table 4).**
The paper reports "Slope +0.158 [0.154, 0.160] per doubling" and similar intervals, bootstrapped over 3 seeds. A seed-level bootstrap over 3 units has only 10 distinct resamples, so its intervals are not meaningful at three decimals. OMP is not trained, yet it is reported "over 3 seeds"; please say what varies. The headline slot-head 100k numbers and the set-decoder d = 512 at 100k rest on 1–3 seeds.
*Fix:* Report per-seed values, or use t-intervals with the n stated. Bootstrap over evaluation worlds with seeds as a random effect. Drop the third decimal in the prose.

**M6. The filesystem world is much harder than the matched synthetic setting, and this is not explained (Sec. 4.1 vs 4.2 / Appendix B).**
In the synthetic runs, the support head at M = 64, d >= 64 recovers the full set at every N (>= 98%), and NNLS at d = 64, M = 256 has N* = 24.5. In the filesystem world, even OMP with the dictionary and N has kappa(2) < 0.5 at d = 64. The only explanation given is in the last paragraph of Appendix D: contents act as per-object noise with the same energy. The likely shared metadata component (same-category files) is not discussed either; Remark 13's mean-offset effect may apply.
*Fix:* Add an ablation without contents, and one with centred metadata. This would show whether the d >= 128 restriction comes from the world's construction rather than from pooling.

### MINOR

**m1. Prop. 15 (p. 9).** "In exact arithmetic with a continuous codebook with distinct rows, A*(z) = 1 for all N (Proposition 2)." Distinct rows are not sufficient: c1 + c4 = c2 + c3 is possible with distinct rows. Prop. 2(a) needs a joint density and holds almost surely. In the goal-conditioned case the Bayes accuracy should be that of (z, t), not of z. The first sentence ("every post-pooling network ... has accuracy at most A*(z)") is true by definition of A* and does not need a proposition or the name "data processing".
*Fix:* Change the wording to "almost surely, for C with a joint density". Write A*(z, t) for the goal-conditioned case. Demote the statement to a remark.

**m2. Remark 9 (p. 8).** "Its variance is σn²/N and the per-object SNR does not decay with N." With per-object noise, each object's signal variance is σ²/N² against noise σn²/N, so the per-object ratio σ²/(N σn²) does still decay. What stays constant is the aggregate ratio that enters Lemma 6. "Per-object SNR" is also used for σ²/(N σn²) in Remark 7.
*Fix:* Use a single term and definition for the SNR throughout.

**m3. Sec. 4.2 and Fig. 2, the sqrt(d) claim (abstract: "a sqrt(d) law that needs noise added after pooling").** The empirical support is three points at σn/σ = 0.3. The measured NNLS thresholds (5.3, 7.6, 11.6) lie at per-object SNR of roughly 2.1, 1.5 and 1.0. By Remark 7 these points are mostly *not* in the sqrt(d) regime; only the Fano limits are. "Close to sqrt(2)" from factors 1.43 and 1.53 is weak evidence. Since the studied agent has no such noise, this result is tangential to the main question.
*Fix:* Present the sqrt(d) law as known theory (Wainwright, 2009) and drop it from the abstract, or extend the d range.

**m4. Sec. 4.2.** "NNLS follows d = c N* log(M/N*) with c = 1.11 ... 1.17 times the Donoho–Tanner small-δ value." The Donoho–Tanner asymptotic in Fact 14 is N* ≈ d/(2 log(M/d)), which has a different log argument and a constant of 2. How the 1.17 is computed is unclear.
*Fix:* Give the formula used for the comparison.

**m5. Pooled kappa (Sec. 4.1).** Averaging kappa(N) over an arbitrary 13-point N grid weights small N heavily, and the grid choice drives the "slope per doubling".
*Fix:* Report kappa at fixed N (for example 10 and 30) in the main text, and justify the grid.

**m6. OMP configuration (Appendix C).** "Selects 2N + 7 atoms" and the 0.75 stopping constant look ad hoc.
*Fix:* Explain the choices, or show that results are insensitive to them.

**m7. Fig. 1.** The figure mixes two unrelated experiments with different y-axes (kappa vs N*). Panel (b) plots the formula of an earlier preprint, which reads as a rebuttal device. Legend entries are small, and "earlier N*" is unexplained in the legend.
*Fix:* Split the panels, or caption (b) more explicitly.

**m8. Prop. 8 statement.** "This is at most δ ≤ 1/2 whenever ..." is awkwardly phrased.
*Fix:* Write "for δ ≤ 1/2, this is at most δ whenever ...".

**m9. Citations.** Bangachev et al. (2026) appears as a NeurIPS 2026 poster, and Wang et al. (2026) as ICML 2026 / PMLR v306. Both are cited as arXiv preprints; please update.

**m10. Reproducibility (Appendix E).** "A claim-to-file map accompanies the source" conflicts with "Code and logs will be released with the camera-ready version." Reviewers have neither.
*Fix:* Provide an anonymous code link.

**m11. Abstract.** "All readouts are near chance for d ≤ 64." Table 4 gives the 100k set decoder kappa = 0.073 at d = 64 and a kappa = 0.5 point at N = 2.2.
*Fix:* Qualify the sentence slightly.

## Weak or machine-sounding sentences

The prose is not padded with generic filler; the problem is the opposite. It is telegraphic, number-packed and aphoristic, and several sentences read as compressed notes:

- "We ask what limits this." (abstract): a vague antecedent.
- "z holds the target, and a set decoder reads it." (abstract): too strong for kappa = 0.6 at best.
- "OMP over the known name embeddings ... improve with d (κ rises by 0.158 and 0.101 per doubling; 0.60 and 0.40 at d = 512)." The abstract carries about ten numbers.
- "To read this result we separate three known limits."
- "In exact arithmetic nothing is lost:"
- "Part (a) has no robustness, so a ceiling on mean pooling needs a noise, precision or margin assumption."
- "Every one of these thresholds depends on M and on the decoder."
- "Pooling scales each object by 1/N, which costs something only against an absolute noise floor added after pooling."
- "A head below what an explicit decoder reads from the same z has a learning problem."
- "The cap depends on the task distribution and on where the goal enters, and is vacuous when the state reveals the task."
- "Its κ = 0.5 point is 4.8, 10.0 and 19.8 objects."
- "For d ≥ 128, then, z determines the target well above chance ..."
- "This is a scaling argument without a proof." (Remark 13)
- "Every number in this paper is read from stored result files; a claim-to-file map accompanies the source."
- Sec. 4.1 "Results" is a single paragraph with more than 30 numbers; a small table would be clearer.

## Citation checks (cited results only)

- Garg, Kleinberg & Peng (COLT 2026, PMLR v336): linear readout of k-sparse features needs Ω((k²/log k) log(m/k)) and O(k² log m) suffices. This is consistent with the paper's Ω̃(N² log(M/N)) and Θ̃(k² log m).
- Bangachev et al. (arXiv 2605.23556): d = Θ(k log(n/k)) at margin Θ(1/√k) for S_{n,k}. This is as stated in Appendix A.2.
- Talhi et al. (arXiv 2602.05950): they locate an independent bottleneck at the sum/mean readout stage. This is as stated.
- Wang et al. (arXiv 2601.20844 / ICML 2026): the minimal embedding dimension for subset membership is ≤ 2k in exact arithmetic, and limits are attributed to learnability. The citation is fair, but the paper underuses it (see M2).
- Kleyko et al. (2023): compares decoders for superpositions, with compressed-sensing decoders outperforming the others. "Decoder dependence" is a fair reading.
- Yehudai et al.: the arXiv 2407.15160 paper appears in PMLR v337. This is consistent.
- I did not verify Donoho–Tanner constants beyond the standard ρ_W(δ) ~ 1/(2 log(1/δ)) asymptotic, which matches.

## Scores

- **Soundness:** 3/4. The mathematics is correct, but the main empirical interpretation is confounded (M1) and the CIs come from 3 seeds.
- **Presentation:** 2/4. The text is accurate but dense, number-heavy and rebuttal-framed, and the key positive control is buried in the appendix.
- **Contribution:** 2/4. The theory is known, and the empirical finding comes from one constructed world and is close to Wang et al.'s conclusion.
- **Overall:** 4/10 (weak reject). I would move to 6 if M1's controls confirm a gap that is not explained by the rank step, and if the framing is generalised away from the preprint audit.
- **Confidence:** 4/5.

## Would I accept?

Not in the current form. The paper is careful and honest, and its proofs are right. But its headline "learnability gap" is most simply explained by giving one readout the sort order and N and making the other learn them. Its theory is a curated summary of known results. With the controls in M1 and a reframing as "sorted-slot vs set-valued readout of pooled states", it could be a reasonable workshop paper.
