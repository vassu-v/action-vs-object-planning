# Blind review: "What Limits Object Grounding from a Mean-Pooled Agent State?" (draft_v1.pdf, 14 pp.)

## Summary

The paper re-examines an earlier, unpublished analysis ("citation withheld"). That analysis claimed that an agent which mean-pools N object embeddings into z ∈ R^d cannot name one object once N exceeds the root of d/(2(N−1)) = ln N, whatever network reads z. The submission argues that this claim mixes three separate questions:

1. **Goal-blind selection.** A selector that never sees the goal is capped by how predictable the target is from the present set (Prop. 1; 1/N for uniform targets, at every d).
2. **Goal-conditioned readout over a known vocabulary of M embeddings.** This is nonnegative sparse support recovery. Noiselessly it is injective in exact arithmetic (Prop. 2). With efficient decoders, the thresholds depend strongly on M and on the decoder. A √d law appears only under absolute noise added after pooling (Thm. 3, Prop. 10).
3. **Learning.** Whether a trained head realises what z supports.

The synthetic experiments measure the 50% exact-recovery thresholds:

- At d = 128, M = 256: 7.5 for the matched filter, 22.0 for OMP and 72.8 for NNLS with a sum row.
- NNLS fits d ≈ 1.11 N log(M/N).
- MLP decoders fall short of z, and closing the gap partly depends on the training budget.

In a filesystem agent, three findings stand out:

- The goal term in the scorer is exactly 0 at step 1 in all 140 cases, so outcomes are set by goal-blind first choices and ties.
- The encoder has at most 64 informative coordinates.
- In a "named" controlled world, OMP reading z reaches N50 ≈ 22 at d = 512, while the trained slot head stays at N50 ≈ 2.

The authors state that none of the bounds is new. The claimed contributions are the diagnosis, the correction and the measurements.

## Strengths

- **The core point is correct and worth stating.** A pooled vector over a known codebook is a compressed-sensing measurement. A "capacity ceiling independent of the readout" therefore needs a noise, precision or margin assumption. The three-way split (goal access / information in z / learning) is a useful lens for object-centric agents.
- **The proofs are mostly correct.** I checked Props. 1, 2, 4, 7, 10 and 13, Lemma 8, Thm. 3 and Thm. 12 line by line. The Fano and union-bound constants, the without-replacement variance, the Hoeffding exponents d/(8N), d/(8(N−1)) and d/(8N²), and the concavity step in Prop. 10 all check out.
- **The synthetic study is careful.** It uses several codebook families and an M sweep, cluster-bootstrap CIs, a check of the NNLS penalty against an exact LP, and centring for hash codebooks (with Remark 15 explaining why the matched filter fails without it). It also compares to Fano and to ML achievability under noise.
- **The agent forensics are concrete and checkable.** The goal term is identically 0, there are 20-way ties, the effect probability of 0.0000 on .log files, success maps exactly to seeds whose goal-blind first choice is right, and the working directory leaks into the hashed embeddings. Ablations of the pointer heads are reported honestly (goal-only query = 1.00, pooled-only = 0.28) rather than used as evidence.
- **The limitations paragraph and Appendix D are candid.** The claim-by-claim status table is useful.
- **Cited results say what the paper says they say.** I checked Garg et al. (linear readout needs Θ̃(k² log m), against O(k log(m/k)) for nonlinear decoding), Bangachev et al. (d = Θ(k log(n/k)) for maximal margin Θ(k^{-1/2})), and the existence and venues of Wang et al., Jiang et al., Dey et al., Li et al. and Clarkson et al. The three "unchecked from memory" entries (Donoho & Tanner 2005 PNAS 102(27):9446–9451; Bruckstein, Elad & Zibulevsky 2008 IEEE TIT 54(11):4813–4820; Donoho & Tanner 2009 JAMS 22(1):1–53) match the standard bibliographic data as far as I know.

## Weaknesses

- **The paper is defined against a document the reader cannot see.** The first page asks "how large can N be", but then spends most of its space on what "a previously posted analysis" got wrong. A workshop reader cannot judge the earlier claims, and "citation withheld for anonymous review" signals that the earlier analysis is the authors' own. That makes this partly an erratum. The standalone message (pooled vector = sparse measurement; the √d law only under absolute post-pooling noise; failures of trained heads are mostly goal-access and learning problems) should lead, with the earlier analysis demoted to a paragraph and Appendix D.
- **The contribution beyond prior work is thin.** All bounds are known (the paper says so). Prop. 1 is close to a tautology: a selector without the goal cannot beat the Bayes rate given the state. The empirical threshold fits essentially reproduce Donoho–Tanner and standard OMP and matched-filter scalings. The new material is (i) the measurements on one in-house toy agent, much of which is debugging specific to that code (ties, a zero goal term, a script-runner bug, a binder that creates one fixed file), and (ii) the conceptual separation. That separation is reasonable but not developed into anything predictive for other agents.
- **The relevance of the "known vocabulary" regime to object-centric RL is assumed, not argued.** Slot or object encoders produce continuous embeddings from an open set, not rows of a fixed codebook C known to the decoder. That is exactly the regime of Prop. 4 (unknown continuous objects treated as interference), which the paper dismisses as "not a bound on grounding". The interesting middle ground is a continuous object family with finite precision or noise, or a goal given as a noisy embedding, and it is not analysed. As written, the refutation of the earlier formula holds for the codebook model the authors chose, not necessarily for the setting the earlier analysis targeted.
- **The headline agent metric is degenerate (see Issue 3).**

## Numbered issues

### MAJOR

**M1 (p. 1–2, Abstract, Intro, Sec. 5): Reframe around a standalone question.**
The abstract's second sentence is about another paper's claim, and the reader cannot see that paper.
*Fix:* Open with the question and the answer. One clause can note that an earlier heuristic (state it in one line, with its formula) does not describe a limit of z. Move "what changes in the earlier analysis" entirely to Appendix D. If the earlier analysis is the authors' own, say so after de-anonymisation and treat it as a correction.

**M2 (Sec. 2–3, Prop. 2, Thm. 3, Sec. 5): Justify or scope the known-codebook model.**
The main conclusion ("not a ceiling on grounding over a known vocabulary, where the other objects are decodable") depends on the decoder knowing C, N and equal weights. The limitations sentence acknowledges this but does not discuss its consequence.
*Fix:* Either (a) add a result or experiment for an open or continuous object family: for example, a codebook unknown to the decoder but drawn from the same distribution, with the goal supplied as an embedding, under finite precision or small per-object noise. Or (b) restrict the title and abstract claims explicitly to the finite-vocabulary setting, and state where the earlier per-object formula (Prop. 4) *is* the relevant quantity. The superposition probe (App. C) already shows that it is relevant for a matched filter among N unknown candidates.

**M3 (Sec. 4.2, Fig. 1b, Table 4, Abstract): N50 at accuracy 0.5 is uninformative for the trained heads.**
With N same-category candidates, chance at N = 2 is already 0.5. An N50 of 1.4–2.2 is therefore "at or below chance from the first grid point". It is also a logistic extrapolation below the smallest N evaluated (N ∼ U{2,…,60}). OMP's N50 at d = 32, 64 (1.4, 1.9) falls in the same degenerate range, so the claim that "OMP doubles per doubling" holds only for d ≥ 128.
*Fix:* Report a chance-normalised accuracy, (acc − 1/N)/(1 − 1/N), and define the threshold on that, or report the N at which accuracy falls to, e.g., 2/N. Do not report thresholds outside the evaluated N range. State in the abstract that the explicit decoder also fails at d ≤ 64.

**M4 (Sec. 4.2, App. C data scaling): The "near chance" claim conflicts with the reported numbers.**
Pooled held-out top-1 for the slot head is 0.16–0.18 at d = 256. If N is uniform on 2…60, chance pooled over N is about 0.06. Table 4 also shows 0.06–0.07 at N = 30 against 1/N = 0.03.
*Fix:* Give the pooled chance baseline for the same evaluation distribution. Then either qualify "near chance" (e.g. "2–3× chance, far below OMP") or explain the discrepancy.

**M5 (Sec. 4.2 and 4.1, "learning problem" conclusions): The comparison is confounded by side information.**
OMP in the named world knows the full name dictionary, which names belong to the 40-name target pool versus the 600-name distractor pool, and N. The learned heads know none of this. The paper notes this confound for the synthetic MLP ("mixes side information with training budget") but not for the agent. Concluding that the head's shortfall is "not a property of z" is fair. Concluding that it is a learning problem (Prop. 17) is not established.
*Fix:* Add a learned decoder given the same side information (e.g. a head with access to the dictionary, or a learned unrolled or attention-over-dictionary decoder). Alternatively, soften the claim to "z supports more than the head extracts".

**M6 (p. 5, AI usage disclosure): Remove unfinished text and verify the bibliography before submission.**
The submitted PDF contains a bracketed "[TODO: author to confirm or rewrite this statement…]". It also says three references "have not been checked against their publishers". Separately, a bibliography entry carries the note "NeurIPS 2026 spotlight according to the first author's homepage".
*Fix:* Finish the disclosure in the author's own words. Check the three entries (they appear correct to me) and delete the "unchecked" sentence. Remove the homepage note and cite the venue. As a reviewer, an unresolved TODO in a submission is close to a desk-reject signal.

### MINOR

**m1 (Thm. 3, p. 2; Lemma 8, p. 8): State the probability model.**
Fano with H(S) = log C(M,N) requires S uniform on N-subsets, independent of C. The decoder must be allowed to know C (the proof uses I(S; z | C)), and the error is averaged over C, S and η. Add "S uniform on N-subsets, independent of C, η; Ŝ = Ŝ(z, C)" to the theorem statement.

**m2 (Sec. 3, p. 2, lines ~95–97; Prop. 16): Separate sufficient from necessary conditions.**
"ℓ1 recovery of all N-sparse vectors needs d ≳ N log(eM/N) (Candès & Tao; Donoho)" and "OMP needs d ≳ KN log M (Tropp & Gilbert)" cite sufficient conditions. Use "succeeds when", and add a separate citation if a necessity claim is intended. Prop. 16 is a collection of cited results with "sufficiently sparse" and "moderate constant K". Call it a "Fact" or "Summary of known results" rather than a Proposition.

**m3 (Remark 5, p. 7–8): Re-check the description of the earlier formula's error.**
The printed earlier expression, with (N−1)σ²/N in the denominator, tends to (d/2) log 2 only as σn → 0 *and* N → ∞ (for finite N it tends to (d/2) log(1 + N/(N−1))). Replacing σ² by σ²/N² in the numerator alone does not recover eq. (2) unless the denominator is (N−1)σ²/N². State precisely which terms were wrong.

**m4 (Sec. 4.1, line ~150): Name the cell behind "while the matched filter stops at 9.2".**
Fig. 1a (M = 256) shows 12.7 at d = 256. The 9.2 is the M = 64, d = 128 cell. Name the cell.

**m5 (Table 1 vs Table 2): Explain differing noiseless NNLS values.**
Table 1 gives 24.5 / 72.8 at d = 64 / 128, and Table 2 gives 23.8 / 73.2. Presumably these come from different set draws. Say so, or use one run.

**m6 (Sec. 2 vs App. A.2 vs App. C): Use one indexing convention for positions.**
Positions are indexed {0,…,N−1} in A.2 and {1,…,N} in App. C.

**m7 (Sec. 2): State the assumption behind "T1 implies T2".**
It assumes the canonical order is a known function of codebook indices and that the goal t is given as an index or identifiable embedding. In the original agent the order is by path name, which the encoder does not embed (App. D). That is itself a decisive reason the original slot head cannot work, and it deserves a sentence in the main text.

**m8 (Sec. 4.2, "Original environments"): Remove the internal jargon.**
"Effect model fires", "Variant A", "binder", "identity success", "planner level" and "33× episodes" (Fig. 1b legend; the text says 20 000 episodes) are internal jargon. Define each or remove it.

**m9 (Fig. 1b): Reconsider the dashed comparison line.**
The dashed "earlier formula" line is a set- or selection-capacity heuristic plotted against an N50 for a different task with chance 0.5 at N = 2. Either justify the comparison or drop the line.

**m10 (Sec. 4.1 "Learned decoders"): Add seeds for the longer-training result.**
The 12 000-step results are from one or two seeds while the headline uses them (Appendix D: "six times more training raises N⋆ from 6.8 to 11.5"). Add seeds or mark the result as single-seed in Appendix D.

**m11 (App. C, reproducibility): Explain why the earlier d-sweep is not reproduced.**
"No code or logs for that sweep survive". If the earlier analysis is the authors' own, this is a reproducibility problem for the record being corrected. Say whether the sweep was re-run with the present encoder, and why that would or would not reproduce it.

**m12 (References): Update or verify venue details.**
- Wang et al. (arXiv:2601.20844) appears to have a PMLR/ICML 2026 version; cite the venue.
- Garg et al. is correctly cited as COLT 2026, PMLR 336:5358–5376.
- Xu et al. (2019) is cited for the multiset {v} vs {v, v} point, which is fine. Aldridge et al. is cited only in the appendix.

**m13 (Anonymity): Remove identifying details.**
The AI disclosure's level of detail (named model family, "autonomous coding and research agents") and the homepage remark are not deanonymising by themselves. However, "citation withheld" for a third-party-looking analysis invites identification. Check the workshop's policy.

## Sentences that read as filler, generic or machine-patterned

The prose is not padded. If anything it is over-compressed: dense chains of numbers and undefined shorthand. The more noticeable tic is a repeated "X, not Y" closing construction, which reads as templated when it appears about a dozen times in 14 pages. Examples:

- "The bound concerns the task distribution and where the goal enters, not pooling" (p. 2)
- "either way it is not a property of z." (p. 4)
- "That world tests output parameterisation and goal access, not the capacity of z." (p. 13)
- "so Prop. 1 describes a mechanism there, not a measured cause." (p. 4)
- "the absolute post-pooling model is an assumption about a deployment channel, not a property of that agent." (p. 9)
- "This is a scaling argument, not a theorem." (p. 9)
- "Theorem 3 is an upper bound on the achievable N, not a prediction of it." (p. 8)
- "so they act as learned templates on each object, not as decoders of z." (p. 13)
- "The agent's collapse comes from the goal-blind argument head and its learning problem, not from the capacity of z" (p. 4)

Other sentences that are generic or carry little information:

- "Agents and world models often compress a scene into one state vector, such as the mean of per-object embeddings, and then choose an action and the object it acts on." (p. 1). Generic opener; it needs a concrete citation of such an architecture.
- "We rebuilt the theory and reran the agent; the formula does not describe a limit of the pooled vector." (p. 1). Fine as a sentence, but it frames the paper as a rebuttal.
- "None of the bounds is new …; what is new is the diagnosis, the correction (Sec. 5) and measurements on the same pooled vectors." (p. 2). "The correction" is vague.
- "Vision-language policies that encode the instructed target but act on a default object (Jiang et al., 2026) show the same gap between what a representation holds and what the policy uses." (p. 4). An analogy bolted on for recency; either connect it concretely or drop it.
- "Keeping a set of tokens instead of one vector is the usual remedy (Li et al., 2026; Dey et al., 2026)." (p. 4). Generic.
- "valid but conservative." (p. 10). Fragment.
- "The d behaviour is therefore real but confined to a noise model the agent does not have." (p. 3). Acceptable, but it repeats Remark 11 and line 133 almost verbatim.

## Scores

| Criterion | Score |
|---|---|
| Soundness | 6/10 (proofs correct; experimental conclusions about the agent partly confounded, M3–M5) |
| Presentation | 4/10 (dense, defined against an unseen paper, unresolved TODO, internal jargon) |
| Contribution | 4/10 (known bounds; new content is mostly a diagnosis of one in-house agent) |
| **Overall** | **5/10: borderline, lean reject in current form** |
| Confidence | 4/5 |

A reframed version would be a reasonable workshop paper. It should lead with the standalone claim, use a chance-normalised metric, add a side-information-matched learned decoder, and either scope the claims to known vocabularies or add a continuous-object experiment.
