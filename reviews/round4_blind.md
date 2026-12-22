# Review: "What Limits Naming an Object from a Mean-Pooled Agent State?" (F3ML workshop, ICLR 2027)

## Summary

The paper asks why trained heads fail to output the position of a target object, in a fixed canonical order, from the mean of N object embeddings. It reviews known limits: a Bayes cap for goal-blind selectors, support-recovery thresholds, and a sqrt(d) Fano regime that needs absolute noise added after pooling. It argues that none of these explains the failure of trained heads. The test bed is a constructed filesystem world. Each file vector sums hashed Gaussian codes of content, metadata and path name. The target is the single present name from a 40-name pool, and the order is lexicographic by name. In this world:

- OMP over the known dictionary, and a learned 640-way set decoder followed by a hand-coded rank step, recover the position well above chance from d = 256 (pooled kappa 0.60 and 0.36 at d = 512).
- Slot heads that map z directly to a position stay at or below about 0.09.
- Three controls address width, the 640-label set loss, and a learned rank head (two-stage, end-to-end, and on the true set without z). Their reading is that learning the rank step is the bottleneck.
- Pointer heads, which score per-object embeddings, do well.

Appendices restate known sparse-recovery results with proofs, give synthetic codebook experiments, and include a long reproduction and critique of an earlier preprint (Gupta, 2026).

## Strengths

- Each "bottleneck" claim has a control aimed at it, and the controls are well chosen: width doubling, an auxiliary set loss on a shared trunk, a fixed versus learned rank step, and a rank head on the true set. The decomposition z -> set (learnable) versus set -> position (hard) is clean and useful.
- Using a readout that sees only z plus world constants as a lower bound on Bayes accuracy (Remark 15) is the right logic for "the information is in z".
- The statistics are unusually honest. The training seed is the unit; t-intervals are labelled approximate; a replicate disagreement beyond the intervals is disclosed ([r2] vs [r3] at d = 512); limitations and missing ablations are stated outright.
- The synthetic appendix is careful: cluster bootstrap over codebooks, an exact-LP cross-check of the penalised NNLS, a centring analysis for hash codebooks, and Fano and ML-union-bound reference values next to the measured thresholds.
- The citations I checked say what the paper says they say: Wang et al. (2026) attribute limits to learnability; Bangachev et al. (2026) give d = Theta(k log(n/k)) at margin Theta(k^-1/2); Garg et al. (COLT 2026) give a roughly k^2-for-linear versus k log(m/k)-for-nonlinear gap; Weller et al. (ICLR 2026) and Clarkson et al. (JAIR) exist as cited.

## Weaknesses (overview)

The empirical core is sound, but it answers a narrower question than the title asks. "Learning the rank step is hard" looks like a property of the chosen output (a lexicographic rank over hash-coded names that carry no order information, predicted by an MLP with a softmax over 62 slots) and of the training budget. It does not look like a property of mean pooling: the rank head fails even with the true set and no z. The obvious learning-to-rank control, a structured comparison- or count-based rank head, is missing, so "the position output is the bottleneck" cannot be told apart from "this head architecture is a poor inductive bias for counting". The practical conclusion, to use pointer heads, is already standard in object-centric RL and is not connected to that literature. Much of the length is known theory and a critique of one non-peer-reviewed preprint.

## Issues

### MAJOR

1. **The bottleneck may be the head's inductive bias, not the position output (Sec. 3.3, Table 1).** Given the true set indicator, the target's rank is 1 + sum_j x_j [name_j <lex target]. That is a bilinear function of the set indicator and the target identity, and a counting or pairwise-comparison head (RankNet-style, or Deep Sets over present names with a learned "precedes" score) represents it exactly. A plain MLP with softmax cross-entropy reaches only kappa about 0.35 on it. That shows this parameterisation is sample-inefficient for counting, not that "z to position is not learnable". The 100k-episode run supports a budget reading: the two-stage rank head goes from 0.169 to 0.286 at d = 512 (Table 4). *Fix:* (a) add a structured rank head: pairwise learned comparator plus sum, or ordinal regression on the count. (b) Add a rank-head learning curve on the true set (600/20k/100k/500k). (c) Add an order-informative control, where the canonical order is a function of the embeddings (e.g., sort by a fixed projection) or names carry an order-preserving code. If slot heads then succeed, the claim becomes precise: "arbitrary orders over unstructured identifiers are what fail". If (a) succeeds, revise the abstract's last sentence.

2. **The scope does not match the title and the first page.** The title and introduction frame the question as a limit of naming from a *mean-pooled* state. But the decisive control (rank head on the true set, no z) removes pooling entirely and still fails. Nothing in Sec. 3.3 depends on mean pooling: a slot head on any set encoding (sum, attention-pooled, or the true indicator) would face the same rank step. *Fix:* reframe as "learning canonical-order position outputs over unordered identifiers", or add the same slot-head experiment with a non-mean-pooled set encoder, to show whether pooling matters at all.

3. **The task is not goal-conditioned selection in the usual sense (Secs. 1 and 3.1).** The target is the unique present member of a fixed 40-name pool, so its identity is a function of S, and Prop. 1 is never binding. "A target that changes per episode" overstates goal dependence. The goal-conditioned slot head (given the target's path vector) barely differs from the goal-blind one. The constant-query pointer reaching 0.84 confirms that a fixed template finds the target. *Fix:* state on page 1 that the target is marked by pool membership, not by an external instruction. Better, add a variant where several target-pool names are present and the goal picks one, which is the agent-relevant case.

4. **The pointer comparison does not test what the paper says about pooling (Sec. 3.4).** Pointer heads see per-object embeddings, which is more than z (acknowledged), and the target is template-separable, so "pointer heads avoid the bottleneck" is close to true by construction. It is also standard practice: pointer networks (Vinyals et al., 2015) and pointer-style action heads over entities in AlphaStar and entity-based RL policies. None of this is cited. *Fix:* cite and position against pointer networks and object-centric/entity-based action selection (e.g., relational/entity RL, slot-based agents). Present 3.4 as a sanity check, not a finding.

5. **The contribution is small next to the length.** Section 2 and Appendix A (about 4 pages) restate known results. Appendix A's own first sentence says all of them are known, and Prop. 1 and Remark 15 hold by definition. Apart from Remark 15, none is used in the experimental argument. Appendices C.2 and D plus Table 7 (about 4 pages) reproduce and critique one Research Square preprint, including a debugging account of its script runner. Workshop readers will find the delta to be one constructed world plus one controlled decomposition. *Fix:* shrink Sec. 2 to one paragraph plus Remark 15, move most of App. A to citations, and cut App. C.2/D/Table 7 to a short paragraph or a separate note. Use the space for issue 1's controls.

6. **The "harder than synthetic" explanation is unablated (Sec. 3.5, App. C).** The paper attributes OMP's weak d = 64 to 128 performance to file contents acting as post-pooling noise and to metadata dominating the energy. It then says "We did not run an ablation without contents" (and none with centred metadata). Both are cheap with the existing pipeline, and they decide whether the d = 128 boundary means anything. *Fix:* run both, or drop the causal language ("reflects how this world was built").

### MINOR

7. **The abstract contradicts the body.** "With a learned rank step the set decoder keeps under half of its accuracy." Sec. 3.3 says 43 to 51%, and 0.132/0.260 = 0.51 at d = 256. *Fix:* "about half".
8. **"Five training seeds" is applied to OMP (abstract, Table 1)**, which is not trained. *Fix:* say "five world/evaluation seeds" for the explicit decoders.
9. **Inconsistent thresholds.** The abstract says "from d = 256"; Sec. 3.2 says OMP is "clearly above chance from d = 128". At d = 128 the N-inferred set decoder (0.077 ± 0.022) and the goal-conditioned slot head (0.042 ± 0.021) have overlapping intervals, so "modest margin" is not established for the z-only readout. *Fix:* state the d = 128 claim for the N-given variant only, or call it inconclusive.
10. **"Slot heads stay at or below 0.09" (abstract)** holds at 20k episodes only. At 100k, Table 4 has 0.098, 0.109 and 0.123. *Fix:* qualify by budget.
11. **Fig. 1a mixes runs.** [r2] (3 seeds) is used for the set decoder and [r3] elsewhere, while App. C shows that the runs disagree beyond the intervals. *Fix:* use one run, or plot both.
12. **Internal provenance labels ([r1]/[r2]/[r3], "round-3 controls", "first-step dumps", "Recomputed OMP matches the logged OMP on 520 of 520 episodes")** read like a lab notebook. *Fix:* replace with descriptive names; move provenance to the release.
13. **Talhi et al. (2026) is cited as also locating "a bottleneck of sum and mean pooling in the readout" (Sec. 4).** Their "readout" *is* the linear pooling, and their bottleneck is symmetry-aware expressivity. Here the failure is a learned post-pooling head. *Fix:* state the difference.
14. **Missing learning-to-rank and differentiable-sorting work** (e.g., RankNet/ListNet, NeuralSort, Sinkhorn/soft sorting), which is directly relevant to "learning the rank step". Also missing: learnability-of-sorting results for MLPs.
15. **Pooled kappa averages a 13-point N grid skewed toward small N, while training uses N ~ U{2..60}.** *Fix:* say why, or also report a uniform-N average.
16. **Pointer heads train on 3000 episodes, everything else on 20 000.** This works against the pointer, but it complicates Table 1. *Fix:* add a 20k pointer row, or note the asymmetry in the table header (it is in the caption, not the table).
17. **Remark 17 and Table 7 point out an algebraic error in the cited preprint.** This is fine, but for a double-blind venue a full appendix devoted to one prior preprint invites authorship inference. *Fix:* condense.

## Weak or machine-sounding sentences

The prose is dense and mostly concrete, not padded. The problem is the opposite: telegraphic compression and aphorisms that stand in for argument.

- Abstract: "Known limits on this (a cap for goal-blind selectors, support-recovery thresholds, a √d law under noise added after pooling) do not explain why trained heads fail." The parenthetical list is unparseable for a newcomer, and the sentence sets up a straw man, since no one expected these bounds to explain optimisation failures.
- "Set-function architectures pool per-element embeddings by a sum or a mean (Zaheer et al., 2017), and some agents form their state the same way." "Some agents" is vague and uncited.
- "We give a concrete instance, with controls that locate which part of the learning fails." Generic.
- "Telling the target apart is easy here; computing its position from z is the hard part." Aphoristic, and "from z" is misleading given major issue 2.
- "Wider heads memorise more and generalise no better." Slogan-like.
- "The boundary at d = 128 therefore reflects how this world was built." This is causal without the ablation.
- "So z to the set of names is learnable at these budgets, and z to the position is not, whether the rank step is learned end to end, in two stages or with set supervision." Overgeneralises from one head architecture.
- "The bottleneck is the position output; pointer heads, which score each object, avoid it." The headline claim is stated more strongly than the controls support.
- "presumably by matching the specific target name present": speculation presented as an explanation.

The AI-usage disclosure is appropriate. Several passages (round labels, exhaustive provenance counts, debugging narratives in C.2) read like accumulated agent logs rather than a curated paper.

## Scores

- Soundness: 3/5. The measurements and controls are careful, but the headline interpretation outruns them (issues 1 to 3).
- Presentation: 2.5/5. Page 1 is clear but over-compressed; the appendices are bloated and notebook-like.
- Contribution: 2/5. One constructed world, a narrow decomposition, and a conclusion (use pointer heads) that is already practice.
- Overall: 4/10 (weak reject). I would move to 6 if a structured rank head and an order-informative control were added and the paper were reframed around learning canonical-order outputs rather than mean pooling.
- Confidence: 4/5.
