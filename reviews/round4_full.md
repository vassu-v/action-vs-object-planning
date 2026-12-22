# Round 4 full review (Reviewer 1), F3ML @ ICLR 2027

Paper: "What Limits Naming an Object from a Mean-Pooled Agent State?" (`paper/main.tex`, `paper/appendix.tex`, `paper/main.pdf`, 18 pp.; main text ends on p. 4, AI disclosure on p. 5; PDF built 15:06, after the last .tex/table edits at 15:04, so it is current).

Evidence read: `paper/CLAIMS.md`, `paper/AUTHOR_NOTES.md`, `paper/tab_{main,named,perN}.tex`, `paper/figures/{gen_figures.py,extra_rows.json,fig_main.png}`, `experiments/fs/round3/{RESULTS.md,summary.json,ctl.py,logs/ctl*.jsonl}`, `experiments/synthetic/RESULTS.md`, `paper/references.bib`, `related/venue_rules.md`, `reviews/round3_{full,blind,second_opinion}.md`, `reviews/REVIEW_LOG.md`. I did not rerun experiments. I read the training-accuracy records (`ctltrain` rows) in the round-3 logs directly.

---

## 1. Summary

The paper asks what limits an agent whose state is the mean of N object embeddings from naming one object, defined as outputting its position in a canonical (lexicographic) order. Section 2 collects known limits (goal-blind Bayes cap, support-recovery thresholds that depend on M and the decoder, a √d Fano regime that needs absolute post-pooling noise), with proofs in App. A. The empirical core is a constructed "named" filesystem world (file names embedded as hashed Gaussians, a target name drawn per episode from 40 names disjoint from 600 distractors). Readouts are scored by pooled chance-corrected κ with 95% t-intervals over seeds.

New in round 4 (the round-3 controls):
- OMP (knows N) 0.159/0.366/0.603 and a learned set decoder + fixed rank step 0.140/0.260/0.364 at d = 128/256/512; the z-only set decoder (N inferred) 0.077/0.196/0.290. Slot heads stay at ≤ 0.09 (20k episodes).
- Width (slot head 512 vs 256) and 640-label set supervision change slot heads by ≤ 0.012.
- A learned rank head on top of the set decoder keeps 43–51% of κ; end to end falls to slot-head level; a rank head given the *true* name set and no z reaches only κ ≈ 0.35.
- Pointer heads, which score each object's own embedding, reach 0.43/0.68/0.86.

Headline: "The bottleneck is the position output; pointer heads, which score each object, avoid it."

## 2. Strengths

- **S1. The decisive controls were run and run cleanly.** Width-matched slot head, width-halved set decoder, auxiliary set loss on a shared trunk, two-stage / oracle-trained / end-to-end learned rank, and a rank head on the true set with no z. All share the training pool, step counts and evaluation worlds; 5 seeds at 20k. This is exactly what rounds 2–3 asked for, and it turns a confounded claim into a located one.
- **S2. Numbers trace to files and the tables are generated.** I checked all 45 cells of Table 1 and all 60 cells of Table 5 against `summary.json`, plus 30 further numbers (§8). Two small numerical errors and several wording issues; nothing that changes a conclusion.
- **S3. Honest statistics.** One "above chance" criterion stated up front, t-intervals over seeds, one-seed cells marked †, and the paper volunteers that two runs of the same set decoder disagree at d = 512 by more than either interval. That is rare and to the paper's credit.
- **S4. The pointer story is now correct.** "Constant learned query" replaces "goal-only", the first controlled world is described as testing only output parameterisation, and the main text gives the pointer numbers.
- **S5. The world-difficulty explanation is measured.** Name coherence equals iid Gaussian; contents act as per-object noise at SNR 1; names carry 7–21% of ‖z‖². The missing ablation is admitted.
- **S6. The rewrite reads better.** Framing is standalone, the preprint audit is in appendices C–D, no "X, not Y" tic, the abstract carries three numbers instead of ten, main text fits 4 pages.

## 3. Weaknesses (overview)

- **W1. The headline is broader than what was tested.** The controls show that an MLP *classifier over 62 position slots* fails to learn an *arbitrary* lexicographic order of 640 hashed names from 20k episodes. "The position output" in general is not tested: the order carries no information in the embeddings, and no structured (count-shaped) rank parameterisation was tried. (M1)
- **W2. Pointer heads are presented as a remedy for the same bottleneck, but they read per-object embeddings, not z.** The abstract and the Fig. 1a panel title blur this. (M2)
- **W3. Pooled κ hides that "the target is in z" holds only for small N.** At d = 256, OMP's κ(20) = 0.01. (M3)
- **W4. Submission blockers are unchanged:** F3ML's "primarily human-authored" rule and unverified references. (M4, author only)
- **W5. Contribution remains narrow:** known theory, one constructed world, one task family. Acceptable for a workshop if the claim is scoped.

---

## 4. Numbered issues

### MAJOR

**M1. "The bottleneck is the position output" overgeneralises what the controls isolate.**
*Where:* abstract last sentence; Sec. 1 ¶3 ("learning the rank step does"); Sec. 3.3 last paragraph ("z to the position is not [learnable], whether the rank step is learned end to end, in two stages or with set supervision"); Sec. 3.4 last sentence ("computing its position from z is the hard part").
*What the evidence shows* (`round3/summary.json`, `ctl.py`):
- The rank head is `mlp(640→256→256→62)` with cross-entropy over 62 slots. Given the true name set it reaches κ 0.356/0.340/0.340, and κ ≈ 0.1 at N = 60. Its final training CE is 0.005 (`ctltrain` info, d = 128 seed 0), so it fits the training set and fails to generalise. The target's position is a bilinear count, 1 + Σ_j x_j·[name_j < name_t], i.e. a 640 × 40 comparison table (~25k bits) that the hashed names do not encode. With 20k episodes the head sees each target name ~500 times.
- So the failure is at least partly sample complexity of memorising an arbitrary order through an unstructured classifier. It is not shown to be a property of position outputs as such, nor of reading pooled states. Round-3 blind M1(b) (a world where the order is a function of the embeddings) was not run.
- The two-stage learned rank is not "not learnable": 0.060/0.132/0.169 with CIs well above every slot head (e.g. [0.146, 0.192] vs ≤ 0.076 at d = 512). It loses about half, which is what the abstract says elsewhere.
- "Computing its position *from z* is the hard part" conflicts with the true-set result: computing the position is hard with or without z.
*Fix (text, AI-fixable):* scope the headline, e.g. "Learning the position in a canonical order that the embeddings do not encode is the bottleneck: a set decoder followed by a hand-coded rank step reads z well, and replacing that step with a learned rank classifier loses half or more of the accuracy, even from the true set." In Sec. 3.3 replace "is not [learnable] … in two stages" with "loses half or more of its accuracy when the rank step is learned (43–51% kept in two stages, slot-head level end to end)". In Sec. 3.4 write "learning its position in the name order is the hard part, with or without z".
*Fix (experiment, AI-fixable, minutes of CPU):* either (a) a structured count head on the true set, e.g. position = 1 + Σ_j x_j σ(W_{j,t}) trained by regression or by a CE over the induced count; if it reaches κ ≈ 1 from 20k episodes, the bottleneck is the unstructured classifier, not position outputs; or (b) a variant world in which the canonical order is a fixed function of the name embedding (sort by a fixed projection) and the slot head is retrained. Either result sharpens the claim; (b) is what makes it about pooled states. If neither is run, keep the scoped wording above and add "the order is arbitrary with respect to the embeddings" to Limitations.

**M2. Pointer heads are not readouts of z; the abstract and Fig. 1a present them as if they were.**
*Where:* abstract ("pointer heads, which score each object, avoid it"); Fig. 1a panel title "readouts of the same pooled z" (the pointer curve is in that panel); Sec. 3.4.
*Problem:* pointers score each of the N+2 present objects' own embeddings (App. B, "Pointer heads"); the constant-query pointer uses no z at all and still reaches 0.33/0.57/0.84, and the per-object scorer reaches 0.96–1.00 from d = 128 (Table 4). An agent whose argument network sees only z cannot use a pointer. Sec. 3.1 says "so they see more than z", but the abstract and the figure title do not. The practical conclusion, "give the argument head per-object access", is fine and worth stating, but it is a change of input as well as of output, so the pointer result cannot by itself attribute the gap to the output format.
*Fix (AI-fixable):* abstract: "pointer heads, which also see each object's embedding, avoid it". Retitle Fig. 1a ("readouts of z; pointer for reference") or move the pointer to its own marker style with a legend note "sees objects". In Sec. 3.4 add one sentence: the pointer changes both the input and the output, so it shows the task is easy with per-object access, not which change matters. Round-3 blind M3 (when a pooled-only argument readout is a real constraint: memory bottleneck, communication channel, retrieval vector) is still not addressed; one sentence in Sec. 4 would do.

**M3. "The target is in z" holds only for small N; pooled κ hides this.**
*Where:* abstract ("recover the target's position well above chance"); Sec. 3.2 title and first paragraph.
*Evidence* (Table 5, `summary.json` cells): OMP κ(N) at d = 256 is 1.00/1.00/0.47/0.01/0.00 for N = 2/4/10/20/60, and at d = 512 1.00/1.00/1.00/0.50/0.00. The set decoder is at 0.07 (d = 256) and 0.13 (d = 512) at N = 20. Pooled κ averages a 13-point grid of which 8 points are N ≥ 15, where every z-readout is near chance at d ≤ 256. OMP's κ = 0.5 points (4.8/9.8/20.0) appear only in App. D.
*Fix (AI-fixable):* one clause in the abstract and Sec. 3.2: "…well above chance for up to about 5, 10 and 20 objects at d = 128, 256 and 512 (OMP's κ = 0.5 points)". This also answers the title more directly than pooled κ does.

**M4. Submission blockers (carried over; author only).**
*Where:* AI usage disclosure (p. 5); `references.bib` lines 330, 650, 662, 673.
- The disclosure accurately says AI agents drafted the proofs, wrote and ran all experiments and drafted the manuscript. F3ML requires "primarily human-authored" (`related/venue_rules.md`). Unchanged since round 2.
- Four entries remain marked UNVERIFIED (`wainwright2009info` journal fields; `donoho2005nonneg`, `bruckstein2008uniqueness`, `donoho2009counting` "from memory"), and `bangachev2026dimensionality` / `wang2026r2k` are still cited as arXiv although the round-3 blind reviewer found NeurIPS 2026 and ICML 2026 / PMLR v306 versions.
*Fix:* see §6 (human-only list). Rewording the disclosure without the rewrite would be misrepresentation.

### MINOR

**m1. Abstract: "keeps under half of its accuracy"** is false at d = 256: 0.1316/0.2597 = 50.7% (`summary.json`). Sec. 3.3 correctly says 43–51%. Write "about half" or "43–51%". Also it is κ, not accuracy.

**m2. Fig. 1a plots a different run from the text it illustrates.** Sec. 3.2 says the set decoder "reaches 0.36 (Fig. 1a)", but Fig. 1a plots the [r2] run (0.401 at d = 512; `gen_figures.py` l.139–140); the N-inferred curve is likewise [r2] (0.300), not the 0.29 quoted. The caption mentions "an earlier run", but a reader reading 0.36 in the text sees ≈ 0.40 in the figure. Either plot [r3] at d ≥ 128 (with [r2] only at d ≤ 64, marked) or quote the plotted values in the sentence that cites the figure.

**m3. Budget qualifiers.** Abstract "Slot heads … stay at or below 0.09" and Sec. 3.2 "three to five times every slot head" hold at 20k episodes only. 100k slot heads reach 0.084–0.123 (one seed, `summary.json` b100k rows; r1 100k 0.087/0.098 at d = 256), and 0.196/0.098 = 2.0×. Add "at 20 000 episodes".

**m4. The above-chance criterion is applied by rounding.** OMP at d = 64 has lower bound 0.0001 (`summary.json`), which by the stated rule excludes 0. App. B prints "[0.000, 0.033]" and lists "four" intervals that exclude 0 at d ≤ 64; with OMP it is five. Sec. 3.2 lists only "the set decoders at d = 64" and omits the goal-conditioned slot head (0.021 [0.010, 0.032]). Either state OMP's interval as excluding 0 and justify the d ≤ 64 abstention on effect size (κ ≤ 0.073; OMP 0.017), or adopt an explicit practical threshold. The appendix and AUTHOR_NOTES justification "OMP's interval touches 0" is not literally true.

**m5. Rank heads and N.** App. B says rank heads "are not given the name order or N"; Sec. 3.1 says every position output is restricted to the N document slots, so N reaches them through the output mask (as `RESULTS.md` states). Write "N enters only through the output mask".

**m6. Mask effect numbers.** App. B: re-scoring changes slot heads by ≤ 0.003 ✓ for slot256/512, but the aux heads move by up to 0.0046 (h256, d = 128) and e2e by 0.011. "For the two-stage rank head the N-slot mask adds 0.015 to 0.021": at d = 128 it adds 0.0126 (0.0605 vs 0.0479). Write 0.013–0.021 (the error is inherited from `round3/RESULTS.md` §D).

**m7. Content noise vs "the agent adds no noise".** Sec. 2 says noise added before pooling removes the √d regime and that the agent adds no noise; Sec. 3.5 says contents "act as noise added after pooling with σ_n/σ = 1/√N". Both are true, but read together they look contradictory. Say: contents are per-object (pre-pooling) noise with SNR 1 relative to the names, which matches the synthetic post-pooling convention at σ_n/σ = 1/√N; it lowers the level of recovery and does not create a √d regime.

**m8. "Training seeds" for OMP.** Abstract ("five training seeds") and Table 1 caption apply "training seeds" to OMP, which is not trained; for OMP the seed selects the evaluation worlds. One clause in "Statistics" (round-3 blind M5 asked this).

**m9. Pointer appendix wording.** "no lower at d = 512": the constant query is 0.837 vs 0.856, i.e. 0.019 lower but within the intervals. Write "within 0.02".

**m10. Fig. 1b caption.** "all but the fixed rank step output the position" is unclear: the fixed rank step also outputs a position. Intended meaning: "all but the fixed rank step *learn* the position".

**m11. Synthetic appendix nit.** "The SNR at the Fano limit is below 1 only in the σ_n/σ = 0.3 row (1.0, 0.65, 0.43)": 1.0 is not below 1. Write "at most 1".

**m12. Sec. 3.3 h256 set decoder cost "at most 0.054"**: 0.3643 − 0.3096 = 0.0547 → 0.055 when computed from unrounded values (cf. round-3 m2). Trivial, but CLAIMS.md computes from rounded values.

**m13. Abstract density, still a little telegraphic.** "Known limits on this (…) do not explain why trained heads fail" and "The bottleneck is the position output" are the kind of compressed sentences the round-3 blind reviewer flagged. This should be handled in the author's rewrite (M4), not by another agent pass.

**m14. Anonymity.** App. D still says "No code or logs for this sweep are in the public repository", and App. B describes the preprint's agent in detail. This is permitted third-person self-citation, but a reviewer may infer authorship. Keep the code link out; consider an anonymous mirror (AUTHOR_NOTES already says this).

---

## 5. Round-3 MAJOR items: resolved or not

| Round-3 item | Status | Evidence / residual |
|---|---|---|
| Full M1: human-authorship rule; unverified bib | **Not resolved** | Disclosure unchanged in substance; 4 UNVERIFIED entries, 2 venue updates pending (M4 here). Author only. |
| Full M2: main claim stronger than set-decoder control; supervision, width, rank step, N to slot heads, causal attribution | **Resolved (experiment); wording partly** | All requested controls run: width (A), aux set loss (C), oracle true-set rank head and learned rank (B), slot-head mask stated and unified (D), z-only DPI readouts in main text, 100k N-inferred row in Table 4. Residual: headline generalises beyond "arbitrary order + unstructured classifier" (M1 here). |
| Full M3: d ≥ 128 boundary, two standards for "above chance" | **Mostly resolved** | One criterion, stated; "no claim for d ≤ 64"; t-intervals; d ≥ 128 slopes. Residual: OMP's d = 64 interval is reported by rounding (m4). |
| Full M4: pointer results mis-described, missing in main text | **Resolved** | "Constant learned query", correct numbers (0.331 vs 0.434; 0.570 vs 0.675), Sec. 3.4 in main text, first world "tests only the output parameterisation". Residual: pointer presented as a readout of z in abstract and Fig. 1a (M2 here). |
| Blind M1: learnability gap confounded with rank step / side info | **Mostly resolved** | Controls (a) learned rank and (c) width-matched run; claim restated as output format. Control (b) order-as-function-of-embedding not run (M1 here). |
| Blind M2: closest prior conclusion (Wang et al.) not discussed | **Resolved** | Intro ¶2 and Sec. 4 position against Wang, Bangachev, Weller, Garg. |
| Blind M3: relevance to object-centric RL; when is a pooled readout forced | **Partly resolved** | Pointer moved to main text as positive control; no sentence on when a pooled-only argument readout is a real constraint (M2 here). |
| Blind M4: framing centred on the preprint | **Resolved** | One sentence in the intro; audit in App. B–D. |
| Blind M5: statistics too thin | **Mostly resolved** | t-intervals, n per row, † for one-seed cells, replicate discrepancy disclosed. Residual: "training seeds" for OMP (m8); 100k arms one seed; 3-seed reference rows. |
| Blind M6: filesystem world harder than synthetic, unexplained | **Partly resolved** | Coherence, energy shares and effective noise measured and reported (Sec. 3.5, App. B). Contents-free / centred-metadata ablation not run (stated). |
| Second opinion: say "output parameterisation", not "learnability" | **Resolved** | Abstract and Sec. 3.3 now say position output; residual over-breadth in M1. |
| Second opinion: width-matched slot head | **Resolved** | Slot h512 vs h256: Δ ≤ 0.012. |
| Second opinion: soften "all readouts near chance for d ≤ 64" | **Resolved** | "We make no claim for d ≤ 64"; above-chance cells listed. |
| Second opinion: 2-page track preferred | **Not taken** | Author's call (AUTHOR_NOTES §3). |

---

## 6. Who can fix what

**An AI rewrite / agent run can fix:**
- M1 text scoping; M1 cheap experiment (structured count rank head on true sets, or order-by-projection world), minutes of CPU each.
- M2 abstract clause, Fig. 1a title/marker, one sentence on when pooled-only readouts are forced.
- M3 per-N scope clause in abstract and Sec. 3.2.
- m1–m12 (all wording or number fixes; m2 needs a figure regeneration; m6 also needs `round3/RESULTS.md` corrected).
- Optional: contents-free ablation (blind M6), more seeds on the 100k arms and the 3-seed reference rows, extending [r3] to d = 32, 64 so Fig. 1a can use one run.
- Re-attempting the bibliography lookups (publisher pages) to narrow what the author must check.

**Only the human author can fix:**
- M4: rewriting the paper in their own words, re-deriving Prop. 1, Prop. 2 and Thm. 3, rerunning one experiment end to end, and then writing a truthful disclosure. Until then the paper does not meet F3ML's rule, whatever its score.
- Hand-checking the four UNVERIFIED references and the two venue updates against publisher pages (venue rules put this on the author).
- Choosing the track (2-page short vs 4-page regular), deciding on an anonymous code link, and stating the relationship to the preprint after de-anonymisation.
- m13 (prose voice) is best left to the author's rewrite.

---

## 7. Headline check against `experiments/fs/round3/RESULTS.md`

`RESULTS.md` concludes: "z → name set is learnable; z → sorted-slot index is not, at these budgets, whether the rank is learned end to end, in two stages, or with set supervision on a shared trunk. The set decoder's advantage depends on the hand-coded rank step (order + N)." It also says that part of the loss is the rank function itself (κ ≈ 0.35 from the true set) and the rest is composing a learned rank with a noisy decoded set.

The paper's headline, "The bottleneck is the position output; pointer heads, which score each object, avoid it", is **consistent with RESULTS.md but broader than it**:
- RESULTS says "sorted-slot index"; the paper says "position output". The evidence covers an MLP classifier learning an arbitrary lexicographic order, not position outputs generally (M1).
- RESULTS' "not learnable … in two stages" is itself too strong given two-stage 0.169 [0.146, 0.192] at d = 512; the paper inherited it (M1).
- "Pointer heads avoid it" is true as stated, but pointers also get per-object inputs (M2).
- Supported without qualification: width and set supervision do not explain the gap (Δ ≤ 0.012), the set decoder's advantage depends on the hand-coded rank step, and the z-only set decoder is 3–5× every 20k slot head at d ≥ 256.

## 8. Verification log (round-3 numbers emphasised)

Sources: `SJ` = `experiments/fs/round3/summary.json`; `TR` = `ctltrain` rows in `round3/logs/ctl*.jsonl`; `X` = `paper/figures/extra_rows.json`; `COH` = `round3/coherence.txt` (via `RESULTS.md`); `S` = `experiments/synthetic/RESULTS.md`.

| # | Paper value (location) | Source value | OK? |
|---|---|---|---|
| 1 | OMP 0.60 at d=512 (abstract) | SJ 0.6030 | ✓ |
| 2 | Set dec. + fixed rank 0.36 at d=512 (abstract, 3.2) | SJ [r3] 0.3643 | ✓ (Fig. 1a shows [r2] 0.401: m2) |
| 3 | Slot heads ≤ 0.09 (abstract) | SJ 20k max 0.0877 (goal-cond. [r1], d=512); 100k up to 0.123 | ✓ at 20k (m3) |
| 4 | Learned rank keeps "under half" (abstract) | SJ 0.432 / 0.507 / 0.464 | ✗ (m1) |
| 5 | 43–51% kept (3.3) | same | ✓ |
| 6 | N inferred 0.20 / 0.29 (3.2) | SJ 0.1964 / 0.2903 | ✓ |
| 7 | "three to five times every slot head" (3.2) | 20k: 3.2–5.6×; with 100k slot heads 2.0× | ✓ at 20k (m3) |
| 8 | d=128: 0.077 vs at most 0.042 (3.2) | SJ 0.0768 vs 0.0415 | ✓ |
| 9 | Below d=128 κ ≤ 0.073 (3.2) | SJ max 0.0733 (100k [r2], d=64) | ✓ |
| 10 | Width: slot h512 vs h256 Δ ≤ 0.012 (3.3) | SJ −0.008, −0.006, +0.012 | ✓ |
| 11 | Set h256 costs ≤ 0.054 (3.3) | 0.0046, 0.0237, 0.0547 | ✓ (rounding, m12) |
| 12 | Set h256 4–6× slot heads (3.3) | 5.9, 3.9, 4.6 | ✓ |
| 13 | Aux set loss Δ ≤ 0.012 (3.3) | SJ max \|Δ\| 0.0120 | ✓ |
| 14 | End to end 0.034/0.059/0.071 (Table 1) | SJ 0.0336/0.0592/0.0708 | ✓ |
| 15 | Rank head on true set ≈ 0.35; ≈ 0.1 at N=60 (3.3) | SJ 0.356/0.340/0.340; κ(60) 0.08/0.11/0.13 | ✓ |
| 16 | Slot h512 fits training almost perfectly at d=128 (3.3) | TR train_acc slot512 0.999–1.000, 5/5 seeds | ✓ |
| 17 | 100k: slot heads ≤ 0.12, order unchanged (3.3) | SJ 0.084/0.109 (slot), 0.098/0.123 (aux), 0.316/0.464 (fixed), 0.191/0.286 (two-stage) | ✓ |
| 18 | Pointer z-query 0.43/0.68/0.86 (3.4) | SJ ptr_p 0.4338/0.6749/0.8562 | ✓ |
| 19 | z-query adds ≈ 0.1 at d=128, 256 (3.4) | 0.102, 0.104 | ✓ |
| 20 | z vs z+const within 0.02 (App. B) | max 0.014 | ✓ |
| 21 | Constant "no lower" at d=512 (App. B) | 0.837 vs 0.856 | ~ (m9) |
| 22 | Table 1, all 45 cells incl. ± half-widths and slopes | SJ rows and slopes | ✓ all |
| 23 | Table 5, all 60 per-N cells | SJ `cells` | ✓ all |
| 24 | OMP d=64 interval [0.000, 0.033] (App. B) | SJ lo 0.0001 | ✗ criterion (m4) |
| 25 | "Four" intervals exclude 0 at d ≤ 64 (App. B) | five incl. OMP d=64 | ✗ (m4) |
| 26 | 600-episode slot head 0.024 / 0.031, above chance (App. B) | X 0.0235 [0.003, 0.044], 0.0307 [0.012, 0.050] | ✓ |
| 27 | Replicates [r2] 0.401 vs [r3] 0.364 disagree (3.1, App. B) | SJ [0.389, 0.413] vs [0.347, 0.382] | ✓ |
| 28 | Mask: slot heads ≤ 0.003; two-stage +0.015–0.021 (App. B) | slot ≤ 0.003 ✓; aux 0.0046; two-stage 0.0126/0.0208/0.0151 | ✗ minor (m6) |
| 29 | OMP κ=0.5 points 4.8/9.8/20.0; ×4.2 vs ×2.9 (App. D) | X 4.79/9.79/20.00; 4.18; 62.83/21.77 = 2.89 | ✓ |
| 30 | Name coherence 0.0499 vs 0.0498 at d=256 (3.5, App. B) | COH | ✓ |
| 31 | σ_n/σ measured 0.70/0.31/0.13; beyond 0.3 for N ≤ 11 | COH; 1/√11 = 0.302 | ✓ |
| 32 | Names 7–21% of ‖z‖² (3.5) | COH 0.07–0.21 | ✓ |
| 33 | NNLS N* = 24.5 at d=64, M=256 (3.5) | Table 6 / S | ✓ |
| 34 | NNLS 2.1–2.2 below Fano at σ_n/σ=0.3; 2.1–4.0 overall (App. A2) | S: 11/5.3, 17/7.6, 26/11.6; 77/19.3 | ✓ |
| 35 | Donoho–Tanner ratio 1.17 (1.09–1.28), 6 cells (App. A2) | S l.137–139 | ✓ |
| 36 | Round-3 compute ≈ 1 h 10 min wall, ≈ 3 CPU-h (App. B) | `.out`: 15 runs of 579–761 s + 100k ≈ 1870 s | ✓ |

Build: 18 pages, main text ends on p. 4, no undefined references, two harmless float-placement warnings. PDF metadata has no author field.

## 9. Scores

| | Score | Comment |
|---|---|---|
| Soundness (1–4) | **3** | Theory correct; the round-3 controls are well designed and support "width and labels do not explain the gap; a learned rank step loses half or more". The headline generalises past an arbitrary order and an unstructured classifier (M1), and pooled κ hides the small-N scope (M3). |
| Presentation (1–4) | **3** | Clear structure, generated tables, honest statistics. Figure/text run mismatch (m2), pointer presented as a z-readout (M2), a handful of small number and wording slips. |
| Contribution (1–4) | **2** | Known bounds plus a carefully controlled measurement in one constructed world. Useful workshop material; narrow. |
| **Overall (1–10)** | **6** | Weak accept for a workshop on the science, up from a contested 6/4 in round 3 because the confound is now controlled. Would be 7 with M1's scoping plus one of its cheap experiments and M2–M3 fixed. M4 is a precondition for submitting to F3ML at all, independent of the score. |
| Confidence (1–5) | **4** | Checked 36 items plus every cell of Tables 1 and 5 against `summary.json` and the training logs; read `ctl.py`; did not rerun. |
