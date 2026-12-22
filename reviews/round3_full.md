# Round 3 full review (Reviewer 1), F3ML @ ICLR 2027

Paper: "What Limits Naming an Object from a Mean-Pooled Agent State?" (`paper/main.tex`, `paper/appendix.tex`, `paper/main.pdf`, 15 pp.; main text ends on p. 4, AI disclosure on p. 5).
Evidence read: `paper/CLAIMS.md`, `paper/AUTHOR_NOTES.md`, `experiments/fs/round2/{RESULTS.md,n50.csv,slopes.csv,summary.csv}`, `experiments/fs/RESULTS.md`, `experiments/fs/results/r3_named.md`, `experiments/fs/fsexp/r3.py`, `Core/training.py` (FileArgNet), `experiments/synthetic/RESULTS.md` and `results/fits.csv`, `paper/figures/gen_figures.py` and the rendered figures, `related/venue_rules.md`, `reviews/round2_*.md`, `reviews/REVIEW_LOG.md`. I did not rerun experiments.

---

## 1. Summary

The paper asks what limits naming one of N objects from their mean-pooled embedding z ∈ R^d. It separates three limits, all from prior work, with short proofs in Appendix A:

1. a Bayes-rate cap for selectors that never see the goal (Prop. 1);
2. support-recovery thresholds over a known vocabulary, which depend on M and on the decoder, plus a √d Fano regime only under absolute noise added after pooling (Prop. 2, Thm. 3, Fact, Prop. ML);
3. learnability: what a trained head extracts compared with the Bayes accuracy of z (Prop. DPI).

The main empirical claim (Sec. 4.1, Fig. 1a) comes from a "named" filesystem world, where file names are embedded and the target changes per episode. Readouts are scored by chance-corrected accuracy κ pooled over N = 2..60:

- OMP reaches κ = 0.155 / 0.369 / 0.597 at d = 128 / 256 / 512.
- A learned set decoder (z → present names) followed by a fixed rank step reaches 0.125 / 0.254 / 0.401 with 20k episodes.
- Slot heads trained on the same episodes stay at κ ≤ 0.10.
- The paper concludes that "for d ≥ 128 the gap is one of learnability".

Secondary results: synthetic decoder thresholds that replicate Kleyko et al.'s decoder dependence, and a diagnosis of the original agent (goal term 0 at step 1 in 140/140 cases, 91/140 first steps decided by ties). Appendix D compares the results with Gupta (2026).

## 2. Strengths

- **S1. The round-2 control was run, and it is the right control.** A learned set decoder was trained on the same training pool, the same budgets (600 / 20k / 100k episodes, same step counts and batch size) and the same evaluation worlds as the slot heads, alongside OMP without N. OMP was recomputed and matched the logged OMP on 520/520 episodes. The result changes the paper's story in an informative way: most of the slot heads' deficit is not decoding z.
- **S2. The metric problem is fixed.** κ with "<2" for below-grid points, a chance line, pooled chance stated (0.114) and raw top-1 ratios (1.4–1.7×) replace the degenerate N50 ≈ 2.
- **S3. The framing is much better.** The paper now opens with the question, cites the earlier analysis in the third person, and moves the correction to an appendix. The "X, not Y" tic is gone: I found no instance of ", not" in either .tex file.
- **S4. Numbers trace to files.** CLAIMS.md maps nearly every number to a file. I spot-checked 30 numbers (§7). Three are misattributed or misrounded, and none changes a conclusion.
- **S5. The theory is unchanged and still correct**, with the round-2 minor fixes applied: the prior on S in Thm. 3, the "agrees up to constants" wording for Fano vs ML, the exact σ_n → 0 limit in Remark `rem:gauss`, and Prop. 1 called elementary.
- **S6. Limitations are candid.** The width confound, the one-seed 100k/d = 512 cell, the tuned OMP stopping constant, the script-runner bug and the unmeasured task frequencies are all stated.

## 3. Weaknesses (overview)

- **W1. The headline sentence is stronger and less specific than the control.** The set decoder that "reads it" gets a hand-coded rank step, the target/distractor pool split, and N. It is also trained with 640 labels per episode against the slot head's single index, and it is twice as wide. The claim that the slot heads fail *because of the rank function* is not tested. (M2)
- **W2. The d ≥ 128 boundary is drawn with a double standard.** At d = 64 the 100k set decoder is as far above chance as the slot heads the paper calls "above chance" at d ≥ 128, and it beats OMP there. (M3)
- **W3. Pointer-head results are mis-described in the appendix and missing from the main text.** These are the readouts that actually solve the named world. (M4)
- **W4. The submission blockers from round 2 are still open:** human authorship and four unverified bibliography entries. (M1)
- **W5. The contribution is still narrow.** The bounds are known, there is one in-house toy world, and the synthetic section is a replication. For a workshop, the learnability-gap measurement is enough if it is stated precisely.

---

## 4. Numbered issues

### MAJOR

**M1. Submission blockers remain: the F3ML human-authorship rule and unverified references (carried over from round-2 M5).**
*Where:* AI usage disclosure (main.tex, p. 5). `references.bib` entries `donoho2005nonneg`, `bruckstein2008uniqueness`, `donoho2009counting` and `wainwright2009info`, all marked UNVERIFIED and listed as unchecked in `AUTHOR_NOTES.md`.
*Problem:*
- The TODO is gone, which is good.
- The disclosure still says, accurately, that AI agents drafted the proofs, ran all the experiments and drafted the manuscript. F3ML requires "primarily human-authored" (`related/venue_rules.md` l.7, l.21), so the paper as written does not qualify.
- Four cited entries are still unchecked against their publishers. Three of them support Thm. 3 and the Fact. ICLR treats unchecked references as desk-reject grounds.
*Fix:* This is not an editing task for the agents. The author must:
- rewrite the text;
- re-derive Prop. 1, Prop. 2 and Thm. 3;
- rerun one experiment (e.g. `setdec.py` at d = 256) and compare it with `n50.csv`;
- check the four entries against the publisher pages;
- then rewrite the disclosure to state truthfully what they did.

Rewording the disclosure while the text stays agent-written would be misrepresentation.

**M2. The main claim is worded more strongly than the set-decoder control supports.**
*Where:* Abstract ("For d ≥ 128 the gap is one of learnability: z holds the target, and a set decoder reads it"); Sec. 4.1 "Results", last paragraph ("The slot heads must also learn the rank function … At these budgets they do not").
*What the control does match:*
- training pool and evaluation worlds (same rng; OMP 520/520 identity check);
- episodes, step counts and batch size (600 full-batch × 700; 20k × 6000 × 256; 100k × 15000);
- seeds: 3 for the set decoder, 5 for the 20k slot heads, 3 for the 100k slot heads, all on the same seed indices. The 100k set decoder has only seed 0 at d = 512.

*What the control does not match:*
- **(a) Supervision.** The set decoder is trained with BCE on a 640-dimensional multi-label target, i.e. the full set of names in every episode. The slot head gets one slot index per episode. "Same data budget" holds in episodes, not in labels. The paper mentions width but not supervision.
- **(b) Width.** 512 for the set decoder against 256 for FileArgNet (`Core/training.py` l.45–56). This one is acknowledged.
- **(c) Hand-coded structure.**
  - The rank step knows which 40 names are target-pool names.
  - It knows the lexicographic order of all 640 names.
  - It knows N (top N−1 distractors).

  The slot head has to learn all of this. So "a set decoder reads it" is not accurate: the set decoder reads the *names*, and a parameter-free program computes the target's position.
- **(d) How N reaches the slot heads.** This is not stated anywhere. At evaluation the slot heads' logits are truncated to the N+2 present slots (`r3.py` l.224, 226, 281–282: `[:len(files)]`), so they also receive the object count at the output, much as the "N given" rank step does. That *helps* the fairness argument, and the paper should say it. κ, however, uses 1/N chance while the slot heads choose among N+2 slots, which slightly disfavours them at small N (see m6).
- **(e) Causal attribution.** "The slot heads must also learn the rank function" is the natural hypothesis, but no run isolates it. A slot head could also fail because one label per episode is too little supervision for a 640-way set.

*What the evidence does support, and well:* by Prop. DPI, A*(z) ≥ the accuracy of any function of z and the world's constants. OMP without N and the N-inferred set decoder are such functions. They reach 0.062 / 0.271 / 0.495 (OMP without N) and 0.066 / 0.205 / 0.300 (set decoder 20k, N inferred) at d = 128 / 256 / 512, against ≤ 0.044 / 0.098 / 0.088 for every slot head. So the information is present, and the slot heads extract much less of it. At d = 128 this z-only margin is small: 0.062 [.052, .070] against goal-conditioned 20k 0.042 [.029, .055]. The 100k N-inferred set decoder (0.095 at d = 128) is the stronger z-only bound, but it is not reported in the paper.

*Fix:*
- (i) Rewrite the abstract sentence along these lines: "For d ≥ 128, z determines the target's position well above chance. An MLP trained to output the set of names present, followed by a fixed rank step, recovers 67–80% of OMP's κ. Slot heads trained end to end on the same episodes recover 9–27%."
- (ii) State the DPI argument explicitly with the z-only readouts (OMP without N, set decoder with N inferred, at both budgets). Add the 100k N-inferred row to Table 3.
- (iii) State that slot-head logits are restricted to the present slots at evaluation.
- (iv) List supervision richness next to width as an unseparated factor.
- (v) Either run a cheap isolating control, or present the rank-function explanation as a hypothesis. Candidate controls, each costing minutes of CPU:
  - a slot head given the *true* name set (oracle input) that must learn only the rank;
  - a slot head with an auxiliary set-prediction loss at width 512.

**M3. The d ≥ 128 boundary uses two different standards for "above chance", and it is contradicted at d = 64.**
*Where:*
- Abstract: "All readouts are near chance for d ≤ 64".
- Sec. 1 ¶3: "Below d = 128 no readout we tried is clearly above chance".
- Sec. 4.1: slot heads "slightly above chance at d ≥ 128 (CIs exclude 0)".
- Sec. 4.1: "At 600 episodes every learned readout is at chance (κ ≤ 0.031)".

*Problem:*
- The 100k set decoder at d = 64 has κ = 0.073 [0.059, 0.093], κ(2) ≈ 0.57 (Fig. 3), and a κ = 0.5 point of 2.2 [2.0, 2.3] (`n50.csv`). It is listed as 2.2 in Table 3, not "<2".
- The 20k set decoder at d = 64 has 0.053 [0.042, 0.073].
- Both are at or above the slot heads at d = 128–256 (0.031–0.056), which the paper calls "above chance".
- The learned set decoder also beats OMP at d = 64 (0.053 / 0.073 against 0.019), so OMP is not an information reference there.
- Likewise, the 600-episode slot head at d = 256 and 512 has CIs that exclude 0 ([.009, .033], [.019, .042]), yet it is called "at chance".

The d ≥ 128 restriction therefore reflects where *OMP* works, not where z holds no information. The text should say so, because "no readout we tried is clearly above chance" is false as stated.
*Fix:*
- Use one criterion throughout, e.g. "CI excludes 0" or a fixed κ threshold such as 0.05.
- Rewrite the intro sentence along these lines: "Below d = 128 OMP is near chance (κ ≤ 0.02), so we cannot use it as a reference there. A learned set decoder is weakly above chance at d = 64 (κ 0.05–0.07)."
- Change the abstract accordingly.
- Since the claim is restricted to d ≥ 128, report d ≥ 128 slopes as well (`slopes.csv`): OMP +0.221, set decoder 20k +0.138, slot heads +0.010 to +0.055. The all-d slopes include the region at chance.

**M4. Pointer-head results are mis-described (appendix) and the decisive comparison is missing (main text).**
*Where:* App. C "First controlled world"; App. C "What the slot heads learn"; main Sec. 4.1, which does not mention pointer heads at all.

*(a) First controlled world.*
- Per `fs/RESULTS.md` §3, the target's name, content and metadata are fixed, so its embedding is the *same constant vector in every episode*. Its metadata is also unique (length 51, against 11–41 for distractors).
- The pointer's "goal" input is a constant task code (`Gl = torch.ones`). So the "goal-only query" is a learned constant, i.e. a template of that one embedding. It uses no goal information.
- The appendix says the world "tests output parameterisation and goal access". It tests only output parameterisation: the pointer works from a constant query alone, so goal access is not exercised.
- "Names are not embedded and the target is fixed, so the slot carries no information in z" mixes up the cause. The slot is not a function of z because names (which set the order) are not embedded. The fixed target is why a template solves *identity*.
- This is consistent with the parallel replication relayed in `REVIEW_LOG.md`: the pointer picks the target 3600/3600 with z zeroed.

*(b) Named world.* "Pooled-only, goal-only and pooled-plus-goal queries agree within a few points at every d, so they … do not decode z" is not what `r3_named.md` shows:

| d | pooled+goal | constant ("goal-only") | pooled-only |
|---|---|---|---|
| 128 (pooled top-1) | .468 | .394 | .479 |
| 256 (pooled top-1) | .698 | .604 | .697 |
| 256, N = 10 | .78 | .62 | .78 |

A z-dependent query adds 7–9 points pooled, and up to 16 points per N, at d = 128–256. The three agree only at d = 512 and at d ≤ 64. So the pointer does extract something from z (plausibly the target-name component), and the claim "do not decode z" is unsupported at d = 128–256.

*(c) Main text.* In the named world a per-object pointer reaches pooled top-1 0.70 (d = 256) and 0.86 (d = 512), with N50 43 and 188 (`r3_named.md` l.25–26, 109–113). This is far above every readout of z. The reason is that the target is identifiable per object (one of 40 fixed target-pool names): the hard part of this task for z-readouts is the *sorted-slot index*, not identifying the target. OMP's target-identity rate at d = 256 is 1.00 / 1.00 / .99 / .95 for N = 2–8 (`fs/RESULTS.md`). A reader of a paper titled "What limits naming an object…" needs this. It tells them what the measured gap is a gap in, and that the practical remedy (scoring objects) sidesteps it.

*Fix:*
- Correct both appendix paragraphs as above. Say "constant query", not "goal-only", and give the numbers.
- Add one sentence and one row to Sec. 4.1 or Table 3: per-object pointer heads, which see each object's embedding and not only z, solve the named world at a far higher level. The difficulty lies in outputting a sorted-slot index from z.
- Use "goal" consistently. The goal-conditioned *slot* head receives the target's path vector, while the *pointer's* "goal" is a constant.

### MINOR

**m1. A number is attributed to the wrong budget** (Sec. 4.1 l.162–163): "with 100 000 it reaches 0.163 and 0.310 … and inferring N itself, 0.205 and 0.300 at d = 256 and 512". The values 0.205 and 0.300 are the **20k** N-inferred decoder. The 100k N-inferred values are 0.238 (d = 256) and 0.372 (d = 512, one seed). Write "with 20 000 episodes and N inferred, 0.205 and 0.300", and add both N-inferred rows to Table 3.

**m2. Rounding** (Sec. 4.1): the "81%" at d = 128 is 0.1246/0.1549 = 0.804, i.e. 80%. 81% comes from dividing the rounded values. Write "80%, 69% and 67%" (also in CLAIMS.md).

**m3. A range is attached to the wrong noise level** (Sec. 4.2): "Under absolute post-pooling noise with σ_n/σ = 0.3 … a factor 2.1 to 4.0 below the Fano limit". At σ_n/σ = 0.3 the factor is 2.1–2.2 (11/5.3, 17/7.6, 26/11.6). The 4.0 is at σ_n/σ = 0.03 (77/19.3). Write "2.1 to 2.2 below the Fano limit (2.1 to 4.0 over all noise levels, Table 2)".

**m4. One-seed cells are not marked consistently.**
- κ(10) = 0.69 at d = 512 (main text, Sec. 4.1) is the one-seed 100k cell. Mark it.
- Fig. 3 plots the one-seed d = 512 100k set-decoder curve with no marker, and its caption says "mean over seeds with seed-bootstrap bands". Fig. 1a omits the same cell.
- Make the two figures consistent.

**m5. CIs from 3 seeds.**
- A percentile bootstrap over 3 (or 5) seed means is close to the min–max of the seeds and undercovers. OMP's slope CI [0.154, 0.160] and the "CIs exclude 0" statements for slot heads rest on it.
- Use t-intervals over seeds, or show seed-level points.
- Phrase "above chance" claims for 5-seed slot heads with that caveat.

**m6. Chance baseline for the slot heads.** Slot heads choose among N+2 slots (the 2 base files are included; `r3.py` MAXF = 62, `[:len(files)]`), but κ uses 1/N. At N = 2, uniform guessing among N+2 gives κ = −0.5. This is conservative against the slot heads. State it, and report how often they pick a base-file slot.

**m7. Prop. DPI wording** (App. A): "with a continuous codebook with distinct rows, A*(z) = 1 for all N (Prop. 2)". Distinct rows are not enough: c₁ + c₂ = c₃ + c₄ is possible with distinct rows. Prop. 2(a) needs a joint density and holds almost surely. Write "for a codebook drawn with a joint density, almost surely".

**m8. The appendix understates the trace evidence** (App. C, "First-step dump"): "we did not trace the single dense Archive and dense Refactor successes". `fs/RESULTS.md` l.133–134 does trace the Refactor success: it is the seed whose first choice is `src/main.py`. Only dense Archive is untraced.

**m9. Fig. 1a omits the like-for-like readout.** The z-only N-inferred set decoder is not plotted, and neither is the 100k goal-conditioned slot head. Add the N-inferred curve: it is the readout that needs no side information beyond what the slot heads have.

**m10. Fig. 3 style.** It uses a different font and palette from Figs. 1–2, and internal labels (`slot_big`, `slotg_big`, "dict"). Regenerate it with `gen_figures.py`'s style and the paper's names.

**m11. Anonymity and authorship.** `gupta2026pooling` is a single-author preprint whose released code is the agent studied here. Sentences such as "We found no code or logs for this sweep in the released repository" read as if a third party were speaking. Third-person self-citation is allowed. Still, make sure nothing in the submission (code link, PDF metadata, the reproducibility statement about releasing code) identifies the author. After de-anonymisation, state the relationship plainly.

**m12. The title against the measured task.** The named-world task is "output the target's index in name order". Given M4(c), consider defining "naming" in Sec. 2 as outputting r(t, S), which is what Sec. 2 already formalises, and saying in Sec. 4.1 that target *identity* is easy in this world.

**m13. OMP references.** "OMP knows the name, metadata and directory embeddings and N" is correct, but the code scales z by the *total* object count (files + dirs + base files). Say "the object count" or explain how N is derived.

---

## 5. Round-2 MAJOR items: resolved or not

| Round-2 item | Status | Evidence / residual |
|---|---|---|
| Full M1: earlier analysis withheld | **Resolved** | Cited in the third person (Gupta 2026, Research Square DOI); intro stands on its own; App. D quotes the printed expression and values. Residual anonymity care in m11. |
| Full M2: N50 ≈ 2 chance-floor artefact; extrapolation below the grid | **Resolved** | κ with "<2", no extrapolation; κ(2) < 0.5 checked for every slot-head cell (max 0.35); chance lines in Figs. 1a and 3. |
| Full M3: scope of the filesystem conclusion | **Mostly resolved** | Restricted to d ≥ 128; OMP below the formula stated (App. D, with the content-noise explanation); the worlds are separated (Sec. 4.1 vs 4.3); the "scales as predicted" row is replaced. Residual: the d ≤ 64 statement is contradicted by the set decoder at d = 64 (M3 here). |
| Full M4: OMP vs slot head not like for like; need a learned set decoder | **Resolved as an experiment; partly in the claim** | Run with matched pool, budgets, eval worlds and seeds, plus OMP without N. Residual: supervision, width, hand-coded rank and pool split are not matched; the rank attribution is untested; the abstract wording is stronger than this (M2 here). |
| Full M5: TODO, unverified bib, human authorship | **Partly resolved** | TODO removed; "homepage" note removed. Four bib entries are still unverified, and the disclosure still conflicts with F3ML's rule (M1 here). |
| Blind M1: reframe around a standalone question | **Resolved** | Title, abstract and intro lead with the question. |
| Blind M2: justify or scope the known-codebook model | **Resolved (by scoping)** | Sec. 2 "Scope" states which results need a known vocabulary and which do not; no continuous-object experiment (listed as left open in AUTHOR_NOTES). |
| Blind M3: N50 uninformative | **Resolved** | As Full M2. |
| Blind M4: "near chance" contradicts 0.16–0.18 vs 0.06 | **Resolved** | Pooled chance 0.114 stated; raw top-1 1.4–1.7× chance reported (checked: 1.37–1.68 for the 20k/100k heads at d ≥ 256). New inconsistency in the "at chance" labels (M3 here). |
| Blind M5: side-information confound | **Partly resolved** | The set decoder gets OMP's side information. The slot heads' share of N (logit truncation) is not stated, and supervision is not matched (M2 here). |
| Blind M6: TODO / unverified bib | **Partly resolved** | As Full M5. |
| Second opinion: AI disclosure vs "primarily human-authored" | **Not resolved** | M1. |
| Second opinion: "X, not Y" pattern | **Resolved** | No instance found. |
| Second opinion: Tiny/Short (2 pp.) track | **Not taken** | Still a 4-page Regular paper. This is the author's call, not a defect. |
| REVIEW_LOG: pointer works with z zeroed (target fixed) | **Partly resolved** | Not claimed in the main text, but the appendix wording is still inaccurate (M4(a)), and the named-world pointer claim contradicts its source (M4(b)). |

---

## 6. Questions for the authors

1. A slot head (width 256 or 512) given the *oracle* name set as input: does it learn the rank at 20k episodes? This separates "rank is hard to learn" from "the set is hard to learn from z".
2. A slot head with an auxiliary 640-way set loss: does it close the gap? This separates supervision from parameterisation.
3. How often do the slot heads pick one of the two base-file slots?
4. Why does a constant pointer query reach only .394 / .604 pooled at d = 128 / 256, while a z-dependent query reaches .479 / .697? What does the z-dependent query use?

## 7. Verification log (30 spot-checks)

Sources: `n50` = `experiments/fs/round2/n50.csv`, `sl` = `slopes.csv`, `sum` = `summary.csv`, `F` = `experiments/fs/RESULTS.md`, `S` = `experiments/synthetic/RESULTS.md`.

| # | Paper value | Source value | OK? |
|---|---|---|---|
| 1 | OMP κ d=32 −0.016 [−0.030, 0.010] | n50 −0.0162 [−0.0301, 0.0101] | ✓ |
| 2 | OMP κ 0.019 (d=64) | 0.0195 | ✓ |
| 3 | OMP 0.155 / 0.369 / 0.597 | 0.1549 / 0.3692 / 0.5972 | ✓ |
| 4 | OMP slope +0.158 [0.154, 0.160] | sl 0.1576 [0.1540, 0.1603] | ✓ |
| 5 | OMP κ=0.5 point 4.8 / 10.0 / 19.8 | 4.776 / 10.000 / 19.761 | ✓ |
| 6 | OMP without N loses 0.09–0.10; slope +0.146 | 0.093 / 0.098 / 0.102; 0.1455 | ✓ |
| 7 | Set decoder 20k 0.125 / 0.254 / 0.401 | 0.1246 / 0.2542 / 0.4009 | ✓ |
| 8 | Set decoder slope +0.101 [0.099, 0.104] | 0.1007 [0.0986, 0.1037] | ✓ |
| 9 | 81% / 69% / 67% of OMP | 80.4% / 68.9% / 67.1% | ✗ (m2) |
| 10 | Set decoder 100k 0.163 / 0.310 | 0.1633 / 0.3101 | ✓ |
| 11 | "inferring N" 0.205 / 0.300 (after the 100k clause) | 20k N-inferred 0.2053 / 0.2998; 100k is 0.2385 / 0.3723 | ✗ attribution (m1) |
| 12 | Slot 20k 0.031 / 0.053 / 0.052 | 0.0311 / 0.0530 / 0.0520 | ✓ |
| 13 | Goal-conditioned 20k 0.042 / 0.056 / 0.088 | 0.0415 / 0.0558 / 0.0877 | ✓ |
| 14 | 100k slot heads 0.087 / 0.098 (d=256) | 0.0871 / 0.0978 | ✓ |
| 15 | Slot-head slopes +0.01 to +0.04 | 0.0101–0.0376 | ✓ |
| 16 | Slot-head CIs exclude 0 at d ≥ 128 | smallest lower bound 0.0014 (slot_orig, d=128) | ✓ |
| 17 | Raw top-1 1.4–1.7× pooled chance at d ≥ 256 | 1.37–1.68 for the 20k/100k heads (slot_orig 1.18–1.24, not covered by the sentence) | ✓ |
| 18 | κ(2) < 0.5 for every slot head | sum: max 0.35 (goal-conditioned 100k, d=256) | ✓ |
| 19 | 600 episodes κ ≤ 0.031 | max 0.0307 (slot_orig, d=512) | ✓ number; label "at chance" inconsistent (M3) |
| 20 | κ(10) d=512: 0.44 / 0.69 vs 1.00 | sum 0.4352 / 0.6944 (1 seed) / 1.0000 | ✓ (one seed unmarked, m4) |
| 21 | Pooled chance 0.114 | 0.1136 | ✓ |
| 22 | "All readouts near chance d ≤ 64" | set decoder 100k d=64 0.073 [.059, .093], κ=0.5 point 2.2 | ✗ (M3) |
| 23 | Table 3 slope row, slot heads +0.010 to +0.038 | 0.0101–0.0376 | ✓ |
| 24 | Synthetic MF / OMP / NNLS 7.5 / 22.0 / 72.8 | Table 1 / S | ✓ |
| 25 | c = 1.11 (1.06–1.40, 11 cells); 1.17× Donoho–Tanner | fits.csv 1.113 (1.061–1.398), n=11; dt ratio 1.172 | ✓ |
| 26 | Noise 5.3 / 7.6 / 11.6; ×1.43, ×1.53 | Table 2; 1.434, 1.526 | ✓ |
| 27 | "2.1 to 4.0 below Fano" at σ_n/σ = 0.3 | 2.08–2.24 at 0.3; 3.99 at 0.03 | ✗ context (m3) |
| 28 | MLP N* 3.8 / 6.8 / 12.8; 11.5 at 12k steps (one seed) | S l.233–237 | ✓ |
| 29 | 140/140 zero goal term; 10/10 identical first choice; 91/140 ties | F l.123–139 | ✓ |
| 30 | First world: slot .089 / .088; pointer 0.94–0.99; constant query 1.00; pooled-only 0.28 | F §3a/3b (.936–.989; .282–.290) | ✓ numbers; interpretation (M4a) |

Also checked:
- Table 3 against n50, all cells I read (≈ 25): ✓.
- App. D: OMP ×4.1 from d = 128 to 512 (19.76 / 4.776 = 4.14) against the formula's ×2.9 (62.83 / 21.77 = 2.886): ✓.
- Training top-1 0.29 / 0.44 / 0.61 / 0.92 / 1.00: ✓ (F).
- Named-world pointer "within a few points": ✗ (M4b).

Build: 15 pages, no undefined references, two harmless float-placement warnings. The main text fits in 4 pages.

## 8. Scores

| | Score | Comment |
|---|---|---|
| Soundness (1–4) | **3** | Proofs correct. The decisive control was run and supports "information present, end-to-end slot heads fail to extract it" at d ≥ 256 clearly, and at d = 128 modestly. The causal attribution and the abstract wording go beyond the control (M2). The d ≤ 64 and pointer descriptions are inaccurate (M3, M4). |
| Presentation (1–4) | **3** | Much improved: standalone framing, κ metric, CLAIMS map, no filler pattern. Some misattributed numbers, inconsistent "at chance" labels, and Fig. 3 style. |
| Contribution (1–4) | **2** | Known bounds plus one careful measurement of a learnability gap in an in-house world. Useful for a workshop; narrow. |
| **Overall (1–10)** | **6** | Weak accept for a workshop *on the science*, conditional on M2–M4 (text changes plus, ideally, one oracle-set control). M1 is a precondition for submitting to F3ML at all, independent of the score. |
| Confidence (1–5) | **4** | Checked 30 numbers against CSVs and logs, read the evaluation code for the slot heads, did not rerun. |
