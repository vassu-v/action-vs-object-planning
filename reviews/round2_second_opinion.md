# Round 2 second opinion: is this worth submitting, and where?

Reviewer role: senior researcher, asked for a go/no-go and a venue call, not a line edit.
Read: `paper/main.tex`, `paper/appendix.tex` (skimmed), `reviews/round2_full.md`, `reviews/round2_blind.md`, `related/related_work.md`, `related/venue_rules.md`, `related/people.md`, and skimmed both `RESULTS.md` files. I did not rerun anything. The two round-2 reviews checked the proofs and 31 numbers; I take those checks as given and do not repeat them.

**Verdict.** Do not submit as it stands, anywhere. There is a real, honest small paper in here. It is a 2- to 4-page note about a gap between what a pooled vector contains and what a trained head learns. Right now it is dressed as a rebuttal of an unseen preprint. The authorship of the current draft also conflicts with the one venue it targets.

---

## 1. The real contribution, after removing prior work

All the bounds are known: the goal-blind Bayes cap, identifiability, the Donoho–Tanner/OMP/matched-filter thresholds, Fano with a √d regime under absolute post-pooling noise, and data processing. The decoder- and M-dependence of thresholds for summed codebook vectors was shown before by Kleyko et al. (2023) and Summers-Stay et al. (2018). What is left is this:

> On the same mean-pooled agent states, an explicit sparse decoder recovers the goal object's position up to N₅₀ ≈ 22 at d = 512, and its threshold roughly doubles per doubling of d, while trained argument heads gain almost nothing with d (+0.008 vs +0.095 top-1 per doubling), even with 5× more data. So the failures of pooled-state grounding in this agent are goal-access and learnability failures, not a capacity ceiling of z.

The second half rests on one in-house toy world, and the paper gets there by debugging the author's own earlier agent (a zero goal term, ties, a script bug). That part is an erratum, not a finding.

## 2. Is it enough? Which venue?

**F3ML (ICLR 2027, non-archival, Regular = 4 pp., deadline Feb 1 2027).** The paper is borderline on content. Both reviewers gave it 5/10, and I agree. F3ML asks for "formulations that should shape ML theory". This paper's theory is entirely known. Its one formulation-level idea is to separate goal access, information in z, and learnability. That idea fits F3ML, but the 4-page draft spends its space on correcting an unseen document. The bigger problem is that, as written, it cannot be submitted honestly: the disclosure says AI agents did "every stage … drafting this manuscript", and F3ML requires "primarily human-authored". See §4.

**Best F3ML route: the Tiny/Short track** (conceptual note, ≤2 pp.). The paper would state the three-limit decomposition, show one figure (OMP vs trained head on the same z), and move everything else to the appendix. Two pages is something the author can genuinely write and defend himself. That is what the authorship rule needs, and it is the only way I see to submit to F3ML in good faith. Note the conflicting rules: the ICLR workshop guidelines say tiny papers allow no AI-generated content, and F3ML says both tracks must be "primarily human-authored". Either way, the text has to be his.

**TMLR.** TMLR's bar is correct claims of interest to some audience, not novelty, so the current draft is closer to TMLR's bar than to a main-track bar. It is still not enough yet:
- one toy environment;
- learned heads trained with 1–5 seeds on modest budgets;
- no learned decoder given the same side information as OMP;
- no evidence beyond the codebook setting.

TMLR also states that "low-quality contributions … that appear to be largely LLM-generated will be closely examined". A TMLR version would need the learnability gap shown in at least two settings: the named filesystem world, plus a standard object-centric or CLS-pooled setup, such as slot or patch features on a public benchmark. It would also need a side-information-matched learned decoder. That is weeks of work, not days. TMLR is a sensible second step after a non-archival workshop, not the first target.

**Better-fit 2027 venues (I am uncertain about 2027 dates and whether each one runs; check every one):**
- **ICLR 2027 Blogposts track.** A "when is a pooling ceiling real?" explainer with the correction folded in fits well. In past years the deadline was around December to February, so it may already have passed.
- **"I Can't Believe It's Not Better" (ICBINB)-style negative-result workshops.** These are the natural home for "the claimed ceiling is not a ceiling; here is what actually broke". They have run at NeurIPS and ICLR in several recent years. Whether one runs in 2027 is unknown.
- **ICML 2027 workshops,** deadlines around May 2027. HiLD (high-dimensional learning dynamics) fits the learnability angle, and mechanistic-interpretability or superposition workshops fit the Garg et al./superposition link. Both are uncertain.
- **NeurIPS 2027 NeurReps** (symmetry and geometry in neural representations). It has a non-archival extended-abstract track, and the pooling and set-function audience is there. Uncertain.
- **The honest venue for the correction itself is the original preprint.** Post a revised version of the author's Research Square preprint with an erratum that withdraws the ceiling claim. That is quick, it removes the need for "citation withheld", and it is what a careful researcher would do whatever happens to the new paper.

**Recommendation.** (1) Revise the old preprint with an erratum now. (2) Aim for F3ML Tiny/Short with an author-written 2-page note built around the learnability gap. (3) Grow it toward TMLR only if the decisive experiment below comes out cleanly.

## 3. The three changes worth the most per hour

1. **Run the decisive experiment and fix the metric** (a few CPU-hours; this is round-2 M2 + M4 together). In the named world at d ∈ {128, 256, 512}:
   - Train a learned set decoder z → present names (multi-label over the 640 names, top-N), then apply the deterministic rank.
   - Run OMP without the metadata and directory atoms.
   - Report everything with the chance-corrected score κ = (acc − 1/N)/(1 − 1/N), along with the per-doubling slopes. Drop N₅₀ ≈ 2.

   This one run decides the paper's only new claim:
   - If the learned set decoder tracks OMP, the story becomes "the slot-indexed output head is the problem, and the fix is known", which is clean and useful.
   - If it does not, the story becomes "z holds it and gradient-trained readouts at this budget don't get it". That is the learnability gap, and it connects directly to Wang et al.'s learnability-not-geometry argument and to Jiang et al.'s encoded-but-not-used finding.

   Either outcome is publishable. Without the run, neither is.
2. **Reframe around the standalone question and the learnability gap.** Delete the rebuttal structure:
   - The abstract and introduction should open with "what limits naming an object from a pooled state", not with "a previously posted analysis argued".
   - State the known-vocabulary scope in the title or abstract. This is blind-review M2: the refutation holds for a decoder that knows C, not for open-set slot embeddings.
   - Fold "what changes in the earlier analysis" into one appendix paragraph that cites the revised preprint in the third person.
   - Cut the agent forensics (ties, zero goal term, script bug) to one sentence plus the appendix. They matter to the author, not to readers.
3. **Make it short and the author's own.** Cut to 2 pages, or 4 at most, with one figure: OMP vs learned set decoder vs slot head on κ, against d. Then have the author rewrite every sentence and re-derive Props. 1–2 and Thm. 3 himself, so he can defend them at a poster. This is a precondition for F3ML, and it also fixes the prose tics the blind reviewer flagged.

Lower priority: cite Kleyko et al. 2023 and present §4.1 as a replication. Add the Wagstaff-positioning sentence. Fix the scope wording on OMP: it scales faster than the formula but sits below it at every d, and it is at chance for d ≤ 64.

## 4. What would embarrass the author if submitted as-is

- **The AI disclosure versus F3ML's rule.** The disclosure says AI agents did "every stage … drafting this manuscript", which is a self-declared violation of "primarily human-authored". The only acceptable fix is to make the statement true by having the author write and own the paper. Softening the wording while the text stays agent-written would be misrepresentation, and ICLR says it will use AI-detection tools. Do not do that.
- **Visible unfinished text.** The red `[TODO: author to confirm…]` is in the PDF. The sentence "three bibliography entries … added from memory and have not been checked" is there too, along with a bib note citing "NeurIPS 2026 spotlight according to the first author's homepage". ICLR treats unchecked references as desk-reject grounds. The arXiv CS one-strike rule (one-year ban for evidence of unchecked LLM output) makes posting this version to arXiv risky as well.
- **The self-correction framing.** "A previously posted analysis (citation withheld)" is obviously the author's own preprint. Reviewers infer this (the blind reviewer did), and it reads as evasive. ICLR allows citing one's own work in the third person. The dignified version is an erratum on the original plus a paper that stands on its own.
- **Overclaims both reviewers caught:**
  - "Trained head stays at N₅₀ ≈ 2" is the chance floor, extrapolated below the grid.
  - "Near chance", when the head is 2–3× chance.
  - The appendix row "scales with d as the formula predicts".
  - "The earlier d-sweep cannot have come from it" needs "information-driven" added.
  - "Matches it in both regimes" (Fano vs ML).
  - Prop. 1 is implied to be novel, but it is the Bayes rate.
  - "Learning problem" is concluded from a comparison where OMP gets privileged side information.
- **Tone.** The paper reads as a rebuttal ("We find that claim unsupported"). It also repeats an "X, not Y" closing pattern about a dozen times, which reviewers now read as machine-written.
- **Outreach.** `related/outreach_drafts.md` and `people.md` float co-authorship with Peng and Bangachev. Approaching them with an agent-drafted paper that refutes the author's own preprint, before he has checked the proofs himself, would cost more credibility than it gains. If he contacts anyone, it should be after the rewrite, with one specific technical question, as `people.md` itself advises.
- **Defensibility.** The author stepped away from this work about six months ago. If a reviewer or poster visitor asks why NNLS beats the Donoho–Tanner small-δ value by 1.17× and he cannot answer, that is the real embarrassment. Making the paper his own is not only a formal requirement.
