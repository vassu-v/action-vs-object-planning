# Round 3 second opinion

Read: `paper/main.tex` (all), `paper/main.pdf` (page layout), `paper/appendix.tex` (grep only), `paper/AUTHOR_NOTES.md`, `experiments/fs/round2/RESULTS.md`, `reviews/round2_second_opinion.md`. Nothing was rerun.

## 1. Did the revision fix what I flagged?

Mostly, yes.

**Fixed:**
- **The decisive experiment was run.** It adds a learned set decoder with the same side information as OMP, OMP without N, chance-corrected κ, and seed-bootstrap slopes. It gave a clear answer: the set decoder reaches 67–81% of OMP at 20k episodes, while slot heads reach 9–27%.
- **The framing changed.** The paper now opens on the standalone question, and the correction is in Appendix D. The prior preprint is cited in the third person.
- **The scope is stated.** The known-vocabulary scope is in Sec. 2. The claim is restricted to d ≥ 128.
- **The overclaims are fixed.** N50 ≈ 2 is now reported as "<2", the chance multiples are stated precisely, Prop. 1 is called a Bayes rate, and Kleyko et al. is credited as prior work being replicated.
- **The visible TODO and the "from memory" sentence are gone from the PDF.**
- **The disclosure is honest.** `AUTHOR_NOTES.md` states the authorship problem correctly and does not soften the disclosure.
- **The body fits in 4 pages.**

**Not fixed, or new:**
- **The headline word "learnability" is now slightly wrong.** The result says z → name-set is largely learnable. What fails is learning the composition with the rank function, at a smaller width. That is an output-parameterisation finding. Say so in the abstract and introduction. Leave "learnability gap" for the residual 20–30% gap to OMP.
- **The width confound is still open.** The fix is a width-matched slot head, which takes about an hour of CPU time.
- **The abstract says "all readouts near chance for d ≤ 64".** The 100k set decoder at d = 64 is 0.073, and its CI excludes 0. Soften the wording.
- **Three bib entries are still unverified** (`% UNVERIFIED` comments in `references.bib`). The author must check them.
- **The disclosure still says AI did every stage.** That stays true until the author rewrites the paper.

## 2. Is it worth submitting to F3ML once the author has rewritten it?

**Yes.** The content is now a clean, correct, modest result: on the same pooled states, a set-shaped readout recovers the target and a slot-shaped readout does not. Each part is backed by controls.

**The 2-page short track is still my first choice.** The core is one figure (Fig. 1a) plus the three-limit decomposition, and he can genuinely write and defend 2 pages. Choose the 4-page regular track only if he re-derives the proofs himself and can explain the NNLS constant and the √d noise regime at a poster.

**Either way, there are four preconditions:**
- the author rewrites the text himself;
- he reruns one experiment end to end;
- he checks the bibliography by hand;
- the disclosure is updated truthfully afterwards.

## 3. What would make it a TMLR paper (priority order, rough effort)

1. **A second, non-toy setting.** Pooled slot or patch features from a pretrained object-centric or ViT model on a public benchmark, for example CLEVR-style "which object is the referent". Compare a set decoder against a slot/index head there. This is the biggest gap, at 1–3 weeks.
2. **Separate width from output parameterisation.** Run width- and parameter-matched slot heads, and a slot head given the rank function as an auxiliary target or curriculum. This takes 1–3 days on CPU.
3. **Budget and seed scaling.** Use 5+ seeds everywhere, fill the one-seed d = 512/100k cell, and plot κ against training episodes per readout, to show whether the gap shrinks with data or persists. This takes 2–4 days.
4. **Connect to existing theory on why compositional rank or count targets are hard for gradient-trained MLPs.** Relevant links are counting/sorting learnability and Yehudai et al. on counting. If possible, add one small controlled experiment that isolates the rank function without pooling. This takes about 1 week.
5. **An open-set variant.** Use unseen continuous object vectors (Prop. 3 regime), so the claims are not limited to a known vocabulary. This takes 3–5 days.

The total is roughly 4–6 weeks of the author's own focused work. That is realistic for a TMLR submission in spring 2027, after the F3ML decision.

## 4. Anything still embarrassing?

- **Submitting the current text as-is** would be embarrassing: it is agent-written against a "primarily human-authored" rule. This is still the main risk, and only the rewrite fixes it.
- **Unverified bibliography entries.** Check them by hand before submission.
- **The "learnability" headline overstates.** A sharp reviewer will say "your own set decoder learns it". Fix the wording before submission.
- **The original-agent forensics in Sec. 4.3** (zero goal term, ties, script bug) are fine as one compact paragraph. Cut them in the 2-page version.
- **Outreach to the researchers in `people.md`** should wait until after the rewrite, with one technical question, as in round 2.

**Bottom line:** the science is now presentable. What remains is authorship, not research.
