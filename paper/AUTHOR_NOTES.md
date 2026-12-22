# Notes for the author (not part of the PDF)

## Blockers only you can clear

1. **F3ML authorship rule.** F3ML requires submissions to be "primarily human-authored". The
   AI-usage disclosure in the paper is accurate: AI agents drafted and checked the proofs, wrote
   and ran all experiment code, did the literature search, and drafted the manuscript, figures
   and tables. As the paper stands, it does not meet that rule. The fix is to make the paper your
   own, not to soften the disclosure:
   - rewrite every sentence in your own words;
   - re-derive Prop. 1, Prop. 2 and Thm. 3 (and the Fano lemma) yourself, so you can defend them
     at a poster;
   - rerun at least one experiment end to end (e.g. one seed of `experiments/fs/round3/ctl.py`
     at d = 256) and check the numbers against `experiments/fs/round3/summary.json`;
   - then update the disclosure to say, truthfully, what you wrote and checked yourself.
   The disclosure now says "the authors"; keep it plural while the paper is anonymous.
2. **Bibliography entries to check by hand** (ICLR treats unchecked references as a desk-reject
   risk). Their fields were not checked against the publisher from this environment:

   | key | what to check | used for |
   |---|---|---|
   | `donoho2005nonneg` | PNAS 102(27):9446–9451, 2005 (fields written from memory) | NNLS uniqueness, Sec. 2 and appendix Fact |
   | `bruckstein2008uniqueness` | IEEE TIT 54(11):4813–4820, 2008 (from memory) | NNLS uniqueness |
   | `donoho2009counting` | JAMS 22(1):1–53, 2009 (from memory) | Donoho–Tanner weak threshold |
   | `wainwright2009info` | IEEE TIT 55(12):5728–5741, 2009 (journal fields not confirmed) | Fano bound, Thm. 3 |
   | `bangachev2026dimensionality` | Venue. Cited as arXiv 2605.23556; the blind reviewer saw a NeurIPS 2026 poster | margin versions, Sec. 4 |
   | `wang2026r2k` | Venue. Cited as arXiv 2601.20844; the blind reviewer saw ICML 2026 / PMLR v306 | Prop. 2 attribution; intro and Sec. 4 positioning |

   Both round-2 reviewers said the first three agree with their own recollection. That is not a check.
3. **Regular (4 pages) or short track (about 2 pages).** The main text now fits in 4 pages. The
   second-opinion reviews (rounds 2 and 3) recommend the 2-page short track, because two pages you
   wrote yourself are easier to defend. A 2-page cut would keep Sec. 2 in two paragraphs,
   Fig. 1 and Table 1 (trimmed to OMP, set decoder fixed/learned rank, slot head, pointer) and
   Secs. 3.2–3.4; Sec. 3.5 and the related work would go to the appendix. Check the current F3ML
   call for the exact limits and deadline (noted as Feb 1, 2027 in `related/venue_rules.md`).

## Anonymity

- The paper cites the Research Square preprint once in the main text, in the third person, and
  compares it with the measurements in Appendix D. Do not add "our earlier work" anywhere, and do
  not link the GitHub repository in the submitted PDF. Consider an anonymous code link
  (e.g. anonymous.4open.science) if the venue allows; the reproducibility appendix currently says
  code will be released with the camera-ready version.
- After de-anonymisation, state the relationship to the preprint plainly in one sentence.
- The second opinion suggested posting a revised version of the preprint with an erratum on the
  ceiling claim. That is your decision; Table 7 in Appendix D lists what would go in it.

## Things you should know before defending the numbers

- Two runs of the same set decoder (width 512, 20 000 episodes) with different initialisation
  seeds give 0.401 (3 seeds, round 2) and 0.364 (5 seeds, round 3) at d = 512; the intervals do
  not overlap. The paper says so and treats all intervals as approximate. Fig. 1a uses the round-2
  run because it covers d = 32–64; Table 1 and Fig. 1b use the round-3 run.
- "Above chance" means the 95% t-interval over seeds excludes 0. By that rule some readouts are
  above chance at d = 32–64 (listed in App. C); the paper makes no claim there because OMP's
  interval touches 0.
- The fixed rank step is hand-coded: it knows which 40 names are target names, the order of all
  640 names, and N (or infers N). The paper says the set decoder's advantage depends on it.

## Review items left open (not text changes)

- Contents-free and centred-metadata ablations of the named world (would show how much of the
  d = 128 boundary is the world's construction).
- A rank head given the name order, or trained on noise-augmented decoded sets.
- Seeds: OMP without N and the round-2 set decoders have 3; the 100k controls have 1.
- A second, non-toy setting (e.g. pooled object or patch features from a pretrained model) is the
  biggest gap for a journal version.
- Per-state task-frequency ceiling of the original agent (Prop. 1 there): not measured.
