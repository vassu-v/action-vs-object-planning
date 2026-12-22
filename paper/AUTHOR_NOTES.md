# Notes for the author (not part of the PDF)

## Before submitting anywhere

1. **F3ML authorship rule.** F3ML requires submissions to be "primarily human-authored". The
   AI-usage disclosure in the paper is accurate: AI agents drafted and checked the proofs, wrote
   and ran all experiment code, did the literature search, and drafted the manuscript, figures
   and tables. As the paper stands, it does not meet that rule. The fix is to make the paper your
   own, not to soften the disclosure:
   - rewrite every sentence in your own words;
   - re-derive Prop. 1, Prop. 2 and Thm. 3 (and the Fano lemma) yourself, so you can defend them
     at a poster;
   - rerun at least one experiment end to end (e.g. `experiments/fs/round2/setdec.py` at d = 256)
     and check the numbers against `experiments/fs/round2/n50.csv`;
   - then update the disclosure to say, truthfully, what you wrote and checked yourself.
2. **Short-track option.** The second-opinion review (`reviews/round2_second_opinion.md`)
   recommends the F3ML Tiny/Short track (about 2 pages): the three-limit decomposition plus
   Fig. 1a (the learnability gap), with everything else in the appendix. Two pages you write
   yourself are easier to defend than four pages you edited. Check the current F3ML call for the
   exact page limit and the deadline (noted as Feb 1, 2027 in `related/venue_rules.md`).
3. **Anonymity.** The paper cites the Research Square preprint in the third person, as ICLR allows
   for one's own prior work. Do not add "our earlier work" anywhere, and do not link the GitHub
   repository in the submitted PDF.
4. **Erratum on the preprint.** The second opinion suggests posting a revised version of the
   Research Square preprint with an erratum on the ceiling claim. That is your decision; the
   comparison table in Appendix D lists what would go in it.

## Bibliography entries to check by hand

These are cited in the paper and needed there, but their fields were not checked against the
publisher from this environment. Check each one before submission (ICLR treats unchecked
references as a desk-reject risk):

| key | what to check | used for |
|---|---|---|
| `donoho2005nonneg` | PNAS 102(27):9446–9451, 2005 (fields written from memory) | NNLS uniqueness, Sec. 3 and appendix Fact |
| `bruckstein2008uniqueness` | IEEE TIT 54(11):4813–4820, 2008 (from memory) | NNLS uniqueness |
| `donoho2009counting` | JAMS 22(1):1–53, 2009 (from memory) | Donoho–Tanner weak threshold |
| `wainwright2009info` | IEEE TIT 55(12):5728–5741, 2009 (journal fields not confirmed) | Fano bound, Thm. 3 |
| `bangachev2026dimensionality` | Venue. Cited as arXiv 2605.23556 only; an earlier note said "NeurIPS 2026 spotlight" from the first author's homepage, which was not confirmed and has been removed | margin versions |
| `wang2026r2k` | The blind reviewer thinks there is an ICML 2026 (PMLR) version; cited as arXiv 2601.20844 | Prop. 2 attribution |
| `okada2021dreaming` | ICRA venue (in the .bib, not cited in this draft) | not cited |

Both round-2 reviewers said the first three agree with their own recollection of the published
versions. That is not a check.

## Review items deliberately left open

- Continuous open-set objects: the blind reviewer asked for either an experiment or explicit
  scoping. This draft scopes (Sec. 2, "Scope") and does not add an experiment.
- Width versus output parameterisation: the set decoder (width 512) is wider than the slot head.
  A width-matched slot head would separate the two.
- Per-state task-frequency ceiling of the original agent (Prop. 1 there): not measured.
- 100k set decoder at d = 512 has one seed.
