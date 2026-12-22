# Notes for the author (not part of the PDF)

## Blockers only you can clear

1. **F3ML authorship rule.** F3ML requires submissions to be "primarily human-authored". The
   AI-usage disclosure in the paper is accurate: AI agents drafted and checked the proofs, wrote
   and ran all experiment code, did the literature search, and drafted the manuscript, figures
   and tables. As the paper stands, it does not meet that rule. The fix is to make the paper your
   own, not to soften the disclosure:
   - rewrite every sentence in your own words;
   - re-derive the proofs yourself, so you can defend them at a poster: Prop. 1 (goal-blind
     ceiling), Prop. 2 (identifiability), Prop. 4, Lemma 5 and Thm. 6 (Fano bound), Thm. 10 and
     Prop. 11 (matched filter) in Appendix A;
   - rerun at least one experiment end to end (e.g. one seed of `experiments/fs/round3/ctl.py`
     at d = 256) and check the numbers against `experiments/fs/round3/summary.json`;
   - then update the disclosure to say, truthfully, what you wrote and checked yourself.
   - The abstract and a few sentences are still compressed (round-4 full review m13); fix that in
     your own rewrite rather than through another agent pass.
   The disclosure now says "the authors"; keep it plural while the paper is anonymous.
2. **Bibliography entries to check by hand** (ICLR treats unchecked references as a desk-reject
   risk). Their fields were not checked against the publisher from this environment:

   | key | what to check | used for |
   |---|---|---|
   | `donoho2005nonneg` | PNAS 102(27):9446–9451, 2005 (fields written from memory) | NNLS uniqueness, Sec. 2 and appendix Fact |
   | `bruckstein2008uniqueness` | IEEE TIT 54(11):4813–4820, 2008 (from memory) | NNLS uniqueness |
   | `donoho2009counting` | JAMS 22(1):1–53, 2009 (from memory) | Donoho–Tanner weak threshold |
   | `wainwright2009info` | IEEE TIT 55(12):5728–5741, 2009 (journal fields not confirmed) | Fano bound, Thm. 6 |
   | `bangachev2026dimensionality` | Venue. Cited as arXiv 2605.23556; the blind reviewer saw a NeurIPS 2026 poster | margin versions, Sec. 4 |
   | `wang2026r2k` | Venue. Cited as arXiv 2601.20844; the blind reviewer saw ICML 2026 / PMLR v306 | Prop. 2 attribution; intro and Sec. 4 positioning |
   | `vinyals2015pointer` | NeurIPS 2015, vol. 28, pp. 2692–2700 (added in the final pass, written from memory) | intro: pointer outputs are standard |
   | `vinyals2019grandmaster` | Nature 575(7782):350–354, 2019; author list truncated with "others" (from memory) | intro: AlphaStar's pointer-style unit selection |

   Both round-2 reviewers said the first three agree with their own recollection. That is not a check.

   Optional: one more entity-based RL citation with per-entity action selection (e.g. a relational /
   entity-attention policy paper you know well) would strengthen the positioning; none was added
   because none could be checked here.

3. **Regular (4 pages) or short track (about 2 pages).** Your call; it is not decided in the PDF. The main text now fits in 4 pages. The
   second-opinion reviews (rounds 2, 3 and 4) recommend the 2-page short track, because two pages you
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
  seeds give 0.401 (3 seeds, "run 1") and 0.364 (5 seeds, "run 2") at d = 512; the intervals do
  not overlap. The paper says so and treats all intervals as approximate. Fig. 1a, Table 1 and
  Fig. 1b now all use run 2 at d ≥ 128; run 1 appears only as grey points at d = 32, 64.
- "Above chance" means the 95% t-interval over seeds excludes 0. By that rule five readouts are
  above chance at d = 32–64, OMP at d = 64 included (lower bound 0.0001; listed in App. C). The
  paper makes no claim there because the effects are small (κ ≤ 0.073), not because of the interval.
- What the headline does and does not say: unstructured MLP heads (62-way classifiers) fail to
  learn the position in an arbitrary lexicographic order of hashed names, even from the true set
  (κ ≈ 0.35; two-stage 0.17 at d = 512). It does not say that position outputs fail in general.
  Pointer heads read each object's own embedding, so they are not readouts of z. "The target is in
  z" holds for small N: OMP's κ(N) = 0.5 at N ≈ 4.8 / 9.8 / 20 for d = 128 / 256 / 512.
- The "content acts as post-pooling noise" explanation (Sec. 3.5) is a measured hypothesis, not
  an ablation result.
- `experiments/fs/round3/RESULTS.md` §D still says the N-slot mask adds 0.015–0.021 to the
  two-stage head; the correct range is 0.013–0.021 (fixed in the paper; RESULTS.md was not edited
  in this pass).
- The rank head on the true set reaches near-zero training loss (≤ 0.0054 CE, all 15 runs), which
  the text summarises as "it fits its training set". The logged `train_acc.rankOr` field is low
  (0.10–0.37); check in `ctl.py` that it is measured on decoded sets before you defend this.
- The fixed rank step is hand-coded: it knows which 40 names are target names, the order of all
  640 names, and N (or infers N). The paper says the set decoder's advantage depends on it.

## Next experiments the reviewers asked for (not run; no new experiments in the final pass)

1. **Structured rank head** on the true set and on decoded sets: position = 1 + Σ_j x_j σ(s(name_j,
   name_t)) with a learned pairwise comparator, trained by regression or CE over the induced count;
   plus a learning curve (600 / 20k / 100k / 500k episodes). If it reaches κ ≈ 1, the bottleneck is
   the unstructured classifier, not position outputs. Minutes of CPU.
2. **Order-by-projection world**: the canonical order is a fixed function of the name embedding
   (e.g. sort by a fixed random projection); retrain slot heads and rank heads. This is what makes
   the claim about pooled states rather than about arbitrary orders. About 2–3 days on CPU.
3. **Pretrained-feature CLEVR-style task**: frozen per-object features from a pretrained
   object-centric or ViT model, "which object is the referent", mean-pooled; compare slot head, set
   decoder + fixed rank, learned rank, pointer, at 2–3 widths of a projection of z, 5 seeds. The main
   gap for a journal (TMLR) version; 1–3 weeks on one GPU or Colab.
4. Also open: a goal-conditioned variant with several pool names present and a goal that picks one;
   contents-free and centred-metadata ablations; a 20k-episode pointer row.

## Review items left open (not text changes)

- Contents-free and centred-metadata ablations of the named world (would show how much of the
  d = 128 boundary is the world's construction).
- A rank head given the name order, or trained on noise-augmented decoded sets.
- Seeds: OMP without N and the round-2 set decoders have 3; the 100k controls have 1.
- A second, non-toy setting (e.g. pooled object or patch features from a pretrained model) is the
  biggest gap for a journal version.
- Per-state task-frequency ceiling of the original agent (Prop. 1 there): not measured.
