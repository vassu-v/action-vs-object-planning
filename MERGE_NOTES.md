# Merge notes: claude/pooling-ceiling-paper

This branch merges three Claude branches into one working home for the pooling-ceiling paper.
The three source branches are left as they were on GitHub.

| Source branch | Last commit | What it contributed | Where it lives now |
|---|---|---|---|
| `claude/pooling-ceiling-alt` (base) | 5460c28 | Theory (information ceiling vs matched-filter threshold, exact accuracy formula, slots, additive codes), random-code, trained-agent, word-vector and closed-loop experiments, frozen-state readout control, interface repair with state-removed and counts controls, audit of `paperv2`, review log (best scores: 7, 7, 5) | `pooling-ceiling/` (unchanged except one generated table label) |
| `claude/pooling-ceiling-v2` | 8b248d2 | ICLR 2027 template, filesystem world with names in the embedding, OMP / set decoder / slot head / pointer readouts, width-matched, label and learned-rank controls, synthetic-codebook checks, related work, researcher list, outreach drafts, venue rules, bibliography check, 4 review rounds | `experiments/`, `theory/`, `related/`, `reviews/`; its paper moved from `paper/` to `drafts/v2-paper/` |
| `claude/pooling-ceiling-replication` | a4c60e3 | Clean-room rebuild of the released agent over 10 seeds, first-pick metric, state-blind controls on both other branches, the hard-coded scaling table, unknown-distractor and affine-reader propositions, learned encoders at equal memory | `replication/` (unchanged) |

The git merges were clean: the branches touched different folders, and only `.gitignore` overlapped (union kept).

## The merged paper

`paper/main.tex` (ICLR 2027 template, anonymous). 4-page main text, appendix after the references.
Build: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`.
It reads its numbers, figures and tables directly from the source folders (`pooling-ceiling/paper/numbers.tex`, `pooling-ceiling/figs/`, `drafts/v2-paper/tab_*.tex`, `drafts/v2-paper/figures/`), so there is one copy of every number.

Changes made outside `paper/`:
- `drafts/v2-paper/figures/*.py`: path constants updated for the move (scripts still run from the repo root).
- `pooling-ceiling/src/figures.py` and `pooling-ceiling/paper/tab_trained.tex`: the table's last row cites `Thm.~\ref{thm:converse}` instead of `\eqref{eq:converse}`, so the table builds in both papers.
- `paper/references.bib`: v2's checked file plus alt's entries whose keys v2 lacked. `clarkson2023capacity` (arXiv) and `clarkson2026capacity` (JAIR) are the same paper; the JAIR entry is kept.

## Calls where the branches disagreed or overlapped

1. **Counts control in the repaired benchmark (96% vs 79%).** alt's data (`pooling-ceiling/data/repair_counts.csv`, `repair_ablate.csv`, 5 seeds each) gives 95.8% (93.6–97.9 per seed) for a policy told only files per directory and 78.7% for the same policy with the pooled state. Rechecked from the CSVs. Kept: the benchmark can be solved from aggregate counts, so it cannot test identity loss.
2. **State-removed repair.** alt: 58% (5 seeds). replication: 59% (57–61%, 3 seeds) with its own rerun. Agree; the paper uses alt's 5-seed figure and cites the replication as a check. The earlier alt sentence "the pooled state had carried most of the needed information" was already removed on alt; it does not appear here.
3. **Slots vs pooling.** Not a contradiction, a readout effect.
   - alt (known codebook, given routing): sixteen narrow slots beat every pooled readout that is not told the set at D = 32 and 64; when both readers are told the set, the pool matches or beats slots at D = 64 and 128 (25.6 vs 22.0; >48 vs 42.7).
   - replication R5 (learned encoders, MLP readers): slots lead at d = 32 (0.82 vs 0.62, N = 16), level at d ≥ 64 for N ≤ 16, ahead at N = 32.
   - The replication's pooled reader is an MLP, which alt's table shows is the weakest pooled readout. Kept: "whether slots beat a pool of the same width depends on the readout", with the cases where slots lead stated next to the told-the-set case where the pool leads. alt's abstract had stated only the latter.
4. **Training-set size ("statistical gravity").** alt's 10-seed rerun of the original code: 70, 60, 40, 70% for 100/300/500/700 trajectories. replication's 10-seed rebuild: 9/10, 3/10, 6/10, 5/10 for 100/300/500/1000. They differ in detail, and replication documents process-level non-determinism (hash order). Both reject the 100%→0% cliff. Kept: no cliff; both series reported in the appendix.
5. **The d–N scaling evidence.** alt: the preprint's dimension sweep is not in the released code. replication: branch `scaling-experiment-setup-7824869271247364182` holds a 17-cell table whose values are literals behind `--synthetic`; run for real it scores 0% everywhere. I opened the script on that branch and confirmed the literals and the commit message. Kept both facts. The paper does **not** claim the preprint used that table, since no branch could open the preprint PDF. Shorya should check this against the preprint himself.
6. **Dense-world failures.** v2 said they were action-type failures; replication found Archive failures open with the right action (MOVE) on the wrong file. Kept the replication reading (it is v2's own trace file).
7. **v2's pointer result.** replication showed v2's early pointer did as well with zeros, because its target never changed. v2 had already rebuilt the world with a varying target from a pool of 40 names. Kept v2's later numbers (0.43 / 0.68 / 0.86) and noted the earlier issue in the appendix.
8. **The published equation.** alt: it coincides with the matched-filter scale. replication: it is a true bound for any reader when the distractors' codes are unknown (Prop. 5). Both are right and fit together: the paper states both and says held-out objects are where a real pooling limit could appear.
9. **Archive rates across reruns.** 80/20% (alt), 70/10% (v2), 80/20% (replication), standard/dense, 10 seeds each. Agree within seed noise.
10. **Main-text scope.** Brought in from v2: the filesystem result and its controls (one paragraph and Appendix E). Left in appendix: alt's word vectors, closed-loop agent, graded norms, and v2's synthetic codebook grid. Left out of the merged paper (still on this branch in `experiments/synthetic/` and `drafts/v2-paper/`): v2's synthetic-codebook grid, its Fano/√d post-pooling-noise section beyond alt's Corollary, and its noise figure. The filesystem appendix quotes one synthetic number (NNLS recovers N = 24.5 at d = 64, M = 256) in place of the grid.
11. **Anonymity.** alt wrote "our earlier preprint"; the merged paper refers to it in the third person, as the ICLR template is double-blind. No repository link is in the PDF.

## Review of the merged draft (one pass)

Reviews are in `paper/reviews/`: full reviewer 6/10 (re-derived every proof, recomputed about 90 numbers from the raw files, no mismatches), blind reviewer 5/10 (PDF only; all main-text theorems re-derived and correct), and a reference check that opened the source page for all 27 cited entries no branch had checked (all exist and match; one title-casing fix).

Fixed after review: removed repo paths and the provenance appendix from the PDF (anonymity); dropped "independent" and said which rerun supports each audit point; reworded the scaling-table finding neutrally; added the frozen-state rows and definitions to Table 1; defined ρ, the noise and the readouts in the main text; renamed chance-corrected accuracy κ_c; gave the full range for the learned rank head (20–62%) and the 100k-episode slot-head figure (0.11–0.12); said pointer heads score 0.84 without z; added the seed-42 and p = 0.02 caveats and the goal-input caveats; narrowed "practical sizes" and "twice as many"; fixed merge leftovers in the appendix; made the diagnostic conditional on an estimate of ρ.

Not fixed (author's call or needs new work): the paper is still organised around correcting one preprint (the blind reviewer suggests reframing around "capacity claims about pooled states must name the decoder"); Figure 1's small fonts (regenerating needs matplotlib, not installed here); no held-out-object or pretrained-agent experiment.

## Not done here (by request)

No new experiments. Held-out objects, a pretrained agent and structured rank heads are still untested. Nothing submitted, posted or sent; no PR opened; the three source branches and `main` untouched.

## Left for Shorya

- Rewrite the paper in your own words (F3ML wants submissions "primarily human-authored"; see `related/venue_rules.md`), re-derive the proofs you will defend, then update the AI-use statement truthfully.
- Hand-check the bibliography before submission. An agent opened the source page for every previously unchecked entry (`paper/reviews/merged_bib_check.md`), but ICLR holds authors responsible, and `paper/BIB_STATUS.md` lists each cited entry and its source.
- Check whether the preprint's dimension sweep came from the hard-coded table (point 5).
- Decide 4-page Regular or 2-page short track (`drafts/v2-paper/AUTHOR_NOTES.md` has the 2-page cut plan).
