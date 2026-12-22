# Round 4 second opinion

Read: `paper/main.tex` (abstract, Secs. 1 and 3), `paper/AUTHOR_NOTES.md`, `experiments/fs/round3/RESULTS.md`, `reviews/round3_second_opinion.md`, and the end of `reviews/REVIEW_LOG.md`. Nothing was rerun.

## 1. Did the revision fix what I flagged?

Yes. The round-3 controls answer the width question directly and settle it:

| what was varied | effect on κ |
|---|---|
| slot head widened from 256 to 512 | changes by at most 0.012 |
| set decoder narrowed from 512 to 256 | costs at most 0.054, and it still scores 4–6× the slot heads |
| 640-label auxiliary set loss added | no measurable effect |
| learned rank step in place of the fixed one | keeps 43–51% of the set decoder's κ |
| set decoder and rank head trained end to end | falls back to slot-head level |
| rank head given the true set, no z | reaches only about 0.35 |

The other round-3 items are also fixed:
- **Framing.** The abstract now locates the failure in the position output, not in "learnability". "Learnable" is used only in the scoped sense, about z → name set.
- **Small d.** The claim for d ≤ 64 is withdrawn. The paper states that the d = 64 set-decoder intervals exclude 0.
- **Pointer heads.** The "goal-only" pointer is renamed as a constant learned query. The appendix error ("do not decode z" at d = 128–256) is corrected.

Remaining nits for the author:
- **Abstract wording.** "Slot heads … stay at or below 0.09" holds only at the 20k budget. At 100k, with one seed, the slot head reaches 0.109 and slot + aux reaches 0.123. Say "at 20k episodes", or "≤ 0.12".
- **Bibliography.** `references.bib` still has six `% UNVERIFIED` entries.
- **Disclosure.** It is still accurate, and the paper is still agent-written.

## 2. Is it worth submitting to F3ML once he rewrites it?

**Yes.** The result is clean, modest and fully controlled.

**The 2-page short track is still my first choice.** The core fits in two pages:
- Fig. 1;
- the width/label/rank controls;
- the pointer contrast.

**The regular 4-page track** is fine only if he re-derives Prop. 1, Prop. 2 and Thm. 3 himself.

## 3. Should the AI keep iterating?

**No.** The returns from more AI iteration are now low. The remaining work belongs to the author:
- rewrite the paper in his own words;
- re-derive the proofs;
- rerun one experiment himself;
- check the bibliography entries by hand;
- update the disclosure truthfully.

After that, what the paper needs is new settings for TMLR, not more polishing.

## 4. Most useful next experiment for TMLR

**A second, non-toy setting.** Take frozen per-object features from a pretrained object-centric or ViT model on a CLEVR-style "which object is the referent" task. Mean-pool them, then compare four readouts:
- a slot/index head;
- a set decoder plus a fixed rank step;
- a learned rank step;
- a pointer head.

Run it at 2–3 widths of a projection of z, with 5 seeds.

**The question it answers:** does "the position output is the bottleneck, pointers avoid it" hold outside a hashed-name world?

**Rough effort:** 1–3 weeks, and a single GPU (or Colab) is enough.

**If time is short:** the cheaper step is to order names by a learnable feature (non-hashed). This tests whether the hardness of the rank step comes from the hashing, and takes about 2–3 days on CPU.
