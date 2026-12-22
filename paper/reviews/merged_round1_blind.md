# Review: "Pooling Is a Code with a Capacity" (F3ML, ICLR 2027)

**Summary.** The paper treats a mean-pooled state as a superposition code whose codebook the decoder knows. It separates an information ceiling, N_info = d log(1+ρ)/(2 log V), from a matched-filter scale N_mf, for which it gives an exact finite-size formula. It shows that a published threshold N* is the matched-filter scale, and that N* bounds every reader only when the distractor codes are unknown. Toy experiments show that better readouts of the same states ground 1.7 to 2 times more objects. An audit finds the preprint's benchmark cannot test its claim.

**Score: 5/10 (borderline).** **Confidence: 4/5.**

## Assessment

**Correctness.** I re-derived the main-text results; all hold.
- **Theorem 1:** a Gaussian max-entropy bound, then Σ_a I(x_a;z) ≤ I(x;z), Fano, and concavity. The 70% ceilings in Table 1 check out (218.9 at D=128).
- **Theorem 2:** E[φ_g|y] = κy, so the true score is √κR + √(1−κ)G.
- **Corollary 6** and N_info/N_mf = (1+1/ρ)log(1+ρ).
- **Proposition 11:** the most clarifying result.
- **Theorem 5:** the pairwise term (1+tρ/2N)^{-d/2}.
- **Numbers:** N*≈22 at d=128 and 350.5 at d=4096.

**Novelty.** The theory is textbook: Gaussian capacity plus Fano, the HRR/VSA matched-filter calculation, and SPARC union bounds. The authors acknowledge this. What is new is the framing, Proposition 11 and the controls. The paper is organised around correcting one non-peer-reviewed preprint, which narrows its significance. The link to "the age of LLMs" is thin: no LLM or pretrained model appears.

**Experiments.** Mostly well controlled; the frozen-encoder control is the right one. Weaknesses:
- Every setting is synthetic, with Gaussian noise injected at ρ=100.
- The iterative readout needs a closed name list.
- The held-out-object test, which the paper itself calls most important, is missing.

## MAJOR

1. **Section 4 reads like a rebuttal, and parts of it are risky.**
   - "A d–N table … consists of literals in its script; run for real … 0%" reads as an allegation of fabricated results. **Fix:** report only what you observed, neutrally.
   - Move audit items (3)–(6) to the appendix and keep (1), (2) and (7) in the main text.
   - Recast "What stands from the preprint" (Sec. 5) as implications rather than a verdict.
   - If the authors are connected to the preprint, say so in the camera-ready version.

2. **"Independent" is overstated** (Abstract, Secs. 3–4, App. G). The AI disclosure says autonomous agents wrote all the code and that three parallel drafts were merged. **Fix:** say exactly what was independent (separate codebases? separate agents? separate humans?), or say "three separate reimplementations".

3. **The 4-page main text does not stand alone** (Sec. 3).
   - The abstract's 24.6→43.7 (frozen states) is not in Table 1, which shows 25.5/44.4 (end-to-end).
   - The table entries "told the set A", "–" and ">48" are unexplained.
   - These terms are undefined: "MLP slot heads", "640-label set loss", "hand-coded rank step", "pointer heads".
   - Pointer heads read the per-object embeddings, not z, so their 0.86 is not comparable to the other numbers.
   - **Fix:** add the frozen-state rows to Table 1, define each readout in one line, and cut the filesystem paragraph to what supports the claim.

4. **Overgeneralisation.** "Read about twice as many objects" does not match the data: the trained gain is 1.1× at D=32 and 1.7× at D=128, and the AMP gain vanishes as V→∞. "At practical sizes" also overreaches: every setting is small, synthetic and noise-injected, and Sec. 5 itself makes "no prediction for production systems". **Fix:** give a range with its conditions, and replace "practical" with "the sizes we test".

5. **The diagnostic depends on an undefined ρ.** Theorem 1 binds only because noise is injected. For a deterministic float state the ceiling lies far above practical N, as the paper concedes. **Fix:** say how a practitioner should set ρ (or B bits of precision), or present the diagnostic as conditional on that choice.

6. **The Theorem 5 claim in Sec. 2 is understated.** "Joint decoding reaches the same order" rests on exponential-time block ML decoding, with log(NKV) in place of log V. **Fix:** say so, and point to Theorem 7 as the efficient route. Note that Theorem 7 needs an agreed order and all objects present.

## MINOR

- κ is used both in Theorem 2 and for chance-corrected accuracy in Sec. 3. Rename the second.
- ρ is never defined in the main text. Define it right after Eq. (1).
- In the proof of Theorem 2, λ is undefined; write λ = N/N_mf. The limit statement should also say how d grows with V.
- p.2 l.94: "up to N−1 for N" is garbled. Write "with N in place of N−1".
- App. D: "exceeded bound the bound". App. F cites "(Appendix F)" inside itself.
- Figure 1: legends and axis labels are unreadable at print size. Define AMP and LMMSE in the caption.
- The appendices read like a lab notebook and risk de-anonymising the submission. They give repo paths (`pooling-ceiling/src/audit.py`, `replication/REPORT.md`), wall-clock minutes, and remarks on Python set ordering. Use an anonymised supplement link and one reproducibility table.
- The "Slots" paragraph mixes Table 1 results with a separate run that uses MLP readers. Put both in one table with matched readouts.
- "Slot Attention … imperfect at N=2 (99%)" adds nothing. Cut it or explain it.
- Several 2026 references lack a venue or arXiv ID (e.g. Jayaram 2026; Li et al. 2026).

## Recommendation

The core is clean and correct: the information/readout separation, the exact matched-filter formula, Proposition 11, and the frozen-encoder control. It merits a workshop slot. As written, the audit framing, the dense Sec. 3 and the overgeneralised claims make the paper borderline. It would be a clear accept if reframed around the general lesson: capacity claims about pooled states must name the decoder. The preprint would then be one case study.
