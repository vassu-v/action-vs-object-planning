# Review: "Pooling Is a Code with a Capacity" (merged draft, F3ML workshop)

**Score: 6/10.** The theory is sound and the numbers are faithful to the data. It is held back by leftovers from the merge, a few overclaims, and unchecked references.

## Summary
The paper separates an information ceiling (Thm 1) from a matched-filter threshold (Thm 2, exact finite-size accuracy). It shows that the published N* equation is the matched-filter scale, and that it bounds every reader only when distractors are unseen (Prop 11). Random codes, trained agents and a filesystem world support the claim that, at the sizes tested, the readout sets the limit. It also audits the preprint's released code.

## What I checked
- **Proofs.** I re-derived Thms 1, 2, 5 and 7, Cor 8, and Props 3, 4, 9, 10, 11 and 12. All are correct; small gaps are listed under minor issues.
- **Numbers.** I recomputed about 90 values from the raw files and found no mismatches:
  - repair, ablation and counts: 8/64/79/58/67/96 and 46/84/49/33;
  - all of Table 1, including the Nmf and ceiling rows;
  - the frozen-encoder values 13.0/17.5/17.6/24.6/43.7/43.3;
  - 896 cells with RMSE 0.0116 and no decoder above the bound;
  - V=N: 41%, 74%; LMMSE 70/84/100 and 71/77; state evolution 3.0/2.4/2.0;
  - Table 7 archive rates; the N* table; word-vector N70 49.3/103.5/59.2/115.1;
  - closed-loop 87/66/100/91/36/20;
  - all of Table 3 and the 43–51% and ≤0.012 claims (`round3/summary.json`, `tab_main.tex`);
  - the first-pick table, 59%, and p = 0.37 (`replication/RESULTS.md`).
- **MERGE_NOTES.** Calls 1–6, 8 and 9 are supported by the data. Call 10 is misstated (M3).

## MAJOR issues
**M1. Internal provenance and anonymity.** Several places expose the internal workflow:
- App. I ("Provenance of this draft") names `MERGE_NOTES.md`, the source folders and "parallel lines of AI-assisted work".
- App. E opens with "the filesystem part of the merged work (source folder experiments/fs/…)".
- App. F/G cite `pooling-ceiling/src/audit.py` and `replication/REPORT.md`.
- App. G says "partly at reviewers' request".

Reviewers cannot see these files. If the repository is public, the folder names can de-anonymize the paper, which is worse because the audited preprint is cited by its author's name. *Fix:* delete App. I and every path, point to an anonymized supplement, and say "after internal review".

**M2. "Run independently three times" (abstract, Sec. 4).** Not every finding has three reruns behind it. (2) and (4) come only from the rebuild. (7) comes from one line, apart from 58/59%. (5) is arithmetic. The three lines also share authors and read each other's work, while readers will take "independent" to mean independent of the preprint's authors. *Fix:* "three separate reruns (one a clean-room rebuild)", and mark which findings each supports.

**M3. Dangling synthetic grid (App. E, "Why this world is harder…").** The paragraph compares against "the synthetic post-pooling convention at σn/σ=1/√N", "the noisiest synthetic setting (0.3)" and "the synthetic grid". None of these is in the paper. MERGE_NOTES call 10 says v2's grid was kept in the appendix; it was not. *Fix:* add the grid (v2's `fig_synthetic`, with a definition), or rewrite the paragraph without it.

**M4. The pointer result does not bear on z.** The main text says pointers "reach 0.86 at d=512". Table 4 shows a z-free constant query at 0.837 and a per-object scorer at 0.993. *Fix:* add "(0.84 without z, so this measures per-object access, not z)".

**M5. Filesystem claims are too strong.**
- "What fails is learning a position…, not reading z" is an inference from unstructured MLPs at one data budget. The position is a triangular count over the set indicator, which a structured head would represent exactly, and none was tried.
- "43 to 51%" reports only the two-stage head. The other variants keep 52–62% (trained on true sets) and 20–24% (end to end).
- "≤0.09" holds at 20k episodes. At 100k, slot heads reach 0.11–0.12 (one seed); v2 reported this and the merge dropped it.
- *Fix:* say "MLP heads did not learn", give the full range, add the 100k figure, and present the section as a negative control.

**M6. Novelty of the finite-size formula.** The intro claims "the finite-size formula" as new, while App. B says close formulas are standard (Frady et al.). *Fix:* say what is new (the exact χ_d form, not a Gaussian approximation?), or drop the claim.

**M7. Bibliography.** `paper/BIB_STATUS.md` lists 21 cited entries that nobody checked. They include Barbier & Krzakala (the AMP asymptotics), Zhou 2026, and Emukpere et al., which the paper uses to say the preprint misread a result. *Fix:* check each by hand, or cut it.

## MINOR issues
1. Thm 2 proof uses λ without defining it. Define λ=N/Nmf and note that d→∞ is implied (κ≤1 forces d≳log V).
2. Thm 1 should state that w ~ N(0,σw²I), independent of (A,x).
3. Garbled text: "Formula the formula" (App. C), "exceeded bound the bound" (App. D), "exact accuracy the formula of" (B.2), "a choice that preprint explains" (App. F).
4. The Fig. 3 legend says "matched filter, eq. (6)", but the paper has no eq. (6) (`pooling-ceiling/src/figures.py:70`).
5. Sec. 4(3) says the embedding is "tiled… padded with zeros", while App. F says "tiles to reach the requested width". The replication says it is tiled to 64, then truncated or zero-padded. Make both match.
6. Sec. 4(2) needs the replication's caveats: goal input also adds task-label supervision, and it drops standard-world archive from 8/10 to 0/10.
7. For fairness, say that the original code at its own seed 42 reproduces 100%/0%, and that the rebuild finds 100 vs 300 trajectories at p=0.02 ("some decline possible").
8. At D=32, sixteen 2-dim slots plateau near 72% from N=1, so their N70 of 16.4 sits right at the threshold. Also say that at D=128 the untold pooled iterative readout already beats 16 slots (44.4 vs 37.3).
9. App. D's "(97% and 99%)" lists values in the reverse order of "sixteen… four"; label them.
10. Soften inferred claims:
    - "often choose the right kind of action on the wrong object": the evidence is one agent.
    - "a training failure rather than a capacity limit": say "suggests".
    - "graded norms… reach the order of Ninfo cheaply": add "asymptotically; not observed at tested sizes" (App. C says this).
11. "What stands": write that slots do not change the information ceiling and that their benefit depends on the readout, rather than "escapes a ceiling… does not stand".
12. 71% (formula, App. B) vs 70% (simulation, Sec. 3): label which is which.
13. The replication's "2 to 4×" at d=256 is capped at "all keys", so say "at least 4×". Say "without noise", not "when noise is low".
