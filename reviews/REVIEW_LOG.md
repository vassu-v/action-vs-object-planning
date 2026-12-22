# Review log

Each round: who reviewed, what they found, what changed.

## Round 1 (Dec 22): theory and experiments
- Theory critic (Opus, high effort): proofs correct; MAJOR: goal-blind 1/N needs t ⊥ z | S and uniform target; √d noise scaling only for N ≫ σ²/σn² and Fano is an upper bound only; "cost of mean pooling" only under absolute post-pooling noise; Thm 7.1 is per fixed S; identifiability, Fano and Thm 7.1 are known results and must be cited. 12 minor items. See round1_theory.md.
- Experiment critic (Opus, high effort): counts match logs; MAJOR: goal reaches B's scorer only via logs/tmp/docs substrings, so B's first action is goal-independent; dense Archive/Refactor/Deploy failures are wrong file with effect-model ties, not wrong action; pointer/per-object heads solve a trivial template match; slot head at chance by construction; N* ≈ 2–3 is a crossing() artefact; CIs ignore seed clustering. Extra runs R1–R6. See round1_experiments.md.
- Bibliography check (Opus, low effort): 12 of 14 unverified entries confirmed; 2 still unverified (wainwright2009info journal fields, okada2021dreaming venue); added arXiv 2612.20875.

### Round 1 fixes
- Theory: assumptions (A1) t ⊥ z | S and (A2) uniform target stated; Variant B link marked as illustration since (A2) fails in the code; Fano framed as upper bound with ML-decoder union bound as achievability; √d regime stated; "cost of mean pooling" limited to absolute post-pooling noise; Thm 7.1 per-fixed-S plus all-sets version (d ≳ N² log M); known results attributed; identifiability caveats and min-separation bound; numbers corrected.
- Experiments: R1 goal adds nothing at step 1 (140/140), first choice identical across tasks (10/10 seeds), 91/140 first steps decided by ties; R2 goal-only pointer and template match 100%, pooled-only ~28%; R3 names-in-embedding world: OMP on pooled vector N50 = 1.4/1.9/5.4/11.2/21.9 for d=32..512, trained slot heads ~1.5–2.2 at all d; R4 cluster bootstrap, logistic N* 7.3/7.8/9.2/11.4, per-seed d trend not significant; R5 48–82% of identity failures are no-op loops; R6 seed SD ≤ 0.015. Thread-count non-reproducibility was a working-directory artefact, now corrected.

## Round 2 (Dec 22): first full draft
- Full reviewer (Opus, high, repo access): 5/10. Proofs and 31 numbers check. MAJOR: M1 withheld earlier analysis; M2 N50≈2 floor artefact back (chance 0.5 at N=2, extrapolated values); M3 filesystem conclusion too broad (OMP scales faster than old formula, at chance d≤64); M4 OMP vs slot head not like-for-like, need learned set decoder + fixed rank; M5 TODO in PDF, unverified bib, F3ML "primarily human-authored" conflict. See round2_full.md.
- Blind reviewer (Opus, high, PDF only): 5/10. MAJOR: built around unseen paper; known-vocabulary assumption needs scoping or continuous experiment; N50 degenerate; "near chance" contradicts 0.16–0.18 vs 0.06; unfair OMP comparison; unfinished text. Filler: repeated "X, not Y" pattern. See round2_blind.md.
- Second opinion: Fable unavailable (needs usage credits); rerun on Opus.
- Second opinion (Opus, high; Fable unavailable): don't submit as is. New content is the learnability gap on the same pooled vectors; best first target F3ML short track written by the author; TMLR later. Embarrassment risks: AI disclosure vs "primarily human-authored", TODO in PDF, "citation withheld", N50≈2 floor, "X, not Y" pattern. See round2_second_opinion.md.
- Parallel replication session (relayed by coordinator): with the pooled vector zeroed, the pointer head still picks the target 3600/3600, because the target file never changes in that world. The "pooled + goal ≥0.89" result says nothing about the pooled vector. Matches our R2 (goal-only 100%, template match 100%).

### Round 2 fixes (experiments)
- Learned set decoder (z → names, then fixed rank) vs OMP vs slot heads, chance-normalised κ = (acc − 1/N)/(1 − 1/N) pooled over N=2..60, d=128/256/512: OMP 0.155/0.369/0.597; OMP without N 0.062/0.271/0.495; set decoder 20k 0.125/0.254/0.401; slot head 20k 0.031/0.053/0.052; goal-conditioned slot head 0.042/0.056/0.088. Slopes per doubling: OMP +0.158, set decoder +0.101, slot heads +0.01 to +0.04. OMP above chance clearly only from d=128. Slot head N50 now "<2" at every d. See experiments/fs/round2/RESULTS.md.

## Round 3 (Dec 22): revised draft
- Full reviewer: 6/10 (weak accept for a workshop). 30 numbers checked, 3 minor errors. Round-2 MAJORs: 8 resolved, 5 partly. Remaining: AI statement vs F3ML authorship rule (author only); "a set decoder reads it" overstated (640 labels per episode vs 1, 2x width, fixed rank step given N and order); "near chance for d ≤ 64" false for 100k set decoder; pointer descriptions inaccurate in both worlds.
- Blind reviewer: 4/10 (weak reject). Main claim confounded by output format; Wang et al. 2026 already argue learnability; narrow setting; reads like a rebuttal; CIs over 3 seeds; unexplained gap between filesystem and synthetic difficulty.
- Second opinion: mostly fixed; worth submitting to F3ML (2-page short track preferred) once the author rewrites it; call it output parameterisation, not learnability; width-matched slot head ~1 h CPU.

### Round 3 fixes (experiments)
- Controls at d=128/256/512, 5 seeds, 20k episodes: width explains at most 0.05 κ; the 640-label auxiliary loss has no measurable effect; replacing the fixed rank step with a learned one keeps 43–51% of κ, end-to-end training falls to slot-head level, and a learned rank on the TRUE set reaches only κ≈0.35. The gap is the output format (learning to rank hashed names), not width or labels. Pointer heads: pooled-only query κ .434/.675/.856; "goal-only" was a constant query and is renamed. Filesystem world is harder because file content acts as post-pooling noise at σn/σ = 1/√N and names carry only 7–21% of pooled energy. See experiments/fs/round3/RESULTS.md.

## Round 4 (Dec 22): draft v3
- Full reviewer: 6/10. Round-3 M2 and M4 resolved, M3 mostly, M1 (authorship rule, unverified refs) author-only. 36 spot checks plus all 105 table cells: two small number errors. Headline broader than evidence: shows an MLP failing to learn an arbitrary name order, not that position outputs fail in general.
- Blind reviewer: 4/10. Careful controls; but the failure looks like MLP inductive bias for a counting function; target is not a real external goal; pointer result standard (cite pointer networks, entity-based RL); about half the length restates known theory; "content acts as noise" untested; lab-notebook labels.
- Second opinion: everything flagged in round 3 fixed; F3ML short track once the author rewrites it; further AI iteration has low value; next TMLR experiment: pooled frozen features from a pretrained object-centric or ViT model on a CLEVR-style task.
- Decision: stop the review loop after a final wording and number fix pass. Scores have levelled (6 and 4); remaining issues need the author or new settings.

### Final pass
- Headline narrowed to MLP heads failing to learn an arbitrary name-order position; numbers fixed (43–51%, mask 0.013–0.021, Fig. 1a matches text); pointer networks cited (flagged for hand check); content-as-noise called a hypothesis; lab labels removed. Main text 4 pages, 18 total, builds clean.
