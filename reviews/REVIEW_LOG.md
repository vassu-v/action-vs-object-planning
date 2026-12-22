# Review log

Each round: who reviewed, what they found, what changed.

## Round 1 (Dec 22): theory and experiments
- Theory critic (Opus, high effort): proofs correct; MAJOR: goal-blind 1/N needs t ⊥ z | S and uniform target; √d noise scaling only for N ≫ σ²/σn² and Fano is an upper bound only; "cost of mean pooling" only under absolute post-pooling noise; Thm 7.1 is per fixed S; identifiability, Fano and Thm 7.1 are known results and must be cited. 12 minor items. See round1_theory.md.
- Experiment critic (Opus, high effort): counts match logs; MAJOR: goal reaches B's scorer only via logs/tmp/docs substrings, so B's first action is goal-independent; dense Archive/Refactor/Deploy failures are wrong file with effect-model ties, not wrong action; pointer/per-object heads solve a trivial template match; slot head at chance by construction; N* ≈ 2–3 is a crossing() artefact; CIs ignore seed clustering. Extra runs R1–R6. See round1_experiments.md.
- Bibliography check (Opus, low effort): 12 of 14 unverified entries confirmed; 2 still unverified (wainwright2009info journal fields, okada2021dreaming venue); added arXiv 2612.20875.

### Round 1 fixes
- Theory: assumptions (A1) t ⊥ z | S and (A2) uniform target stated; Variant B link marked as illustration since (A2) fails in the code; Fano framed as upper bound with ML-decoder union bound as achievability; √d regime stated; "cost of mean pooling" limited to absolute post-pooling noise; Thm 7.1 per-fixed-S plus all-sets version (d ≳ N² log M); known results attributed; identifiability caveats and min-separation bound; numbers corrected.
- Experiments: R1 goal adds nothing at step 1 (140/140), first choice identical across tasks (10/10 seeds), 91/140 first steps decided by ties; R2 goal-only pointer and template match 100%, pooled-only ~28%; R3 names-in-embedding world: OMP on pooled vector N50 = 1.4/1.9/5.4/11.2/21.9 for d=32..512, trained slot heads ~1.5–2.2 at all d; R4 cluster bootstrap, logistic N* 7.3/7.8/9.2/11.4, per-seed d trend not significant; R5 48–82% of identity failures are no-op loops; R6 seed SD ≤ 0.015. Thread-count non-reproducibility was a working-directory artefact, now corrected.
