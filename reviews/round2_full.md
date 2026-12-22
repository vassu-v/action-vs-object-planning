# Round 2 full review (Reviewer 1), F3ML @ ICLR 2027

Paper: "What Limits Object Grounding from a Mean-Pooled Agent State?" (`paper/main.tex`, `paper/appendix.tex`, `paper/main.pdf`, 14 pp., main text exactly 4 pp.)
Evidence used: `paper/CLAIMS.md`, `theory/derivations.md`, `experiments/synthetic/RESULTS.md` and `results/*.csv`, `experiments/fs/RESULTS.md` and `results/r3_named.md`, `related/related_work.md`, `related/bib_check.md`, `related/venue_rules.md`, `reviews/round1_*.md`.
Guidance followed: `skills-workspace/peer-review/SKILL.md`, `skills-workspace/ara-rigor-reviewer/SKILL.md` (claim–evidence mapping, scope calibration, falsifiability). Working draft; local processing only.

---

## 1. Summary

The paper revisits an earlier, uncited ("citation withheld") analysis. That analysis claimed that naming one of N objects from their mean-pooled embedding z ∈ R^d fails beyond the root N* of d/(2(N−1)) = ln N, whatever network reads z. The paper splits the question into three limits:

1. **Goal-blind selection** (Prop. 1). It is capped by the predictability of the target from S, which is 1/N for uniform targets, at every d.
2. **Goal-conditioned readout over a known vocabulary of M embeddings.** This is support recovery of an N-sparse simplex vector. It is identifiable in exact arithmetic (Prop. 2), and its thresholds depend on M and on the decoder (cited Donoho–Tanner, Tropp–Gilbert, Garg–Kleinberg–Peng, Bangachev et al.). A √d law appears only under absolute noise added after pooling (Thm. 3, with a matching ML union bound).
3. **Learned readout.** This is a learning question.

Experiments:

- **Synthetic codebooks.** Matched filter, OMP and NNLS reach N* of 7.5, 22.0 and 72.8 at d = 128, M = 256.
- **Original filesystem agent.** The goal term is exactly 0 at step 1 in 140/140 cases, the first choice is identical across tasks, and ties decide 91/140 first steps.
- **"Named" filesystem world.** OMP reads the target's rank from z with N50 rising from 1.4 to 21.9 over d = 32 to 512, while trained slot heads stay near chance.

The paper states that none of the bounds is new. It claims the diagnosis, the correction and the measurements.

## 2. Strengths

- **S1. Correct and checkable theory.** I re-derived every proof in Appendix A: Props. 1, 2, 5 (gauss), 8 (sep), the Lemma/Thm. 3 Fano, Prop. ML, Thm. MF, Prop. MF-unif and Prop. DPI. All are correct. Constants check, including the without-replacement variance, the Hoeffding exponents d/(8N) and d/(8(N−1)), the union-bound step q^k, and the (1−ε) factor in Remark "Two regimes".
- **S2. Round-1 theory MAJOR items are resolved**, and none is reintroduced in the theory:
  - (A1)/(A2) are now separate, with the list and E[1/N] forms.
  - The Fano bound is framed as an upper limit with ML achievability.
  - The √d regime is restricted to N ≫ σ²/σ_n².
  - "Cost of mean pooling" is limited to absolute post-pooling noise (Remark noise-model).
  - Thm. MF is for-each, with a for-all companion and the Garg et al. contrast.
  - Attribution is explicit ("None of the bounds is new").
  - The position-Fano bound is dropped.
- **S3. Numbers match their sources.** I checked 31 numbers against the evidence files (§7). All match.
- **S4. Honest reporting of weak points.** The paper reports that the trivial per-object scorer is not counted as evidence. It labels the goal-blind 1/N MLP result as holding by construction. It discloses the working-directory bug, uses clustered bootstraps, adds an exact-LP check of the penalty constraint, adds a data-scaling check for the slot head, and lists explicit limitations.
- **S5. The step-1 dump (R1) is a clean diagnosis.** It shows that the original agent's "grounding" outcomes are goal-blind argmaxes plus ties. Readers who build pooled-state agents will find this useful.

## 3. Weaknesses (overview)

- **W1. The paper's target is unverifiable.** The whole contribution is a correction of an analysis that reviewers cannot read.
- **W2. Chance floor in the headline learned-head metric.** The headline metric for the learned head in the named world (N50 ≈ 2) is pinned by the chance floor. This is the round-1 "N* ≈ 2–3 floor artefact" in a new place, including extrapolated values below the grid.
- **W3. The filesystem conclusion is stated more broadly than the evidence.** In the named world no decoder of z beats the earlier formula at any d, and at d ≤ 64 even OMP is at chance. The comparison between OMP and the slot head also mixes privileged side information with learning.
- **W4. Narrow contribution for a theory workshop.** The bounds are known, much of Sec. 4.2 debugs one codebase, and close prior work on decoder-dependent thresholds for summed codebook vectors (Kleyko et al. 2023) is not cited.
- **W5. Submission blockers.** These are a TODO in the PDF, bibliography entries the authors flag as unchecked, and an AI-use statement that conflicts with the venue's "primarily human-authored" rule.

---

## 4. Numbered issues

### MAJOR

**M1. The corrected analysis is withheld, so the central claims cannot be checked.**
*Where:* Abstract ("A previously posted analysis…"), Sec. 1 ¶2 ("citation withheld for anonymous review"), Sec. 5, App. A Remark `rem:gauss` (quotes its printed equation), App. D Table `tab:correction` (quotes printed values ≈12, 22–23, 40–41 and a "grounding debt" theorem).
*Problem:* Every "earlier analysis said X" statement is unverifiable. Readers must trust the authors' transcription of an algebra error, of printed roots, of a theorem's proof and of a reported d-sweep with no surviving code. ICLR double-blind policy expects authors to cite their own prior work in the third person, not to withhold it. If the work is someone else's, withholding it is not justified at all.
*Fix:*
- Cite it in the third person, for example "[X, 2026, preprint]", with the full reference.
- Add an appendix quoting verbatim the equations, claims and numbers being corrected.
- Rewrite the Introduction so that the three-limit decomposition stands on its own as the contribution, with the earlier analysis as one worked example. The general question in the title, not one preprint, should be the hook.

**M2. The learned-head metric in the named world sits on the chance floor (round-1 experiments item 8 and theory item 14b, reintroduced).**
*Where:* Abstract ("stays at N50≈2 for every d"); Sec. 4.2 ("stays at N50 = 1.5 to 2.2"); Fig. 1b; Table `tab:named`, column N50; Table `tab:correction` ("N50 1.5 to 2.2").
*Problem:*
- In this world N ≥ 2, and chance top-1 at N = 2 is exactly 0.5 (uniform among the N docs files). Any head at chance therefore has N50 ≈ 2 by construction. "N50 ≈ 2" means "at chance", and it is not a threshold. It cannot show a d-dependence, so the d-flat curves in Fig. 1b are partly forced by the metric.
- The reported values 1.4 [0.9, 1.9] (OMP, d = 32), 1.5 [1.4, 1.6], 1.6 [1.0, 2.1] and 1.7 [1.4, 2.0] (slot heads) are logistic extrapolations below the grid (`r3_named.md` collapse-point table). Round 1 asked that such values be reported as "<2", and the synthetic section does that (Table `tab:full`). The named-world section does not.
*Fix:*
- Report a chance-corrected metric: κ(N) = (acc − 1/N)/(1 − 1/N), and the N at which κ = 0.5, or the N at which top-1 falls to the midpoint between 1 and 1/N.
- Mark below-grid values "<2" in the text, Fig. 1b and both tables.
- Add a 1/N or "chance" reference to Fig. 1b.
- The per-doubling slopes (+0.008 slot head versus +0.095 OMP, `r3_named.md` l.119/135) are a better summary and can carry the claim. Lead with them in the abstract instead of "N50≈2".

**M3. The scope of the filesystem conclusion does not match the evidence.**
*Where:* Abstract (last two sentences); Sec. 1, third contribution; Sec. 5 ("The agent's collapse comes from the goal-blind argument head and its learning problem, not from the capacity of z"); Table `tab:correction`, row "Collapse point scales with d as the formula predicts … yes for an explicit decoder of z (OMP)".
*Problem:*
- (a) In the named world, OMP's N50 (1.4 / 1.9 / 5.4 / 11.2 / 21.9) is **below** the earlier formula (8.5 / 13.4 / 21.8 / 36.6 / 62.8) at every d. Fig. 1b shows this, but the text never says it. At d = 32 and 64, OMP is itself at chance. At those d the named world cannot tell "z lacks the information" from "the head fails to learn". The case against a capacity ceiling *in the agent setting* rests on (i) OMP's faster-than-formula d-scaling at d ≥ 128 and (ii) the synthetic NNLS results, not on beating the formula. `fs/RESULTS.md` l.415 attributes the gap to content vectors acting as per-object noise of equal energy. That explanation belongs in the paper.
- (b) "Scales with d as the formula predicts" is wrong for OMP. OMP grows ×11.5 from d = 64 to 512 against ×4.7 for the formula, and ×5.9 from 64 to 256 against ×2.7.
- (c) Sec. 5 blends two different worlds:
  - In the original environments the failure is goal-blind argmaxes and ties. This is measured (R1).
  - In the named world it is a learning failure. This is shown only for d ≥ 128.
*Fix:*
- State in Sec. 4.2 that OMP stays below the earlier formula and why.
- Restrict the "learning problem, not capacity" claim to d ≥ 128 in the named world.
- Replace the row in Table `tab:correction` with "d-scaling: faster than the formula for OMP (×5.9 vs ×2.7 over d = 64→256); absolute level below the formula at all tested d".
- Separate the two worlds in the Sec. 5 summary sentence.

**M4. The named-world comparison is not like for like, and a decisive control is missing.**
*Where:* Sec. 4.2 "Names embedded, target varying"; App. C "Named world".
*Problem:*
- OMP is given the dictionary of all 640 name vectors plus the metadata and directory vectors, N, and the lexicographic order of the names. It computes the rank from decoded names.
- The slot head must learn, from 600–100 000 episodes, an arbitrary rank function: how many of 600 hashed distractor names sort before each of 40 hashed target names.
- The head's failure may therefore be a property of this hard combinatorial target, not of "the slot-indexed output parameterisation" as such. The data-scaling check (top-1 .160 → .181 at d = 256) shows the head is data-hungry, not why.
- The synthetic Sec. 4.1 has exactly the right intermediate learner, the support MLP (z → set). It is missing here.
*Fix:* Add one run at d ∈ {128, 256, 512}: a learned set decoder z → present names (multi-label head over the 640 names, top-N), followed by the deterministic rank computation. Also report OMP without the metadata and directory atoms.
- If the learned set decoder approaches OMP, the diagnosis "slot-indexed head, learning problem" is strongly supported.
- If it does not, the claim should be weakened to "learned readouts at this budget".

Either outcome is informative, and the run costs minutes of CPU (R3 units were 92–330 s).

**M5. Submission blockers: TODO, unverified references, and the venue's human-authorship rule.**
*Where:* The "AI usage disclosure" paragraph, with a red `\todo` visible in `main.pdf` p. 5. `references.bib`, where entries `donoho2005nonneg`, `bruckstein2008uniqueness` and `donoho2009counting` are marked "UNVERIFIED … from memory". `related/bib_check.md` also lists `wainwright2009info` journal fields as unverified. The paper cites that entry for Thm. 3, Prop. ML and Lemma `lem:cap`.
*Problem:*
- The PDF cannot be submitted with a TODO.
- ICLR treats unchecked or hallucinated references as desk-reject grounds (`related/venue_rules.md`). For the record, the fields of these four entries agree with my own recollection of the published versions, but the authors must check them against the publishers.
- F3ML requires submissions to be "primarily human-authored". The disclosure says AI agents were used "extensively in every stage of this work … drafting this manuscript". As written, the disclosure itself says the paper does not meet that rule.

This is a policy matter for the AC, not a judgment of the science. I flag it because it decides whether the paper can be considered at all.
*Fix:*
- The human author verifies the four entries.
- The human author rewrites the argument and the disclosure in their own words, states what they personally checked, and removes the TODO.

### MINOR

**m1. The M-dependence range is understated** (Sec. 4.1 "factor 1.25 to 3.4"; App. D table). The range excludes censored cells. NNLS at d = 64 goes from 56+ (M = 64) to 13.3 (M = 1024), a factor ≥ 4.2. Write "1.25 to 3.4 where both ends are uncensored (≥ 4.2 for NNLS at d = 64)".

**m2. Necessity claims are attributed too broadly** (Sec. 3, "a guarantee for all S at once needs d ≳ N² log M, which is necessary for any linear readout").
- Prop. MF-unif proves *sufficiency* for the matched filter.
- Garg et al.'s lower bound is Ω((k²/log k)·log(m/k)) for per-feature linear-threshold decoding (`related_work.md` §2). Top-N selection with known N is an adaptive threshold and is not obviously in that class.

Write: "sufficient for the matched filter (Prop. MF-unif); Garg et al. show Ω̃(N² log(M/N)) is necessary for per-feature linear readout". Likewise, "ℓ1 recovery … needs d ≳ N log(eM/N)" cites sufficiency results (Candès–Tao, Donoho). Write "succeeds when".

**m3. Thm. 3 omits the prior on S.** Fano with H(S) = log C(M,N), and the trace computation in Lemma `lem:cap`, both assume S uniform on N-subsets and independent of (C, η). Add this to the statement.

**m4. "A union bound for the exhaustive ML decoder matches it in both regimes" (Sec. 3) is too strong.** At σ_n/σ = 0.01, Fano is vacuous (≥ M−1) while ML gives 57/138/255 (Table `tab:noise`). The two agree only up to constants and log(NM) versus log(M/N), as the appendix says. Use the appendix wording in the main text.

**m5. The earlier formula is not a ceiling even for the setting it "describes"** (Sec. 5; App. C "Superposition probe"). The probe exceeds the formula by 1.4–1.5× at every d (12.5 vs 8.5, …, 50.8 vs 36.6; `probe_superposition_Nstar.csv`). Say explicitly that the formula gets that probe's d-scaling right but its level wrong (too low). Do not call it "the setting the formula describes" without qualification.

**m6. A planner-level sentence is out of context** (Sec. 4.2, last sentence, "grows from 7.3 to 11.4"). These numbers come from the *first* controlled world, where names are not embedded and the slot head is at chance by construction. They are not from the named world the paragraph discusses. The d = 256 CI is [8.3, 24.4]. Name the world and give the CI, or move the sentence to the appendix.

**m7. Values are attributed to the wrong head** (Sec. 4.2). "The original slot head stays at N50 = 1.5 to 2.2": the original-recipe head spans 1.5–1.9 (`r3_named.md`), and 2.2 belongs to the 20 000-episode heads. Write "the slot heads".

**m8. A pointer result is stated without its range** (App. C, "A pointer head … reaches 0.99"). Pooled+goal top-1 is .989/.989/.973/.936 for d = 32…256 (`fs/RESULTS.md` l.240). Write "0.94 to 0.99".

**m9. The encoder argument is overstated** (Sec. 4.2 "so the earlier d-sweep cannot have come from it"; App. C "this encoder cannot produce a d-dependence beyond 64"). Changing nominal d changes the networks' input width and initialisation, so success rates can still move with d through optimisation, even with identical information. Write "cannot produce an *information-driven* d-dependence beyond 64".

**m10. A limit in Remark `rem:gauss` is loose.** The printed expression tends to (d/2)·log((2N−1)/(N−1)) as σ_n → 0. That is ≈ (d/2) log 2 only for large N. State it exactly.

**m11. Wording and definitions of N\*.**
- Abstract: "the N up to which half of all sets are recovered" reads as a for-all guarantee, which the paper itself distinguishes from for-each. Write "half of random sets".
- Fig. 1a caption defines N* as "the largest N with at least 50% exact set recovery". App. B's definition is monotone up to N, with linear interpolation. Use one definition.

**m12. Inconsistent terminology.** The abstract says "a reward that sees the goal only through filename substrings". The body calls the same component "a hand-written scorer that re-ranks the ten best candidates". Use one term ("planner scorer").

**m13. Figures.**
- *Fig. 1b:*
  - There is no chance reference.
  - The three slot-head curves and OMP at d ≤ 64 overlap illegibly in the 1–2.5 band.
  - Points below N = 2 are plotted, which ties in with M2.
  - Suggested fix: plot the chance-corrected threshold or the slopes, or use a linear y-axis inset.
- *Fig. 1a:* The open "MLP 12k steps" marker at d = 64 (11.5) is hidden under the OMP marker (10.7). Offset it or annotate it. The legend mixes panel-(a) and panel-(b) series; split it by panel.
- *Fig. 2 (noise):*
  - The σ_n/σ = 0.3 Fano line (dark orange, dotted) runs almost exactly along the σ_n/σ = 0.1 NNLS curve (orange, solid). A reader can take it for NNLS exceeding its own Fano limit.
  - The 0.01/0.03 blues and the 0.1/0.3 oranges are hard to tell apart.
  - The noiseless censored point at d = 256 (128+) is not visible.
  - Use distinct hues or direct line labels, and draw each Fano line only next to its own curve.

**m14. Related work is missing directly relevant prior art** (Sec. 5 ¶ "Related work").
- *Kleyko et al. 2023* ("Efficient decoding of compositional structure in holistic representations") compares about 10 decoders for summed codebook vectors. It shows the decoder changes capacity by a large factor, which is the same message as "thresholds depend on the decoder by an order of magnitude". Cite it, and present Sec. 4.1 as a replication on this setting.
- *Talhi et al. 2026* argues that the readout, not the encoder, is the bottleneck for sum/mean readouts.
- *Ennadir et al. 2025 ("Pool Me Wisely")* gives pooling expressivity in transformers.
- *Yehudai et al. 2026* finds a d-versus-vocabulary threshold for counting.
- *Wagstaff et al. 2019* (cited) needs one sentence of positioning: their latent ≥ N bound is for continuous universality on infinite domains, while Prop. 2 is for a finite vocabulary in exact arithmetic, so there is no contradiction. Readers will ask.

All of these are in `related/references.bib` already.

**m15. Prop. 1 is presented as the one non-known result** (App. A, first sentence: "All results below except Proposition 1 are known"). It is an elementary Bayes-classifier observation. Call it "elementary (included for its role in the diagnosis)" rather than implying novelty.

**m16. Two noiseless values per cell.** Table `tab:full` gives 72.8 (d = 128) and 24.5 (d = 64). Table `tab:noise` at σ_n = 0 gives 73.2 and 23.8. Say that these come from separate runs with different codebook draws, or reuse one.

**m17. One generalisation goes beyond the logs** (Sec. 4.2, "A task succeeds exactly in the seeds whose goal-blind first choice happens to be right"). The evidence verifies this for standard Log/Archive, dense Config and dense Refactor (`fs/RESULTS.md` l.131–134). The single dense-Archive success is not explained there. Either show it or restrict the sentence.

**m18. A bug that changes the task is only in the appendix.** In the original environment `logs/sum.log` contains Python's "can't open file" message, and `RUN scripts/sum.py` never produces its intended output (`fs/RESULTS.md` l.157–165). So the "standard Log success" cells rest on a bugged environment. One clause in the main-text limitations would make this visible.

---

## 5. Questions for the authors

1. Is the "previously posted analysis" your own preprint? If so, why not cite it in the third person as ICLR allows (M1)?
2. In the named world, what N50 (or chance-corrected threshold) does a learned set decoder z → names, followed by a deterministic rank, reach at d = 256 and 512 (M4)?
3. What is OMP's N50 if the metadata and directory atoms are removed from its dictionary, and if the content vectors are made known? This would separate content noise from decoder side information (M3a).
4. Can you measure E_S[max_r P(r(t,S) = r | S)] for the original agent's task distribution? It is the quantity Prop. 1 says bounds the argument network, and the paper lists it as unmeasured.
5. Does the slot head's held-out accuracy at d = 256 keep rising beyond 100 000 episodes, or does it plateau? The difference matters for "learning problem" versus "output parameterisation".
6. For Fig. 1a, would the exact-LP decoder change any plotted NNLS point by more than its CI? The paired check moved 24.5 → 24.7 and 5.5 → 6.0.

## 6. Scores

| | Score | Comment |
|---|---|---|
| Soundness (1–4) | **3** | Proofs correct; numbers match sources; issues are metric (M2), scope (M3) and a missing control (M4), not errors in derivations. |
| Presentation (1–4) | **2** | Dense but clear writing. However, the target is withheld (M1), there is a TODO in the PDF, Figs. 1b and 2 have readability problems, and the planner sentence is out of context. |
| Contribution (1–4) | **2** | A useful three-way decomposition and a clean diagnosis. All bounds are known, decoder-dependence was shown before (Kleyko et al. 2023; Summers-Stay et al. 2018), and much of Sec. 4.2 is specific to one codebase. |
| **Overall (1–10)** | **5** | Marginally below acceptance. The analysis is careful and honest. With M1–M4 fixed (M5 being a precondition), I would move to 6–7 for a workshop. |
| Confidence (1–5) | **4** | I re-derived all proofs and checked 31 numbers against the result files. I did not rerun experiments. |

## 7. Verification log (spot-checks against evidence)

All of the following match exactly, or to the stated rounding.

**Synthetic (S = `experiments/synthetic/RESULTS.md`, CSVs in `results/`):**
1. d = 128, M = 256: MF 7.5, OMP 22.0, NNLS 72.8 (S:100, 103, 106; `nstar.csv` 72.842).
2. Table `tab:full`, all 45 cells, against S:97–107. Spot-checked 12 cells, including 2.464 → 2.5 (d = 16, M = 1024) and 13.333 → 13.3.
3. MF at d ≥ M stops at 9.2 (d = 128, M = 64) (S:99).
4. NNLS fit c = 1.113 (1.061–1.398), relative error 0.025, 11 cells; OMP 1.635 with relative error 0.206 (11 cells); MF 3.458 with relative error 0.233 (8 cells) (`fits.csv`).
5. Donoho–Tanner ratio 1.172 (1.090–1.281), 6 cells (`fits.csv`). Recomputed by hand: 2.464/1.924 = 1.281.
6. Rademacher/hash NNLS −3% to +16% (S:111–113).
7. Noise thresholds 5.3/7.6/11.6 at 0.3 and 19.3/42.9/75.0 at 0.03 (`noise_nstar.csv`). Per-doubling factors recomputed: 1.43, 1.53; 2.22, 1.75.
8. NNLS below Fano by a factor 2.1–4.0, recomputed from Table `tab:noise` (min 11/5.3 = 2.08, max 77/19.3 = 3.99).
9. Per-object SNR at the Fano limit 1.01/0.654/0.427 (`noise_nstar.csv`).
10. MLP N* 3.8/6.8/12.8; 12k steps 11.5; 0.246 ± 0.014 → 0.99; seed SD ≤ 0.015 (S:233–258).
11. Goal-conditioned MLP 0.70/0.47/0.26 (S:241–243).
12. Exact-LP check 24.5 → 24.7 and 5.5 → 6.0 (S:325–331; `exact_simplex_check.csv`).
13. 144 560 trials. I counted the rows of `algorithmic.csv.gz`: 144 560.
14. Matched filter versus the Thm. MF bound: 11.5 vs 4.2. Recomputed: 256/(8 ln 2048) = 4.20.
15. Uncentred and centred hash, and tiled hash: 23.5 vs 22.7 (S:155–175).

**Theory (D = `theory/derivations.md`):**
16. Earlier-formula roots 5.63/8.48/13.35/21.77/36.56/62.83. Recomputed by root-finding.
17. log C(1024, 80) = 277.68 nats = 400.60 bits; d ≥ 63.19 → 64 and d ≥ 27.98 → 28. Recomputed.

**Filesystem (F = `experiments/fs/RESULTS.md`, R3 = `results/r3_named.md`):**
18. Baseline table, all cells (F:79–90).
19. 140/140 zero goal term; 242/530 candidates; 10/10 identical first choice; 91/140 ties; 20-way ties (F:124–139).
20. 7 RUN-first seeds and 8 settings.yaml seeds (F:131–134).
21. Working-directory reproducibility 90/140 and 140/140 (F:155–157).
22. Original controlled world: slot head .089/.088, pointer ablation 1.00/.28/1.00 (F:222–243). The ".99" pointer value needs the range noted in m8.
23. OMP N50 1.4/1.9/5.4/11.2/21.9; slot heads 1.5–2.2 (F:404–407).
24. Slopes +0.0082 (slot_orig, 5/5 seeds) and +0.0952 (OMP) (R3 l.119, 135).
25. Table `tab:named`, every row (F:369–398).
26. Training top-1 0.29/0.44/0.61/0.92 and 1.00 at d = 512 (F:425–430).
27. Data scaling .112→.129, .130→.142, .160→.181; goal-conditioned .133/.149/.190; OMP .128/.213/.398 (F:430–436; R3 table).
28. Planner .178–.239; slope +0.0073 [−0.0027, +0.0174]; collapse points 7.3…11.4 with CIs; p(2) 0.39–0.56 (F:258–295).
29. No-op loops 48%/81%/82% and 68% ties (F:310–319).
30. Superposition probe 12.47/18.73/30.24/50.81. Recomputed ×4.07 against ×4.31 (`probe_superposition_Nstar.csv`).
31. Mean pairwise cosine 0.70–0.75 and ≤ 64 informative coordinates (F:177–184).

**Citations.** All 24 cited keys exist in `paper/references.bib`, and the build has no undefined references. The uses match `related/related_work.md`:
- Garg et al.: linear-versus-nonlinear split; see m2 for the scope of the necessity claim.
- Bangachev et al.: margin version.
- Wang et al.: exact-arithmetic Θ(k).
- Amir et al.: injectivity.
- Jiang et al.: encoded but not used.
- Dey et al. and Li et al.: per-object tokens.
- Arora et al. and Summers-Stay et al.: compressed-sensing view of sums.

Four entries remain unverified (M5).

**Round-1 status.**
- *Theory MAJORs (2, 3, 6, 8, 17):* all resolved.
- *Experiments MAJORs:*
  - 3, 4, 6, 7 and 9 are resolved.
  - 8 (floor artefact) is resolved for the planner but **reintroduced** for the named-world selection probe (M2), together with theory item 14b (extrapolation below the grid).

**Anonymity.** No identifying strings in the PDF text or metadata. Main text is exactly 4 pages, within the F3ML Regular limit.
