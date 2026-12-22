# Claims → evidence (round 3 draft)

Every number in `main.tex` (abstract, main text, figure captions) and in the main appendix
tables, with the file it comes from. Paths are relative to the repository root.

Abbreviations:
`R2` = `experiments/fs/round2/RESULTS.md`, `T2` = `experiments/fs/round2/tables.md`,
`n50` = `experiments/fs/round2/n50.csv`, `sl` = `experiments/fs/round2/slopes.csv`,
`S` = `experiments/synthetic/RESULTS.md`, `F` = `experiments/fs/RESULTS.md`,
`D` = `theory/derivations.md`.
Figures: `paper/figures/gen_figures.py` regenerates `fig_thresholds` (panel a from `n50`,
panel b from `experiments/synthetic/results/{nstar,mlp_gauss,mlp_long}.csv`) and `fig_noise`
(from `experiments/synthetic/results/noise_nstar.csv`). `fig_named_kappa_vs_N` is a copy of
`experiments/fs/round2/plots/named_kappa_vs_N.pdf`, written by `experiments/fs/round2/analyze.py`.

## Abstract and introduction

| Claim | Source |
|---|---|
| κ = (acc − 1/N)/(1 − 1/N); pooled over N = 2…60 (13-point grid) | R2 "Metric" (l.37–43); R2 l.29 (grid) |
| OMP slope +0.158 per doubling; set decoder 20k +0.101 | sl rows `OMP (dict + N),kappa,all d` (0.1576) and `set dec. 20k + rank (N given),kappa,all d` (0.1007); R2 l.67, l.69 |
| κ 0.60 (OMP) and 0.40 (set decoder) at d = 512 | n50 rows (0.5972, 0.4006); R2 l.49 |
| Slot heads +0.01 to +0.04 per doubling | sl: slot_orig 0.0101, slot_big 0.0127, slotg_big 0.0220, slot_big5x 0.0330, slotg_big5x 0.0376 |
| Slot heads κ ≤ 0.10 | n50: largest slot-head value 0.0978 (goal-cond. 100k, d = 256) |
| Every readout near chance for d ≤ 64 | n50 rows d = 32, 64 (largest: set dec. 100k 0.073 at d = 64; OMP 0.019); R2 finding 3 (l.94–97) |
| Formula of Gupta (2026), d/(2(N−1)) = ln N; roots 8.5/13.4/21.8/36.6/62.8 | `gen_figures.py` prints the roots; D §0 table |
| Goal-blind cap, support recovery, √d under absolute noise | theorems.tex `prop:blind`, `prop:ident`, `thm:fano`; D §3, §5, §6 |
| Gupta (2026) bibliographic data | Research Square article page rs-10086987, opened 2026-12-22 (title, author, v1, DOI) |

## Sections 2–3 (setting, scope, known limits)

| Claim | Source |
|---|---|
| Prop. 1, Prop. 2, Thm. 3 statements and proofs | theorems.tex; D §3, §5, §6; appendix A |
| Thm. 3 needs S uniform on N-subsets, independent of (C, η) | D §6 (Lemma uses H(S) = log C(M,N) and the without-replacement trace) |
| NNLS N* ≈ d/(2 log(M/d)); no ceiling for d ≥ M; OMP d ≳ KN log M | D §8 (cited results; Fact in appendix A) |
| Matched filter d ≥ 8N log(M/δ) per fixed S; d ≳ N² log M for all S | D §7 Thm 7.1, Prop. 7.2 |
| Garg et al.: Ω̃(N² log(M/N)) necessary for per-feature linear readout | `related/related_work.md` §0 item 1 and §2; reviews/round2_full.md m2 |
| ML union bound agrees with Fano up to constants and log(NM) vs log(M/N) | D §6 Prop. 6.4; appendix paragraph after `prop:ml` |
| Agent adds no noise to z | D §6.4; theorems.tex `rem:noise-model` |

## Section 4.1 (learnability gap, named world)

| Claim | Source |
|---|---|
| World design: names embedded, (g(content)+g(meta)+g(path))/√3, 40 target names, 600 distractors, N ~ U{2..60}, d 32–512 | F:331–347; R2 l.11–20 |
| Pooled chance top-1 0.114 | T2 l.67–75 (pooled chance column) |
| Set decoder d → 512 → 512 → 640, BCE, rank step, same budgets and pools as slot heads | R2 l.11–22; `experiments/fs/round2/setdec.py` docstring |
| OMP without N: stopping rule 0.75·sqrt(2 ln M/d), constant tuned on 135 separate worlds | R2 l.24–28 |
| OMP κ −0.016 [−0.030, 0.010] (d=32), 0.019 (d=64), 0.155/0.369/0.597 (d=128/256/512) | R2 l.49; n50 |
| OMP slope +0.158 [0.154, 0.160] | sl `OMP (dict + N),kappa,all d` |
| OMP κ=0.5 point 4.8 / 10.0 / 19.8 | n50 (4.7764, 10.0000, 19.7607); R2 l.49 |
| OMP without N loses 0.09–0.10 at d ≥ 128; slope +0.146 | n50 (0.062/0.271/0.495 vs 0.155/0.369/0.597); sl 0.1455; R2 l.98–101 |
| Set decoder 20k 0.125/0.254/0.401, slope +0.101 [0.099, 0.104]; 81/69/67% of OMP | n50; sl; R2 l.104–106 |
| Set decoder 100k 0.163/0.310 (d=128/256) | n50; R2 l.107–108 |
| Set decoder with N inferred 0.205/0.300 (d=256/512) | n50; T2 l.33–34 |
| Slot head 20k 0.031/0.053/0.052; goal-cond. 20k 0.042/0.056/0.088; 100k 0.087 and 0.098 (d=256) | n50; R2 l.55–59 |
| Slot heads slightly above chance at d ≥ 128 (CIs exclude 0) | n50 pk_lo > 0 for every slot head at d ≥ 128 (smallest: slot_orig d=128, 0.0014) |
| Raw top-1 1.4–1.7× pooled chance at d ≥ 256 | T2 l.114 (1.37×), l.120 (1.66×), l.123 (1.60×), l.126 (1.68×) |
| κ(2) < 0.5 at every d and budget for slot heads, so "<2" | T2 slot-head rows, N=2 column (max 0.35); R2 finding 1 (l.84–87) |
| 600 episodes: every learned readout κ ≤ 0.031 | n50: max set dec. 600 0.024, slot_orig 0.031 (d=512) |
| Residual gap: κ(10) at d=512 0.44 (20k) and 0.69 (100k, one seed) vs 1.00 | T2 l.24, l.29, l.9 |
| Set decoder width 512 exceeds the slot head's | R2 l.132–133 |

## Section 4.2 (synthetic)

| Claim | Source |
|---|---|
| Codebooks Gaussian/Rademacher/hash; d ≤ 256; M ≤ 1024 | S:41–48 |
| d = 128, M = 256: matched filter 7.5, OMP 22.0, NNLS + Σw=1 72.8 | S:100, S:103, S:106 |
| M = 64 → 1024 lowers N* by ×1.25–3.4 (uncensored); ≥ 4.2 for NNLS at d = 64 (56+ vs 13.3) | S:272; Table `tab:full` (S:97–107) |
| c = 1.11 (1.06–1.40, 11 cells) | S:132–135; `experiments/synthetic/results/fits.csv` |
| 1.17 × Donoho–Tanner small-δ value, d/M ≤ 1/8 | S:137–139 |
| σ_n/σ = 0.3: 5.3, 7.6, 11.6; ×1.43, ×1.53 | S:188–190, S:200 |
| NNLS 2.1–4.0 below Fano | S:197 |
| MLP N* 3.8 / 6.8 / 12.8 vs NNLS 9.0 / 24.5 / 72.8 | S:233–236; `gen_figures.py` output (3.78, 6.83, 12.80) |
| 12k steps: N* 11.5 at d = 64, seed 0 only | S:109, S:237; `results/mlp_long.csv` (11.46) |

## Section 4.3 (original agent)

| Claim | Source |
|---|---|
| 10 training seeds | F:73–76 |
| Goal term 0 for every first-step candidate, 140/140 | F:124–126 |
| Same first choice across the seven tasks, 10/10 seeds | F:127–128 |
| 91/140 first steps decided by ties | F:135–139 |

## Section 5 (limitations)

| Claim | Source |
|---|---|
| Script-runner bug writes "can't open file" into a hashed log | F:157–165 |
| Per-state task frequencies not measured | "Not supported" list below |

## Appendix tables and paragraphs

| Table / paragraph | Source |
|---|---|
| Table `tab:full` (Gaussian N*) | S:97–107 |
| Table `tab:noise` + Fano / ML rows; separate run (23.8 vs 24.5) | S:186–193 |
| MF vs Thm bound: 2.4–4.1×, 11.5 vs 4.2 | S:144–148 |
| Uncentred / centred hash; tiling | S:153–175 |
| Exact-LP check 24.5 → 24.7, 5.5 → 6.0 | S:325–331 |
| 144 560 trials | S:355 |
| MLP goal-conditioned 0.70 / 0.47 / 0.26; seeds; 12k-step values | S:241–258 |
| Baseline table (the "resolver agent" is "Variant A" in the code) | F:79–90 |
| Working-directory reproducibility (90/140, 140/140) | F:149–166 |
| First-step dump details (242/530 candidates; .log prob 0.0000; 7 and 8 seeds; 120/120) | F:118–147, F:168–173 |
| Encoder ≤ 64 informative coordinates; cosine 0.70–0.75 | F:177–184; D §11 |
| First controlled world: slot .089/.088; pointer 0.94–0.99 (.989/.989/.973/.936); ablation 1.00/.28/template 1.00 | F:222–223, F:238–244 |
| Planner level: .18–.24; slope +0.007 [−0.003, +0.017], 6/10; 7.3 [6.1, 9.1] … 11.4 [8.3, 24.4]; p(2) 0.39–0.56 | F:258, F:276–298 |
| No-op loops 48–82%; 68% ties | F:308–322 |
| Named-world readout details, 520/520 identity check | R2 l.11–33 |
| Table `tab:named` (all cells) | n50 (pooled_kappa and n50 columns, printed by a one-off script from n50) |
| Slope row of `tab:named` | sl kappa rows (0.1576, 0.1455, 0.1007, 0.0101–0.0376) |
| Raw top-1 slopes +0.128 / +0.078 / +0.011 / +0.018 | sl top1 rows (0.1282, 0.0780, 0.0111, 0.0179) |
| Slot head training top-1 0.29 / 0.44 / 0.61 / 0.92; 1.00 at d = 512 | F:425–431 |
| Superposition probe 12.5 / 18.7 / 30.2 / 50.8; ×4.1 vs ×4.3; 1.4–1.5× | F:455–459; `probe_superposition_Nstar.csv` |
| Prop. `prop:gauss`, Remark `rem:gauss` (exact limit (d/2) log((2N−1)/(N−1))) | D §1; reviews/round2_full.md m10, round2_blind.md m3 |
| Comparison table: OMP κ=0.5 point ×4.1 from d=128 to 512 (4.78 → 19.76) vs formula ×2.9 (21.77 → 62.83) | n50; `gen_figures.py` roots |
| OMP below formula: content vectors act as per-object noise | F:415 |
| Compute | S:81–87; F:480–487 |
| Counting example 277.7 nats / 400.6 bits; d ≥ 64, d ≥ 28 | D:279–281 |

## Not supported / deliberately not claimed

- The per-state task-frequency ceiling of the original agent was never measured, so the paper does not claim Prop. 1 explains the agent's collapse (stated as a limitation).
- No claim for d ≤ 64 in the named world: OMP is not clearly above chance there.
- No claim that width is irrelevant: the set decoder (width 512) is wider than the slot head.
- No claim about continuous open-set objects or image encoders (Sec. 2, Scope).
- The synthetic per-object scorer (100%) is trivial by construction and is not used as evidence.
- Position-Fano bound (Prop. 6.3 in D) is vacuous and is not used.
- The d-sweep reported by Gupta (2026) has no code or logs in the released repository; the paper says only that the released encoder cannot test d.
