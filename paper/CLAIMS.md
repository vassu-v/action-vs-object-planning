# Claims → evidence (round 4 draft)

Every number in `main.tex` (abstract, main text, captions, Table 1) and in the main appendix
tables, with the file it comes from. Paths are relative to the repository root.

Abbreviations:
`R3` = `experiments/fs/round3/RESULTS.md`, `SJ` = `experiments/fs/round3/summary.json`
(rows and slopes, 95% t-intervals over training seeds, written by `experiments/fs/round3/analyze.py`),
`X` = `paper/figures/extra_rows.json` (written by `paper/figures/extra_rows.py`: 600-episode rows and
OMP κ = 0.5 points, same method as `analyze.py`), `COH` = `experiments/fs/round3/coherence.txt`,
`R2` = `experiments/fs/round2/RESULTS.md`, `S` = `experiments/synthetic/RESULTS.md`,
`F` = `experiments/fs/RESULTS.md`, `D` = `theory/derivations.md`.

Generated, not typed: Table 1 (`paper/tab_main.tex`), Table 4 (`paper/tab_named.tex`) and Table 5
(`paper/tab_perN.tex`) are written by `paper/figures/gen_tables.py` from SJ and X. Figures:
`paper/figures/gen_figures.py` writes `fig_main` (both panels from SJ), `fig_synthetic` (from
`experiments/synthetic/results/{nstar,mlp_gauss,mlp_long}.csv`) and `fig_noise`
(`experiments/synthetic/results/noise_nstar.csv`). Rebuild order:
`python paper/figures/extra_rows.py && python paper/figures/gen_tables.py && python paper/figures/gen_figures.py`.

Run labels used in the appendix: [r1] = round-1 logs (`experiments/fs/logs/r3_named_*.jsonl`),
[r2] = `experiments/fs/round2/logs/setdec_s*.jsonl`, [r3] = `experiments/fs/round3/logs/ctl*.jsonl`.

## Criterion for "above chance"

One criterion everywhere: the 95% t-interval of pooled κ over training seeds excludes 0
(SJ `lo` > 0). Applied to the statements:

| Statement | Check |
|---|---|
| OMP "clearly above chance from d = 128" | SJ OMP (dict + N) lo 0.150 / 0.352 / 0.588 at d = 128 / 256 / 512 |
| OMP "at most on the boundary of chance" at d = 64 | SJ OMP d = 64: 0.017 [0.0001, 0.033] (lower bound rounds to 0.000) |
| "every readout of z has κ ≤ 0.073" below d = 128 | SJ rows d = 32, 64 (max: set dec. 100k [r2] d = 64, 0.073); X 600-episode rows ≤ 0.015. Pointers are excluded: they read objects, not z |
| "A few intervals exclude 0 (the set decoders at d = 64)" | SJ: set dec. 20k [r2] d = 64 [0.010, 0.097]; 100k [r2] d = 64 [0.030, 0.117]; 100k [r2] d = 32 [0.009, 0.041]; goal-cond. slot 20k d = 64 [0.010, 0.032] (all four listed in App. C) |
| 600-episode slot head above chance at d = 256, 512 (App. C) | X: 0.024 [0.003, 0.044], 0.031 [0.012, 0.050] |

## Abstract

| Claim | Source |
|---|---|
| 0.60 (OMP) and 0.36 (set decoder + fixed rank) at d = 512, five training seeds | SJ `OMP (dict + N)` d=512 0.603 (n=5); `set dec. h512 b20k + fixed rank, N given` d=512 0.364 (n=5) |
| Slot heads ≤ 0.09 | SJ, all 20k slot-head rows at d ≤ 512: max 0.088 (`goal-cond. slot head h256 20k`, d = 512) |
| Width and set supervision do not explain it | R3 §A, §C; SJ (see Sec. 3.3 rows below) |
| Learned rank step keeps under half | SJ two-stage / fixed: 0.060/0.140 = 0.43, 0.132/0.260 = 0.51, 0.169/0.364 = 0.46 |
| Rank head given the true set is weak | SJ `learned rank trained on true set, input = true set` 0.356 / 0.340 / 0.340 |

## Section 1 (introduction)

| Claim | Source |
|---|---|
| Wang et al. 2026: dimension 2k suffices in exact arithmetic; limits from learnability | `related/related_work.md` l.87–90 (arXiv 2601.20844 v2 HTML) |
| Five seeds per readout, three for two reference readouts | SJ n: OMP no N and [r2] set decoders n = 3, all others used in the main text n = 5 |
| Gupta (2026) proposed a readout-independent ceiling | Research Square rs-10086987 (bib entry `gupta2026pooling`); App. D |

## Section 2 (setting and known limits)

| Claim | Source |
|---|---|
| Prop. 1, Prop. 2 (now App. A), Thm. 3 (now App. A) statements and proofs | theorems.tex; D §3, §5, §6; appendix A |
| NNLS N* ≈ d/(2 log(M/d)); OMP d ≳ KN log M; matched filter 8N log(M/δ) per fixed S, N² log M for all S | D §7, §8; appendix A (Fact, Thm. `thm:mf`, Prop. `prop:mf-unif`) |
| √d only with absolute post-pooling noise, N ≫ σ²/σn²; agent adds no noise | D §6; Remark `rem:regimes`, `rem:noise-model` |
| Remark `prop:dpi`: readouts using only z and world constants lower-bound the Bayes accuracy | definition of Bayes accuracy |

## Section 3 (filesystem world)

| Claim | Source |
|---|---|
| World: (g(content)+g(meta)+g(path))/√3, 40 target names, 600 distractors, N ~ U{2..60}, d 32–512 | F:331–347; R2 l.11–20; R3 "Setup" |
| Pooled chance top-1 0.114 | `experiments/fs/round2/tables.md` pooled chance column (0.1136) |
| Learned readouts 20 000 episodes, 6000 steps of 256; pointers 3000 episodes | R3 "Setup"; R3 §E heading |
| Position outputs restricted to the N document slots | R3 §D ("mask mN"); `experiments/fs/round3/ctl.py` docstring |
| Two set-decoder runs differ at d = 512 by more than either interval | SJ: [r2] 0.401 [0.389, 0.413] (n=3) vs [r3] 0.364 [0.347, 0.382] (n=5); different initialisation seeds (`setdec.py` seed 1000·d+seed+31 vs `ctl.py` seed) |
| OMP κ 0.60 at d = 512; set decoder 0.36 | SJ (above) |
| Set decoder, N inferred: 0.20 (d=256), 0.29 (d=512); "three to five times every slot head" | SJ `set dec. h512 b20k + fixed rank, N inferred` 0.196 / 0.290; slot-head maxima at d=256 0.061, d=512 0.088 → ratios 3.2–5.2 |
| d = 128: 0.077 vs at most 0.042 | SJ N-inferred d=128 0.077; max slot head d=128 0.042 (goal-cond. 20k [r1]) |
| Width: slot head h512 vs h256 changes κ by ≤ 0.012 | SJ mN rows: 0.015 vs 0.023, 0.056 vs 0.061, 0.068 vs 0.056 |
| Set decoder h256 costs ≤ 0.054; about 4–6× slot heads | SJ 0.136/0.236/0.310 vs 0.140/0.260/0.364; ratios vs max slot head (h256/h512 mN): 0.136/0.023 = 5.9, 0.236/0.061 = 3.9, 0.310/0.068 = 4.6 |
| Aux 640-label loss changes κ by ≤ 0.012 | SJ aux256 vs slot256: −0.002, −0.012, +0.012; aux512 vs slot512: +0.001, −0.005, +0.008 |
| Learned rank keeps 43–51% | SJ (see Abstract) |
| End to end falls to slot-head level | SJ e2e 0.034 / 0.059 / 0.071 vs slot heads 0.015–0.068 |
| Rank head on true set κ ≈ 0.35; ≈ 0.1 at N = 60 | SJ 0.356/0.340/0.340; cells N=60: 0.11 (d=256), 0.13 (d=512); R3 §B |
| Slot heads fit training sets almost perfectly at width 512, d = 128 | R3 §A last bullet (training top-1 ≈ 1.00 on first 4000 episodes, held-out κ 0.015) |
| 100k, one seed: order unchanged, slot heads ≤ 0.12 | SJ b100k rows: fixed rank 0.316/0.464, two-stage 0.191/0.286, slot h512 0.084/0.109, aux 0.098/0.123 |
| Pointer, query from z: 0.43 / 0.68 / 0.86 | SJ `pointer, pooled-only query (ptr_p)` 0.434 / 0.675 / 0.856 |
| Constant query does almost as well; z-query adds about 0.1 at d = 128, 256 | SJ `ptr_g` 0.331 / 0.570 / 0.837; differences 0.103, 0.105, 0.019 |
| Constant query = learned constant (`Gl = torch.ones`), not a goal | R3 §E; reviews/round3_full.md M4 |
| NNLS N* = 24.5 at d = 64, M = 256 | S table l.104 (NNLS + Σw=1, M=256, d=64) |
| Name dictionary coherence matches iid Gaussian | COH (mean |cos| 0.0499 vs 0.0498 at d=256; all d in App. C) |
| Content acts as noise at σn/σ = 1/√N; beyond 0.3 for N ≤ 11 | COH effective σn/σ (0.70, 0.50, 0.31, 0.22, 0.16, 0.13 at N = 2…60); synthetic noise grid max 0.3 (S:186–193); 1/√11 = 0.302 |
| Names carry 7–21% of ‖z‖² | COH energy shares |
| No content-free ablation | R3 "Cut for time" |

## Section 4 (related work, limitations)

| Claim | Source |
|---|---|
| Weller et al.: bound on top-k sets by dimension | `related/related_work.md` l.82–85 |
| Bangachev et al.: d = Θ(k log(n/k)) at margin Θ(k^{-1/2}) | `related/related_work.md` l.92–95; round-3 blind review citation check |
| Garg et al.: linear readout lower bound | `related/related_work.md` §0; round-3 blind review citation check (Ω((k²/log k) log(m/k))) |
| Talhi et al.: bottleneck at the sum/mean readout | round-3 blind review citation check |
| Seeds 3–5; 1 for 100k controls | SJ n columns |

## Appendix tables and paragraphs

| Table / paragraph | Source |
|---|---|
| Table `tab:full` (Gaussian N*), synthetic summary (7.5/22.0/72.8; ×1.25–3.4; c = 1.11, 1.06–1.40, 11 cells) | S:97–107, S:132–135, S:272; `results/fits.csv` |
| Donoho–Tanner comparison: measured/predicted 1.17 (1.09–1.28), 6 cells with d/M ≤ 1/8 | S:137–139 |
| Noise: 5.3/7.6/11.6; ×1.43, ×1.53; 2.1–2.2 below Fano at σn/σ = 0.3 (11/5.3, 17/7.6, 26/11.6); 2.1–4.0 over all levels (77/19.3 = 4.0 at 0.03) | S:186–200; Table `tab:noise` |
| MLP N* 3.8 / 6.8 / 12.8; 11.5 at 12k steps (one seed) | S:233–237; `gen_figures.py` output (3.78, 6.83, 12.80; 11.46) |
| Table `tab:noise` + Fano / ML rows; separate run (23.8 vs 24.5) | S:186–193 |
| MF vs Thm bound: 2.4–4.1×, 11.5 vs 4.2; centred/uncentred hash; tiling | S:144–175 |
| Exact-LP check 24.5 → 24.7, 5.5 → 6.0; 144 560 trials | S:325–331, S:355 |
| MLP goal-conditioned 0.70 / 0.47 / 0.26; seeds; 12k-step values | S:241–258 |
| Named world: OMP 741 atoms, rescaling by total object count, 2N+7 atoms; OMP without N stopping rule; 520/520 identity check | R2 l.11–33; COH ("full dict M 741"); reviews/round3_full.md m13 |
| Learned-readout architectures (set, slot, aux, rank heads; budgets) | R3 "Setup" table; `experiments/fs/round3/ctl.py` docstring |
| Output masks: ≤ 0.003 change for slot heads; +0.015–0.021 for two-stage rank | R3 §D; SJ mN vs mF rows |
| Replicate discrepancy [r2] vs [r3] | SJ (see Sec. 3 row) |
| "Above chance at small d" paragraph | SJ, X (see criterion table) |
| Table `tab:named` (every cell) | generated from SJ and X by `gen_tables.py` |
| Table `tab:perN` | SJ `cells` (N = 2, 4, 10, 20, 60) |
| Slot head training top-1 0.29 / 0.44 / 0.61 / 0.92; 1.00 at d = 512 | F:425–431 |
| Pointer paragraph (within 0.02; 0.331 vs 0.434; 0.570 vs 0.675) | SJ ptr rows; R3 §E |
| Coherence table values, energy shares, atoms 11/26/94, σn/σ measured 0.70/0.31/0.13 | COH |
| Compute: round-3 controls ≈ 1 h 10 min wall, ≈ 3 CPU-hours | `experiments/fs/round3/logs/*.out` (15 runs of 579–761 s at 20k, 844 + 1026 s at 100k, three processes) |
| Original agent: 140/140 zero goal term, 10/10 same first choice, 91/140 ties | F:123–139 |
| Dense Refactor success traced (first choice `src/main.py`) | F:133–134 |
| Baseline table; working-directory reproducibility (90/140, 140/140) | F:79–90, F:149–166 |
| First controlled world: slot .089/.088; pointer 0.94–0.99; constant query 1.00; z-only query 0.28; template 1.00; target embedding constant, metadata unique | F §3a/3b, F:222–244; reviews/round3_full.md M4(a) |
| Planner level; no-op loops; ties | F:258–322 |
| Encoder ≤ 64 informative coordinates; cosine 0.70–0.75 | F:177–184; D §11 |
| App. D: OMP κ = 0.5 point 4.8 / 9.8 / 20.0 (5 seeds), ×4.2 vs formula ×2.9 | X `omp_n50` (4.79, 9.79, 20.00); `gen_figures.py` roots (21.77 → 62.83) |
| App. D: learned readouts span κ ≈ 0.06–0.36 at d = 512 | SJ d=512 rows (slot h256 0.056 … set dec. fixed rank 0.364) |
| Superposition probe 12.5 / 18.7 / 30.2 / 50.8; ×4.1 vs ×4.3; 1.4–1.5× | F:455–459; `probe_superposition_Nstar.csv` |
| Prop. `prop:gauss`, Remark `rem:gauss` | D §1 |

## Not supported / deliberately not claimed

- No claim for d ≤ 64 in the named world: OMP's interval touches 0 there.
- No claim that the fixed rank step's advantage transfers to a world where the order is unknown:
  the step is hand-coded with the name order and N.
- No claim about continuous open-set objects or image encoders (Sec. 2, Scope).
- The per-state task-frequency ceiling of the original agent was never measured (App. C).
- The contents-free and centred-metadata ablations were not run (Sec. 3.5, App. C).
- The rank heads were not given the name order or noise-augmented training sets.
- The 3600/3600 "pointer with z zeroed" figure from a parallel session (REVIEW_LOG round 2) has no
  result file in this repository and is not used.
- The synthetic per-object scorer (100%) is trivial by construction and is not used as evidence.
