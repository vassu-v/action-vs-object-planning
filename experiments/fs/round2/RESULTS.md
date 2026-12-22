# Round 2: named-world controls (M2–M4 of round2_full, MAJOR 3–5 of round2_blind)

Files: `setdec.py` (new runs), `analyze.py` (all numbers below), `tables.md` (complete tables,
all methods, all d), `summary.csv` (method × d × N: top-1, kappa, seed-bootstrap CIs),
`n50.csv` (pooled kappa and N at kappa = 0.5 per method × d), `slopes.csv`,
`plots/named_{top1,kappa}_vs_N.{png,pdf}`, `plots/named_pooled_kappa_vs_d.{png,pdf}`,
raw rows in `logs/setdec_*.jsonl`.

## What was run

* **Learned set decoder + fixed rank step** (the M4 control). An MLP (d → 512 → 512 → 640, BCE)
  maps the pooled vector z to the indicator of which of the 640 known names (600 distractor
  names, 40 target names) are present. A parameter-free step then does what OMP's decoder does:
  target = argmax over the 40 target-name logits; distractor set = top N−1 distractor logits
  ("N given") or every distractor with p > 0.5 ("N inferred"); slot = 1 + #(distractors sorting
  before the target). The learner therefore gets the dictionary only implicitly, through
  training, plus N (or not) and the name order through the rank step. This is the same side
  information OMP gets.
* Budgets are the slot heads' budgets: 600 episodes / 700 full-batch epochs (= `slot_orig`),
  20k episodes / 6000 steps of 256 (= `slot_big`, `slotg_big`), 100k / 15000 steps
  (= `slot_big5x`, `slotg_big5x` of `r3data`). The training pool comes from the same rng as
  `r3.py`, so it is the slot heads' pool. The eval worlds are the same worlds too: OMP was
  recomputed on them and matched the logged OMP on 520/520 episodes (d = 32, seed 0).
* **OMP without N**: same dictionary, no N, no object count (the pooled vector is used at its
  own scale). OMP stops when the best normalised atom–residual correlation drops below
  0.75·sqrt(2 ln M / d), capped at min(127, d−1) atoms. Distractors = selected distractor atoms
  with coefficient > ½ × the target atom's coefficient. The constant 0.75 was picked from
  {0.75, 1, 1.25} on 135 worlds from a separate rng, not on the eval worlds.
* d ∈ {32, 64, 128, 256, 512}, seeds 0–2, N grid {2,4,6,8,10,12,15,20,25,30,40,50,60}, 40 worlds
  per N. Slot heads and the original OMP are re-analysed from `logs/r3_named_*.jsonl`
  (5 seeds) and `logs/r3_named_data.jsonl` (100k heads, d 64–256, 3 seeds).
* **Cut for time:** at d = 512 the 100k set decoder has **one seed** (seed 0). Seeds 1 and 2
  at d = 512 ran with the 600 and 20k budgets only. So no d-slope for the 100k set decoder
  includes d = 512. Everything else has ≥ 3 seeds.

## Metric

kappa(N) = (top-1 − 1/N)/(1 − 1/N), where 1/N is uniform choice among the N docs files.
kappa = 0 is chance and kappa = 1 is perfect. "N at kappa = 0.5" is a log-linear interpolation
of the seed-mean curve. If kappa(2) < 0.5 it is reported as **"<2"**, with no extrapolation
below the grid. CIs are percentile bootstraps over seeds. Slopes are fitted per seed (pooled
kappa or pooled top-1 on log2 d) and then bootstrapped over seeds. Chance lines are drawn in all
plots (1/N on the top-1 plot, 0 on the kappa plots).

## Main table: pooled kappa (mean over the 13 N values) [95% CI], and N at kappa = 0.5

| method | d=32 | d=64 | d=128 | d=256 | d=512 |
|---|---|---|---|---|---|
| OMP (dict + N) | −0.016 [−.030,.010]; <2 | 0.019 [.009,.025]; <2 | 0.155 [.148,.160]; 4.8 | 0.369 [.361,.379]; 10.0 | 0.597 [.588,.612]; 19.8 |
| OMP (dict, no N) | −0.069; <2 | −0.056; <2 | 0.062 [.052,.070]; 2.8 | 0.271 [.240,.295]; 8.2 | 0.495 [.487,.504]; 14.8 |
| set dec. 20k + rank, N given | −0.002; <2 | 0.053 [.042,.073]; <2 | 0.125 [.115,.140]; 3.1 | 0.254 [.226,.284]; 6.3 | 0.401 [.396,.406]; 9.2 |
| set dec. 100k + rank, N given | 0.025; <2 | 0.073 [.059,.093]; 2.2 | 0.163 [.135,.184]; 3.7 | 0.310 [.292,.326]; 7.5 | 0.468 (1 seed); 13.2 |
| set dec. 20k + rank, N inferred | 0.008; <2 | 0.005; <2 | 0.066; 2.3 | 0.205; 5.5 | 0.300; 7.0 |
| set dec. 600 + rank, N given | 0.013; <2 | 0.015; <2 | 0.015; <2 | 0.024; <2 | 0.021; <2 |
| slot head 600 (slot_orig) | −0.007; <2 | −0.003; <2 | 0.011 [.002,.020]; <2 | 0.024 [.008,.033]; <2 | 0.031 [.019,.042]; <2 |
| slot head 20k (slot_big) | 0.012; <2 | 0.006; <2 | 0.031 [.014,.049]; <2 | 0.053 [.046,.060]; <2 | 0.052 [.031,.073]; <2 |
| goal-cond. slot head 20k (slotg_big) | −0.005; <2 | 0.021; <2 | 0.042 [.029,.055]; <2 | 0.056 [.039,.073]; <2 | 0.088 [.069,.106]; <2 |
| slot head 100k (slot_big5x) | – | 0.021; <2 | 0.032; <2 | 0.087 [.069,.103]; <2 | – |
| goal-cond. slot head 100k | – | 0.023; <2 | 0.044; <2 | 0.098 [.079,.113]; <2 | – |

Per-N kappa with CIs is in `tables.md` and `summary.csv`.

## Per-doubling slopes of pooled kappa (d = 32–512 unless noted; seed-bootstrap CI; seeds > 0)

| method | slope / doubling, all d | d = 128 → 512 |
|---|---|---|
| OMP (dict + N) | +0.158 [+0.154, +0.160] 3/3 | +0.221 [+0.214, +0.232] |
| OMP (dict, no N) | +0.146 [+0.144, +0.147] 3/3 | +0.217 [+0.209, +0.226] |
| set dec. 20k + rank (N given) | +0.101 [+0.099, +0.104] 3/3 | +0.138 [+0.128, +0.144] |
| set dec. 100k + rank (N given), d 32–256 | +0.095 [+0.088, +0.101] 3/3 | +0.147 (128–256) |
| set dec. 20k + rank (N inferred) | +0.078 [+0.074, +0.085] 3/3 | +0.117 [+0.116, +0.119] |
| set dec. 600 + rank | +0.002 [+0.000, +0.004] 3/3 | +0.003 [−0.003, +0.014] |
| slot head 600 | +0.010 [+0.006, +0.015] 5/5 | +0.010 [+0.003, +0.017] |
| slot head 20k | +0.013 [+0.005, +0.019] 4/5 | +0.011 [−0.003, +0.020] |
| goal-cond. slot head 20k | +0.022 [+0.019, +0.026] 5/5 | +0.023 [+0.009, +0.037] |
| slot head 100k, d 64–256 | +0.033 [+0.020, +0.043] 3/3 | +0.055 (128–256) |
| goal-cond. slot head 100k, d 64–256 | +0.038 [+0.023, +0.051] 3/3 | +0.054 (128–256) |

The same slopes on raw top-1 are in `slopes.csv` (OMP +0.128, set dec. 20k +0.078, slot_big
+0.011, slotg_big +0.018 per doubling).

## Findings

1. **The N50 ≈ 2 figures are a floor artefact.** With kappa, every slot head at every d and
   budget has kappa(2) < 0.5, so its collapse point is "<2". The earlier N50 values of
   1.5–2.2 for the slot heads and 1.4–1.9 for OMP at d ≤ 64 must be reported as "<2". The
   d-dependence that remains for the slot heads is in pooled kappa, not in a collapse point.
2. **"Near chance" needs to be stated precisely.** The slot heads are above chance at d ≥ 128.
   The CIs exclude 0 (e.g. slot_big 0.053 [.046, .060] at d = 256; slotg_big 0.088 at d = 512),
   and kappa rises slightly with d (+0.01 to +0.04 per doubling). But they recover at most
   about 10% of the above-chance range. On pooled raw top-1 against pooled chance (mean 1/N
   over the grid = 0.114) the slot heads reach 1.4–1.7× chance (0.16–0.19), not 3×. The 3×
   figure holds only against 1/(N+2) at large N.
3. **Where OMP is above chance:** not at d = 32 (−0.016, CI spans 0). Marginally at d = 64
   (0.019 [.009, .025], from isolated N values). Clearly at d ≥ 128 (0.155 / 0.369 / 0.597).
   At d ≤ 64 the named world therefore cannot separate "z lacks the information" from "the
   learner fails". Any learning-vs-capacity claim must be restricted to d ≥ 128.
4. **Sensitivity to side information.** Taking N (and the object-count scale) away from OMP
   costs 0.09–0.10 pooled kappa at d ≥ 128 (N at kappa 0.5: 4.8 → 2.8, 10.0 → 8.2,
   19.8 → 14.8) and pushes d ≤ 64 below chance. The d-slope is almost unchanged
   (+0.146 vs +0.158 per doubling). N is useful side information, but it is not what makes
   OMP scale.
5. **The learned set decoder closes most of the gap. The slot heads' deficit is mainly the
   rank function they must learn, not z → name-set decoding.** At the slot heads' own 20k
   budget, the set decoder + fixed rank reaches 0.125 / 0.254 / 0.401 pooled kappa at
   d = 128 / 256 / 512. That is 81% / 69% / 67% of OMP, against 20% / 14% / 9% for slot_big
   and 27% / 15% / 15% for the goal-conditioned slot head. At 100k it matches OMP at d = 128
   (0.163 vs 0.155) and reaches 84% at d = 256 (0.310 vs 0.369). The 100k slot head at d = 256
   reaches 0.087–0.098. Its d-slope (+0.10 per doubling) is 64% of OMP's; the slot heads'
   slopes are 0.01–0.04. Even with N inferred from its own probabilities, the set decoder
   (0.205 / 0.300 at d = 256 / 512) beats every slot head by 3–4×.
6. **What does not close.** At 600 episodes the set decoder is also at chance (≤ 0.024), so at
   the original small budget every learned readout fails. The set decoder also stays below OMP
   at d = 256–512 (kappa at N = 10, d = 512: 0.44–0.69 vs 1.00), so a smaller residual gap
   remains in learning z → set at these budgets.

### Suggested restatement for the paper

"In the named world, an explicit decoder (OMP) recovers the target's slot well above chance for
d ≥ 128 (pooled kappa 0.16 / 0.37 / 0.60 at d = 128 / 256 / 512; +0.16 per doubling of d) and
is at chance for d ≤ 64. A learned set decoder (z → present names) followed by a fixed rank
step, trained on the same 20k episodes as the slot head, reaches 0.13 / 0.25 / 0.40 (+0.10 per
doubling), and 0.16 / 0.31 with 100k episodes. Slot-indexed heads, with or without the target
name as goal, reach only 0.03–0.10 (+0.01 to +0.04 per doubling), and their collapse point is
below the smallest tested N (<2) at every d. The information is present in z for d ≥ 128 and is
largely learnable as a set. What the slot heads fail to learn at these budgets is the
composition with the rank function (counting which names sort before the target), not the
decoding of z. A residual gap to OMP (about 20–30% of its kappa at d ≥ 256) remains for the
learned set decoder. At 600 episodes every learned readout is at chance."

Caveats: the set decoder's d = 512 / 100k cell has one seed. The OMP stopping constant was tuned
(lightly, on separate worlds). The MLP width of the set decoder (512) is larger than the slot
head's FileArgNet; this run does not separate width from output parameterisation.
