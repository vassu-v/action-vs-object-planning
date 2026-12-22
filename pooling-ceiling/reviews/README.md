# Review log

Each round used three independent reviewer agents: a full reviewer (paper, source, data), a blind reviewer (built PDF only, author name removed) and a second-opinion reviewer. These are machine reviews, not peer review. This log records what they raised and what was done.

## Round 1: theory

Blind score 5/10.

| Raised | Action |
|---|---|
| The matched filter was presented as a ceiling; it is one decoder | Two limits separated throughout: information ceiling and matched-filter threshold |
| Missing the best linear estimator | LMMSE added to the random-code experiments |
| Slots proposition compared unequal budgets | Restated at equal total width, with the decoder named |
| Decoder assumed to know the codebook | Stated as an assumption; trained agents learn it |
| Noise model decides the scaling | Corollary for fixed noise after an unnormalised mean added (order sqrt(d)) |
| Tools are not new | Prior-work paragraph says so and narrows the contribution |

## Round 2: full paper

Scores 6, 6, 6. No errors found in theorems, proofs, tables or number macros.

| Raised | Action |
|---|---|
| Repair experiment lacks a control without the state; reviewers estimated 53-59% | Ran it, plus a harder variant. 58% without state against 79% with it. The claim that the state carried most of the information was wrong and is removed; abstract, Section 2, Fig. 4a and limitations rewritten |
| Planning accuracy needs a baseline | Always-move rate and balanced first-step accuracy added |
| Pool and slots compared with different readouts, width 128 only | Iterative readout run inside slots at widths 64 and 128; abstract states both directions; Slot Attention added to the table |
| Iterative readout is told N | Readout that estimates N gives the same result |
| Learning rates not tuned | Sweep added in the appendix |
| The corrected preprint has the same author | Disclosed, with a list of what stands |
| Normal intervals with 3-5 seeds | Student-t intervals |
| Identical Log and Archive rates in the audit table | Explained: Archive needs the log that the first task creates |

## Round 3: revised paper

Scores 7 (full), 6 (second opinion), 5 (blind). The full reviewer found no major issues; no reviewer found an error in the theory.

| Raised | Action |
|---|---|
| The state's 20 points in the repair experiment could come from aggregate counts (second opinion) | Tested. A policy given only files per directory scores 96%, above the pooled state's 79%. The paper now says this benchmark cannot test loss of object identity |
| "The interface, not pooling, produced the failures" is too broad: new policy, not the released agent (all three) | Claim limited to Summary Generation and to the replacement policy; pooling's share is stated as undetermined |
| Slots are given the goal's slot, the pool is not told which objects are present (blind) | Both readouts told the set. The pool then wins at widths 64 and 128, so the earlier width-64 reversal was a side-information effect; abstract and Section 5.2 changed |
| N at 70% compared with a zero-error ceiling | Table and Fig. 1b use the bound inverted at 70% |
| Graded norms oversold; not better at tested sizes | Said in the abstract and text |
| Mixed protocols, run counts, log N given to the action head, balanced routing, implicit N in the graded-norm theorem | Disclosed or corrected |

## Round 4

Scores 7 (full), 7 (second opinion), 5 (blind). None of the three raised a major issue. The full reviewer re-derived the theory, reran the counts control on a new seed and rebuilt every number from the data.

| Raised | Action |
|---|---|
| The comparison with the published threshold used V=16, not V=N | Run at V=N without noise: at N=36 (threshold 22) message passing is right for every object, the matched filter for 41% |
| The frozen-state readout is told N | Repeated with N estimated from the state |
| "Two to three" times mixed two references | "A little over two", against the matched filter's own capacity |
| Why slots led at width 64 | Explanation narrowed to what the runs show |
| Repair: which fault matters | The missing goal input does most of the work; stated |
| Always-move baseline averages over models | Per-model range given |
| Graded norms overstated in the conclusion | Now asymptotic only |

## What the reviewers still object to

Editing cannot fix these:

- The information-theoretic tools are standard. The new parts are the application, the finite-size formula and the correction.
- Much of the paper corrects one unrefereed preprint, which narrows its audience.
- Agents are small and synthetic (16 handles, 64 names, at most 48 objects, added Gaussian noise). No pretrained world model is tested.
- Trained agents stay far below the information ceiling, so the experiments test readouts and not the ceiling.
- The iterative readout needs a closed list of names.
