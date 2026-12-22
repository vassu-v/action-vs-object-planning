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
