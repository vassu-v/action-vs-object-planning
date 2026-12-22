# Review log

Reviewers were subagents told not to edit anything. "Full" read code, theory and results. "Blind" saw only result tables with neutral labels.
"Second opinion" argued for the original paper. Written from their reports.

| Round | Reviewer | Main findings | Outcome |
|---|---|---|---|
| 1 | theory (THEORY 1-4, first draft) | Designed code cannot be decoded without N; Prop. 1 holds only for a finite dictionary; "same ceiling" does not mean same performance; linear-in-d does not identify the matched filter. Proposed the d >= N affine-reader limit | All fixed; proposal became Prop. 4 |
| 1 | full (R1-R4) | R3 blamed the missing goal as the only cause; the unpooled arm was confounded by a score term; rebuild refused file overwrites; ridge undisclosed as post hoc; "0%" false for d=256 | Fixed; all filesystem arms rerun. It also ran the original planner on rebuilt networks: 42/42 outcomes agree |
| 1 | blind (R1-R4 tables) | A state-blind agent matches the pooled one, so the tasks need little state; deploy behaves oddly; pooled does worse at N=20 than at 41 and above. Asked for state-blind and unpooled controls at every N, and a trained reader | State-blind added at N=20 and 441; deploy traced to placeholder text. Not done: goal-conditioned unpooled agent at N=20 or 441, trained reader on the same vectors |
| 1 | second opinion (all) | The threshold is true when distractor codes are unknown; R4 compared V=4 data with ln N; additive codes missing; slot baseline handicapped with d/8 slots | Prop. 5, V=4 bound column, THEORY 8 and `slot_split` added |
| 2 | second opinion (THEORY 5-9, R2-R4) | Props. 4 and 5 verified. First-pick metric ignored the action type; 9.3 false at nonzero error; Gaussian noise not stated; N* comparison selective; overclaims in R3 and R4 | Metric recomputed, both columns shown; wording fixed |
| 3 | full (R6, R2-R3 edits) | All counts and both controls verified. R6 was unfair to `v2` (it has a per-object scorer that ignores the pooled vector), left out both branches' own caveats, and called same-seed reruns independent | Wording fixed |
| 4 | blind (R5 tables, neutral labels) | Wide-pooling win is confounded by 3x the parameters; slots may be undertrained | Added a parameter-matched pooled arm and 60,000-step slots. **Both overturned our draft conclusion** |
| 4 | second opinion (R5) | Flattened slot readout handicaps slots; wide pooling at 512 does not contradict a ceiling in pooled width; "slots fall just as pooling does" false at N=32 | Added query-attention slots; section rewritten |
| 5 | full (REPORT, R5) | All numbers verified. Partner-branch criticisms were stale; "slots near-perfect only when memory grows" contradicted R5; "similar size" loose; gravity reported selectively; extra assumptions of Prop. 5 understated | All fixed. These last wording edits were not re-reviewed |
