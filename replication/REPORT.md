# Report: independent replication and attack

Details and tables: `RESULTS.md` (R1-R6), proofs: `THEORY.md`, review history: `reviews/README.md`.
We could not open the preprint PDF. Its equation, N* table and theorem wording are quoted through the two partner branches and must be checked against it.

## What replicated
- **Archive gap.** 8/10 seeds in the standard world, 2/10 in the dense one (p = 0.02). A repeat of the dense runs gave 1/10.
- **Slot attention beats mean pooling at equal memory** in our trained models: .91 against .60-.62 at d=32, N=16, at similar size.
- **The equation d/(2(N-1)) = ln N is a true limit under one extra assumption**: the other objects' codes are Gaussian and unknown to the reader (Prop. 5).

## What broke
- **"No downstream network can pass it."** False when the objects come from a known, finite set, as in the published agent. A nonlinear reader of the same pooled vector goes 2-4x past the matched filter at d >= 128, and a
  designed 15-dimensional code decodes every scene we tested up to N=128.
- **"Slot attention escapes it."** The bits argument caps any fixed-size memory, slots included. Slots stay near-perfect as N grows only when their memory grows too. They are also not necessary: wide pooling with a larger network matches them.
- **The agent experiment does not test pooling.** The argument heads never see the goal. Giving them the goal fixes dense archive with the pooling unchanged (10/10 against 2/10), and an agent that sees no state at all also gets 10/10.
- **The d sweep.** The committed scaling table is hard-coded; the real script scores 0% in all 17 cells and cannot score higher. d was never a real variable: d=256 is d=128 plus zeros.
- **"Statistical gravity."** 300 against 500 trajectories goes the wrong way (3/10 against 6/10, p = 0.37).
- **The N* table** does not solve its own equation for most d (228 against 350.5 at d=4096).

## What the paper must change
1. Drop the hard-coded scaling results and every figure or sentence based on them.
2. Replace the unconditional theorem with conditional ones: a bit budget for any fixed memory; d >= N for exact affine readers; the original equation for unknown Gaussian distractors; binding loss under additive codes; sqrt(d) growth with fixed post-pool noise.
3. Change "slots escape" to "slots use a fixed memory better in our trained models, and avoid the ceiling only when memory grows with N".
4. Rebuild the agent test: goal given to the argument heads, worlds that differ between episodes, targets that vary, a state-blind control, a first-pick metric, a real d.
5. Report training seeds, not repeated evaluations of one model. Remove Summary for Variant B, which cannot create the required file.
6. Remove the statistical-gravity claim. Recompute the N* table. State the "4 objects" world as 9.
7. For the partner drafts: add state-blind controls. With the pooled vector zeroed, `v2`'s pointer head still scores 3,600/3,600, and `alt`'s repaired agent keeps 59% of trials against 79%.

## Not settled
- Width-1600 result: 2/3 seeds, too few. The 75M-parameter run was not attempted.
- Learned encoders were compared with long training only at N=16.
- No test yet of a trained agent in a world that needs the state, with held-out objects. That is the experiment that could still show a real pooling ceiling.
