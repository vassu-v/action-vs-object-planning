# Report: independent replication and attack

Details and tables: `RESULTS.md` (R1-R6), proofs: `THEORY.md`, review history: `reviews/README.md`.
We could not open the preprint PDF. Its equation, N* table and theorem wording are quoted through the two partner branches and must be checked against it.

## What replicated
- **Archive gap.** 8/10 seeds in the standard world, 2/10 in the dense one (p = 0.02). A repeat of the dense runs gave 1/10.
- **Slot attention beats mean pooling at equal memory** in our trained models: .82 against .62 at d=32, N=16 with matched parameters, and .91 with a better slot reader.
- **The equation d/(2(N-1)) = ln N is a true limit under added assumptions**: fresh independent Gaussian codes,
  the other objects' codes unknown to the reader, N equally likely answers, and error near zero (Prop. 5).

## What broke
- **That no downstream network can pass the threshold.** False when the objects come from a known, finite set, as in the published agent. A nonlinear reader of the same pooled vector goes 2-4x past the matched filter at d >= 128
  when noise is low, and a designed 15-dimensional code decodes every scene we tested up to N=128, given N.
- **That slot attention escapes it.** The bits argument caps any fixed-size memory, slots included. This is a proof, not a measurement: our runs did not reach that cap. Slots are also not necessary: wide pooling with a larger network matches them.
- **The agent experiment does not test pooling.** The argument heads never see the goal. Giving them the goal fixes dense archive with the pooling unchanged (10/10 against 2/10), and an agent that sees no state at all also gets 10/10.
- **The d sweep.** The committed scaling table is hard-coded; the real script scores 0% in all 17 cells and cannot score higher. d was never a real variable: d=256 is d=128 plus zeros.
- **"Statistical gravity."** 300 against 500 trajectories goes the wrong way (3/10 against 6/10, p = 0.37), so the reported collapse did not replicate.
  100 trajectories does better (9/10; p = 0.02 against 300, unadjusted), so some decline is possible.
- **The N* table** does not solve its own equation for most d (228 against 350.5 at d=4096).

## What the paper must change
1. Drop the hard-coded scaling results and every figure or sentence based on them.
2. Replace the unconditional theorem with conditional ones: a bit budget for any fixed memory; d >= N for exact affine readers; the original equation for unknown Gaussian distractors; binding loss under additive codes; sqrt(d) growth with fixed post-pool noise.
3. Change "slots escape" to "slots use a fixed memory better in our trained models, and can avoid the bits ceiling only if memory grows with N".
4. Rebuild the agent test: goal given to the argument heads, worlds that differ between episodes, targets that vary, a state-blind control, a first-pick metric, a real d.
5. Report training seeds, not repeated evaluations of one model. Remove Summary for Variant B, which cannot create the required file.
6. Remove the statistical-gravity claim. Recompute the N* table. State the "4 objects" world as 9.
7. In the `alt` draft, change "The pooled state had carried most of the needed information": with the state replaced by zeros its repaired agent still scores 59%, against 79%. `v2` already made the matching correction.

## Not settled
- Width-1600 result: 2/3 seeds, too few. The 75M-parameter run was not attempted.
- Learned encoders were compared with long training only at N=16.
- `v2` now has a test with a varying target, where the pooled vector holds the answer and a set decoder reads it but the published head does not learn to. We did not rerun it.
- We have no test with held-out objects. By Prop. 5 that is where a real pooling ceiling could still appear.
- Giving heads the goal is not a cure-all: it dropped standard-world archive from 8/10 to 0/10, since training had no archive demonstrations there.
