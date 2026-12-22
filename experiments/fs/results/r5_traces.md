# R5: full planner traces (d=64, seeds 0-2, top_k=10)

| head | task | episodes | success | failures | failures ending in a repeated no-op loop | failures with >=3 identical consecutive actions | mean distinct actions in failed eps |
|---|---|---|---|---|---|---|---|
| perobj | ident | 390 | 244 | 146 | 120 (0.82) | 124 (0.85) | 3.29 |
| pointer | ident | 390 | 268 | 122 | 99 (0.81) | 100 (0.82) | 3.38 |
| slot | category | 390 | 308 | 82 | 57 (0.70) | 82 (1.00) | 1.55 |
| slot | ident | 390 | 104 | 286 | 137 (0.48) | 209 (0.73) | 5.20 |
| slot | log | 390 | 175 | 215 | 71 (0.33) | 108 (0.50) | 6.62 |

Steps with a tie at the best score: 7276/10656 (0.68); steps where the chosen action had no state change (no-op): 3866/10656
* perobj/ident: tie at best in 0.44 of steps; target in slate at step 1 for N<=8 in 1.00 of episodes
* pointer/ident: tie at best in 0.53 of steps; target in slate at step 1 for N<=8 in 1.00 of episodes
* slot/ident: tie at best in 0.74 of steps; target in slate at step 1 for N<=8 in 1.00 of episodes
