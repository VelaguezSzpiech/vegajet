# NOTES clrace8: IQ1_S prompt products by tables. CLOSED 2026-12-25 by the user's reset (TRACK.md: 8-bit products, track 4)
All numbers SIMULATED (3d90b9a1ce3b), random inputs, real weights. No card run, no proof, nothing wired into the engine.
- Structure: 81 sums per 4 inputs, 16 tokens side by side in local memory (lane l reads float (l&31)+i), so lanes never hit the same bank.
  One group = 1,536 gate+up rows, a quarter of the columns; tab_sum adds the four parts.
- First version, gate/up, 30 jobs: base 1,114.9 us (68 % arithmetic), tables 920.1 + 17.1 us for the sum. relL2 to the tile kernel 4.7e-7: NOT bit-equal.
- 15 jobs (one round of 60 groups): 461.0 -> 398.5 (weights ahead) -> 356.7 us (tables side by side, one row per phase); value check of the last two not run (NOBASE).
- Why slower than counted (about 206 us): scattered 64-byte weight lines are fetched again per 64 inputs, and the scale conversion waits for its load.
- Not simulated: tab/tab2.hip, 128 inputs per fetch, second half kept in local memory; Down (tab_dn_iq1s_k16) only compiles.
- Bit-equal tables are impossible (other order of sums). Multiply-add kernel: 512 of about 620 vector instructions are products, so little is left there.
- IQ2 formats: not tested.
Sources: tab/tab_v1.hip (first), tab/tab2_v2.hip (356.7 us), tab/tab2.hip (newest). src: merge of iq1m/clpipe only (e6df9418), no code of mine.
