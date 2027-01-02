
## MEASURED 2026-12-24 (cards/r25_v11_ab.log): REFUTED
Same-card interleaved v10 241.39/240.07 -> v11 241.44/240.56 us/layer (+0.27 slower; forecast -4 us, threshold 2 us). 3-deep x prefetch removed 4 wait instructions/loop (q5k 435->431 waits28->24) and raised VGPR57->64 but did not reduce wall time: LDS latency was already hidden; waits are issue slots not dominant stalls. Dropped (source reverted, not committed).
