# Four-row verifier, down (CPU only)

IQ4_XS `vj_hy41_down_rows_iq4xs_p`: change the compiled cost of unpacking from 11 to 8, not the order of sums. Same arguments, counters, grid and four barriers; no inter-group waits. Build via `work/score.sh d8` after `base`, or add `-DVJ_DR_DECODE=8` to this module only. No change to one-row passes.

MEASURED krow1b entry 3 code 12294 us/round. SIMULATED at dram=520, on split9/krow/e{2,3,4}.txt rank 0 addresses and recorded down24 weights/routes: 25.617/28.556/37.660 to 22.908/29.424/35.924 us. Effect = 23 layers times (16/14/31 rounds of differences) / 75; ESTIMATE 26 us/round. No gain credited for the other formats or draft step. Trace8 runs down_sl instead, so validate against trace4 code with the same module hashes: 2058.53 us K4 worst card less stamps, versus 1535.20 raw simulation x 1.35 (prior rows5 calibration, LEARNED.tsv) = 2072.52. Keep only raw differences in score. Real weights and routing, seeded operands, not a replay of every route: the effect may be route-specific. Refuted if no round gain or any bit differs.

`hy41_climb_plan.cpp` exhausts all 2514 histograms, shares contiguous, each group touches at most two strips. Each quarter therefore has the same address range as before. `check8.log`: FP mode, barriers, hazards, HSACO pass. `d8.log`: bit-identical to engg, counters zero and padding untouched. No card run by lane.
