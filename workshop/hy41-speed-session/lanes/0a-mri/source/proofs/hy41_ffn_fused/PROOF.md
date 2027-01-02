# hy41_ffn_fused
Written 2026-12-24 23:1x, before the first card run (job ffn1 was waiting). One token row, one card.
What: the MoE half of a layer in 4 chained launches instead of 10 (core/hy41_ffn.hpp), and the site on 8 groups (vj_hy41_site).

## Forecast per launch
Dense loop: t = 5.5 us (one matrix) or 7.3 us (two) + bytes / 842 GB/s, MEASURED by kexp (kexp/work/cards/pack_2.log). kexp's ffn_in without
router took 17.2 us (8.35 MB) and ffn_out 14.4 us (6.68 MB), MEASURED there.
| launch | MB | read floor at 862 GB/s | forecast us | label |
|---|---|---|---|---|
| in: shared gate/up, routed_down, router, choice | 14.65 | 17.0 | 27 | DERIVED (17.2 + 7.5 for the router + 2 for the choice) |
| gate/up IQ4_XS, IQ3_S | 13.37, 10.81 | 15.5, 12.5 | 21.7, 20.8 | DERIVED, kexp's proof |
| gate/up IQ2_S, IQ2_S + IQ3_XXS | 8.06, 8.85 | 9.4, 10.3 | 34, 44 | MEASURED by dsexp (dsexp/work/cards/bench_r1_arms2.log); the second one FAILED their own limit of correctness there |
| down IQ4_XS, IQ3_S | 6.68, 5.41 | 7.8, 6.3 | 12.8, 12.7 | DERIVED, kexp's proof |
| out: routed_up and shared down | 6.68 | 7.8 | 14.4 | MEASURED by kexp |
| site, 8 groups, no exchange | 0.4 | 0.5 | 9 | ESTIMATE |
Sum for layer class 30 (12 layers): 27 + 21.7 + 12.8 + 14.4 = 76 us. Class 19: 75 us.

## Whole step
The rule counts removed launches only: 246 per step at its 4.7 us = 1156 us (ESTIMATE, upper value). An EMPTY chained launch is 1.27 us (MEASURED,
qwen4-race UPDATE 32), so removing launches alone is worth 312 us. What more there is comes from waiting less and is not claimed before ffn1.

## Correct, addresses
Correct: tests/test_hy41_ffn_emu.cpp on the CPU emulator with random valid blocks, all seven format classes, two sets of grids, against the
plain kernels of core: relL2 <= 5.5e-7; ids, order and weights equal to the bit in 60 cases with ties; NaN and infinite logits still give
ids below 512; site 1.7e-7. Balanced split on three emulated cards: ids, weights, slots, u and partial equal to the whole split to the bit.
Addresses: the same test keeps every buffer between unmapped pages (ends and starts); q8_prove and the span check for every grid
(hy41_ffn_probe --cpu). On the card the choice runs alone first and the expert kernels start only when every id and address is the expected one.

## Refuted if
relL2 > 1e-6 or another id on the card; `in` above 34 us; the 4 launches above 95 us in class 30; or the 10 plain ones not slower than the 4.
