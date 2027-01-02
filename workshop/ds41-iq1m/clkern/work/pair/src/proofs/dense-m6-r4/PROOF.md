# Six-row dense kernels: four matrix rows per activation read

Written before the first card run (one-card probe r4b). Status: probe only, kernel source in clkern/work/wide/r4.hip, not in the engine.

MEASURED (diag1.log): loop time of the two-row kernels is ALU plus LDS; removing the LDS reads saves 55 of 251 us in the chain of six shapes.
A CU holds two groups because each needs 12 to 13 KB of LDS, so eight waves share 1024 registers per lane set and a wave may use up to 128.
Change: a wave takes four rows instead of two. Each activation vector read from LDS serves four rows, and staging is shared by twice the weights.
Same fused multiply-adds in the same order per row, so the results must be equal bit for bit.

Forecast (DERIVED; cycles = ALU + LDS from the ISA per 32 weights and lane; launch cost 5.8 us not scaled; half of the modelled gain counted):

| shape | us today | cycles two rows | cycles four rows | full gain us | counted us |
|---|---|---|---|---|---|
| q_b | 66.5 | 632 | 488 | 13.8 | 6.9 |
| o_a | 49.3 | 632 | 488 | 9.9 | 4.9 |
| o_b | 58.9 | 632 | 488 | 12.1 | 6.0 |
| shared_down | 22.6 | 632 | 488 | 3.8 | 1.9 |
| shared_gate_up | 41.1 | 697 | 526 | 8.7 | 4.3 |
| qa_kv | 38.0 | 618 | 449 | 8.8 | 4.4 |

Sum 28.4 us per layer, 1.14 ms per six-row step. Group counts are also rounded to multiples of 60 (dense-m6-balance), so the two gains overlap.
Bounds: rows are a multiple of 8, 2 and 4; every unit runs once and the last weight byte is the last byte of the matrix (checked for the five Q5_K shapes).
Known obstacle: 98, 93 and 63 VGPR. The class limit in hsaco_gates.txt is 64, so the two Q5_K kernels do not pass the gate as it stands. The gate owner decides; the limit is not touched here.
Refuted if: one-card chain of the six shapes gains less than 23 us at six rows against the two-row kernels, bits differ, or the six-row step gains less than 0.57 ms.

## Card result: REFUTED (r4c, one card, 2026-12-24 23:09)
MEASURED, bits equal. Same chain, six rows: 250.6 us shipped, 264.0 us with four rows (+13.4; forecast -28.4).
q_b 54.7 -> 59.7, o_a 49.3 -> 47.5, o_b 53.7 -> 55.5, gate/up 38.1 -> 37.6, shared Down 20.1 -> 21.9, qa_kv 37.3 -> 35.6. The arm also used balanced group counts, which cost time by themselves.
Taking only the three shapes that gained gives 4.0 us per layer, 0.16 ms per step (DERIVED), a probe gain too small to count, and Q5_K would still exceed the register class limit.
The model was wrong: added ALU and LDS cycles per weight do not predict a kernel with a different number of waves. Possible cause, not tested: fewer waves per SIMD hide less latency.
