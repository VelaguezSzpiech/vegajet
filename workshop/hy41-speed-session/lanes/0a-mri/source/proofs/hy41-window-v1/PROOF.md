# hy41-window-v1: window attention of one card in one launch (30 layers per token)
Reference point: the DeepSeek one-row kernel vj_ds41_iq1m_csa_m1_f32, 24 heads x 634 rows, 44.45 us MEASURED (csa/work/NOTES.md round 4), without k_b, v_b, norm and rope.
## Work of one card, 22 heads (DERIVED)
- score 22 x 512 x 576 = 6.5 M MAC, values 22 x 512 x 512 = 5.8 M MAC, k_b 2.2 M, v_b 2.9 M weights (2 instructions each). Card: 240 SIMD x 16 lanes x 1.725 GHz = 6.6 T instructions/s: 1.0 + 0.9 + 0.65 + 0.87 us.
- reads from HBM: K 0.59 MB, V 0.52 MB, k_b 2.3 MB, v_b 3.1 MB = 6.5 MB = 7.7 us at 0.84 TB/s if nothing else ran; they overlap the arithmetic. So k_b and v_b reads set the floor, not the attention.
## Why the old kernel is far from it
Each lane holds 8 dimensions, so every (head, row) pair ends in a horizontal sum over lanes, about 118 instructions for 17 MACs. Here lanes are ROWS in the score phase (Q in scalar registers) and
DIMENSIONS in the value phase (weights p in scalar registers): one v_fma_mix_f32 per MAC, no horizontal sum, FP16 cache used directly.
## Phases
0 k_b, rope of q, norm and rope of the new row | 1 score | 2 values | 3 v_b, gate. 7 x 8 = 56 workgroups, one per CU, three grid barriers.
## Forecast (ESTIMATE): launch 3 + HBM 7.7 + barriers 3 x 0.8 + stalls 2 = 15 us per layer. Refuted above 25 us or relL2 > 1e-6 against FP64.
## Result (win1, 12-24 22:18, card 2): REFUTED, 78.0 us MEASURED, values right at 13 positions
Mistake in the sum above: q_b (22 x 256 x 1088 B = 6.1 MB) is missing. DERIVED bytes per launch 12.6 MB, floor 14.6 us at 862 GB/s MEASURED. Next: phase stamps.

## Phase stamps of v2 (sw1, 12-24 22:4x, card 1, 22 heads, 67.3 us MEASURED, stamped build 77.7): where the time goes
Cycles of the first shader engine, start to last arrival: norms 9.9 k | q_b 27.3 k | k_b 12.8 k | scores 26.0 k | values 36.3 k | v_b about 10 k.
- Scores and values: 1,900 multiply-adds need 7.7 k cycles, they took 62 k. Reason (from the object): 102 separate scalar loads, each waited for on its own. A miss in the scalar cache costs 200 to 500 cycles. The lane-as-row idea is right, its operand supply was not.
- q_b: every lane reads another row, so each 16-byte load touches 64 lines; the compiler also starts most loads only when the value is needed.
## v3, forecast before the run
Changes: (1) every wave makes the norm itself, one phase and one meeting less; (2) q_b, k_b, v_b with stationary inputs (loop of kexp, MEASURED 0.63 TB/s in vj_hy41_out including the start); (3) scalar cache lines fetched ahead without waiting, workgroups of a head trio on neighbouring units, 9 and 8 loads of 64 bytes; (4) the output gate moves into vj_hy41_out.
Forecast (ESTIMATE): start 2 + q_b 9 + k_b 4 + scores 4 + values 4 + v_b 5 + 4 meetings x 1 = 32 us. Refuted above 42 us.

## Card n3 (12-25 00:3x)
Right at 13 positions, worst 8.4e-7. 61.7 us MEASURED (HIP launch, arguments in host memory) against 32 forecast: REFUTED (limit 42). The forecast took 8,000 cycles per phase; stamps show 21,700 for the values and 10,000 to 11,000 for k_b and scores. Against the plain launches (113 us per layer in the critical path of s3_ffndense, pos 66) about 50 us per layer are left, ESTIMATE until the whole step has run.

## v4: values from the rows that are already in registers (forecast before the code, 12-25 01:1x)
Stamps of v3b (n3, mean over groups, cycles): q_b with start 22,800; k_b 12,100; scores 11,100; wait 8,400; **values 22,700; wait 8,000**; v_b 11,400.
The scores read the whole cache row (latent | key), 64 rows a group, one row a lane. The values need the same latents again, from the transposed copy V. New: the group turns its 64 scores into weights relative to its own block maximum and
sums weight x latent over its rows at once: 16 dims over 16 lanes by halving (15 additions with DPP a lane instead of 4 x 16), the last factor 4 through one swizzle and LDS in a fixed order. v_b then reads the 8 block sums of a head and joins them with the block maxima.
Work (DERIVED): 9 chunks x (8 selections + 3 heads x 45) x 4 cycles = 5,100 cycles, LDS 2,000. Saved: 22,700 + 8,000 - 5,100 - 2,000 = 23,600 cycles = 14 us at 1.7 GHz; extra L2 reads of v_b 3.6 MB, about 2 us.
Forecast: 61.7 -> 49 us (HIP launch). Refuted above 55. Also gone: V, 48 MiB a card, and its state for save and restore.
Exactness: same terms, other order of the sum; fixed order, so equal results in every run.
