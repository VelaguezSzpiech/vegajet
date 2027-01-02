# hy41-q8-row1
Price before the first card run. Floor of the nine launch types of one card: 2834 us per token (DERIVED, 840 GB/s).
Old kernel (663 GB/s and 5 us per launch, DERIVED from 19.68 us for 9.75 MB): 4840 us. Forecast: 4047 us (93 % of the rate, 4 us per launch).

Why it can stream: 65 instructions per 1088 bytes and wave allow 1.73 TB/s, twice the memory rate. 34 registers allow 7 waves per SIMD.
Scales behind the weights of a unit: every load is aligned, one load of 16 bytes and one of 2 per row, no byte shuffling.
Fetches past the last row repeat the last row, so no load sits behind a branch.
Refuted if relL2 > 1e-6, gate_w > 30 us or qakv > 13 us.

## F32 and BF16 segments (price before the run, DERIVED)
Router matrix: 6.29 MB per layer on every card, floor 7.5 us x 41 = 307 us per token. It has the same input as shared gate/up and
routed_down, so it becomes a segment of that launch: saves one launch (about 4 us x 41 = 164 us). Head: 247.7 MB, floor 295 us, forecast 317 us.
A lane reads 16 bytes per step, 4 (F32) or 2 (BF16) steps per row, so the registers stay those of the Q8 loop.

## Result of the first card run (pack_2, MEASURED): correct (relL2 1.0e-7 to 1.4e-7), forecast REFUTED for small launches
qakv 13.52 us (limit was 13), head 383 us (forecast 317). gate_w 27.37 (limit 30), ffn_in 17.19, ffn_out 14.44, qb_w 13.93, out_w 29.08, out_s 17.75, qakv_gate 34.51.
Corrected rule for this kernel: t = 5.5 us (one matrix) or 7.3 us (two) + bytes / 842 GB/s, not 4 us + bytes / (0.93 x 840 GB/s). Look-ahead 2 is worse everywhere (0.3 to 1.4 us).
