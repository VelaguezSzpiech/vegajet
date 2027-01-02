# Wide work groups (512 lanes) for the six-row dense kernels
Written before the card run, 2026-12-24.
- Same arithmetic, same order, same layout (22197b16): the output must be equal bit for bit. Only the group is twice as wide, so one staging of the activations in LDS serves 32 rows (q5k), 8 rows (shared gate/up), 16 rows (q8_0) instead of 16 / 4 / 8.
- Bytes read through L2 per layer and card, six rows (DERIVED from the loops): weights 48 MB; activations 70 (q_b, o_a, o_b, shared Down) + 24 (shared gate/up) + 27 (qa_kv) = 121 MB. With 512 lanes 60 MB.
- L2 of this chip: 16 channels x 64 B x 1725 MHz = 1.77 TB/s (DERIVED). 169 MB = 95 us of the measured 252; 108 MB = 61 us.
- ALU of the q5k loop: 408 cycles for 32 weights and lane = 92 us of about 170 (DERIVED, work/isa.py). Not changed.
- Forecast: 252 -> 218 us per layer (ESTIMATE). refuted_if: chain of the six shapes less than 15 us faster in the same run, or any bit differs.
- LDS 12,288 B per group of 512 lanes, two groups per CU = four waves per SIMD, as before.

## Card result (work/cards/wide1.log, card 1, bits equal for M = 1, 2, 3, 4, 6)
Chain of six shapes, M=6: 245.9 us (22197b16), 250.7 us (512 lanes), 244.9 (same source, 256 lanes). REFUTED for q5k: activation traffic through L2 does not limit it.
Only qa_kv gains: 39.1 -> 33.1 us at M=6, 31.0 -> 30.8 at M=4, 23.1 -> 22.5 at M=2. Shared gate/up 36.9 -> 36.3.
