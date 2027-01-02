# hy41-sparse-v1: sparse attention of one card's 11 heads over 2048 positions in one launch (12 layers per token)
score 11 x 2048 x 576 = 13.0 M MAC, values 11.5 M MAC, one v_fma_mix each at 6.6 T/s: 2.0 + 1.7 us at full issue on 240 SIMD, 48 of 60 CUs used: 4.6 us. q_b, k_b, v_b 2.9 + 1.1 + 1.5 MB, cache 2.4 MB: 7.9 MB = 9.4 us. DERIVED.
Tiles [576][4] make one 16-byte load serve 4 rows, so no horizontal sums. Forecast (ESTIMATE): 9.4 + 5 meets 4 + launch 3 + stalls 2 = 18 us. Refuted above 30 us or relL2 > 1e-6.

## Card n3 (12-25 00:3x)
Right at 10 positions, worst 6.2e-7. 52.0 us at position 64, 64.7 at 1200, 66.8 at 5000 MEASURED against 28 forecast: REFUTED (limit 38).
