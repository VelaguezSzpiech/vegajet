# Proof: `attn-dense-m6-c4`

## Change
The three 6-row dense kernels (`vj_ds41_iq1m_dense_q5k_m6_f32`, `..._q5k_gu_m6_f32`, `..._q8_0_m6_f32`) use `SmallM ? 3 : 6` token loops: M=4 (the common prose/thinking verify width: 1 current + 3 drafts) runs the full 6-token loop, issuing two token FMAs and x staging per weight for tokens 4 and 5 that the epilogue never stores (`if (m < M)`). Add an exact `C=4` template instantiation and dispatch `M == 4` to it. M<=3, M=5 and M=6 keep their existing paths and arithmetic order, so their outputs are bit-identical; M=4 tokens 0..3 accumulate in the same per-token order and are checked against the FP32 reference (relL2 < 1e-6).

## Floors / arithmetic
- M=4 dense probe (v12a, card 2): qb 50.69/50.71, oa 44.58/44.62, ob 49.67/48.16, sgu 35.12/35.22, sdn 20.82/20.40, qk 33.34/31.96 → total 231.06/232.14 us/layer.
- ISA (hs_m6_v12a): q5k C=6 loop 484 instr vs C=3 loop 352 instr → 44 instr per token pass; C=4 saves ~88 instr (-18%). gu C=6 loop 547 instr, 224 FMA (32/token); C=4 saves ~64 token FMAs plus v2 staging. q8 C=6 loop 236 instr, 96 FMA (16/token); C=4 saves 32 FMA plus x stores.
- Forecast: -22 us/layer on M=4 dense (231.6 → ~210), conservative after ~0.55-0.7x static-to-wall translation seen in v9-v11. `ram-prove` step_us_saved = 40 × 22 = 880 us at rows=4; baseline_us 27141.44 → forecast 26921.44.
- Refuted if M4 saves < 8 us/layer, any M=1..6 relL2 > 1e-6, gates fail, or M=3/M=6 regress > 3 us/layer.

## Measured card ABBA (card 2, `attn/work/cards/r31_m6_v13c4_abba.log`, fresh GPU probe with packed weights + row1 tests, VJ_ROW1_ONLY=1)
- v12a_A: M6 247.67; M3 189.69; **M4 231.50** (qb 50.30 oa 44.81 ob 49.69 sgu 35.19 sdn 20.25 qk 31.26); row1 total 126.05; `dense only: PASS`.
- v13_B1: M6 249.10; M3 190.73; **M4 208.09** (qb 45.80 oa 39.10 ob 43.39 sgu 31.43 sdn 19.55 qk 28.82); row1 126.96; `dense only: PASS`.
- v13_B2: M6 249.66; M3 190.11; **M4 207.01**; row1 125.39; `dense only: PASS`.
- **Result: M4 dense 231.50 -> 207.55 us/layer (-23.95 us/layer, -10.3%); forecast -22 us/layer validated (1.09x).** M=6 outputs bit-identical vs v12a for all shapes (same bit_diffs); M6 timing v12a historical 249.08 (249.0/249.1 runs) vs v13 249.38 (+0.3, noise); shared_gu 37.15 historical vs 37.24 v13 (no code-size/I-cache penalty observed warm); M3 189.69 vs 190.42 (+0.7, within noise). All M=1..6 relL2 <= 6.22e-7. Row1 in-place kernels now also card-verified (`dense only: PASS`). Shadowed code growth: q5k 14480 B (+3852), gu 20592 B (+5876), q8 9696 B (+2028); accepted by strict and compiler gates (max .text 22528 B < 24576).
- Model note: static loop reduction 18% translated to 10.3% wall at M=4; consistent with prior 0.55-0.7x translation, no further correction needed.
