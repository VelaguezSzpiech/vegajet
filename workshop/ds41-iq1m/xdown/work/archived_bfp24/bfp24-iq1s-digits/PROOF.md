# Iron Rule Proof: `bfp24-iq1s-digits` (BFP24 activation digits for IQ1_S routed Gate/Up + Down)

## Task (lead CLKERN, 21:45)
Same v2 Q8 loops without the 1 % loss: activations as 24-bit fixed point with ONE scale per 256 columns (block maximum), three balanced signed bytes d0,d1,d2, x = s*(d0 + 256*d1 + 65536*d2). Weights stay the v2 int8 trit table (tab8_i8[2048], 16 KiB LDS) and native gfx906 `v_dot4_i32_i8`. Behind a switch, default OFF. Proof first.

## Arithmetic (exact FP32-equivalent to ~1e-7)
- Weight of an element in an IQ1_S block: `w = d_fp16 * odd * (trit + delta)`, `trit in {-1,0,+1}` (tab8_i8), `delta=+-0.125` per 32-weight qh group, `dl = d_fp16*odd` per same group. The exact dot is `dl*(sum trit_i*x_i + delta*sum x_i)`.
- BFP24 replaces `sum trit*x` by `s * (dot0 + 256*dot1 + 65536*dot2)`, with `x ~= s*(d0+256*d1+65536*d2)`. The delta term keeps the **original x sum** per 16 columns (`sx16 = 0.125*sum16(x_orig)`), so only the trit dot is quantized.
- Quantization: per 256-column block `amax`, `s = amax / 8355711`, `q = clamp(rint(x/s), -8355711, +8355711)` (computed in double in the prep kernel); balanced base-256 decomposition `d0 = ((q+128)&255)-128`, `d1 = (((q-d0)/256+128)&255)-128`, `d2 = (((q-d0)/256)-d1)/256`. Digits lie in [-128,127]. `8355711 = 127*(1+256+65536)` is the symmetric balanced maximum, so no clipping occurs except at the extreme and max quantization error is 0.5 step.
- Error: rms quantization error per element = s/sqrt(12) = amax * 3.46e-8. With one 100x outlier per 256-column block, x_rms = 6.31 and dot relL2 ~= 3.46e-8*100/6.31 = 5.5e-7; with denser/more outliers x_rms grows and the ratio falls. Target <= 1e-6 including 100x outliers; verified by CPU double-reference test.
- Int32 overflow bound (required check): a lane owns at most 16 weights per 256-column block and at most 4 blocks (inter <= 1024). Each digit dot is <= 4*16*127 = 8128 (`|dot_d|` bound). `|dot1<<8| <= 2,080,768`; `|low| = |dot0 + (dot1<<8)| <= 2,088,960 << 2^31`; `|high| <= 8128`. Each block's `s`, `dl`, `sx16` are applied before accumulating into FP32, so no cross-block int accumulation overflow is possible either.
- Formula per 16 weights/lane: `low = dot0 + (dot1<<8)` (int32), `high = dot2`, `val = 65536.0f*float(high) + float(low)`, `y = dl * fmaf(s, val, sx16_signed)`. `s` is the 256-column block scale; `sx16_signed` is `sx16` with sign bit XORed from qh bit 15 as in the exact/Q8 kernel.
- Weight drops/precision: all FP32, no weight requantization, default path untouched; 1e-6 bound means still a rounding change so default OFF.

## Prep kernel (once per row before Gate/Up and before Down)
`vj_ds41_iq1m_bfp24_prep`: grid = rows * (cols/256) blocks of 256 threads; per block computes absmax across 256 threads (shared tree), stores float scale, quantizes each of 256 elements in double, balanced-splits to three int8 planes (coalesced 256 B stores each), and reduces 16-element groups with shuffle-xor to store `0.125*sum16(x_orig)`. Per launch: GU 6x5120 = 30,720 elems, Down 36x768 = 27,648 elems; digits+meta ~100 KB/90 KB. Launch + work estimate ~5 us each (DERIVED: launch 5 us + <1 us work at 840 GB/s); both launches are outside the kernel forecasts and will be measured; net impact = kernel savings - prep cost.

## Forecasts (labels: ESTIMATE from lead / DERIVED from v2 measurements)
- IQ1_S Down 22 experts / 36 slots: exact 146 us (MEASURED v11) -> BFP24 118 us (ESTIMATE: Q8 v2 100 us + two more dot4/16w). Refuted if >130 us.
- IQ1_S Gate/Up 22 experts / 36 slots: exact 228 us (MEASURED) -> BFP24 170 us (ESTIMATE: Q8 v2 136 us + two more dot4/16w). Refuted if >195 us.
- Whole 6-row step: 26 Down layers x 28 us + 14 Gate/Up layers x 58 us = 1,540 us (impact block; ram-prove rows=6 converts to 256.7 us/token bound).
- One row reported too (baselines: GU row1 40 us, Down v11 34 us; Q8 v2 m=1 was 31/25 us).
- Refuted if either kernel >1e-6 relL2 vs double reference (100x outliers included), gates fail, or card probe exceeds Down 130 us / Gate/Up 195 us.
