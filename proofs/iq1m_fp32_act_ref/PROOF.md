# Proof: Exact FP32-Activation Reference Kernels for IQ Experts & Q5_K/Q8_0 Dense (`iq1m_fp32_act_ref`)

**Status**: First of its kind, no baseline (per `COMMON.md` UPDATE 13 Ruling A & Item B).
Once measured on 3x MI50 via `ds41_iq1m_card_verify`, the measured numbers become the baseline
and `iron-rule prove` becomes mandatory for subsequent changes.

## Motivation (UPDATE 13 Item B)

The Q8_32 DP4A fast-path kernels (`iq_expert_kernels_m1`) measured `relL2 = 1.5%..1.8%`
(`cos = 0.99983..0.99990`) per FFN on CPU against the FP32 ggml oracle due to 8-bit activation
quantization. Per coordinator order (UPDATE 13 Item B), we keep Q8_32 DP4A as the fast path and
build an exact FP32-activation reference path for the same packed weights (`IQ1_S`, `IQ1_M`,
`IQ2_XXS`, `IQ2_XS`, `IQ2_S` routed experts + `Q5_K`, `Q5_K_GU`, `Q8_0` dense projections; `BF16`
dense already uses FP32 activations natively). The first real-model card run compares both paths
(KLD, top-1) on identical prompts.

## Byte, VALU, and Launch Arithmetic (DERIVED & ESTIMATE)

1. **Active routed-expert bytes per card (M=1)**:
   - `1,794,908,160 B / 3 cards = 598,302,720 B` (`598.30 MB/card`, DERIVED from `meta/iq1m_allocation.txt`).
   - At MI50 HBM2 measured bandwidth (`862 GB/s` alone, `787..811 GB/s` under concurrent SDMA — UPDATE 10 MEASURED):
     * Pure HBM floor: `598.30 MB / 862 GB/s = 694 us` (`754 us` under concurrent SDMA).
2. **FP32 FMA & unpack VALU floor (M=1)**:
   - `40 layers * 6 experts * (2 * 5120 * 768 + 768 * 5120) = 2.831e9 MACs/card` (DERIVED).
   - With `~1.5..2.0` VALU ops per weight (bit extraction + `v_cvt_f32` + `v_fma_f32`), total VALU ops
     = `4.25e9..5.66e9` -> at `6.624 TVALU/s` peak (`60 CUs * 64 * 1.725 GHz`), VALU floor = `642..855 us`.
   - Conservatively forecasting `520 GB/s` effective bandwidth (`60%` of HBM2 ceiling, ESTIMATE):
     * Routed expert time = `598.30 MB / 520 GB/s = 1,151 us` (vs `2,149 us` unfused naive FP32 = `-998 us`).
3. **Eliminated `act_quant` launches**:
   - FP32-activation kernels read `x_f32` directly and pass `ea_out` in FP32 directly from GU to Down,
     eliminating `2 * 40 = 80` `act_quant` launches/tok (`80 * 1.27 us = 101.6 us` MEASURED launch cost).
   - Total reduction vs unfused naive FP32 reference (`23,040 us` at 26.7% random miss):
     `-998 - 102 = -1,100 us` -> **`21,940 us` FORECAST**.
   - Comparison to Q8 DP4A fast path (`983 us` + `102 us` quant = `1,085 us` vs `1,151 us` FP32-ref):
     the FP32 reference is estimated to be within `~66 us/tok` (`~0.5%` of total token time) at M=1
     while achieving **`relL2 < 1e-5`** (exact FP32 arithmetic on ggml weights, zero extra loss).
4. **LDS & Occupancy**:
   - Staging `x_lds[256]` (`1,024 B`) per 256-weight superblock keeps total LDS strictly below `10,922 B`
     for all 5 IQ types (`IQ1_S/IQ1_M`: `5,120 B`, `IQ2_XXS`: `3,072 B`, `IQ2_XS`: `5,120 B`,
     `IQ2_S`: `9,216 B`, `Q5_K/Q8_0`: `1,024 B`), preserving **6 WGs/CU = 24 waves/CU** at `<= 40 VGPRs`.
5. **Compatibility with Astra's `ram_iq.hpp`**:
   - Reuses `IqSlotDesc` verbatim (zero layout or ABI change to slot descriptors).

## Refutation Criteria

Refuted if any of the 13 `.hsaco` objects fails `vj_strict_gate.py` or `iron_rule_compiler_gate.py`,
if weight decoding differs from ggml by >0 bits, if CPU end-to-end FFN/dense `relL2` vs FP32 ggml
exceeds `1e-4` (target `< 1e-5`), or if MI50 card-measured routed bandwidth is `< 400 GB/s` (or >20%
slower than forecast).
