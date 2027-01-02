# Proof `iq-gu-row1-v2`: Balanced 20-Wave/CU (`SIDE=2`, `<=40 VGPR`) IQ1_S + Exact IQ2_XS M=1 Gate+Up

## Problem
- `9bce8650` cut M=1 IQ1_S Gate+Up from `63.41 -> 40.16 us`, but `SIDE=1` (`320` threads) Mode 0 (`20,544 B` LDS) is capped at **`3 WGs/CU = 15 waves/CU`** with `(4,4,4,3)` SIMD imbalance (`104` wave-rows on the busiest SIMD) and 30 WGs/slot (`29x26 + 14` uneven tail).
- M=1 IQ2_XS (`64.76 us` baseline on 2 layers) reached `53.04 us` in `row1_v4d.log` (`2.157e-7` at `clamp=0`), but hit `1.110e-6` at `clamp=7` because RTZ FP16x2 split with `kSplitScale=1024` only retains ~20.5 bits (~`3e-7` dot error amplified by `clamp=7` denominator clipping).

## New Structure
1. **RNE FP16x2 residual split with `kSplitScale = 2048.0f` (`2^11`):**
   - `_Float16(c0)` uses round-to-nearest-even (`|x - xh| <= 0.5 ULP = 2^-11`), so `2048 * (x - xh)` fits strictly inside `[-32768, 32768]` (zero FP16 overflow!) and retains **22 full mantissa bits** (~4x lower dot error -> IQ2_XS `clamp=7` drops from `1.11e-6` to `~2.7e-7 < 1e-6`), while deleting the redundant second `clamp_f16_val` from the prologue (`-32` VALU).
2. **`SIDE = 2` (`640` threads = two 5-wave halves sharing ONE LDS LUT) at `<= 40 VGPR` (`6 waves/SIMD`):**
   - Sharing `grid8[2048]` (`16,384 B`) across two 5-wave halves uses `16,384 + 2*20*2*20*4 = 22,784 B <= 32,768 B` -> **`2 WGs/CU = 20 waves/CU = (5,5,5,5)` perfectly balanced SIMDs**!
   - Moving the two `v_perm_b32` selector constants (`0x010c000c`, `0x030c020c`) into SGPRs (`u32_uni`) frees 2 VGPRs so Mode 0 fits in `<= 40 VGPR` with 0 spills!
   - Cuts busiest-SIMD wave-rows from `104` (`4 * 26`) to **`96` (`5 * 19.2`)**, halves LUT init cost (`640` threads loading `16 KiB`), and gives `+33%` more waves/CU (`20` vs `15`) to hide HBM + LDS latency.
   - Same `SIDE = 2` structure applies to IQ2_XS (`10,240 + 6,400 = 16,640 B <= 32,768 B` -> `2 WGs/CU = 20 waves/CU`!).

## Forecast & Refutation
- IQ1_S forecast: `33.0 us` (`-7.16 us` vs `40.16 us`); IQ2_XS forecast: `46.0 us` (`-18.76 us` vs `64.76 us`).
- `ram-prove`: `20495.77 -> 20357.37 us/tok` (`-138.4 us/tok`).
- Refuted if `relL2 >= 1e-6` (clamp=0 or clamp=7), any gate fails, or same-card A/B fails to beat `40.16 us` (IQ1_S) and `64.76 us` (IQ2_XS).
