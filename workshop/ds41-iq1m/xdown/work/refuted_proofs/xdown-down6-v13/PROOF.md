# Iron Rule Proof: xdown-down6-v13 (IQ1_S Down: 6-wave m=1 zero-tacc fast path + 6 KiB constexpr LUT/tab + 360-WG balanced grid)

## Corrected Model (from v11 + diag-v9 + v12 refutation)
- `v11` (320 WGs, 8576 B LDS, 40 VGPR, **6 waves/SIMD = 24 waves/CU**, 4912 B `.text`):
  - MEASURED (`v12-ab-c.log`, card 2): `m=1` (6 slots) = **33.74 us**; `m=2/3/4/6` one-row = **59.25 / 83.97 / 108.74 / 158.67 us**; `22x36` = **146.38 us**.
- `v12` (240 WGs, 16384 B LDS, 63 VGPR, **4 waves/SIMD = 16 waves/CU**, 17952 B `.text`):
  - MEASURED (`v12-ab-c.log`): `m=1` = 34.32 us, `m=6` = 206.50 us (+33% slower block loop from 4 vs 6 waves/SIMD + >16 KiB L1I cliff + higher VALU/row).
  - Crucially, `v12` kept `m=1` flat despite a +7-8 us slower 6-slot block loop, confirming that eliminating `tacc` LDS + 5/6 `sum32`s + epilogue barrier saves ~4.2-6 us at `m=1`.

## Structural Changes in v13 (strictly `<= 40 VGPR`, **6 waves/SIMD = 24 waves/CU**, `< 8 KiB .text`)
1. **Dedicated `m=1` (`n_tokens == 1u`) fast path**:
   - Skips zeroing `tacc` in prologue; accumulates `totF = fmaf(w, aF, totF); totS = fmaf(w, aS, totS);` across all tasks in registers; runs **1 `sum32` per row at the end** and stores directly to `y_out` (zero `tacc` reads/writes, zero epilogue `__syncthreads()`).
   - Expected saving: **~4.2 us** at `m=1`.
2. **Precomputed `constexpr` base-3 `kDict[2048]` (4 KiB) + `kTab[256]` (2 KiB)**:
   - `kDict[2048]` packs `(lo_base3) | (hi_base3 << 8)` (0..80 each, exact same 4096 B).
   - `kTab[256]` precomputes `Half4` of `trit + 0.125` at `[0..80]` and `trit - 0.125` at `[128..208]` (2048 B vs 4096 B, zero runtime int->float->FP16 conversion math).
   - Prologue copies `kDict` in 1 `uint4` load/thread (`256 * 16 = 4096 B`) + `kTab` in 1 `uint4` load for `tid < 128` (`128 * 16 = 2048 B`).
   - Total LDS drops from `8576 B` to **`6528 B`** (`4096 + 2048 + 384 tacc`), easily keeping 6 WGs/CU.
   - Expected saving: **~1.5 us** at `m=1`.
3. **Balanced 360-WG 1-residency-batch grid for `hidden = 5120` (6.00 WGs/CU = 24 waves/CU exact)**:
   - Distribute `n_chunks = 640` (8 rows/chunk) across `n_wgs = 360`: WGs `0..279` own 2 chunks (16 rows, `hasS = true`), WGs `280..359` own 1 chunk (8 rows, `hasS = false`).
   - `280 * 16 + 80 * 8 = 5120` exact; fits in 1 residency batch (`360 == 60 * 6`).
   - Cuts busiest-CU workload from **96 rows/CU** (320 WGs: 20 CUs x 6 WGs x 16) to **88 rows/CU** (40 CUs: 5x16 + 1x8 = 88; 20 CUs: 4x16 + 2x8 = 80; **-8.3% tail**).
   - Expected saving: **~1.6 us** at `m=1`, **~11 us** at `m=6`.
4. **`fmaf(float(f.d), float(((f.h >> 11) & 14u) | 1u), 0.0f)`** folds FP16->FP32 conversion into `v_fma_mix_f32` (-2 VALU/block).

## Forecast (DERIVED)
- `m=1` (6 slots): `33.74 - 4.2 - 1.5 - 1.6 - 0.9 =` **~25.5 us** (vs 33.74 us v11, **-8.2 us**).
- `m=6` (`22x36` shared): `146.38 * (88/96) - 1.5 =` **~133 us** (vs 146.38 us v11, **-13 us**).
- `m=6` (36 one-row slots): `158.67 * (88/96) - 1.5 =` **~144 us**.
- Weighted over 26/40 IQ1_S Down layers at `m=1`: `8.2 * 26/40 = 5.3 us/layer` -> priced **5.0 us/layer** in `ram-prove` (`549.2 -> 544.2`).

## Refuted If
- `relL2 >= 1e-6`, `scratch_bytes > 0`, `sgpr_spill_count > 0`, `vgpr_count > 40`, `text_bytes >= 12288`,
- Measured `m=1` (6 slots) > **29.0 us** (v11: 33.74 us) or `m=6` `22x36` > **146.5 us**.
