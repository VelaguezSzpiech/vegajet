# Proof `q1-gu-row1`: One-Row Stationary-LDS Routed Gate+Up for Q1_0 (24 of 40 Layers)

## Problem (COMMON.md UPDATE 66 & 67)
- In our model file, **24 of 40 layers** use `Q1_0` (`type = 41`) for routed Gate+Up (14 use `IQ1_S`, 2 use `IQ2_XS`).
- Every 128-weight Q1_0 block is 18 B (`FP16 d` + 16 B = 128 sign bits); one row (`hidden = 5120`) is `40 * 18 = 720 B`.
- Total HBM weight read for 1 row, 6 slots, `inter = 768` (Gate + Up): `6 * 768 * 2 * 720 B = 6.63552 MB` -> **HBM byte floor `7.88 us` @ 841.87 GB/s**.
- Current `vj_ds41_iq1m_gu_m6_f32_q1_0` (`ops/kernels/vj_ds41_iq1m_q1_table.hip`, UPDATE 42 measured `28.9 us` warm):
  1. Launches `576` WGs (`96 * 6`) on the legacy 8-row grid; `432` immediately return and `144` active WGs = `2.4 WGs/CU` (50% CU tail imbalance: 24 CUs run 3 WGs, 36 run 2).
  2. Builds the 16 KiB LDS table **5 times** (`5120 / 1024`) with **10 `__syncthreads()` barriers** per WG and 256 threads/WG.
  3. Uses unaligned `aligned(2)` 64-bit global loads (no MUBUF `slc`) and `5x ds_bpermute` per row (`__shfl_xor`).

## New Structure: Small-Code Stationary-LDS One-Row Q1_0 (`vj_ds41_iq1m_gu_row1_m6_f32_q1_0`)
- **Zero dead WGs & exact CU fill**: launch `60` WGs (`1.0 WG/CU`, 16 waves = 1024 threads, 32/40 KiB LDS) or `120` WGs (`2.0 WGs/CU`, 8–12 waves, 32 KiB LDS) or `180/240` WGs (`16 KiB` LDS), with exact balanced row ranges per WG (`row0 = (inter * bx) / gx`).
- **Bank-conflict-free 16-entry FP32 sum table**: `float tab[kHalfChunks][4][16][64]` (32 KiB for 16 blocks = 2048 weights, only **3 chunks** `16+16+8`; or 16 KiB for 8 blocks = 1024 weights; or 40 KiB for 20 blocks = **2 chunks** `20+20`). Every lane `l = 0..63` hits `l % 32` (0 bank conflicts).
- **16 weights/lane per step (8 lanes = 1 block of 128 weights, 64 lanes = 8 blocks = 1024 weights)**:
  - Each lane issues `1x buffer_load_ushort` (`q` = 4 nibbles = 16 weights) + `1x buffer_load_ushort` (`d` = FP16 scale shared across all 16 weights) with MUBUF `slc`.
  - `4x ds_read_b32` with immediate `offset:{0,4096,8192,12288}` + `3x v_add_f32` + `1x v_cvt_f32_f16` + `1x v_fma_f32` = **~18 instructions per 1024 weights = ~90 instructions per entire 5120-weight row**!
- **Cold-I$ small code (UPDATE 66)**: single compact `#pragma nounroll` loop over chunks/blocks, targeting `~2.0–2.5 KiB` `.text` (and verified under cold-I$ interleaved launches in our probe AND whole-step TP=3).
- **Wave-private SwiGLU**: each wave owns its Gate+Up row pairs (4–5 pairs/wave), reducing with 4x `v_add_f32_dpp` + 1x `ds_bpermute` (zero epilogue barrier, zero LDS partial array!).

## Floors & Forecast
- HBM byte floor: **`7.88 us`**; Issue floor: **`9.3 us`** (`40 wave-rows/SIMD * 90 insts * 4 / 1.725 GHz`); LDS floor: **`7.4 us`**.
- Forecast (cold I$): **`14.9 us`** (`-14.0 us` vs `28.9 us` across 24 layers = **`-336 us/tok`** -> `ram-prove`: `20495.8 -> 20159.8 us/tok`).
- Refuted if `relL2 >= 1e-6`, any gate fails, or cold-I$ measured A/B fails to beat `vj_ds41_iq1m_gu_m6_f32_q1_0` by `>= 8 us`.
