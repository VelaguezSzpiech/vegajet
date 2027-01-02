# Iron Rule Proof: xdown-down6-v12 (IQ1_S Down: 16 KiB direct table + 240-WG 1-batch grid + zero-tacc register accumulators + stationary x)

## Goal (UPDATE 59 & 60)
Cut IQ1_S Down (26 of 40 layers in S) at **m=1 (6 slots)** from **33.92 us** (v11) below the **22 us** target, while also slashing **m=6 (22x36 shared 146.10 us, 36 one-row 158.55 us)** in the same kernel (`vj_ds41_iq1m_down_m6_f32_iq1s`, exact `IqDownM6F32Args` 56-byte ABI, relL2 < 1e-6).

## Measured Baseline & Diagnosis
From `xdown/work/cards/v11-ab-c.log` and `xdown/work/cards/diag-v9-c.log` (card 2, 150 ms rests):
- v11 m=1 (6 slots): **33.92 us** (v9: 33.90 us); m=2/3/4/6 one-row: **59.23 / 83.98 / 108.48 / 158.55 us**; 22x36 shared: **146.10 us**.
- Diagnostic decomposition (diag-v9-c.log):
  - `empty` (640-WG launch floor): **6.08 us** (m=1) / **6.25 us** (m=6).
  - `noblock` (prologue + task loop + per-task `sum32` + `tacc` LDS + epilogue barrier): **14.35 us** (m=1, +8.27 us over empty) / **37.47 us** (m=6, +31.22 us over empty).
  - Block loop (`v9 - noblock`): **19.65 us** (m=1) / **121.08 us** (m=6).
- Why v8 (UPDATE 52 16 KiB table) failed (+57%, 236.91 us): v8 kept 320 WGs, which exceeded the 4 WGs/CU = 240-WG residency limit at 16 KiB LDS (forcing 2 residency batches), and performed global `y_out` RMW per task.

## Structural Changes in v12
1. **Exact 240-WG 1-residency-batch grid (`block=256`, 4 waves/WG -> 4 WGs/CU = 16 waves/CU = 4 waves/SIMD)**:
   - Partition `n_chunks = 640` (8 rows per chunk, `hidden = 5120`) across `n_wgs = 240` active WGs: WGs `0..159` own 3 chunks (24 rows, 3 rows/half-wave), WGs `160..239` own 2 chunks (16 rows, 2 rows/half-wave). Excess WGs (`blockIdx.x >= 240`) return immediately before LDS/barrier.
   - Fits in **1 single residency batch** at 16 KiB LDS (240 <= 240) and cuts max rows/CU from 96 (320 WGs: 20 CUs x 6 WGs) to **88 rows/CU** (40 CUs x 11 chunks, 20 CUs x 10 chunks; -8.3% tail).
   - 240 prologues instead of 320 (-25%).
2. **Exact 16,384 B LDS direct high-byte table `tab8[2048]` (UPDATE 52)**:
   - Precomputed `constexpr uint64_t kTab8[2048]` (byte `j` is FP16 high byte of trit `j`: `0xBC`/`0x00`/`0x3C`). Loaded via 4 `uint4` copies/thread (zero runtime conversion math).
   - Replaces `1 ds_read_u16 (6.1 cy) + 2 ds_read_b64 (~16 cy)` (~22 LDS cy with dependent wait) with **1 `ds_read_b64` (~8 cy)** + `4 v_perm_b32` (4.3 VALU cy).
   - Delta `+-0.125 * sum(x)` computed once when loading `x` and used as the initial accumulator of the first `v_fma_mix_f32` (only 2 VALU `cmp+cndmask` per row, 0 extra `v_add_f32`).
   - `dl = fmaf(float(d), float(odd), 0.0f)` folds FP16->FP32 conversion into `v_fma_mix_f32` (-1 VALU).
3. **Zero `tacc` LDS & single `sum32` per active token at end**:
   - LDS stays at **exactly 16,384 B** (not 1 byte more, preserving 4 WGs/CU).
   - Dedicated `n_tokens == 1u` fast path holds `tot0, tot1, tot2` in 3 VGPRs, scales `x` by router weight `w` once per block, accumulates across all 6 tasks, and runs **1 `sum32` per row at the end** (direct store to `y_out`, zero epilogue barrier).
   - General `n_tokens = 2..6` path holds `tot[6][3]` in 18 VGPRs (within 64-VGPR `tiled` limit, free at 4 waves/SIMD per UPDATE 46), updates via wave-uniform `switch (tok)` outside the block loop, and runs `sum32` once per active token at the end (eliminating 30/36 `sum32`s and all `tacc` LDS RMWs).
4. **Stationary `x` across 2-3 rows/half-wave & batched weight loads**:
   - Within each `(task, block)`, `x` is loaded once (`2 dwordx4`), scaled (at m=1), summed once for `+-0.125*sum(x)`, and reused across all 2 or 3 hidden rows while all 2-3 rows' weight fields (`lo, h, d`) are issued before `sched_barrier(0)`.

## Floors & Forecast (UPDATE 50 measured cycle table, 60 CUs @ 1.725 GHz = 103.5 Gcy/s, 862 GB/s HBM2)
- **m=1 (6 slots, 23.59M weights = 46,080 wave-octets, 4.608 MB)**:
  - HBM weight read floor: `4.608 MB / 862 GB/s = 5.35 us`
  - VALU floor (22 VALU x 1.07 = 23.54 cy / 8 weights, 88/85.33 = 1.031x CU max): `46,080 * 23.54 / 103.5e9 * 1.031 = 10.80 us`
  - LDS floor (1 random `ds_read_b64` ~8 cy / 8 weights): `46,080 * 8 / 103.5e9 * 1.031 = 3.67 us`
  - Forecast total (probe): `6.1` (launch) + `1.8` (16 KiB LDS fill x 240 WGs) + `11.5` (pipelined block loop) + `0.6` (1x sum32 + store) = **~20.0 us** (vs **33.92 us** v11, **-13.9 us**).
  - Weighted across 26/40 IQ1_S Down layers: `13.9 * 26/40 = 9.04 us/layer` -> priced **9.0 us/layer** in `ram-prove` (`rows=1`, `layer_overhead_us: 549.2 -> 540.2`).
- **m=6 (36 one-row slots / 22x36 shared)**:
  - 36 one-row slots forecast: `6.2 + 1.8 + 69 + 2.5 = ~80-95 us` (vs 158.55 us v11).
  - 22x36 shared forecast: **~75-90 us** (vs 146.10 us v11).

## Refuted If
- `relL2 >= 1e-6` against exact FP32 ggml reference (add=0 or add=1),
- Any scratch spill (`private_segment_fixed_size > 0`) or `vgpr_count > 64` (tiled class) or `lds_bytes > 16384`,
- Measured m=1 (6 slots) > **25.0 us** (v11: 33.92 us) or m=6 22x36 > **146.1 us** (v11: 146.10 us).

## Card Result (MEASURED, REFUTED — `xdown/work/cards/v12-ab-c.log`, card 2, 150 ms rests)
- Verify PASS (`down_rel=2.036e-7` add=0, `1.940e-7` add=1, `evicted_ms=0`).
- Same-card A/B (`v11` / `v12` / `v11`):
  - `m=1` (6 slots): `33.68 / 33.80` (v11) vs **`34.32 us`** (v12) — REFUTED (forecast 20.0 us).
  - `m=2/3/4/6` one-row: `59.23 / 84.08 / 108.85 / 158.68` (v11) vs **`73.62 / 106.00 / 138.59 / 206.50 us`** (v12).
  - `22x36` shared: `146.46 / 146.29` (v11) vs **`236.12 us`** (v12).
- **Model correction**:
  1. Dropping from 6 waves/SIMD (24 waves/CU, 8.5 KiB LDS, 40 VGPR) to 4 waves/SIMD (16 waves/CU, 16 KiB LDS, 63 VGPR) slowed the block loop by ~33% (+33.2 us vs +25.0 us per 6 slots).
  2. `.text` grew to 17,952 B (> 16 KiB L1I cache cliff) and `m=1` inner loop had 164 ins/3 rows (109/2 rows vs v9's 76/2 rows due to `x*w`, `sum8_x`, `asm tl` recompute, `v_perm_b32`).
  3. **Key positive signal**: despite a +7-8 us slower 6-slot block loop and 2x larger LDS prologue, `v12` matched `v11` at `m=1` (`34.32` vs `33.74 us`), proving that eliminating `tacc` LDS + epilogue barrier + 5/6 `sum32`s saves ~6.5 us at `m=1`.
- **Action**: v12 reverted; carry the zero-`tacc`/1-`sum32` `m=1` fast path + balanced grid + compact 6 KiB `constexpr` LUT/tab + block prefetch into `v13` at **6 waves/SIMD (<=40 VGPR, <8 KiB `.text`)**.
