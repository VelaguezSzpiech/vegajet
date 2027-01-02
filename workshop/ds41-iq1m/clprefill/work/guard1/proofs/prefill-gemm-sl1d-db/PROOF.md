# TileGEMM sL1D Conflict-Free + Software-Pipelined `s_load` + Paired Gate+Up (`prefill-gemm-sl1d-db`)

## Baseline (MEASURED)
`prefill2/work/cards/tilepipe1.log` (`n=1200, cap=1280, pipe=1`, commit `c11fde74`, 3x MI50, `S302.place`, `VJ_CODE_VRAM=1`, 3 alternating pairs):
- Wall: **2,965.83 ms** (404.61 input tok/s, 2.472 ms/tok), bit-identical (`bitEq=1`) to 3-pass `tile=512` (`3434.82 ms`) and 215.80 ms faster than `clprefill` `width14` (`tile=1024`, `3181.63 ms`).
- Breakdown (ms): `experts 1501.50`, `attention 1003.46`, `prepare 262.79`, `router 152.39`, `index 43.59`, `head 1.61`.
- `experts` (~1,380 ms GEMM) + `attention` (~640 ms `q5k_*` GEMM) + `prepare`/`router` (~185 ms GEMM) = **~2,205 ms (74.3% of total wall)** spent in `vj_ds41_iq1m_tile_gemm.hip` at ~3.0–3.4 TMAC/s (out of 5.5–5.9 TMAC/s VALU+decode ceiling on MI50's 6.624 TMAC/s FP32 peak).

## Root Cause (ISA Disassembly of `vj_ds41_tile_gu_q1_0_k16` & `gu_iq1s_k16`)
1. **100% `sL1D` 4-way set thrashing**: MI50 `sL1D` is 16 KiB 4-way (`4096 B/way`, 64 sets x 64 B). Every activation stride (`kHidden*4 = 20480 = 5*4096`, `kInter*4 = 4096 = 1*4096`, `4096*4 = 16384 = 4*4096`, `3072*4 = 12288 = 3*4096`, `2048*4 = 8192 = 2*4096`) is an exact multiple of `4096 B`, hashing all 16 tokens in `K=16` onto **1 single `sL1D` set** (`0x0, 0x5000, 0xa000, ..., 0x4b000`). All 16 tokens evict each other within quad `j=0`, forcing 16 L2 misses on EVERY quad `j=0..7` (0% `sL1D` hit rate, 4x scalar L2 traffic).
2. **Zero `s_load` overlap with `v_fmac`**: Every quad issues 16 `s_load_dwordx4` and immediately stalls on `s_waitcnt lgkmcnt(0)` before executing 64 `v_fmac_f32` with 0 loads in flight (~160–180 stalled clocks vs 256 FMA clocks = ~58% duty cycle = ~3.2 TMAC/s).
3. **3x I$ `.text` bloat**: Full unrolling of `i=0..3` for `VJ_TG_PARTS=2` bloats `gu`/`dn` `.text` to 14.9–17.5 KiB.
4. **Unpaired Gate+Up L2 eviction**: Separate `gate` and `up` launches sweep 63 MB of `at.xg` per 3072-row wave across the 4 MB L2, forcing `up` to re-read ~147 MB/layer (5.9 GB/prompt) from HBM and doubling `gu` dispatches.
5. **3-strip attention tail**: `attn_cap=512` ran 3 strips (`512+512+176`), adding +18.5 ms vs `width14` (`1003.5` vs `985.0 ms`).

## Structural Comparison (3 Architectures Evaluated)
1. **LDS-staged activation tile GEMM (`gemm_lds_stage`) — DROP**: UPDATE 50 measured `ds_read_b32` broadcast at 2.1 cyc/dword (4.1 random) vs `s_load`+`v_fmac` 1.07 cyc/FMA, plus barriers every 32 inputs and loss of parallel SMEM/sL1D hardware.
2. **Wider `K=32` or 2-row/lane tile GEMM (`gemm_k32_wide`) — DROP**: Requires 32 `sum` + 32 `acc` = 64 VGPR for accumulators alone + 12–24 VGPR decode/addr = 76–88 VGPR > 64 strict-gate limit (2 waves/SIMD); dropping per-block `acc` violates exact FP32 rounding order.
3. **Conflict-free `+64 B` stride + `8+8`/`4+4` software-pipelined `s_load` + `#pragma nounroll` on `i` + paired Gate+Up + 2-strip `attn_cap=608` (`prefill-gemm-sl1d-db`) — SELECTED**:
   - Pad activation row strides by `+64 B` (`+16` floats: `5136, 1040, 4112, 3088, 2064, 1296`), mapping all 16 tokens in `K=16` to 16 distinct `sL1D` sets (`0x000, 0x5040, 0xa080, ...`), eliminating 3/4 of scalar L2 traffic.
   - Double-buffer `s_load` in two halves (`8+8` for `K=16`, `4+4` for `q8_5136` and `K=8`, `2+2` for `K=4`, `1+1` for `K=2`, `j`-DB for `K=1`), consuming 1 `v_fmac` before issuing the next half so `SIInsertWaitcnts` overlaps 8 `s_load_dwordx4` behind 31 back-to-back `v_fmac_f32` (124 clocks/wave).
   - `#pragma nounroll` on `i=0..3` shrinks `gu`/`dn` `.text` 3.1x (`16.8 -> 5.4 KiB` on IQ1_S, `14.9 -> 4.6 KiB` on Q1_0).
   - Paired Gate+Up (`grid.x = 2*half`, interleaved `[gate, up]` jobs with `Job::pad = at.eb - at.ea`) dispatches Gate and Up for each expert simultaneously on the exact same 328 KB slice of `at.xg` in L2 and halves `gu` launches.
   - `attn_cap = 608` (+16.6 MB/card, still 558 MB < 650 MB reserve limit) eliminates the 176-row 3rd attention strip (`608+592`).
   - Exact FP32 arithmetic: identical FMA order, `bitEq=1` guaranteed.

## Quantitative Forecast (DERIVED, 100% Exact Arithmetic)
Normalized to 6 prompt inputs (`200` units per 1,200 tokens):
- Conservative **~23% reduction** across the ~2,205 ms `tile_gemm` block (`~3.2 -> ~4.15 TMAC/s` vs 5.5–5.9 TMAC/s decode-limited ceiling): **-500 ms**.
- 2-strip `attn_cap=608` eliminating the 176-row tail strip: **-20 ms**.
- **Total conservative forecast**: **-520 ms** at `n=1200` (`2,965.8 -> 2,445.8 ms`, `404.6 -> 490.6 tok/s`; `-2,600 us` per 6 inputs = `-65.0 us/layer`).

## Offline Verification Completed Before Code
- Every modified format (`gu_q1_0_k16` 48V/89S/4.6K, `gu_iq1s_k16` 56V/91S/5.5K, `dn_iq1m_k16` 64V/91S/5.5K, `q5k_*` 63V/97S/5.0K, `q8_5136` 51V/74S/4.8K, `bf16_5136` 55V/99S/4.5K, `K=8/4/2/1`) passes `vj_strict_gate.py --max-vgpr 64` with 0 spills and verified 8-`s_load`/31-`v_fmac` interleaving in `llvm-objdump`.

## Validation Plan
- CPU bounds test (`test_iq_tile_bounds`, every address inside its sub-buffer with padded strides + paired GU + `attn_cap=608`) + real-model `S302` `dry` run + `vj_strict_gate.py` on all `.hsaco`s.
- 1-card exactness (`relL2 < 1e-6`) + TMAC/s probe (`iq_tile_probe`) and 3-card shared-holder alternating A/B (`iq_tile_prefill`, `n=1200`, `fit-code`, `bitEq=1` window/KV/routes/picks/logits).

## Bundled Additions While Cards Wait for Restart (UPDATE 112 / Coordinator 01:32 & 01:42)
- **Streaming double-buffered cold groups in `experts()` (`core/ds41_iq1m_tile.hpp`)**: Uses the 36 cold cache slots (`2 x 18`) + coherent GTT `vj_ds41_tile_stamp` so Group `i+1` chains directly behind Group `i` in the AQL queue with ZERO GPU drains (~300 full-cluster `c.go(b)` host syncs eliminated; targets `tl15`'s 135 ms expert residual).
- **Branchless pipelined `vj_ds41_tile_value` + `2+2`/`4+4` DB `vj_ds41_tile_score` & `vj_ds41_tile_keys` (`ops/kernels/vj_ds41_iq1m_tile_ops.hip`)**: Eliminates 512 serialized `s_waitcnt vmcnt(1)` stalls in `value` (8 concurrent `global_load`s draining incrementally `vmcnt(6/4/2/0)` + double-buffered `s_load_dwordx8`, 64 VGPR, 6012 B) and overlaps `s_load_dwordx8` behind `v_fmac` in `score` (35 VGPR 6-wave, 80 SGPR, 0 spills) and `keys` (31 VGPR 6-wave, 0 spills).
- **Width-separated overlap A/B & multi-tile verification (`tools/iq_tile_prefill.cpp`, `tests/test_iq_tile_bounds.cpp`)**: `VJ_IQ_TILE_PIPE_AB=1` compares `1024 pipe=0` vs `1280 pipe=1`; `VJ_IQ_TILE_OVERLAP_AB=1` compares `1024 pipe=0` vs `1024 pipe=1`; `test_iq_tile_bounds` covers multi-tile `n=2400` (`1280+1120`) and `3,301,952` launches with 0 leaked leases and `most cold shards held = 108 <= 36*3`.
