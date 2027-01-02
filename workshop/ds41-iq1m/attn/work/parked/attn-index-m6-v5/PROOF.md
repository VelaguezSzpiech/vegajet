# 6-Row Index Scorer & Selector v5: 5-Wave/5-WG `wave_score_mx4_m6` (Zero `q_sc`/`w_c` Stalls + 1-Pass Q-Staging) & 15K-Cached `idx_select_m6`

## 1. X-Ray Finding on `t64/ap.log` (`vj_ds41_iq1m_wave_score_m6.hsaco` v4)
1. **`wave_score_mx4_m6` (`117.45 us @ 16K`, `261.60 us @ 64K`, `737.82 us @ 256K`)**:
   - **4-WG/CU occupancy cliff (`14,208 B LDS` + `61 VGPR` = `240` concurrent WGs on 60 CUs)**: At `64K` (`256` WGs), `256 > 240` spills a **16-WG tail wave** running at `1` WG/CU (~100 us penalty, turning `64K` into `261.60 us` instead of ~`140 us`!). At `256K` (`1,024` WGs), `1024/240 = 4.27` takes 5 waves instead of 4 (`1024/300 = 3.41`).
   - **5 serialized `ds_read_b32` + `s_waitcnt lgkmcnt(1/0)` stalls per head (`960`/wave!)**: Disassembly of v4 showed `ds_read_b32 q_sc[0..3]` and `ds_read_b32 w_c[h]` issued immediately before `s_waitcnt lgkmcnt(1/0)` with 0 hiding instructions in between.
   - **2-pass Q-staging (`96` serialized `global_load_dwordx4` + `vmcnt(0)` per WG)**: v4 loaded every query `F4` twice (once for `amax`, once for `pack_f4_to_i8x4`) inside `#pragma nounroll` loops, causing 8 serialized L2 waits per token per WG (`196 MB` L2 traffic at `256K`).
2. **`idx_select_m6` (`154.36 us @ 16K flags=3`)**:
   - `kSelectM6KeyCap = 3072` missed Phase B LDS caching at `n = 16,384`, re-reading `score[16384]` + `cand_mask[16384]` 5 times from global memory on only 6 WGs (`1` WG/CU max), and wrote `cand_mask` as 8 separate byte stores per block.

## 2. Structural Redesign v5 (100% Unchanged ABIs & Grids, 100% Bit-Exact)
1. **`vj_ds41_iq1m_wave_score_mx4_m6` v5 (unchanged 80 B `WaveScoreM6Args` & `ceil(n_max/256)*256` grid)**:
   - **2-token LDS passes (`9,472 B` total LDS, union with `8,704 B` `raw_keys`)**: `q_i8[2][32][8]` (`8,192 B`) + `q_sc[2][32][4]` (`1,024 B`) + `w_c[2][32]` (`256 B`) = `9,472 B` (fits up to 6 WGs/CU!). Also fast for `M=1..2` (1 pass) and `M=3..4` (2 passes) per UPDATE 35.
   - **`<= 48 VGPR` (`5` waves/SIMD, `5` WGs/CU = `20` waves/CU = `300` concurrent WGs on 60 CUs, 0 spills)**: Eliminates the 64K 16-WG tail wave (`256 <= 300`) and cuts 256K waves `5 -> 4`.
   - **One-pass register-buffered L2 Q-staging**: Issues 4 back-to-back `global_load_dwordx4` into `F4 v0..v3`, computes `amax` + `__shfl_xor(amax, 1)` + `pack_f4_to_i8x4` straight from registers, writes 1 vectorized `U4` (`ds_write_b128`) -> 2x fewer L2 bytes and 8x fewer VMEM stalls!
   - **Prefetched `F2 q_sc` + `w_c` ahead of `v_dot4`**: Reads `qsc01` (`ds_read_b64`) before block 0 and `qsc23` (`ds_read_b64`) + `w_c` during block 1 -> hidden behind 32+ cycles of `v_dot4_i32_i8`, cutting serialized `q_sc`/`w_c` LDS stalls `960 -> 0` per wave!
2. **`vj_ds41_iq1m_idx_select_m6` v5 (unchanged 80 B `IdxSelectM6Args` & `M * 256` grid)**:
   - Raises `kSelectM6KeyCap` `3072 -> 15360` (`64,544 B <= 65,536 B` LDS; grid is strictly `M <= 6` WGs across 60 CUs = 1 WG/CU max, so 0 occupancy cost). Caches 100% of `n <= 15,360` and the first `15,360` keys (93.75%) of `n = 16,384` in LDS (4.7x fewer Phase B global reads!).
   - Vectorizes Phase A `cand_mask` writes to aligned `uint64_t` (`0x0101010101010101ULL` / `0ULL`) when `lo + 8 <= n` (8x fewer global stores).

## 3. Roofline & Conservative Claim
- `wave_score_mx4_m6` @ 64K: `261.60 -> ~140 us` (`-120 us`, tail wave eliminated + 0 `q_sc`/`w_c` stalls + 1-pass Q-staging); @ 256K: `737.82 -> ~470 us` (`-265 us`); @ 16K: `117.45 -> ~80 us`.
- `idx_select_m6` @ 16K `flags=3`: `154.36 -> ~85 us` (`-70 us`).
- Conservative per-layer claim across the 40-layer step: **`-45.0 us/layer`** (`2525.3 -> 2480.3 us/layer`).
