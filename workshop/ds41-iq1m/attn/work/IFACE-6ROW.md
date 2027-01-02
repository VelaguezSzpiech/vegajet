# Attn Lane Phase 2 (6-Row Step) Kernel Interface (`IFACE-6ROW.md`)

All twelve Phase 2 symbols live in three `.hsaco` modules (`attn/work/m6/`, existing M=1 `hs50` modules untouched). All symbols pass ROCm 6.4.1 `vj_strict_gate.py`, `iron_rule_compiler_gate.py` (`VERIFIED_1TO1`), `ram_t1_preflight.py` (46 modules / 61 required kernels), and ASan/UBSan CPU tests.

## 1. 6-Row Exact FP32 Dense Projections v4 (`vj_ds41_iq1m_dense_m6_f32.hsaco`)
ABI header: `ops/kernels/vj_ds41_iq1m_dense_abi.hpp` (`DenseF32Args` 56 B, `DenseQ5kGuF32Args` 64 B).
v4 (`6f34122f`) eliminates 3x serialized `s_waitcnt vmcnt(0)` stalls per K-pair by issuing all 3 L2 `x` loads ahead of the 6 HBM weight loads (`s_waitcnt vmcnt(6)` waits only for fast L2 `x`), moving `pack_pair` after `s_barrier` so all 6 HBM loads fly across `ds_write_b128 + sx + s_barrier`, and adding terminal `s_waitcnt(0)` (`DRAIN=OK`).

| Symbol | Args | Grid (work-items) | Block | Metrics (ROCm 6.4.1) | Parity |
|---|---|---|---|---|---|
| `vj_ds41_iq1m_dense_q5k_m6_f32` | `DenseF32Args` (56 B) | **`x = ((rows+15)/16)*256`**, `y = max(1, n_groups)` | 256 | 64 VGPR, 48 SGPR, 13,824 B LDS, 0 scratch, 7,968 B text | K-pair FP32 `rel64 <= 2.63e-7` |
| `vj_ds41_iq1m_dense_q5k_gu_m6_f32` | `DenseQ5kGuF32Args` (64 B) | `x = ((rows+3)/4)*256`, `y = 1` | 256 | 51 VGPR, 44 SGPR, 13,824 B LDS, 0 scratch, 7,268 B text (`x4/wait=3.33 PASS`) | K-pair FP32 `relM1 <= 6.23e-7` |
| `vj_ds41_iq1m_dense_q8_0_m6_f32` | `DenseF32Args` (56 B) | `x = ((rows+7)/8)*256`, `y = max(1, n_groups)` | 256 | 47 VGPR (5-wave / 20w/CU), 50 SGPR, 12,288 B LDS, 0 scratch, 4,760 B text | K-pair FP32 `rel64 <= 1.92e-7` |

**Grid compatibility**: ALL THREE grids (`16 / 4 / 8` rows/WG) are **100% UNCHANGED** — drop-in compatible with Flow (`b399d6cb` / `394510de`) and Astra (`8c80becb`).

## 2. 6-Row Shared-KV FP32 CSA v4 + GPU Index Union (`vj_ds41_iq1m_csa_m6_f32.hsaco`)
ABI header: `ops/kernels/vj_ds41_iq1m_csa_m6_abi.hpp` (`CsaM6UnionArgs` 88 B, `CsaM6Args` 168 B, `kCsaM6AbiMagic = 0x43534D36u`).
v4 (`152dcd65`) adds **`n_planes = 16`** support (`384 WGs = 6.4 WGs/CU` saturating all 60 CUs at 5-wave/SIMD occupancy, halving per-WG batches `25 -> 13`, `+192 B` LDS -> `8,864 B`) and terminal `s_waitcnt(0)` on top of v3's 3-barrier union + 0-WaveScratch-LDS 5-wave DPP softmax.

| Symbol | Args | Grid (work-items) | Block | Metrics (ROCm 6.4.1) |
|---|---|---|---|---|
| `vj_ds41_iq1m_csa_m6_union` | `CsaM6UnionArgs` (88 B) | `x = 256`, `y = 1` | 256 | 13 VGPR, 39 SGPR, 16,400 B LDS, 0 scratch, 3 barriers, 1,628 B text (`PASS`) |
| `vj_ds41_iq1m_csa_m6_f32` | `CsaM6Args` (168 B) | `x = heads * n_planes * 256` (`n_planes` in `{1,4,8,16}`), `y = 1` | 256 | 48 VGPR (5-wave / 20w/CU), 96 SGPR, 8,864 B LDS, 0 scratch, 10,192 B text |

ABI, `N=1/4/8` grids, window modes (`kCsaM6FlagRing`), fused RoPE (`kCsaM6FlagRope`), workspace (`heads * n_planes * M * 520 * 4` B), and self-resetting counters (`heads * 4` B) are **100% backward-compatible**.

## 3. 6-Row MX4 Index Scorers + Top-512 Selector + 1M Batched Radix v4 (`vj_ds41_iq1m_wave_score_m6.hsaco`)
ABI header: `ops/kernels/vj_ds41_iq1m_index_m6_abi.hpp` (`WaveScoreM6Args` 80 B, `IdxSelectM6Args` 80 B, `IdxRadixM6Args` 96 B, `IdxRadixM6Work` 264,224 B, `kIndexM6AbiMagic = 0x49444D36u`).
Compiled with `-ffp-contract=off`; all 7 symbols pass `vj_strict_gate.py` (`DRAIN=OK`, 0 spills, 0 FLAT/MUL32/BFE64) and `VERIFIED_1TO1`.

| Symbol | Args | Grid (work-items) | Block | Metrics (ROCm 6.4.1) | Purpose |
|---|---|---|---|---|---|
| `vj_ds41_iq1m_wave_score_m6` | `WaveScoreM6Args` (80 B) | `x = ((n_max + 31)/32)*256`, `y = 1` | 256 | 48 VGPR (5-wave), 42 SGPR, 12,672 B LDS, 0 scr | Drop-in FP32 v2 (3-tok ping-pong LDS + 1-nop `octet_sum_x3`; bit-exact on ANY FP32 `q`) |
| **`vj_ds41_iq1m_wave_score_mx4_m6`** | **`WaveScoreM6Args` (80 B)** | **`x = ((n_max + 255)/256)*256`**, `y = 1` | 256 | 61 VGPR (4-wave), 30 SGPR, 14,208 B LDS, 0 scr | **MX4-native 1-lane/key `v_dot4_i32_i8` (26 TOP/s, 8x fewer WGs, 0 DPP/s_nop, 2 barriers; bit-exact vs M=1 on DS4.1 `fp4_e8m0_row` / `idx_q_prep_m6` queries!)** |
| `vj_ds41_iq1m_idx_select_m6` | `IdxSelectM6Args` (80 B) | `x = m_tokens * 256`, `y = 1` | 256 | 29 VGPR, 65 SGPR, 15,380 B LDS, 0 scr | `M=1..6` parallel top-512 + `2048x8` mask (1-bar emit) |
| `vj_ds41_iq1m_radix_hist_m6` | `IdxRadixM6Args` (96 B) | `x = radix_m6_groups(n_max)*256`, `y = M * np` | 256 | 19 VGPR, 33 SGPR, 4,096 B LDS, 0 scr | Batched 1M radix histogram (4 passes: `shift = 24, 16, 8, 0`) |
| `vj_ds41_iq1m_radix_digit_m6` | `IdxRadixM6Args` (96 B) | `x = 256`, `y = M * np` | 256 | 16 VGPR, 23 SGPR, 16 B LDS, 0 scr | Batched 1M radix digit selection (`shift = 24, 16, 8, 0`) |
| `vj_ds41_iq1m_radix_count_m6` | `IdxRadixM6Args` (96 B) | `x = radix_m6_groups(n_max)*256`, `y = M * np` | 256 | 19 VGPR, 32 SGPR, 16 B LDS, 0 scr | Batched 1M radix stripe `gt`/`eq` counts |
| `vj_ds41_iq1m_radix_emit_m6` | `IdxRadixM6Args` (96 B) | `x = radix_m6_groups(n_max)*256`, `y = M * np` | 256 | 21 VGPR, 70 SGPR, 32 B LDS, 0 scr | Batched 1M radix 1-bar ping-pong emit (picks + optional mask/list) |
