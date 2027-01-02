# IronGate Proof: `hy41_gu_s64` (`GuS64` v4b — 64-Row-Coalesced Paired FP32 `v_fma_mix_f32` Expert Gate+Up)

## 1. Gap & Ranking
- **Block**: `expert_gate/up` across all 41 MoE layers (owner: `balance`).
- **MEASURED baseline (`synth/work/blocks/best-1090.tsv`, base 8,166 us/tok)**: **1,109.94 us/step** (40 uniform layers: `1,066.21 us` + Mixed Layer 15 `22+18`: `43.73 us`) vs **489.70 us** HBM2 read floor at 862 GB/s (**620.24 us gap**, 2.27x floor).

## 2. Structural Change
Production `vj_hy41_gu_row1_*` maps 1 row to 16 lanes (`192` threads/WG, `6-8` WGs/CU), paying 2-plane `split2` activation conversion (`42 v_mul_f32 + 16 v_cvt_pkrtz_f16_f32`), 16-lane cross-lane DPP reductions, `loads=20-43%` scalar/vector load stalls, and an un-packed raw path on Mixed Layer 15 (`43.73 us`).

`GuS64` v4b (`ops/kernels/vj_hy41_gu_s64.hip`) changes the mapping structurally:
1. **64-row coalesced wave64 (`1 lane = 1 output row`)**: Zero cross-lane DPP reductions; every `raw_buffer_load_b32` fetches 64 contiguous rows (256 B coalesced) with single 32-bit `v_off` + scalar `s_off` (zero 64-bit VGPR address adds).
2. **Direct FP32 `v_fma_mix_f32` on plain `f32[1536] u` via `s_load_dwordx16`**: Eliminates `split2` / `USplitSb` / `boost/restore` completely, cuts `loads` busy from `20-43%` to `9-13%`, passes `hy41_fp_check.py` (no rounding instruction the reference does not use, same mode), and improves accuracy vs FP64 double (`relL2 1.77e-7..2.06e-7` vs `2.47e-7..2.84e-7`).
3. **Paired Wave-0 = Gate / Wave-1 = Up (`768 WGs x 128 threads`, `6` superblock chunks)**: Both waves share the exact same `u_sb` in L1K and `kTab` in LDS, eliminating `m.flag` and the 2nd `__syncthreads()`, halving atomic traffic (`cur == 6` vs `12`), achieving exact power-of-2 LDS (`1024..4096 B`, `16` WGs/CU = `32` waves/CU), and natively handling **Mixed Layer 15 (`22+18`)** in one launch (`4800 B` LDS, `30` VGPR).
4. **Waitcnt-safe parallel L2 epilogue + stateless winner self-reset `sync` + overlapped `u`-half LDS + deferred `dh` (v4b)**:
   - Replaces v3c's opaque inline-asm `global_load_dword ... glc` (invisible to LLVM `SIInsertWaitcnts`) with LLVM-tracked `__builtin_amdgcn_raw_buffer_load_b32(..., GLC=1)` over exact `kGuS64PartBytes` SRD (`12` parallel GLC loads + `7` LLVM-emitted `s_waitcnt vmcnt(...)` hiding `u` loads behind SwiGLU `exp+div`).
   - Winner wave (`cur == kChunks`) self-resets `sync[slot*8 + tg] = 0u` immediately after `global_atomic_add` (eliminates prologue clear loop and eliminates the odd-41-layer `(epoch & 1)` bank collision under static launch-list replay in `hy41/synth`).
   - Overlaps `u`-half LDS loads with `t`-half FMAs (`<=31 VGPR`) and defers `dh` load to `g == 7`.
5. **SoA bank-deconflicted LDS (`IQ2_XXS`) + zero-LDS 4-op parity signs (`IQ2_XXS`, `IQ3_XXS`)**: Eliminates 2x LDS bank conflicts and `ksigns_iq2xs` lookups with `0 MUL32`.
6. **Zero extra weight bytes**: `pack_gu_row64_expert` uses the exact same byte count per expert as raw GGUF (`0` extra weight bytes across all 41 layers); shared scratch is `384 KiB part + 1 KiB sync = 394,240 B`.

## 3. Apples-to-Apples Forecast (`irongate/sim/forecast`, model `8a40d2d72d96`)
Source: `balance/work/base-gu.json` (both arms in the same run) and `balance/work/new-gu-s64.json`.

| Format | Layers | Real `best-1090` | `ctl` sim (`8a40`) | `GuS64` v4b sim | Sim Ratio | Forecast Real | Delta (41L) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `IQ4_XS` (23) | 12 | 22.84 us | 23.271 us | 18.386 us | 0.7901x | 18.05 us | -57.5 us |
| `IQ3_S` (21) | 11 | 28.34 us | 28.791 us | 20.754 us | 0.7209x | 20.43 us | -87.0 us |
| `IQ2_S` (22) | 9 | 27.77 us | 28.366 us | 20.150 us | 0.7104x | 19.73 us | -72.4 us |
| `IQ2_XXS` (16) | 5 | 29.02 us | 27.541 us | 18.312 us | 0.6649x | 19.30 us | -48.6 us |
| `IQ3_XXS` (18) | 3 | 28.47 us | 28.768 us | 19.393 us | 0.6741x | 19.19 us | -27.8 us |
| **40 uniform** | **40** | **1,066.21 us** | **1,075.26 us** | **780.02 us** | **0.7254x** | **772.97 us** | **-293.29 us (-27.5%)** |
| Mixed L15 (`22+18`) | 1 | 43.73 us | (raw L15) | 20.291 us | ~0.464x | ~20.29 us | ~-23.44 us (-53.6%) |
| **All 41 layers** | **41** | **1,109.94 us** | — | **800.31 us** | — | **~793.26 us** | **~-316.73 us (-28.5%)** |

## 4. CPU Correctness, Address, FP, Waitcnt & Strict Gate Proof (`balance/work/gu-s64-cpu.log`)
- **18/18 real part-1 GGUF cases** (`HY41_EMU` on `ops/kernels/vj_hy41_gu_s64.hip`, 6 kernels x 3 scales `1, 1e-5, 30`): `relL2 = 9.954e-8..3.412e-7` vs FP64 `double`, `rev_eq=1 shuf_eq=1 sync_zero=1` (bit-identical across forward/reversed/shuffled WG schedules AND repeated static `epoch=1` launches).
- **6/6 failure-exit tests** (`abi=0`): `clean=1 PASS`.
- **41/41 MoE layer host span/bounds/zero-extra-weight-byte proof** (`core/hy41_gu_s64_step.hpp`): `PASS`.
- **6/6 strict gate (TheRock 7.12)**: `27..31 VGPR`, `60..67 SGPR`, `0 SCR`, `0 FLAT`, `0 MUL32`, `PASS(<=40 6-wave)`.
- **6/6 `hy41_fp_check.py`**: `PASS` (no rounding instruction the reference does not use, same mode).
- **6/6 epilogue waitcnt ISA audit**: `12` parallel `buffer_load_dword ... glc`, `0` inline `global_load_dword ... glc`, `7` LLVM-tracked `s_waitcnt vmcnt(...)`, `1` `global_atomic_add ... glc` + `buffer_wbinvl1_vol` + winner `global_store_dword 0` self-reset -> `PASS`.

## 5. Refutation Bar & Bundled Card Probe
- **Refuted if**: Any format fails `relL2 <= 1e-6` vs double or bit-determinism, or measured 41-layer Gate+Up aggregate on MI50 saves `< 170 us` (`< 15%`) vs `ctl`.
- **Card bundle**: `hy41_gu_lut_probe --s64 --ctl22` packs `ctl`, `GuS64` v4b (all 5 uniform + Mixed L15), and `attn`'s 22-gps `ctl22` arm alternating in one process (`REPS=41`, `batch=10` cold HBM2 = 160 distinct experts, `VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1`).
