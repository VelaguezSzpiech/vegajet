# Proof: `q1-gu-lut` — Q1_0 Routed Gate+Up Column-Split Sum Tables (`VJ_IQ_PLANAR_Q1=1`)

**HOLD for exact arithmetic.** CPU real layer 4, synthetic seed-31 activations, 48 shards sampled every 37th row: before SwiGLU, 797/1008 Gate and 800/1008 Up results differ from file-layout m6z. Scale and sign bytes match. m6z builds four-sign sums then applies each scale in a lane FMA across five chunks before xor reduction. Planar uses sequential eight-sign sums, scales after combining four quarters, then groups five parts. This is not a cache effect. No speed credit against m6z under the no-rounding-change requirement.

M1 also fails against mega5-p16 arm 0 (`gu_row1_m6_f32_q1_0` at 24 sites): 809/1008 Gate, 787/1008 Up. This comparison uses the device NPL=8 balanced nibble tree, fused scales over 16-block chunks and DPP reduction, not the former sequential CPU stub. The m5 object shows `v_fma_mix_f32` and DPP at 0x1A8C and 0x1F60 respectively.

From src: `g++ -std=c++17 -O2 -mfma -ffp-contract=off -I. -Iinclude tests/iq1_q1_order_cpu.cpp -o ../work/joint/q1_full` then `../work/joint/q1_full ../../experts/work/q1lut/experts_l4_q1.bin`. Exit 1 = arithmetic mismatch; exit 2 = fixture/decode failure (also verified with a truncated fixture).

Written BEFORE kernel/engine code (Iron Rule).

## Problem & Measured Baseline (DIAGNOSIS.md P2, UPDATE 77)
- Q1_0 (GGML type 41, 18 B per 128 weights = 36 B per 256 columns) is the gate/up format of **24 of 40 layers** (20 mixed Q1_0/IQ1_S layers + 4 Q1_0/Q1_0 layers).
- Measured critical path at 6 rows (`gate/math_engine/catalogs/critpath/pos{16,1200}_m6.txt`):
  - `gu_m6_q1_0 [routed]`: **1933.5 us** (pos 16) / **1909.9 us** (pos 1200) across 20 mixed layers (~96.7 us/layer).
  - `gu_m1_q1_0 [routed]` + `gu_m1_q1_0`: **834.8 us** (pos 16) / **837.7 us** (pos 1200) across 4 Q1_0/Q1_0 layers.
  - Total Q1_0 gate/up on the m=6 critical path: **2768.3 us** (pos 16) / **2747.6 us** (pos 1200).
- Isolated probe (`experts/work/cards/q1_hybrid1.log`): `vj_ds41_iq1m_gu_m6_f32_q1_0` on 21 tasks / 36 slots takes **91.72 us**; 6x `gu_m1_f32_q1_0` takes **272.53 us**.
- Why the existing row-owned table kernel is slow at 6 rows: each workgroup owns 8–32 output rows and rebuilds the 16-entry 4-weight sum tables repeatedly per expert/token; multi-row tasks loop serially over `m_rows` up to 6.

## New Structure: Column-Split 256-Entry Sum Tables on Planar Q1_0 Weights
- **Planar permutation (`planar::q1_0`)**: exact lossless permutation of each Q1_0 gate/up matrix (`R` rows × `C` cols, `nb = C/256`, `R * nb * 36` B, 0 extra bytes) done once at load behind `VJ_IQ_PLANAR_Q1=1` (Q1_0 down stays in file layout):
  - Per 256-column super-block `b`: `f16 d0[R]` (2R B), `f16 d1[R]` (2R B), then `u32 A[8][R]` (32R B).
  - Every load across 64 lanes is 100% coalesced (`256 B` per `buffer_load_b32`, `128 B` per `buffer_load_b16`).
- **Kernels (`ops/kernels/vj_ds41_iq1m_lut_q1_0.hip`)**:
  - `vj_ds41_iq1m_lut_gu_q1_0` (`T = 768`, `PASS = 36`, `PIPE = 1`): double-buffered half-block pipeline (`g=1` VMEM loads overlap `g=0` LDS lookups, `(j+1, g=0)` loads overlap `(j, g=1)` lookups), `v_lshlrev_b32_sdwa` byte extraction (1 VALU/byte), `32 × 256` FP32 sum table in 32 KiB LDS (`2 WGs/CU = 24 waves/CU = 6 waves/SIMD`).
  - `vj_ds41_iq1m_lut_gu_q1_0_r1` (`T = 512`, `PASS = 6`, `PIPE = 1`): small-m (`m <= 3`) high-occupancy variant (`grid = (m*20, 6)` -> `120 WGs = 2 WGs/CU = 16 waves/CU` even at `m = 1`).
  - `vj_ds41_iq1m_gu_m1_f32_q1_0_pl` (`T = 256`): exact planar one-row reference kernel (`IqGuM1F32Args` ABI) for `run_token` / `VJ_IQ_EXACT=1` parity.
  - Reuses `vj_ds41_iq1m_lut_gu_sum` (from `vj_ds41_iq1m_lut_iq1s.hip`) for column sum + DS4.1 clamped SwiGLU.
  - Works identically on BOTH the 20 mixed layers (`PureM6`, `Desc` from `ph.tasks`, composes with `VJ_IQ_PLANAR=1` IQ1_S Down) AND the 4 Q1_0/Q1_0 layers (`OneRowM1`, `Desc` from `ph.flat_tasks`).

## Floors, ISA Comparison & CPU Verification
| Metric (36 slots, `m = 6`, 283.1M weights) | BASE `gu_m6_f32_q1_0` | NEW `lut_gu_q1_0` (`T=768, PIPE=1`) |
|---|---:|---:|
| `.text` bytes | 5,180 B | **1,972 B** (2.63× smaller) |
| VGPR / SGPR / LDS / spills | 56 / 44 / 16 KiB / 0 | **36 / 36 / 32 KiB / 0** |
| Resident waves/CU (waves/SIMD) | 16 (4.0) | **24 (6.0)** |
| Active WGs (`21 tasks / 36 slots`) | 504 (serial `m_rows` tail) | **120** (exact 2 WGs/CU) |
| Dynamic `ds_write_b32` (table builds) | 276,480 | **15,840** (17.5× fewer) |
| Dynamic `ds_read_b32` (weight lookups) | 1,105,920 (4 w/read) | **552,960** (8 w/read, 2.0× fewer) |
| Dynamic `s_barrier` | 34,560 | **1,440** (24× fewer) |
| VALU per 256 weights/lane | ~224 | **~66** (0.258 VALU/weight, 3.4× fewer) |
| Floors (HBM distinct / shared / LDS / VALU) | 47.3 / 28.9 / 33.6 / ~55 us | **47.3 / 28.9 / 22.5 / 17.6 us** |

- **CPU real-weights exactness (`planar_q1_test`)**: `432 matrices, 1,698,693,120 weights, mismatches=0, bounds=0 PASS` (all 24 Q1_0 layers × experts `{0,191,383}` × ranks `0..2`, bit-exact forward & inverse).
- **CPU address proof (`addr_q1`)**: `6,000 random routes, 174,702,730 replayed addresses, bad=0, largest parts=5,898,240 / 5,898,240 B PASS` (all PASS geometries 36/18/12/6, `m=1..6`, cuts 512/768/1024, PureM6 & OneRowM1).
- **CPU arithmetic proof (`q1_eng --cpu`)**: `3,584 real rows (Layer 4, cuts 512/768/1024), relL2=1.558e-7 PASS` vs FP64 ggml FILE decode.
- **Strict gate (`vj_strict_gate.py`) & Iron Rule compiler gate (`iron_rule_compiler_gate.py`)**:
  - `vj_ds41_iq1m_lut_q1_0.hsaco`: `VERIFIED_1TO1` (36 VGPR, 32768 B LDS, 0 spills, 1972 B text, 6.0 waves/SIMD).
  - `vj_ds41_iq1m_lut_q1_0_r1.hsaco`: `VERIFIED_1TO1` (44 VGPR, 32768 B LDS, 0 spills, 1976 B text, 4.0 waves/SIMD).
  - `vj_ds41_iq1m_gu_m1_f32_q1_0_pl.hsaco`: `VERIFIED_1TO1` (35 VGPR, 32768 B LDS, 0 spills, 2616 B text, 2.0 waves/SIMD).
- **Unit tests & full build**: `test_iq_m6_step`, `test_iq_p2p_chain_m6`, `test_iq_flow_m6`, `test_q1_planar_dispatch` (`VJ_IQ_PLANAR=0/1`) ALL PASS under ASan/UBSan; `iq_prefill_decode` + 104-kernel `vj_hsaco_gate` bundle built cleanly; `--dry` PASS for `0/0`, `0/1`, `1/1`.

## Forecast & Impact
- Reference card measurement (`clunlock/work/cards/lut-v2-p12.log`, Card 1, synthetic weights, 36 slots): **53.94 us** table kernel + **7.00 us** part sum = **60.94 us** (relL2 `1.14e-7` PASS).
- Conservative forecast: **61.7 us/layer** vs **91.7 us/layer** (`-30.0 us/layer`) × **24 Q1_0 gate/up layers** = **-720.0 us/step (-0.72 ms/step)** at 6 rows (pos 16 and pos 1200).
- Pass criterion (clunlock INBOX): whole-step m=6 at pos 16 and pos 1200 faster by at least **0.4 ms**, exact check PASS (`relL2 < 1e-6` per kernel, `VJ_IQ_EXACT=1` PASS whole step).

## Card Measurements on Real Layer-4 Q1_0 Weights (`experts/work/cards/q1_lut_v4.log`, Card 2)
Measured on 48 real Layer-4 Q1_0 experts against FP64 ggml FILE reference with 64 KiB `0x5a` guard bands and 150 ms thermal rests (`ALL PASS`, 0 guard failures, `relL2 = 1.33e-7 .. 1.97e-7`).
Shipped variant selected from Card 0 (`q1_lut_v2.log`) + Card 2 (`q1_lut_v4.log`):
- `vj_ds41_iq1m_lut_gu_q1_0` (`T=1024, PASS=36, VGPR=31, SGPR=32, 32 KiB LDS, 0 spills, 1,996 B text`, 32 waves/CU) for `m >= 3`
- `vj_ds41_iq1m_lut_gu_q1_0_r1` (`T=1024, PASS=12, VGPR=31, SGPR=32, 32 KiB LDS, 0 spills, 1,992 B text`, 32 waves/CU) for `m <= 2`
- `vj_ds41_iq1m_lut_gu_sum_q1` (`T=64, VGPR=15, SGPR=35, 0 LDS, 0 spills, 1,336 B text`, scalar `Row` load + 5g/5u interleaved `buffer_load_dword`) + odd `chunks` stride (`p.chunks | 1u`, breaks 4 KiB HBM2 channel aliasing)

| Case (real Layer-4 Q1_0) | Baseline `gu_m6_q1` | Shipped Q1_0 LUT (`T=1024 + sum_q1 + odd`) | Delta | `relL2` |
|---|---:|---:|---:|---:|
| `m=1 6res` (`base_gu_m1=24.44`, `row1=18.68`) | 26.75 us | **20.76 us** (`15.72 + 5.04`, PASS=12) | **-5.99 us** | 1.71e-7 PASS |
| `m=1 2cold` | 17.64 us | **16.59 us** (`12.31 + 4.28`, PASS=12) | **-1.05 us** | 1.58e-7 PASS |
| `m=2 12dist` | 36.39 us | **30.00 us** (`24.53 + 5.47`, PASS=12) | **-6.39 us** | 1.56e-7 PASS |
| `m=3 18dist` | 49.67 us | **38.69 us** (`32.88 + 5.81`, PASS=36) | **-10.98 us** | 1.44e-7 PASS |
| `m=4 24dist` | 61.23 us | **58.45 us** (`51.76 + 6.69`, PASS=36) | **-2.78 us** | 1.43e-7 PASS |
| **`m=6 21x36sh`** (real route) | 88.64 us (PureM6) / ~209 us (OneRowM1) | **58.69 us** (`50.11 + 8.59`, PASS=36) | **-29.95 us** / **-150 us** | 1.66e-7 PASS |
| `m=6 36dist` | 86.27 us | **67.80 us** (`59.55 + 8.25`, PASS=36) | **-18.47 us** | 1.58e-7 PASS |
| `m=6 24ch_hot` (4 hot / rank 2) | 61.23 us | **48.41 us** (`41.77 + 6.64`, PASS=36) | **-12.82 us** | 1.41e-7 PASS |
| `m=6 coldmix` (512/768/1024) | 80.51 us | **44.28 us** (`37.65 + 6.63`, PASS=36) | **-36.23 us** | 1.97e-7 PASS |
| `m=1 q1_m1_pl` (exact ref kernel) | 24.44 us | 161.87 us (`run_token` ref only) | n/a | 2.49e-7 PASS |

- **Derived whole-step expectation across all 24 Q1_0 gate/up layers** (20 mixed PureM6 + 4 Q1_0/Q1_0 OneRowM1, pos 16 and pos 1200):
  - **6 rows**: `20 * (-29.95 us) + 4 * (-150 us)` ≈ **-1.15 to -1.20 ms/step** (conservative booked proof `-0.72 ms/step`; pass threshold `-0.40 ms`).
  - **1 row**: `20 * (-5.99 us) + 4 * (-20 us)` ≈ **-0.18 to -0.20 ms/step** (faster at m=1 as well!).

## Refuted If
- `relL2 >= 1e-6` vs FP64/ggml reference on real Q1_0 model weights,
- any replayed address escapes its buffer,
- strict gate or Iron Rule compiler gate fails, or
- measured whole-step m=6 saving at pos 16 and 1200 is `< 0.4 ms`.
