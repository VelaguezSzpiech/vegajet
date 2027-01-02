# Proof: In-Place 0-Extra-VRAM Repacked Dense Layout (`attn-dense-inplace-v11`)

## 1. Whole-Step Objective (UPDATE 68 Owner's Directive)
- **Target**: Repack dense Q5_K and Q8_0 weights **in place with 0 bytes extra VRAM** (starting from loader hook `796de24c`, which previously cost +0.931 GiB/card for 288 B padding), capturing the ~1.4 ms/step 6-row speedup (`273.59 -> ~238.6 us/layer`, `-35.0 us/layer x 40 = -1,400 us/step`) across all 40 layers without reducing resident expert capacity.
- **Floors**:
  - HBM bandwidth floor: `48.14 MB/layer / 862 GB/s = 55.84 us/layer` (39% less HBM traffic than 288 B `v10`'s 73.1 MB / 84.8 us).
  - Compute floor (M=6): `390.07M FMAs/layer / 6.60 TFMA/s = 59.1 us/layer`.
  - Current raw `v6` (`main`): **273.59 us/layer** (`564` loop instructions `q5k_m6`, `664` `q5k_gu_m6`, `235` `q8_0_m6`).

## 2. Exact Bit-For-Bit Bijective In-Place Layout (`0` Extra Bytes)
1. **Q5_K (`176 B` per 256 elements, 16-byte aligned, exact bijection with raw 176 B GGUF)**:
   - `[0..127]` (`128 B`): `qs[128]` (lane-major 4-bit low nibbles, 16 lanes x 8 B `global_load_dwordx2`, 16 B aligned).
   - `[128..159]` (`32 B`): `qh[32]` (5th bits, 16 B aligned; aligned directly to bit 4 via 1 native `v_alignbit_b32`, combined via native `v_and_or_b32`).
   - `[160..171]` (`12 B`): 4 groups x 24 bits `[sc0(6) | sc1(6)<<6 | mn0(6)<<12 | mn1(6)<<18]`, unpacked in 3 VALU ops (`2 cndmask + 1 alignbit`) + `v_bfe_u32` (saves 15 VALU ops/row vs raw GGUF `scales[12]` bit-juggling!).
   - `[172..175]` (`4 B`): `halves` (`fp16 d` | `fp16 dmin << 16`), loaded together with `[160..171]` in ONE 16B-aligned `global_load_dwordx4`!
   - Total = `128 + 32 + 12 + 4 = 176 B` (**0 extra bytes**).
2. **Q8_0 (`272 B` per 256 elements, 16-byte aligned, exact bijection with raw 272 B GGUF)**:
   - `[0..255]` (`256 B`): `int8_t q[256]` contiguous, 16-byte aligned (eliminates 34-byte misalignment, `v_perm_b32`, extra `global_load_dword`, and `x[16]` reorder!).
   - `[256..271]` (`16 B`): `uint16_t d[8]` (8 raw FP16 scales contiguous, 16-byte aligned).
   - Total = `256 + 16 = 272 B` (**0 extra bytes**, 5.6% less HBM traffic than 288 B `v10`).

## 3. Kernel Architecture (`vj_ds41_iq1m_dense_m6_f32.hip` v11)
- Retains all of `v10`'s proven structural wins:
  - Folded min (`w = fmaf(q, sc, -mn)` -> eliminates `sx_lds`, `dpp_xor1`, `if ((t & 3) == 0)` branch, 24 `sx` FMAs/2 rows!).
  - Ping-pong `float4` LDS x reads (`13,312 B` 4-wave tiled class, `<= 64 VGPR`).
  - Hoisted lane/index invariants (`ln, half_w, sub_k, t, k_off, r0/r1_delta, ib_rot, hdr_bit_off`).
- Fixes `v10`'s wasted recomputation of `d0/dm0/d1/dm1` (4x -> 1x) and `sc0/nm0/sc1/nm1` (2x -> 1x), saving **32 VALU ops/2 rows**, which offsets the 5-bit `v_alignbit_b32 + v_and_or_b32` unpack (~38 ops) -> near-identical static loop count (~440 vs `v10`'s 435, vs `v6`'s 564) WITH **39% less HBM traffic** and **0 bytes extra VRAM**!
- All other dense GPU consumers (`dense_row1.hip`, `dense_f32.hip`, `dense.hip`) and `CpuTp3Backend` are updated to the exact same in-place 176 B / 272 B layout so every path (M=1, M=2..6, prefill, output/LM head, engram, CPU check) stays 100% consistent with zero silent fallbacks.

## 4. Verification Plan
1. `iron-rule ram-prove` PROVED before code; `merge_gate.py` checks `"impact"` block (`40 x 35.0 = 1400.0 us`).
2. Bit-for-bit pack/unpack round-trip test (`unpack(pack(raw)) == raw` for random Q5_K & Q8_0 matrices) + CPU ASan+UBSan exactness (`relL2 < 1e-6`) across `dense_m6`, `dense_row1`, `dense_f32`, `dense`, `prefill_q5x4`, `loader`, `runtime`, `ram_engine`.
3. `vj_strict_gate.py`, `vj_hsaco_gate`, `iron_rule_compiler_gate.py VERIFIED_1TO1` on all dense HSACOs.
4. Same-card interleaved A/B on Card 2 comparing raw `v6` vs in-place `v11` across `M = 1, 2, 3, 4, 6` + tails (`relL2 < 1e-6`).

## 5. Measured Card 2 Results & Model Correction (UPDATE 68 / UPDATE 71)
- **Measured Card 2 ABBA (`attn/work/cards/r31_m6_v11_abba.log`, `v6_raw -> v11 -> v11 -> v6_raw`, 0 bytes extra VRAM)**:
  - `v6_raw`: `270.23 / 270.81` -> mean **270.52 us/layer**
  - `v11`: `250.12 / 250.42` -> mean **250.27 us/layer** (**-20.25 us/layer x 40 = -810 us/step**; ALL 8 shapes + M=1,2,3,4,6 + tails PASS `relL2 <= 6.22e-7`):
    - `qb`: `58.47 -> 54.36` (-4.11), `oa`: `52.02 -> 46.08` (-5.94), `ob`: `57.38 -> 51.91` (-5.47), `sgu`: `40.49 -> 37.50` (-2.99), `sdn`: `23.40 -> 21.91` (-1.49), `qa_kv`: `38.79 -> 38.52` (-0.27).
    - `M=1`: `193.6 -> 180.4`, `M=2`: `197.9 -> 184.5`, `M=3`: `204.0 -> 194.4`, `M=4`: `255.8 -> 234.1 us/layer`.
- **Measured Card 2 `v11c` (`attn/work/cards/r31_m6_v11c_abba.log`, `lds_barrier()` VMEM-across-barrier overlap)**:
  - Q5_K improved another `-1.3 us/layer` (`qb 54.04`, `oa 45.93`, `ob 51.36`, `sgu 37.41`, `sdn 21.72` = **210.46 us** vs `v6_raw` `231.18 us`, **-20.72 us/layer** on Q5_K alone).
  - ISA audit of `v11c` caught a regression in `q8_0_m6` (`38.90 -> 40.49 us`): `ld_f16` converted FP16->FP32 before `sched_bar()`, forcing `s_waitcnt vmcnt(3/2)` before `ds_write_b128` and `s_barrier`.
- **`v11d` Q8_0 fix (verified via ISA + compiler gate + ASan/UBSan; card measured above)**:
  - Deferred `q8_0_m6` FP16->FP32 conversion (`ld_u16` before `sched_bar()`, convert after `lds_barrier()`): ISA confirms `s_waitcnt vmcnt(5/4)` only for L2 x, all 4 HBM weight loads fly across `ds_write_b128 + s_barrier`, graduated `vmcnt(1) -> vmcnt(0)` post-barrier (`41 VGPR`, 0 spills).
  - **Model correction**: Pre-code forecast `-35.0 us/layer` (`-1.40 ms/step`) assumed 0-byte in-place `v11` would match 288 B `v10` (`239.4 us`). Silicon measured `-20.25 us/layer` (`-810 us/step`) on `v11` and `-20.72 us/layer` on Q5_K in `v11c` (~`-850 to -950 us/step` expected with `v11d` Q8_0 fix); the ~10 us gap vs 288 B `v10` is the remaining 5-bit `v_alignbit_b32 + v_and_or_b32` unpack + `hdr24` `v_perm_b32` VALU instructions required to keep 176 B / 0 extra VRAM.
- **Measured Card 2 `v11d` ABBA (`attn/work/cards/r31_m6_v11d3_abba.log`, fresh probe; Note: probe binary at that time still had old row1 reference so row1 self-check reported FAIL, dense M6 verify PASS relL2=0.  M6 only, all 8 shapes exact)**:
  - `v6_raw` `269.55 / 270.47` -> mean **270.01 us/layer**; `v11d` `252.11 / 250.56` -> mean **251.34 us/layer** (**-18.67 us/layer** vs `v6_raw`).
  - Q5_K shapes: `qb 58.60->54.14`, `oa 51.98->46.17`, `ob 57.00->51.58`, `sgu 40.37->37.59`, `sdn 23.28->22.07` (**-19.6 us/layer** on Q5_K); `qa_kv` `39.03/38.71->39.59/40.03` (Q8_0 +1 us slower).
- **Final source state `v12a` (this commit)**: q5k/q5k_gu keep `lds_barrier()` (VMEM across barrier, -0.7 us/layer Q5_K measured in v11c), while `run_q8_loops` uses plain `__syncthreads()` again because the extra `lgkmcnt(0)` inside `lds_barrier()` forced q8_0 into a worse wait schedule (v11d qa_kv 39.6-40.0 vs v11 38.5). Disassembly of the rebuilt `v12a` q8_0_m6 confirms the 235-instruction loop with `s_waitcnt vmcnt(0)` at the barrier (same schedule as v11's 38.5 us object). `v12a` object sha256 pending card-only check; all CPU/gate checks pass.
- **Measured Card 2 `v12a` ABBA (`attn/work/cards/r31_m6_v12a_abba2.log`, fresh probe, VJ_M6_ONLY, same run as v11d)**:
  - `v11d`: `250.09 / 251.83` -> mean **250.96 us/layer** (`qa_kv 39.86/39.87`).
  - `v12a`: `248.99 / 249.24` -> mean **249.12 us/layer** (`qa_kv 37.94/38.50`) -> **-1.84 us/layer** vs v11d, all from restoring the q8_0 wait schedule; total vs raw `v6`: **270.01 -> 249.12 = -20.89 us/layer (-0.84 ms/step at 6 rows)**. M1: 178.4/179.1/177.7 vs v11d 178.5. Fresh probe reports `dense only: PASS` for all 8 shapes and M=1..4 sweep of v12a.
  - `r31_m6_v12a_abba2` v12a per-shape M6: `qb 54.16, oa 46.15, ob 51.55, sgu 37.15, sdn 21.86, qa_kv 38.22` (sum 249.09).
- **Model correction (Iron Rule rule 5)**: pre-code forecast was **-35.0 us/layer** (-1.40 ms/step); measured is **-18.7 to -20.7 us/layer** (-0.75 to -0.83 ms/step), i.e. only ~0.55x of forecast. The pre-code `refuted_if` threshold of 25 us/layer was missed; the layout is still a measured win on both M6 (~-19 us/layer) and M1 (~-15 us/layer: `193.9 -> 179.0 us/layer`), and 0 extra VRAM. Use the corrected elasticity (~0.55-0.6x static decode forecast) for the next proof. Next attempt: restore v11's Q8_0 wait schedule (`__syncthreads()` in q8 loop instead of `lds_barrier()`) and verify row1/M6 with a rebuilt probe.
- **All 5 dense HSACOs (`dense_m6_f32`, `dense_row1`, `dense_f32`, `dense`, `prefill_q5x4`)** updated to the same 0-extra-VRAM in-place layout (`176 B` Q5_K, `272 B` Q8_0):
  - All 5 PASS `vj_strict_gate.py` (0 spills, 0 scratch, 0 flat, 0 mul32, 0 bfe64) and `vj_hsaco_gate` (0 waived).
  - All 3 M6 kernels PASS `iron_rule_compiler_gate.py VERIFIED_1TO1` (`64 / 63 / 41 VGPR`, `13312 / 13312 / 12288 B LDS`, `0` scratch).
  - `dense_row1` stays compact (`2824 / 2232 / 1600 B`, `50 / 49 / 34 VGPR`, `q8_0_row1` smaller and 6-wave with zero `byte_perm`/register-shuffle).
  - Loader (`GgufShardSet::stream_dense_slice_packed`, `RamEngine`, `Ds41Iq1mEngine`) and `CpuTp3Backend` wired with 0 extra VRAM and exact bit-for-bit pack/unpack inverse tests.
