# Lane w2-fast-woa-fp8-6wave — REPORT

Branch `lane/w2-fast-woa-fp8-6wave` (base `fa34967`, branched from `dc20445`). Strictly offline: no `gpuq`, no `/dev/kfd`,
no GPU execution; TheRock 7.12 `gfx906` code-object build, `vj_strict_gate.py`, and host `VJ_CPU_EMU` parity only.

## Result
`olora_wo_a_fp8_kernel<1>` was rewritten for the M = 1 decode path. The 48 B kernarg ABI and mangled symbol are unchanged;
the kernel now stages one activation tile for 16 weight rows per workgroup, streams weights with coalesced
`__builtin_amdgcn_raw_buffer_load_b128` (`glc|slc`, aux 3), and decodes E4M3 / UE8M0 with bit tricks and no LDS bank
conflicts. It passes the required gate at **39 VGPR (<= 40, 6-wave), 0 spills, 0 flat ops, 0 `s_bfe_i64`, 0 B scratch,
7,052 B `.text`** and `test_ds41_woa_fp8_parity` with worst relL2 **1.22e-07** (limit `1e-6`).

## Root cause of the 90 GB/s baseline
1. **Activation quantisation dominated the block.** Each 4-row workgroup re-quantised the same activation slice, so the
   `R / 4 = 256` workgroups per group did the same work 256 times. Only 32 of 256 threads participated per 1024-element
   K tile (one 32-block per thread), and each element executed two full IEEE `v_div_scale_f32` sequences
   (`x / s` and `a / q`) even though both divisors are exact powers of two. The other 224 threads sat at
   `__syncthreads()` while one warp ran the long serial quantisation loop.
2. **Low per-row amortisation and narrow loads.** The old decode read each weight row with `uint2`/8 B loads instead of
   128-bit MUBUF loads, and staged activations linearly (`uint16_t[kKC]`) at a lane stride that creates LDS bank
   conflicts on read.

## What changed
- **`ops/kernels/vj_mla_olora_sliding_delta.hip` (`MT == 1` path only):**
  - 4 waves x 4 rows/wave = **16 rows per workgroup** share one activation quantisation per K tile. For the DS41
    `groups=8, R=1024, dg=4096` shape the launch is `64 x 8 = 512` workgroups (`2,048` waves across 60 CUs; > 240 WGs).
  - **All 256 threads** cooperatively quantise: 8 threads own one 32-element block (4 bf16 values = one `uint2` per
    thread), max reduced with `shfl_xor` masks 1/2/4. Power-of-two reciprocal multiplies replace the two divisions;
    the E4M3 x power-of-two product is exact in bf16 (low 20 fp32 mantissa bits are zero), so the staged value is the
    high half with no RNE/NaN branch.
  - Activation is staged as a conflict-free SoA `uint2 xs2[4][64]`: lane `l` reads `xs2[j*64+l]` (consecutive 8 B
    across lanes, uniform use of all 32 LDS banks; compiler emits `ds_read2st64_b64`).
  - Weight rows are read as 16 E4M3 codes per lane with `raw_buffer_load_b128` over a 4-SGPR MUBUF SRD, aux 3
    (`glc|slc`, streaming). The UE8M0 scale is one `raw_buffer_load_b8` per lane per 32-column block, aux 0 (cacheable,
    shared by the 32-row block), over a second SRD at the scale plane.
  - Compact bit-trick decode `dec_e4m3_fast_v2` (`((b & 0x7f) << 20) + (120 << 23)`, subnormal via `2*nrm - 2^-6`)
    cuts 13 -> 11 ops/code; `fp8_dot4` consumes each dword of the 128-bit load against 4 staged bf16 activations in
    ascending element order. Row-loop unroll keeps 4 accumulators in VGPRs with zero scratch.
  - Other `MT` tiles keep the original kernel body and the original `dec_e4m3_fast` so their gates are unchanged.
- **`ops/kernels/vj_mla_olora_sliding_delta.hip` launcher:** MT=1 grid x is `ceil(R / 16)` (other MT still `ceil(R / 4)`).
- **`core/vm_ds41_dispatch.cpp`:** `pack_wo_a` mirrors the same 16-rows/WG grid for native-FP8 MT=1 (48 B kernarg and
  symbol unchanged).
- **`tests/test_vm_ds41_dispatch.cpp`:** expected MT=1 FP8 `grid_x` updated from `256 * 256` to `64 * 256`.

## Gate (TheRock 7.12, `gfx906`, exact required command)
```
python3 tools/vj_strict_gate.py --skip-manifest --max-vgpr 48 \
  --src ops/kernels/vj_mla_olora_sliding_delta.hip \
  build-gpu/hsaco/vj_mla_olora_fp8_mt1.hsaco
```
Result: **rc 0**.

| kernel | VGPR | SGPR | LDS B | scratch | .text B | FLAT | MUL32 | BFE64 | status |
|---|---|---|---|---|---|---|---|---|---|
| `olora_wo_a_fp8_kernel<1>` | **39** | 43 | 2,048 | 0 | 7,052 | 0 | 0 | 0 | **PASS (<=40 6-wave)** |

`vj_isa_scan`: `kernels=1 instructions=1237 text=7052 B lds_dword=0`; no banned inline asm. The manifest
`vj_hsaco_gate` run during the CMake build also passed for all four native-FP8 objects:

| object | VGPR | SGPR | LDS B | scratch | .text B | status |
|---|---|---|---|---|---|---|
| `vj_mla_olora_fp8_mt1` | 39 | 43 | 2,048 | 0 | 7,052 | PASS |
| `vj_mla_olora_fp8_mt2` | 40 | 40 | 4,096 | 0 | 4,304 | PASS |
| `vj_mla_olora_fp8_mt4` | 45 | 40 | 8,192 | 0 | 5,076 | PASS |
| `vj_mla_olora_fp8_mt8` | 64 | 40 | 16,384 | 0 | 6,588 | PASS |

## CPU parity / dispatch tests (TheRock 7.12 build, `VJ_CPU_EMU`)
- `./build-gpu/test_ds41_woa_fp8_parity`: **PASS**, worst relL2 **1.22e-07** (limit `1e-6`).
  Single-token cases (`m=1`) are `1.22e-07`, `8.65e-08` and `9.85e-08`; `m = 2..8` cases are exactly `0`.
- `ctest --test-dir build-gpu -R 'test_ds41_woa_fp8_parity|test_vm_ds41_dispatch' --output-on-failure`: **2/2 passed**.
- `./build-gpu/test_vm_ds41_dispatch`: **PASS** (still asserts the same 48 B kernarg bytes, symbol and object name).

## Offline HBM2 headroom estimate (not a silicon measurement)
For `groups=8, R=1024, dg=4096`, each workgroup/k-tile executes ~3.5k wave-instructions (16 rows x ~174 decode/store
instructions + cooperative staging), ~7.2M wave-instructions per layer. At 60 CUs x 4 SIMD x 1.14 GHz = 273.6G
wave-inst/s that is an issue floor of ~26 us/layer, versus ~47 us/layer HBM2 floor at 715 GB/s (33.6 MB read once).
The new kernel therefore has ~1.8x instruction headroom under the HBM floor, with one 1024 B `b128 glc|slc` streaming
request per wave per row-tile and 512 workgroups (>240) to fill the 60 CUs. The decode and staging are no longer the
bottleneck by this static model.

## Not verified
- No GPU execution (`gpuq` / `/dev/kfd` forbidden here): the 650+ GB/s / ~47 us per-layer claim is a static instruction and
  traffic model, not a measured MI50 number. Likewise the baseline 90 GB/s figure is taken from the lane diagnosis.
- MT=2/4/8 were not performance-tuned; they retain the previous body and gates.
- Only the targeted CMake targets (`hsaco_vj_mla_olora_fp8_mt{1,2,4,8}`, `test_ds41_woa_fp8_parity`,
  `test_vm_ds41_dispatch`) were built/run, not the full `ctest` suite.
