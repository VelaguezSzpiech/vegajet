# LoRA Offline Deliverable (`alow`)

Offline gfx906 HIP LoRA kernel pair (`vj_m5n_low_a`, `vj_m5n_low_b`) compiled and strict-gate verified under `VJ_ALLOW_GPU=0`. No GPU execution or runtime performance claims are made.

## Concrete Files

| File | SHA-256 | Notes |
| --- | --- | --- |
| `/srv/dev-bulk/builds/m5n/fast/agents/alow/low.hip` | `b15a01d3752daaef6caa05814f63e16699a1f02facc7ea2c472d9e3070e51adf` | Verbatim `#include "low.hpp"`, both `extern "C" __global__` kernels (matches compiled `low.hsaco`) |
| `/srv/dev-bulk/builds/m5n/fast/agents/alow/low.hsaco` | `e6053200fb8ca876b3d9155b8eadd1a245cbd06e56ccf40489a7de1379d` | gfx906 AMDHSA code object produced by compile run 1 (`rc=0`) |
| `/srv/dev-bulk/builds/m5n/fast/agents/alow/low.verify.log` | `a289980b6c18dcd97476d0bb573eb88a69146a79cb396274daf58dda9350eaf9` | Post-restore strict gate, ISA audit, `.text` size, AMDHSA `.note` metadata, and `1737/1737` checks |
| `/srv/dev-bulk/builds/m5n/fast/agents/alow/low.gate` | — | Output from compile run 2 (failed on non-template `pat`; see Verification below) |
| `/srv/dev-bulk/builds/m5n/fast/agents/alow/low.hpp` | `f14a866d4b329f6dd0ba964155a225479cde881911e0d61c6bdaf50824ac4d84` | Unmodified verbatim header |
| `/srv/dev-bulk/builds/m5n/fast/agents/alow/abi` | `50cfc3a97b25bc8c8278d821189d6c1363ba00c1240c3d3bc1ec1c0dd072fbff` | Unmodified kernarg ABI map (`vj_m5n_low_a=48`, `vj_m5n_low_b=160`) |

Temporary disassembly is in `/srv/dev-bulk/builds/m5n/fast/agents/alow/tmp/low.disasm`.

## Launch Configuration

### `vj_m5n_low_a(LowA a)`
- **ABI / kernarg**: `LowA` by value, `kernarg_segment_size = 48` B (`align = 8`), no hidden implicit args.
- **Grid**: `(rank, M, 1)` where `rank` in `{32, 64}`, `1 <= M <= 30`. One WG per `(r, t)`.
- **Block**: `(256, 1, 1)` (4 Wave64 waves).
- **Dynamic LDS**: `16` bytes (`4 * sizeof(float)` via `extern __shared__ float smem[]`). Static LDS (`group_segment_fixed_size`) = `0`.
- **Semantics**:
  - `use_h = (a.hcols != 0) && (r >= 32)`
  - `!use_h`: dot over `n = a.xcols` (`1024`/`3072`), `x[t*3072 + x0 + i]` and `wa[r*n + i]`.
  - `use_h`: dot over `n = a.hcols` (`1376`/`1344`), `h[t*hstride + i]` (`hstride = hcols + 256`) and `wa[32*xcols + (r-32)*n + i]`.
  - Specialized fast paths for `n == 3072`, `n == 1024`, `1024 < n <= 2048 && (n & 3) == 0`, plus general fallback with scalar tail for arbitrary `n`.
  - 64-lane wave XOR reduction (`__shfl_xor`) + 4-float dynamic-LDS cross-wave sum, writing `z[t*64 + r]`.

### `vj_m5n_low_b(LowB a)`
- **ABI / kernarg**: `LowB` by value, `kernarg_segment_size = 160` B (`align = 8`), no hidden implicit args.
- **Grid**: `(192, M, 1)` where `tiles = 192` covers `192 * 16 = 3072` output columns (`4` `float4`s / 64 B cache line per tile).
- **Block**: `(64, 1, 1)` (1 Wave64 wave: `j_lane = lane & 3`, `r_grp = lane >> 2` across 16 rank groups).
- **Dynamic LDS**: `0` bytes. Static LDS (`group_segment_fixed_size`) = `0`.
- **Semantics**:
  - Reads `sc = a.scale[t]` directly from kernarg via scalar `s_load_dword` (zero scratch).
  - **Zero scale (`sc == 0.0f`, handles `+0.0f` and `-0.0f`)**: if `a.base == a.out` returns immediately; otherwise lanes `0..3` perform an exact 128-bit integer (`v4u`) bit-copy from `base[t*3072 + tile*16 .. +15]` to `out[...]`, bypassing `z`/`wb`.
  - **Non-zero scale**: lanes `0..3` hoist `base` `float4` load before `wb` loads (safe when `base == out` because `out` is only written after reduction); specialized paths for `rank == 64` (`v4f` `z` load + 4 `wb` `v4f` loads) and `rank == 32` (`v2f` `z` load + 2 `wb` `v4f` loads) plus general fallback loop; in-wave XOR reduction over masks `32, 16, 8, 4` across all 4 components; lanes `0..3` store `fmaf(sc, sum, base)` to `out[t*3072 + j]`.

## Verification

1. **Compile run 1 (`bash compile`)**: **PASS (`rc=0`)**, produced `low.hsaco`, `1737/1737` `PROTECTED.sha256` verified.
2. **Compile run 2 (`bash compile`)**: attempted an optimization pass (`amdgpu_waves_per_eu(6, 6)` + `__builtin_amdgcn_sched_barrier(0)` + `__builtin_amdgcn_ds_swizzle`); failed (`rc=1`, `1737/1737` intact) because `swz_xor` took runtime `int pat` instead of a template non-type `template <int Pat>`. Per the 2-compile limit, no 3rd `bash compile` was run; `low.hip` was restored verbatim to the compile-run-1 source matching `low.hsaco`.
3. **Post-restore verification (`low.verify.log`, all wrapped in `bash "$B/verified-build"`, `1737/1737` on every step)**:
   - `vj_strict_gate.py --max-vgpr 40 --src low.hip --kernarg-map abi --require-abi-set low.hsaco`: **PASS**
     - `vj_m5n_low_a`: `VGPR=21`, `SGPR=26`, `LDS=0`, `SCR=0`, `TEXT=1420`, `FLAT=0`, `MUL32=0`, `BFE64=0`, `PASS(<=40 6-wave)`
     - `vj_m5n_low_b`: `VGPR=22`, `SGPR=28`, `LDS=0`, `SCR=0`, `TEXT=1292`, `FLAT=0`, `MUL32=0`, `BFE64=0`, `PASS(<=40 6-wave)`
   - `.text bytes`: `2828` (`<= 24576`)
   - AMDHSA metadata: `wavefront_size=64`, `kernarg_segment_size=48` (`vj_m5n_low_a`) / `160` (`vj_m5n_low_b`), `group_segment_fixed_size=0`, `private_segment_fixed_size=0`, `vgpr_spill_count=0`, `sgpr_spill_count=0`.
   - Diagnostic `--audit` (non-blocking): `vj_m5n_low_a` `x4/wait=2.33` (`HAZ=0`), `vj_m5n_low_b` `x4/wait=1.11` (`HAZ=0`), plus standard `s_endpgm` trailing-store drain flags (`TERMINAL_DRAIN`).
   - Note for optional follow-up if recompiled by parent: LLVM throttled VGPRs to 21–22 (10-wave target) under `__launch_bounds__(..., 6)`, serializing `w0..w3` loads in `vj_m5n_low_b` (`rank==64`) and `x0..x2`/`w0..w2` in `vj_m5n_low_a` (`n==3072`), and HIP `__shfl_xor` emitted `ds_bpermute_b32` with width-clamp ALU per step. Switching to `amdgpu_waves_per_eu(6, 6)` + `__builtin_amdgcn_sched_barrier(0)` between loads and FMAs and `template <int Pat> __builtin_amdgcn_ds_swizzle` for masks `16..1` + `ds_bpermute` for `32` will collapse the load waits into single bursts while staying `<= 40` VGPRs.
