# Wave64 (gfx906) warp-width porting catalogue — part 2

Scope: how 32-lane-warp CUDA kernels are correctly rewritten for AMD wave64 (gfx906/Vega 20), with concrete code shapes and primary-source URLs, plus gfx906-specific numerical traps. Sufficient to audit ~58 warp-width sites (22 in `src/qwen35/q36_engine.cu`, 36 in `src/qwen35/q36_kernels.cuh`) and classify each: safe-as-is / needs-width-abstraction / needs-different-algorithm.

---

**Q510** `HIP __shfl_xor __shfl_down __shfl_up width semantics wave64 ds_bpermute warpSize` — 1 authoritative hit
- `USED` HIP itself lowers **every** shuffle (`__shfl`, `__shfl_up`, `__shfl_down`, `__shfl_xor`) to `__builtin_amdgcn_ds_bpermute(index<<2, var)`, and `warpSize` is `__builtin_amdgcn_wavefrontsize()` = **64** on gfx906. Verbatim: `__shfl_xor(var, lane_mask, width=warpSize) { int self=__lane_id(); int index=self^lane_mask; index = index >= ((self+width)&~(width-1)) ? self : index; return __builtin_amdgcn_ds_bpermute(index<<2, var); }` and `__shfl_down(var, d, width) { index=(int)((self&(width-1))+d) >= width ? self : index; ds_bpermute(index<<2,var); }`. The `width` argument is what partitions a wave64 into two 32-lane sub-warps (`(self & ~31)` base + `(src & 31)` offset). — https://github.com/ROCm/clr/blob/develop/hipamd/include/hip/amd_detail/amd_warp_functions.h
- `DERIVED` A 3-arg call `__shfl_xor_sync(mask, v, m)` with no width silently defaults to `width = warpSize = 64` on HIP but `32` on CUDA — the single highest-risk class in the audit. The 4-arg form `__shfl_xor_sync(mask, v, m, 32)` (already used in `q36_kernels.cuh`) is the fix.

**Q511** `HIP __ballot __activemask __all_sync __any_sync 64-bit lane mask __builtin_amdgcn_ballot_w64 wave32` — 2 hits
- `USED` `__ballot(p)` = `__builtin_amdgcn_ballot_w64(p)` returning `unsigned long long` (64-bit mask); `__activemask()` = `__ballot(true)` (64-bit) with the comment "Since threads in a wave do not make independent progress, __activemask() always returns the exact active mask". `__lane_id()` on wave64 = `__builtin_amdgcn_mbcnt_hi(-1, __builtin_amdgcn_mbcnt_lo(-1,0))`. — https://github.com/ROCm/clr/blob/develop/hipamd/include/hip/amd_detail/amd_warp_functions.h
- `USED` `__ballot_sync/__all_sync/__any_sync/__reduce_*_sync` `static_assert(sizeof(MaskT)==8, "The mask must be a 64-bit integer. Implicitly promoting a smaller integer is almost always an error.")`, and `#define __hip_adjust_mask_for_wave32(MASK) do { if ((int)warpSize==32) MASK &= 0xFFFFFFFF; } while(0)` — masks are 64-bit on wave64 and only truncated in wave32 (RDNA) mode. `__shfl_*_sync` do **not** static_assert and do **not** check the mask (GCN executes the whole wavefront in lockstep, so the mask is ignored except in wave32). — https://github.com/ROCm/clr/blob/develop/hipamd/include/hip/amd_detail/amd_warp_sync_functions.h
- `DERIVED` Rule: any `__ballot_sync/__all_sync/__any_sync/__reduce_*_sync(0xffffffff, ...)` is a **compile error on HIP** (needs `0xffffffffffffffffULL`); `__shfl_*_sync(0xffffffffu, ...)` compiles and ignores the mask. `q36_*` uses only `__shfl_xor_sync`, so no ballot-mask breakage, but this is the trap that upstream llama.cpp hits in `topk-moe.cu`.

**Q512** `wave64 as two 32-lane sub-warps idiom cost ds_bpermute LDS roundtrip` — 2 hits
- `USED` Furnace fork (`sixvolts`, incorporates iacopPBK/skyne98) documents the cost precisely: "On GCN, __shfl_xor lowers to ds_bpermute_b32 — an LDS roundtrip plus s_waitcnt per step. … A full wave64 float sum becomes 5 DPP/swizzle ops + 1 shfl instead of 6 LDS roundtrips." — https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/main/ggml/src/ggml-cuda/common.cuh
- `USED` skyne98's wave64 primitive set encodes the idiom: reduce the low 32 lanes with `ds_swizzle_b32` (xor 1/2/4/8/16) then a single cross-half `__shfl_xor(value, 32, WAVE_SIZE)` with `WAVE_SIZE = 64`; broadcast = `__builtin_amdgcn_readfirstlane`; arbitrary-lane broadcast = `ds_bpermute_b32` at byte address `src_lane*4`. — https://github.com/eslowney/llama.cpp-gfx906/blob/main/ggml/src/ggml-cuda/gfx906-wave-primitives.cuh
- `DERIVED` `const int warp = threadIdx.x/32, lane = threadIdx.x%32` defines two **contiguous** sub-warps per wave64; it is safe only if every shuffle in the group passes `width=32` (or uses offsets all < 32 over contiguous lanes). Strided sub-warp assignment (`lane = tid & ~31` style) would break under the default width=64.

**Q513** `__syncthreads scope workgroup s_barrier LDS bank conflict wave64 DPP ds_swizzle instead of shuffle` — 3 hits
- `USED` `__syncthreads()` = `__barrier(CLK_GLOBAL_MEM_FENCE|CLK_LOCAL_MEM_FENCE)` → `__builtin_amdgcn_fence(RELEASE,"workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(ACQUIRE,"workgroup")` — block-wide `s_barrier`, **independent of wave size**, so shared-memory reductions over `threadIdx.x` with `__syncthreads()` are safe as-is on wave64. — https://github.com/ROCm/clr/blob/develop/hipamd/include/hip/amd_detail/amd_device_functions.h
- `USED` Furnace fork replaces shuffle with DPP VALU ops: `v_add_f32_dpp`/`v_max_f32_dpp` with `quad_perm:[1,0,3,2]` (xor1), `quad_perm:[2,3,0,1]` (xor2), `row_ror:8` (xor8); `v_mov_b32_dpp row_shl:4 row_mask:0xf bank_mask:0x5` + `row_shr:4 bank_mask:0xa` (xor4, no single Vega op); `ds_swizzle_b32 offset:swizzle(SWAP,16)` (xor16, "no LDS storage"); mandatory `s_nop` prefixes as VALU→DPP hazard waits. — https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/main/ggml/src/ggml-cuda/common.cuh
- `USED` HIP exposes these as builtins: `__hip_ds_swizzle` → `__builtin_amdgcn_ds_swizzle`, `__hip_move_dpp` → `__builtin_amdgcn_mov_dpp`, `__hip_ds_bpermute` → `__builtin_amdgcn_ds_bpermute`. — https://github.com/ROCm/clr/blob/develop/hipamd/include/hip/amd_detail/amd_warp_functions.h
- `DERIVED` For a 32-lane tree over a wave64, "needs a different algorithm" only pays off when the reduce is in the hot path; correctness-wise the `__shfl_xor_sync(...,width=32)` tree is already fine.

**Q514** `gfx906 Vega 20 wave64 no matrix core MFMA V_DOT2_F32_F16` — 2 hits
- `USED` Vega 7nm ISA (the gfx906 spec) defines a Wavefront as "A collection of 64 work-items that execute in parallel on a single GCN processor" and documents **V_DOT2_F32_F16, V_DOT2_I32_I16, V_DOT2_U32_U16, V_DOT4_I32_I8, V_DOT4_U32_U8, V_DOT8_I32_I4** — the packed per-wavefront dot instructions; the doc contains **no MFMA/tensor/matrix instructions**. — https://gpuopen.com/wp-content/uploads/2019/11/Vega_7nm_Shader_ISA_26November2019.pdf
- `USED` LLVM AMDGPUUsage: gfx906 = "Radeon Instinct MI50 / MI60 / Radeon VII / Radeon Pro VII" (Vega 7nm); MFMA (`v_mfma_*`) belongs to gfx908 (CDNA1/MI100) and later. — https://llvm.org/docs/AMDGPUUsage.html
- `DERIVED` gfx906 has **no matrix cores** (MFMA) but does have the `v_dot2_f32_f16`/`v_dot4_i32_i8` class; any "tensor-core" code path must be re-expressed as wave-level dot+reduce, not MFMA. (Caveat: LLVM's *gfx9-generic* restriction list also enumerates `v_dot*` as "not available on gfx906", which contradicts the ISA doc and the skyne98 fork that emits `__builtin_amdgcn_sdot4` on gfx906 — flag before relying on it.)

**Q515** `llama.cpp gfx906 wave64 matrix core WARP_SIZE physical warp size issue` — 3 hits
- `USED` Upstream llama.cpp fixes logical warp at `#define WARP_SIZE 32` and every reduce passes the width explicitly: `warp_reduce_sum` → `for (offset=width/2; offset>0; offset>>=1) x += __shfl_xor_sync(0xffffffff, x, offset, width);`, plus `ggml_cuda_get_physical_warp_size()` returns **64** under `GGML_USE_HIP && (__GFX9__||__GFX8__)` else 32, and `warp_reduce_all/any` fall back to the shfl loop when `width != physical`. — https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/common.cuh
- `USED` `topk-moe.cu` shows both idioms in one file: `__ballot_sync(0xFFFFFFFFULL, ...)` (64-bit mask, `ULL`) and `__shfl_xor_sync(0xFFFFFFFF, top1, offset, WARP_SIZE)` (explicit width). — https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/topk-moe.cu
- `DEAD` Issue #30755 "no matching function for call to group_mask_warp_inplace" (rocm 6.3.4 / gfx906) turned out to be a broken ROCm install (mixed 6.3.4/7.2.4 paths), not a wave64 defect. — https://github.com/ggml-org/llama.cpp/issues/30755
- `DERIVED` llama.cpp's canonical safe shape = **force logical warp 32, always pass explicit width, gate the physical-warp-size divergence**; this is the exact template to apply to the two 3-arg `__shfl_xor_sync(0xffffffffu, acc, m)` sites in `q36_engine.cu`.

**Q516** `skyne98 ggml-gfx906 wave64 primitives MI50` — 2 hits
- `USED` skyne98's foundational wave64 primitive set, `gfx906-wave-primitives.cuh` (carried by the eslowney fork with credit), is the reference code: `WAVE_SIZE=64`, `ds_swizzle_xor` (`ds_swizzle_b32 … offset:0x041F/0x081F/0x101F/0x201F/0x401F`), `wave_reduce_sum` = 5 intra-half swizzle steps + `__shfl_xor(value,32,WAVE_SIZE)`, `__builtin_amdgcn_readfirstlane`, `ds_bpermute_b32` broadcast, `v_dot2_f32_f16`/`__builtin_amdgcn_sdot4` dot helpers. — https://github.com/eslowney/llama.cpp-gfx906/blob/main/ggml/src/ggml-cuda/gfx906-wave-primitives.cuh
- `DEAD` The credited URL `github.com/skyne98/ggml-gfx906` now 404s (renamed/deleted); skyne98's live gfx906/MI50 repo is `skyne98/mx-llama.cpp` (spec/wiki baseline). — https://github.com/skyne98/mx-llama.cpp
- `DERIVED` The swizzle+`__shfl_xor(32)` shape is the "different algorithm" option if the GDN/GEMV reduces ever need to beat the `ds_bpermute` shuffle latency.

**Q517** `iacopPBK llama.cpp-gfx906 29 gfx906 kernels warp-cooperative GEMV` — 2 hits
- `USED` `iacopPBK/llama.cpp-gfx906` is the richest kernel fork (repo live): warp-cooperative GEMV (2 rows/workgroup, **no LDS**), Y-tile prefetch, load-defer pipelining, SGPR broadcast, fast-math intrinsics — the local corpus attributes ~29 gfx906 kernels to it. — https://github.com/iacopPBK/llama.cpp-gfx906
- `USED` Derivative `arte-fact/llamacpp-gfx-906-turbo` bundles iacopPBK Wave64 kernels + "8 HIP correctness fixes" (TurboQuant KV compression), confirming the fork family ships wave64-specific fixes. — https://github.com/arte-fact/llamacpp-gfx-906-turbo
- `DERIVED` "2 rows per workgroup, no LDS" is the answer to both Q510 and Q513 for GEMV: two 32-lane row-reductions share one wave64 with zero shared memory, each reduced by a `__shfl_xor_sync(...,32)` tree; it does not need LDS at all.

**Q518** `nlzy vllm-gfx906 milpster gfx906-llama-cpp MI50` — 2 hits
- `USED` `nlzy/vllm-gfx906` (vLLM fork, now archived) and `milpster/gfx906-llama-cpp` (ROCm 6.1; +23% prefill / +11% TG @120k vs upstream; Vega20 tile config, q8_0-native GCN tile kernel, mixed F16-K/q8_0-V tile kernel, cost split, pipeline parallelism). — https://github.com/milpster/gfx906-llama-cpp and https://github.com/nlzy/vllm-gfx906
- `USED` milpster fork compiles CUDA with `-use_fast_math` and carries `SOFTMAX_FTZ_THRESHOLD -20.0f` (softmax exp flush threshold) in `fattn-common.cuh`. — https://github.com/milpster/gfx906-llama-cpp/blob/main/ggml/src/ggml-cuda/CMakeLists.txt
- `DERIVED` These forks are decode/prefill kernels, not warp-width re-architectures; their relevance to the audit is the tile config + `-use_fast_math` numerical choices, not a substitute for the width abstraction.

**Q519** `gfx906 fp16 denorm flush-to-zero FP_DENORM FMA contraction fast-math tolerance` — 3 hits
- `USED` Vega 7nm ISA: `FP_DENORM` mode field, default **mode 0 = "flush input and output denorms"**; half-precision denormal control shares bits [3:2] with double precision (no independent fp16 control). fp16 accumulation with subnormal inputs/outputs therefore silently flushes on gfx906 where CUDA may not. — https://gpuopen.com/wp-content/uploads/2019/11/Vega_7nm_Shader_ISA_26November2019.pdf
- `USED` Strata's own CMake deliberately **removes** `--use_fast_math` when `STRATA_HIP_GFX906` is on (`$<IF:$<BOOL:${STRATA_HIP_GFX906}>,,--use_fast_math>`), with the rationale that FMA contraction "changes tie results" for Q8_K magic-bias rounding and the embedding gather's separately-rounded ops. — https://github.com/Niko1221/Strata/blob/main/CMakeLists.txt
- `USED` HIP shuffle `_sync` masks are ignored on AMD (no `__hip_check_mask`), and `__shfl_xor`/`__shfl_down` clamp to the width-group — so "masking" is not a divergence source on wave64, but **width** is (see Q510). — https://github.com/ROCm/clr/blob/develop/hipamd/include/hip/amd_detail/amd_warp_sync_functions.h
- `DERIVED` A greedy gfx906 port will diverge from CUDA on: (1) fp16 denormal flush in softmax/attention and dot accumulators, (2) fast-math FMA contraction vs separately-rounded fp32 ops, (3) any 3-arg `__shfl_xor_sync` defaulting to width=64; tolerance must be re-derived, never copied from the CUDA baseline.

---

## Summary

Top 3 leads:
1. **Explicit width is the whole fix.** HIP lowers `__shfl_xor` to `ds_bpermute` with `warpSize=64`; the safe rewrite is `__shfl_xor_sync(0xffffffffu, v, off, 32)` (already used in `q36_kernels.cuh`). The two 3-arg sites in `q36_engine.cu` (`k_gdn_ab:194`, `k_gemv_f32:220`) default to width=64 — flag "needs width abstraction" (contiguous lanes + offsets<32 make them coincidentally correct, but fragile). Evidence: HIP header source, strong.
2. **Vote masks are 64-bit, shuffle masks are ignored.** `__ballot/__activemask` return 64-bit; `__ballot_sync(0xffffffff,…)` is a compile error (needs `…ULL`); `__shfl_*_sync` masks are no-ops on wave64. Evidence: HIP warp_sync_functions.h, strong.
3. **"Different algorithm" = DPP/ds_swizzle, not LDS.** Wave64 32-lane reduce costs 6 `ds_bpermute` LDS roundtrips vs 5 DPP/swizzle + 1 `__shfl_xor(32)`; llama.cpp/skyne98/sixvolts all converge on this. Evidence: furnace `common.cuh` + skyne98 primitives, strong.

Definitively ruled out:
- gfx906 has **no MFMA matrix cores** (Vega 7nm ISA has zero MFMA; MFMA starts gfx908/MI100) but does have `v_dot2_f32_f16`/`v_dot4_i32_i8`.
- `__syncthreads()` is wave-size-independent (`s_barrier` workgroup scope) — shared-memory reductions are safe as-is.
- Issue #30755 (`group_mask_warp_inplace`) was a broken ROCm install, not a wave64 defect.

gfx906 numerical traps that make a greedy output diverge: fp16 denormal flush-to-zero (`FP_DENORM` mode 0, shared with fp64), FMA contraction under fast-math (Strata explicitly disables `--use_fast_math` on gfx906), and any 3-arg `__shfl_xor_sync` silently widening to 64.
