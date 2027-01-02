# strata-dsv41 → gfx906 (MI50) port audit — session 80346f, 2026-11-12

Status: **read-only source audit.** Nothing was built, run, or edited. No GPU was touched. No web search was
made, so there are no new Q ids. Paths are relative to `~/src/strata-mi50` (fork commit `2c3cbc98`) unless they
start with `up:` (`~/src/strata-0.2.12`).

## 0. Headline (read this first)

- **The fork already builds `strata-dsv41` for gfx906.** It builds through the fork's *wave64 HIP backend*
  (`STRATA_ENABLE_HIP` + `STRATA_EXPERIMENTAL_GFX906`), not through `STRATA_HIP_GFX906`. Recipe:
  `deploy/mi50/Dockerfile.glm5:22-27` and `docs/GLM5.md:133-138`.
- That binary runs **GLM-5.3-Flash on 4× MI50 in production** (`docs/GLM5.md:1-18`).
- Per the fork's docs, the dsv41 unit tests `ds4_gguf_test`, `ds4_iq_test`, `ds4_tq_test` and `ds4_route_guard_test`
  pass on an MI50 (`docs/GLM5.md:201`).
- **No DeepSeek-V4.1 model has been run on it** (`README.md:471-472`, the fork author's own statement).
- So the port is mainly **validation** of the DeepSeek-only kernels on wave64, plus performance work. It is not a
  compile port. **The first correct-token milestone needs no source changes, unless a DeepSeek-only kernel turns
  out wrong on wave64 (UNVERIFIED until run).**
- Everything below about runtime behaviour on the MI50 is UNVERIFIED here. The fork claims are external (xxDoman's
  rig: 4× MI50, ROCm "10", per `docs/GLM5.md:7`).

## 1. Build gating

| Route | Gate | Result for dsv41 |
|---|---|---|
| Upstream `STRATA_HIP_GFX906` (the CUDA sources through `include/strata/platform/hip_compat`) | `up:CMakeLists.txt:978` and fork `CMakeLists.txt:1002` read `if(STRATA_BUILD_DSV41 AND NOT STRATA_HIP_GFX906)` | **Excluded.** It would also fail to compile, because this route leaves `STRATA_USE_HIP` undefined. dsv41 then takes its NVIDIA branches: `cuda_fp8.h`/`cuda_bf16.h` (`src/dsv41/ds4_numerics.cuh:10-14`; that compat dir has no such headers), `nvcuda::wmma` (`src/dsv41/ds4_iq.cu:834-836`), PTX `globaltimer` asm (`src/dsv41/ds4_pcie.cuh:49-52`) and `__ldcv` (`src/dsv41/ds4_kernels.cu:80-91`). **Do not use this route.** |
| Upstream `STRATA_ENABLE_HIP` | `up:cmake/hip_backend.cmake:13-35`: only listed wave32 arches; anything else is `FATAL_ERROR` | **gfx906 refused at configure.** |
| **Fork `STRATA_ENABLE_HIP` + `STRATA_EXPERIMENTAL_GFX906`** | `cmake/hip_backend.cmake:13,26-27,103-104`. `STRATA_USE_HIP=1` comes from `cmake/hip_backend.cmake:102`. dsv41 gets `-include include/strata/dsv41/hip_extra.h` (`CMakeLists.txt:1168-1172`) | **Builds.** The fork prints a deprecation warning for the *Qwen* engine on this route (`CMakeLists.txt:158-166`); that warning does not apply to dsv41. |

**Fork configure line, verbatim from `deploy/mi50/Dockerfile.glm5:22-27`:**

```
-DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_EXPERIMENTAL_GFX906=ON
-DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON
```

The build target is `strata-dsv41`.

**What fails today on our side:**

- We have no build of this target. Our 0.2.12 tree cannot build it (see the table).
- The fork's base image uses ROCm "10" (`docs/GLM5.md:7`). Our builder is ROCm 7.2.1 (`results/ornith-strata-build-notes.md:11`).
  Whether the fork's dsv41 compiles on 7.2.1 is **UNVERIFIED**.
  - `include/strata/hip_compat/intrinsics.hpp:110-117` already has a `HIP_VERSION_MAJOR < 7` fallback for
    `__syncwarp`.
- hipBLAS/rocBLAS needs gfx906 Tensile assets. Stock ROCm ships none; use the `xxdoman/strata-mi50` assets
  (`results/ornith-strata-build-notes.md:41-44`).

**Why the wave64 route is correct by construction:**

- The fork's shim runs every CUDA "warp" as a **logical 32-lane group, two per wave64**
  (`include/strata/hip_compat/intrinsics.hpp:119-157`):
  - every `__shfl*_sync` is `width = 32`;
  - `__ballot_sync` on gfx906 shifts by `linear & 32`;
  - a partial mask traps.
- `__dp4a` becomes `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`) on gfx906 (`intrinsics.hpp:26-28`).
- The fork's only other dsv41 changes are GLM additions plus a 2-rows-per-warp `q8_mv`
  (`diff up:src/dsv41 src/dsv41`).
  - Notable diff sites: `ds4_kernels.cu:1612-1662` (sigmoid router flag) and `ds4_gguf.cu:453-486` (q8_mv RW=2).
  - New files: `glm5_*.cu`, `ds4_stripe.hpp`.

## 2. gfx906 blockers in `src/dsv41` and its kernels

| # | Site | Issue | On gfx906 today | Class |
|---|---|---|---|---|
| 1 | `__shfl_xor_sync`, `__shfl_sync`, `__shfl_up/down_sync`: about 60 sites (`ds4_kernels.cu:42-1804`, `ds4_gguf.cu`, `ds4_iq.cu`, `vendor/*.cu`) | wave32 assumption | Safe. Width 32 from the shim. Every offset is ≤ 16; no 32 or 64 offset exists in dsv41 (grep). `glm5_vision.cu:93` is an LDS tree, not a shuffle | none |
| 2 | `ds4_tq.cu:29-30`, `ds4_tqw.cuh:103` | a local `__shfl_xor` macro (CUDA only); TQW is gfx12 only | Not compiled for gfx906 (`ds4_tq.cu:25` gates on `__GFX12__`). Trellis is not used by the Coder file | none |
| 3 | `warpSize`, `__activemask`, `__match_any`, `__any/__all_sync`, `__ballot` | — | **0 occurrences** in `src/dsv41` (grep) | none |
| 4 | `warp = tid >> 5`, `lane = tid & 31` (`ds4_gguf.cu:464`, `ds4_iq_hip*.inc`, …) | logical-warp arithmetic | Safe on logical wave32 (same finding as `results/ornith-64lane-audit.md:31-38`) | none |
| 5 | `__syncwarp` (`ds4_gguf.cu:380-406`, `ds4_iq.cu:1421`) | ordering | ROCm ≥ 7 is native; < 7 uses fence + `wave_barrier` (`intrinsics.hpp:110-117`) | none |
| 6 | **WMMA**: `ds4_wmma.cuh:13-30` (`set_wmma`), `sparse_attn_wmma_kernel` (`ds4_kernels.cu:1166-1316`) | gfx11/12 matrix cores | Compiles to `__builtin_trap()` on gfx906 (`ds4_wmma.cuh:27-28`). Runtime default is off: the attention takes WMMA only on gfx12/1151 (`ds4_kernels.cu:2178-2221`, `2647-2652`). **Trap: `DS4_FAST_ATTN=1` on MI50 would launch it and trap.** Guard it with a gfx906 refusal (≈5 lines) | trivial |
| 7 | WMMA IQ prompt sets `ds4_iq_hip.inc`, `ds4_iq_hip_r.inc` | gfx11/12 only | Runtime gate on `gcnArchName` gfx11/gfx12 (`ds4_iq_hip.inc:248-280`, `ds4_iq.cu:1208`); otherwise the scalar dp4a kernels | none (performance: needs a new kernel, see 5.6) |
| 8 | `strata_pf_gemm_f16_ld` (`src/prefill/wmma_gemm.cu`; called at `ds4_model.cu:4332-4343`) | RDNA3 WMMA GEMM | Runtime gate `strata_wmma_gfx11_device()` (`wmma_gemm.cu:45-60,275`) returns false, so the code falls back to `cublasGemmEx` → `hipblasGemmEx` | none (needs gfx906 rocBLAS assets) |
| 9 | `tc_ok()` (`ds4_gguf.cu:1095-1108`, `ds4_iq.cu:1103-1106`) | tensor-core tiles | false on gfx906, so the F32/dp4a kernels run | none |
| 10 | `nvcuda::wmma` expert tiles (`ds4_iq.cu:834-960`) | CUDA only | `#if !defined(STRATA_USE_HIP)`, not compiled | none |
| 11 | FP8 E4M3 / BF16 | no hardware FP8 on gfx906 | Bit-exact software paths on HIP (`ds4_numerics.cuh:18-61`): BF16 RNE by integer math, E4M3 decode and round in ALU | none (correct; costs ALU in the indexer and KV pack) |
| 12 | cuBLAS calls: `cublasSgemm` (`ds4_model.cu:3993,4454`), `cublasGemmEx` (`ds4_model.cu:3996,4346,4405,4423,4435`), `ds4_vision.cu:194,629,634` | mapping | All mapped by `include/strata/hip_compat/cublas_v2.h:43-55` (`hipblasGemmEx`, `hipblasSgemm`). The 4 extra runtime names are in `include/strata/dsv41/hip_extra.h:9-50`. No hipBLASLt or cuBLASLt is used | none |
| 13 | `cp.async`, `memcpy_async`, `__pipeline`, `ldmatrix`, `mma.sync` | async copy / MMA | **0 in dsv41** (grep). The only PTX is `globaltimer` (`ds4_pcie.cuh:51`), gated off on HIP; gfx906 returns `pull_clock() = 0` (`ds4_pcie.cuh:53-57`), so the host times the pull | none |
| 14 | `__nanosleep` in spin loops (`ds4_kernels.cu:1495,1833,1874`, `ds4_pcie.cuh:61`) | sm_70 only | No sleep on HIP: a busy spin on volatile host-mapped words. Correct, and it burns one wave per spinner. GLM runs the same device-routed spin path on MI50 | none / tune |
| 15 | `ld_fresh` / `__ldcv` (`ds4_kernels.cu:80-91,1512`) | uncached load | HIP uses volatile 32-bit loads | none |
| 16 | Dynamic LDS: `index_score_kernel` (`ds4_kernels.cu:651-660`, launch `:2541-2544`) | gfx906 has 64 KB LDS per workgroup | 64 heads × 128 × 4 B + 256 B ≈ 33 KB, which fits. The other `extern __shared__` users (`ds4_kernels.cu:1386-1440`, `vendor/sampler.cu:121,217`) are small. `cudaFuncSetAttribute(MaxDynamicShared…)` exists only in `vendor/exl3_legacy.cu:683-685`, which is not compiled on HIP (`CMakeLists.txt:1005-1007`). The static IQ codebooks are at most 2048 words = 8 KB; IQ1_M's 32 KB "fast" table is CUDA only (`ds4_iq.cu:527-537`) | none |
| 17 | `__launch_bounds__(1024)` kernels (`ds4_kernels.cu:352,1519,1684`, `glm5_*`) | wave64 register budget: 1024 threads = 4 waves per SIMD, so ≤ 64 VGPRs | Compiles (GLM build). Spills are possible: a performance item, UNVERIFIED | moderate (performance only) |
| 18 | PCIe stream lane (RAM-tier experts streamed into VRAM during decode) | NVIDIA one-GPU only | `ds4_model.cu:6377-6382`: on HIP the lane is "off", so non-VRAM experts run on the **CPU lane** | moderate (performance: the largest lever on 1 card; see 5.5) |
| 19 | DeepSeek-only device kernels, **never run on wave64**: `compress_kernel` `:593`, `index_score_kernel` `:651`, `topk_kernel` `:719`, `sparse_attn_kernel` `:843`, `unpack_sel_kernel` `:1006`, `sparse_attn_packed_kernel` `:1023`, `markov_kernel` `:1383`, `confidence_kernel` `:1519`, `engram_dequant_kernel` `:1543`/`engram_dequant_tok_kernel` `:2072`, and the softplus-sqrt branch of `route_kernel` `:1612-1662` (all `ds4_kernels.cu`) | correctness on wave64 | Partly unit-tested (route guard; packed KV via `ds4_gguf_test`, `CMakeLists.txt:1055-1056`). GLM uses its own MLA/KDA kernels (`docs/GLM5.md:82`), so the CSA/indexer/sparse-attention, Engram and DSpark kernels are **UNVERIFIED** on MI50 | unknown until run; likely none to moderate |

Net: **no blocker needs a new kernel for correctness.** New kernels are a performance matter only (§5).

## 3. Quant formats of the Coder file and gfx906 kernel coverage

**Measured here:** the tensor-info headers of shards 2–5 in
`$MNT/coding/models/dsv41-flash-1017-coder/IQ2_XXS/`, parsed read-only on 2026-11-12.
- Shards 2–5 were still downloading. Their headers were complete: 40 layers for every per-layer role.
- Shard 6, the Engram, was not parsed. Its type, IQ4_NL, comes from the file's README, line 115.

| Role | GGUF type (layers) |
|---|---|
| Routed experts, gate and up (5120×2304×192) | **IQ2_XXS (17), IQ1_M (16), IQ2_XS (7)**: per-layer mix, gate and up the same |
| Routed experts, down (2304×5120×192) | **IQ1_M (28), IQ2_XXS (8), IQ2_XS (4)** |
| Shared experts gate/up/down; `attn_q_b`, `attn_output_a/b`; `token_embd`; `output`; `engram_kv` (2 layers) | **Q5_K** |
| `attn_kv`, `attn_q_a` | **Q8_0** |
| Router `ffn_gate_inp`; compressor kv/gate; indexer q_b/k/proj | **BF16** |
| Norms, `hc_*`, `attn_sinks`, `exp_probs_b(_vl)` | F32 |
| Engram tables (shard 6) | IQ4_NL (README) |

The "IQ2_XXS" name is a label. **About half the expert tensors are IQ1_M.**

**dsv41's own device kernels** (they are separate from the Qwen engine's; vendored into `strata::dsv41k`, per
`CMakeLists.txt:998-1000`):

- Ids: `kIQ2_XXS = 16`, `kIQ2_XS = 17`, `kIQ1_M = 29`, `kIQ4_NL = 20`, `kQ5_K = 13` (`ds4_iq.cuh:22-24`).
- Block sizes: `ds4_iq.cu:40-50`. Dispatch: `DS4_IQ_SWITCH` (`ds4_iq.cu:1125-1140`).
- Dense Q5_K and Q8_0 are GEMV through `ds4_gguf.cu` (`ds4_iq.cuh:22`, "GEMV only").
- The expert dot products use `__dp4a` (16 sites each in `ds4_iq.cu` and `ds4_gguf.cu`), and `__dp4a` becomes
  native `v_dot4_i32_i8` on gfx906.
- So **every type in this file has a gfx906 code path today.**
- The fork reports `ds4_iq_test` passing on MI50 (`docs/GLM5.md:201`); that test covers "every type the device takes"
  (`CMakeLists.txt:1106-1107`). This is external and UNVERIFIED here.
- GLM's production file was UD-Q4_K_XL, which never exercised IQ1_M, IQ2_XXS or IQ2_XS in a real model run.

**The Qwen-engine gfx906 build** (`up:src/kernels/cuda/iq_kernels.cu`, which `STRATA_HIP_GFX906` compiles):

- It has IQ1_M, IQ2_XXS, IQ2_XS and Q5_K kernels (grep), but dsv41 does not link them.
- They are useful only as a speed and accuracy reference.
- The Ornith work's `STRATA_D_FMTS` gap (`results/ornith-strata-build-notes.md:20`) does not apply to dsv41.

**Restriction:** gate and up must share one type per layer (`ds4_gguf.cu:1203`). The header data is consistent
with that.

## 4. Multi-device, placement, Engram, DSpark

**Device list:**
- `--gpus` (`ds4_main.cpp:2536-2537`); default is all visible devices (`ds4_model.cu:2765-2768`).
- On MI50, also set `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES`. Without them it silently uses one card
  (Q413, external).

**Groups and tensor parallel (TP):**

- A TP path exists: `--tp N`, default `tp = 2` (`ds4_model.hpp:64`).
- Members exchange data through all-reduces over host-mapped pinned memory with device-side flags:
  - `allreduce` at `ds4_kernels.cu:2827`;
  - `ar_rs_kernel`/`ar_sum_kernel` at `:1907-2017`;
  - buffers at `ds4_model.cu:3402-3426`.
- **For this file TP collapses to 1** (`ds4_model.cu:2780-2801`):
  - the members must split `n_ff = 2304` into whole 256-value blocks and 128-aligned parts, and `heads % tp == 0`;
  - tp=2: 1152 % 256 ≠ 0, refused;
  - tp=3: 768 passes the block test, but 64 heads % 3 ≠ 0, refused.
- The engine prints "each GPU its own layers". **So there is no TP or expert-parallel path for the Coder: only the
  layer split.** That is inference from the code; `g.heads = 64` is read from `attn_sinks` (64).
- Group members must also have equal total VRAM unless tp equals the GPU count (`ds4_model.cu:2826-2829`).

**Layer split:**
- Contiguous layer ranges, sized by each group's free memory (`ds4_model.cu:3080-3101`).
- With chunked prompts, a DP picks the split that streams least (`:3105-3147`).
- `DS4_SPLIT=a,b,…` overrides it (`:3149-3161`).
- The head goes on the last layer's device (`:3165`).
- Dense weights always stay in VRAM; the engine refuses a card that cannot hold them (`:3170-3215`).

**Hand-off between cards:**
- Decode: pinned-host bounce (`ds4_model.cu:684-686`; ~1.7 ms per peer copy, measured upstream on other cards).
- Prompt chunks: `cudaMemcpyPeerAsync` (`:14968`).
- Decode is sequential through the cards, so extra cards add capacity, not parallelism.

**Expert tiers** (flags in `ds4_main.cpp:117-119`):
- VRAM slots, chosen by the hot-expert profile (`data/dsv41/profile-coder.bin`, 192-wide; `docs/DEEPSEEK41.md:85`);
- a pinned RAM tier;
- the **CPU lane** (ggml-cpu AVX2 rows, `ds4_gg_cpu.cpp`, `STRATA_NATIVE_EXPERTS`);
- SSD (`--ssd-cache GB`, `--ssd-policy`, `--mmap-experts`);
- `--vram-experts F`.

On HIP the PCIe stream lane is off (§2 row 18), so every non-VRAM expert is computed on the CPU.

**Engram:**
- Rows are known from token ids alone. They are read early by the reader's own threads into pinned memory, with a
  clock-evicted row cache (`ds4_engram_io.hpp:1-10`).
- They are copied up and dequantized on the GPU (`engram_dequant_tok_kernel`, `ds4_kernels.cu:2072`;
  `ds4_model.cu:15085`).
- Only 2 layers carry Engram (`engram_kv` count 2 in the GGUF header).
- The pack references the GGUF in place; no weights are copied (`tools/dsv41/pack_gguf.py:3-5`).

**DSpark drafter:**
- Its blocks are placed first, so they land on group 0 alone (`ds4_model.cu:3087-3092,3162-3166`).
- `--dspark auto` turns it **off** when the routed experts exceed 1.5× the total VRAM room (`ds4_model.cu:2927-2936`).
  - **1× MI50:** 66 GB of experts against ~29 GB of room → **off** (inference).
  - **2× MI50:** ~58 GB of room → it loads, and takes ~8 GB of experts' room on card 0.
- **Risk (UNVERIFIED):** the drafter's `dspark_n_routed_experts` must be ≤ the model's 192. Otherwise the load stops
  with "not covered" (`ds4_model.cu:2951-2954`). Check its GGUF metadata before `--dspark on`.
- This settles the Q413 conflict: upstream keeps the drafter on group 0 in a split.

**CUDA 3070 and HIP MI50 in one process: not possible without major work.** Blockers:
- CMake allows one backend: `CMakeLists.txt:155-157`.
- In the HIP build every `cuda*` name is a macro for `hip*` (`include/strata/hip_compat/cuda_runtime.h:85,115,129`),
  so a translation unit speaks one runtime.
- `strata_ds4_launch` is a plain `<<<>>>` launch (`ds4_launch.h:9-12`).
- `ds4_model.cu` (16,136 lines) makes ~700 `cuda*` calls and ~225 kernel or library dispatches against per-device
  `cudaStream_t`.
- The all-reduce and hand-off flags rely on one runtime mapping the same pinned pages.

A mixed rig would need:
- the kernels compiled twice into separate namespaces;
- a per-device backend table;
- host-mapped buffers registered in both runtimes (UNVERIFIED that CUDA and ROCm can both register the same pages).

Estimate: weeks. The 8 GB 3070 cannot hold the 8 GB drafter either. **Not worth pursuing before the MI50 path works.**

## 5. Ranked port plan

The sizes are estimates (inference). GPU steps need the W3 GPU ownership and bench_record.

1. **Build the fork's dsv41 for gfx906, unchanged** (0 lines; ≤ 0.5 day).
   - Run in the `strata-gfx906-builder` image with the `Dockerfile.glm5:22-27` flags, target `strata-dsv41`, plus the
     test targets `ds4_gguf_test ds4_iq_test ds4_dq_test ds4_route_guard_test`.
   - Use a *copy* of `~/src/strata-mi50`, not `strata-fn*`.
   - If ROCm 7.2.1 fails, the first suspects are HIP 7 API drift in `hip_extra.h` / `intrinsics.hpp`.
   - Run it inside the `xxdoman/strata-mi50` image for the rocBLAS gfx906 assets.
2. **Unit gates on one MI50** (GPU; 0.5 day). Run `ds4_iq_test` (all expert types, including IQ1_M, IQ2_XXS and
   IQ2_XS), `ds4_dq_test` (dense Q5_K and Q8_0), `ds4_gguf_test` (packed KV, `--lane`) and `ds4_route_guard_test`.
   These are no-model checks of most of what §2 row 19 depends on.
3. **Pack the Coder** (CPU only; hours; needs shards 2–5 complete with `.ok`). Use `tools/dsv41/pack_gguf.py --model
   …/IQ2_XXS --engram …Engram-IQ4_NL.gguf` and the shipped `profile-coder.bin`.
   - Leave out `--skip-tensors` and `--dense-override` (`docs/DEEPSEEK41.md:75-77`).
   - Validate with `strata-dsv41 --pack-info`.
4. **Milestone A — first correct token on one MI50** (GPU; 1–3 days including debugging).
   - Command: `strata-dsv41 --pack <pack> --gpus 0 --tp 1 --dspark none --max-context 8192 --ids <prompt> --n 16
     --dump-logits F`, with `DS4_FAST_ATTN` unset (or 0) and `DS4_LAUNCH_CHECK=1`.
   - With 62 GiB of RAM, about 27 GB of experts sit in VRAM and the rest go to the RAM tier and CPU lane. RAM is tight
     next to the OS and Engram cache, so allow `--ssd-cache`.
   - Gate it against llama.cpp `xxdoman/llama-mi50-rocm7.2:v5` (loads `deepseek41`, Q413) on the same files:
     - top-k logprobs, not exact text (`docs/GLM5.md:39-41`);
     - plus `tools/dsv41/smoke.py` (must name Paris).
   - If it diverges, bisect with `DS4_WINDOWS=1` (no chunk path), `--prefill-chunk 0`, and layer-by-layer dumps.
   - The likely culprits are the §2 row 19 kernels: 0–300 lines of fixes.
5. **Single-card speed** (days):
   - **a.** Port the PCIe stream lane to HIP (`ds4_model.cu:6377-6382`; RDNA's `gfx11/12` `wall_clock64` → gfx906
     `s_memrealtime` in `ds4_pcie.cuh:53`). That is ~50–150 lines, and the gain is unknown.
   - **b.** A/B `--experts 5` against 6.
   - **c.** Profile the 1024-thread kernels for VGPR spills.

   The external anchor is 23 t/s on 1× MI50 with private patches (Q413).
6. **gfx906 prompt kernels** (new code, about 300–600 lines, 1–2 weeks, optional): a dot2/dp4a tile for the IQ prompt
   sets and the sparse attention that `ds4_iq_hip*.inc` and `sparse_attn_wmma_kernel` cover only with WMMA. Prompt
   speed only; decode is unaffected.
7. **2× MI50 layer split** (0 lines; 1 day):
   - Run `--gpus 0,1`; TP collapses to 1 anyway (§4). Try `DS4_SPLIT` A/B.
   - The Coder (72 GB) does not fit 2×32 GB, so a CPU-lane remainder of roughly 10–15 GB stays (inference).
   - Then `--dspark on` after the expert-count check in §4. Fully resident needs a third MI50 (plan doc Q414).
8. **Do not start:** a CUDA 3070 + HIP split in one process (§4), or reviving the `STRATA_HIP_GFX906` route for dsv41
   (§1).

## Not verified here

- Runtime correctness of every dsv41 kernel on MI50; the fork's unit-test claim (`docs/GLM5.md:201`).
- That the fork's dsv41 compiles under ROCm 7.2.1.
- The DSpark drafter's expert count.
- The Engram shard's internal types.
- The P2P path between our MI50s.
- All performance figures, which are external or inferred.
