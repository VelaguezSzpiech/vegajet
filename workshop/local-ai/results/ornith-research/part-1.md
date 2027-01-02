# Ornith research — part 1 (Q500–Q509)

Strata forks / issues / PRs touching the qwen35/q36 family and gfx906 (MI50/MI60/Radeon VII / wave64 / Vega20).

**Q500** `read github.com/xxDoman/strata-gfx906` (README + llms.txt: releases 0.2.9/0.2.3/0.2.1/0.1.45/0.1.44.1, the E1–E7 patch set, benchmark claims) — 12 hits
- `USED` Fork is packaging-only (Docker `xxdoman/strata-mi50`), ROCm 7.2.1 + host gfx906 libs/rocBLAS kernels; engine reports `--families = qwen4exp qwen35moe`. README claims **Ornith Q4_K_M (`q36`) 68.0 tok/s decode** but at a **2 229-token prompt** (and 56.0 at 8 744); the 0.1.45 page gives **54.0 tok/s at 16K**, so "68 t/s" is short-context, not 16K. — https://github.com/xxDoman/strata-gfx906
- `USED` E1–E7 enumerated (0.1.45 page): E1 attention-buffer sizing, E2 ident/rinv slack, E3 upload_f32 Q4_K/Q6_K, E4 `X(12)`=Q4_K in STRATA_D_FMTS, E5 CMake/W4A4/rocBLAS+cublas shims, E6 `f16kq` stub, E7 `nextn_predict_layers` optional. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.1.45.md
- `USED` Two patches were **absorbed upstream** (0.2.1): W4A4 `GGML_USE_HIP` (#3172) and `moe_f16_kq.cu` on gfx906 (#3271). The 0.2.3 E-set drops E5a/E6 because upstream took them. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.2.3.md
- `USED` 0.2.3 adds a DFlash2 build fix (`cudaDeviceGetStreamPriorityRange`/`cudaStreamCreateWithPriority`→hip) not in the E1–E7 list. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.2.3.md
- `USED` llms.txt confirms the box is 2x gfx906 (MI50 32GB + Radeon VII 16GB), and the rocBLAS solution-table reader (104 rows, gfx906, tuned vs rocBLAS 5.2.0) only moves **prefill**, never decode. — https://raw.githubusercontent.com/xxDoman/strata-gfx906/master/llms.txt
- `DERIVED` The `.diff`/`.patch` files named in docs (`patches-upstream/pr981-1431.diff`, `patches/0.1.46-gfx906-rocblas-table.diff`, `bench-patches/0001-gfx906-gpu-metadata-1431.patch`) are **not tracked in the repo** (36 commits, no patch files); they live in the build host, so the E-set is documented but not published as literal diffs.

**Q501** `read xxDoman docs/engines/0.1.45.md` (per-patch fix vs stub classification) — 7 hits
- `USED` E1 (real fix): fixed `kAttScoreFloats = 64<<20` (=16 heads × 2048 × 2048) is 4× too small for the 4096 default chunk; re-sizes attention score buffers from model geometry `size_att` + one slab + 512-row warmup. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.1.45.md
- `USED` E2 (real fix): MMQ kernel reads `ids_dst[col_low + jt*J + j]` with `J≤128` past rows and masks only the store → allocate 128 ints of slack for `ident`/`rinv`. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.1.45.md
- `USED` E3 (real fix): `upload_f32` must accept Q4_K/Q6_K because a Q4_K_M qwen35moe file keeps `ssm_alpha`/`ssm_beta` in the expert type; 0.1.45 only accepted F32/BF16/F16/Q8_0. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.1.45.md
- `USED` E4 (real fix): `X(12)`=Q4_K missing from `STRATA_D_FMTS` → `d_qk(12)==0`, Q4_K/Q4_K layer refused with a message blaming Q6_K. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.1.45.md
- `USED` E5 (real fix, 3 sub-hunks): gate the Blackwell NVFP4 W4A4 TU out on gfx906 (pulls `ggml-cuda/vendors/cuda.h`), hand-wire the rocBLAS table reader for gfx906, and add `cublasSgemm*` shims. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.1.45.md
- `USED` E6 (`f16kq` = a deliberate **stub**, not a real kernel): `moe_f16_kq.cu` is gfx11 WMMA code compiled only by the wave32 branch; `moe_fused_iq.cu` calls its 4 entry points unguarded → `undefined symbol`; the fix makes `covers()`/`covers_down()` return false on gfx906. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.1.45.md
- `USED` E7 (real fix): `qwen35moe.nextn_predict_layers` made optional — a Qwen3.6 file without an MTP block is valid and must load. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.1.45.md

**Q502** `read xxDoman docs/engines/0.2.3.md` (E-set re-based on v0.2.3 + DFlash2 + restored qwen35moe) — 6 hits
- `USED` 0.2.3 (engine 0.1.48) builds `qwen35moe` for gfx906 by **removing upstream's `if(NOT STRATA_HIP_GFX906)`** around the family, plus the E-set; upstream v0.2.3 keeps the family out on purpose. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.2.3.md
- `USED` E5c details the cuBLAS shims: `cublasSgemm`, `cublasSgemmStridedBatched`, `cublasGemmStridedBatchedEx` → `hipblas*` in the **platform** compat header; only `cublasGemmEx` was pre-mapped. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.2.3.md
- `USED` DFlash2 build fix: `cudaDeviceGetStreamPriorityRange`/`cudaStreamCreateWithPriority` → `hip*` (0.1.48's drafter calls both, wave64 layer mapped neither). — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.2.3.md
- `USED` Measured: Ornith-1.5-35B-A3B Q4_K_M `q36` decode **68.0** (2 229 tok) / **56.0** (8 744 tok) at the 225 W factory cap; DFlash2 **does not work** on gfx906 (0 of 126 drafts accepted vs MTP 35/56). — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.2.3.md
- `USED` The rocBLAS table reader (E5b) is gated on `STRATA_ENABLE_HIP` upstream while gfx906 takes `HIP_GFX906`, so without re-wiring it compiles to nothing **and still reports a clean build**. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.2.3.md
- `DEAD` No q36 int8-KV in 0.2.3 (that was the 0.1.44.1 line); FP16 prompt path is not bit-identical to default → table rows need an identity gate. — https://github.com/xxDoman/strata-gfx906/blob/master/docs/engines/0.2.3.md

**Q503** `git show e31ba87b` in webzone/strata-gfx906 (the cuBLAS mapping commit) — 3 hits
- `USED` Commit `e31ba87b35fca709b4bdd537e38bf646f68e1122` (2026-10-13) maps exactly the **two** entry points via `#define` macros in `include/strata/platform/hip_compat/cublas_v2.h`: `#define cublasSgemm hipblasSgemm` and `#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx`. — https://github.com/webzone/strata-gfx906/commit/e31ba87b35fca709b4bdd537e38bf646f68e1122
- `USED` It is a **macro/shim**, not a hipblas wrapper call: source-level name substitution so `q36_engine.cu`'s `cublasSgemm`/`cublasGemmStridedBatchedEx` compile as hipBLAS calls. Comment updated to "gemm.cu and q36_engine.cu use". — https://github.com/webzone/strata-gfx906/commit/e31ba87b35fca709b4bdd537e38bf646f68e1122
- `DERIVED` Correct for 64-lane warps **in itself**: a host-side name shim is warp-width-agnostic and hipBLAS is wave64-native on gfx906. The "32-lane warp" concern is a *separate* matter handled by `strata_hip.h` (see Q504), not by this commit. Note `q36_engine.cu` actually uses only 2 cuBLAS names (`cublasSgemm`, `cublasGemmStridedBatchedEx`; plus Create/SetStream/Handle); the 3rd name `cublasSgemmStridedBatched` appears only in a Metal stub (`f2fe9a90`), so webzone's 2-name map is complete for the HIP path. — https://github.com/webzone/strata-gfx906/blob/gfx906/include/strata/platform/hip_compat/cublas_v2.h

**Q504** `read strata_hip.h` (webzone, the wave64 compat layer's warp contract) — 3 hits
- `USED` `strata_hip.h` documents and enforces the contract: "every Strata kernel is written for a 32-lane warp; gfx906 runs 64-lane wavefronts, so here a CUDA warp is a LOGICAL 32-lane half of a wavefront." — https://github.com/webzone/strata-gfx906/blob/gfx906/include/strata/platform/hip_compat/strata_hip.h
- `USED` Device shims: `__shfl*_sync(mask, v, n, ...)` → `__shfl*(v, n, STRATA_SHFL_W(...))` where width **defaults to 32** and "the width argument, when given, wins"; `__ballot_sync` returns only the caller's 32-lane half (`b >> (__lane_id() & 32u)`); `__syncwarp` = wavefront barrier + LDS fences. — https://github.com/webzone/strata-gfx906/blob/gfx906/include/strata/platform/hip_compat/strata_hip.h
- `DERIVED` This is why the q36 kernels' `__shfl_xor_sync(0xffffffff, v, m)` (no width) is **correct on wave64**: it degrades to width=32. So the "kernels assume 32-lane warps" half of upstream's refusal is already satisfied by this layer — the only *missing* piece upstream cited was the cuBLAS names (fixed by e31ba87b / xxDoman E5c). — https://github.com/webzone/strata-gfx906/blob/gfx906/include/strata/platform/hip_compat/strata_hip.h

**Q505** `read github.com/Niko1221/Strata/issues/3172` (gfx906 build failure + upstream fix) — 5 hits
- `USED` Exact errors people hit (0.1.44+/0.2.0-beta, 2× MI50): `src/qwen35/q36_engine.cu:1555:13: error: use of undeclared identifier 'cublasSgemm'; did you mean 'hipblasSgemm'?` and `q36_engine.cu:1958:29 / 1972:29 ... 'cublasGemmStridedBatchedEx'; did you mean 'hipblasGemmStridedBatchedEx'?`; plus `ggml-cuda/vendors/cuda.h:6:10: fatal error: 'cuda_bf16.h' file not found` from `mmq_nvfp4_w4a4.cu`. — https://github.com/Niko1221/Strata/issues/3172
- `USED` Upstream fix = commit `10715d85` "no Qwen3.6 engine (cuBLAS calls the compat layer does not map)": wraps `add_library(strata_qwen35 ...)` and `STRATA_HAVE_QWEN35=1` in `if(NOT STRATA_HIP_GFX906)` — i.e. **excludes** q35, does not map the names. — https://github.com/Niko1221/Strata/commit/10715d856d5e7f0c28ed23c09b8d3b15808e539a
- `USED` Same commit adds `GGML_USE_HIP` to `strata_mmq_w4a4`, and the trellis-overlay `quantize.cu` + `moe_f16_kq.cu` to the HIP source list (the f16kq on gfx906 is the `covers()→false` stub). Niko1221: "I have no gfx906 card, so it was not run on one." — https://github.com/Niko1221/Strata/issues/3172
- `USED` Tail of the thread: 0.2.6 (engine 0.1.51) regressed again on `src/core/dflash2.cpp` with `cudaDeviceGetStreamPriorityRange` / `cudaStreamCreateWithPriority` (the same class as the cublas gap). — https://github.com/Niko1221/Strata/issues/3172
- `USED` Confirmed on-card by petski3 (2× Radeon Pro VII): 0.2.1 builds+serves with `--families = qwen4exp` (no q35), parity with 0.1.43.1. — https://github.com/Niko1221/Strata/issues/3172

**Q506** `read github.com/Niko1221/Strata/issues/3271` (Radeon Pro VII install report, 3 cublas names, f16kq) — 4 hits
- `USED` Lists **three** missing aliases in `platform/hip_compat/cublas_v2.h` for q35: `cublasSgemm`, `cublasSgemmStridedBatched`, `cublasGemmStridedBatchedEx` (the middle one only ever lived in a Metal stub, see Q503), plus `f16kq::*` undefined at link (missing `src/prefill/moe_f16_kq.cu` under gfx906) and `strata_mmq_w4a4` missing `GGML_USE_HIP`. — https://github.com/Niko1221/Strata/issues/3271
- `USED` Extra blocker not in #3172: GCC 16 `<format>` vs HIP `__noinline__` (fix `#undef __noinline__` in the gfx906 compat header), and `STRATA_ENABLE_HIP=ON` + `STRATA_HIP_GFX906=ON` → "enable only one". — https://github.com/Niko1221/Strata/issues/3271
- `USED` `setup.py` refuses gfx906 at step 1 ("cannot be used: not supported"), so the model download/pack is unreachable through setup; author patched `AMD_ARCHS`/`AMD_NAMES` locally. — https://github.com/Niko1221/Strata/issues/3271
- `DERIVED` The author (Marczellito) is the same person/box behind the xxDoman image work; this is the community-side source for the E-set's exact build blockers. — https://github.com/Niko1221/Strata/issues/3271

**Q507** `read github.com/Niko1221/Strata/issues/3574` ("hope support ornith 122b") — 4 hits
- `USED` **The 122B has been run on the q36 path, but only on NVIDIA CUDA** (RTX 3060 sm_89, Colab L4, Colab A100 80GB), **never on gfx906**. kirinriki7777-sys: A100 80GB fully-resident decode **64.0 tok/s**; L4 24GB hybrid **~7.4–8.1 tok/s**. — https://github.com/Niko1221/Strata/issues/3574
- `USED` Three changes needed to load Ornith-1.5-122B (AtomicChat AD-IQ3_S-IQ3_XXS): (1) `kNativeHBytes` 1024→2048 (FF 1024 as Q8_K = 1168 B); (2) add IQ3_XXS/IQ3_S (`X(18) X(21)`) to `STRATA_D_FMTS`; (3) MTP block Q4_K/Q4_K hits the same table. — https://github.com/Niko1221/Strata/issues/3574
- `USED` Niko1221: "Ornith 122B is not in the plan for the next release, but we want to add it later." — https://github.com/Niko1221/Strata/issues/3574
- `USED` Unsloth `UD-Q3_K_XL` 122B would additionally need new `IQ1_S`(19)/`Q3_K`(11) kernels (not just table rows) — refused by `STRATA_GU_FMTS`/`STRATA_D_FMTS`. — https://github.com/Niko1221/Strata/issues/3574

**Q508** `read github.com/Niko1221/Strata/pull/5595` (X(12) Q4_K STRATA_D_FMTS, open) — 3 hits
- `USED` Open PR (Nov 8, 2026, `bahooo22`): adds `X(12)` (GGML_TYPE_Q4_K) to `STRATA_D_FMTS` in **both** branches + adds 12 to `native_grouped_parity.cpp`. — https://github.com/Niko1221/Strata/pull/5595
- `USED` Reason = exactly xxDoman's E4: Q4_K down-expert had no kernel instance, `d_qk(12)` returned 0, and the `exit(1)` hint about `-DSTRATA_Q6K_EXPERTS=ON` "cannot work, because the Q6K branch lacks 12 as well". — https://github.com/Niko1221/Strata/pull/5595
- `DERIVED` This is the same change xxDoman shipped locally months earlier (E4); upstream only got it as an open PR much later, and it is still unmerged/needs-format. Not gfx906-specific, but it is one of the five q35 patches required for Q4_K_M models on the q36 path. — https://github.com/Niko1221/Strata/pull/5595

**Q509** `clone+read fettliu/Strata-MI50, simplexai-labs/PolyStrata, VlDubr/strata-mi50` — 5 hits
- `USED` **fettliu/Strata-MI50**: full MI50-32GB port using `STRATA_ENABLE_HIP` (NOT `STRATA_HIP_GFX906`) with a custom virtual-warp32 (`include/strata/hip_compat/intrinsics.hpp`: half-word `ballot_sync`, `__syncwarp`, `__match_any_sync`, `dp4a` CDNA1 branch). Runs **Qwen3.8-Flash-Next IQ3_XXS** (qwen4exp/pack) at 48 tok/s @128K. **No `src/qwen35/` directory** → q35 does not build or run. — https://github.com/fettliu/Strata-MI50
- `USED` **simplexai-labs/PolyStrata** (929★, by VecSzn): not a Strata fork of `q36_engine.cu` — Qwen3.6/Ornith-1.5 (35B) run on a **separate engine written for PolyStrata**, on NVIDIA RTX 20–50 (and AMD RDNA2/3/4 "beta": RX 6800/6900, 7700/7800/7900, 9060/9070). **No gfx906/MI50 support at all.** — https://github.com/simplexai-labs/PolyStrata
- `USED` **VlDubr/strata-mi50** (branch `mi50`, 4× MI50 32GB, ROCm 10, v0.2.12): Qwen3.8-Flash-Next decode 84 tok/s (1 req) / 172 tok/s (10 concurrent) @262K, plus GLM-5.3-Flash 320B. Keeps upstream's `if(NOT STRATA_HIP_GFX906)` gate → **q35 not built**; its cublas shim (cublasSgemm/cublasGemmStridedBatchedEx) is present but dormant. — https://github.com/VlDubr/strata-mi50
- `USED` **webzone/strata-gfx906** (branch `gfx906`): contributes the HIP image encoder + gfx906 build fixes vs ROCm 10; docs state `strata_qwen35`/`strata-q36` "is not built on gfx906 (#3172)". Commit e31ba87b was a build fix from the v0.1.44.1 era (before upstream gated q35 out), now dormant. — https://github.com/webzone/strata-gfx906/blob/gfx906/docs/GFX906.md
- `DERIVED` Only **xxDoman** actually builds+serves the q35/q36 family on gfx906 (Ornith-35B on `q36`). No fork compiles `q36_engine.cu` for gfx906 in its current published HEAD except xxDoman's images.

## Summary

- **Only xxDoman ships a working qwen35moe/gfx906 build** (Ornith-35B-A3B Q4_K_M, 68 t/s @2.2K / 56 @8.7K / 54 @16K decode on one MI50); its E1–E7 are real fixes except E6 (deliberate `f16kq` stub), and the "68 t/s" is short-context, not 16K.
- **webzone e31ba87b** is a correct, complete macro shim mapping `cublasSgemm`→`hipblasSgemm` and `cublasGemmStridedBatchedEx`→`hipblasGemmStridedBatchedEx`; warp-width-safe because `strata_hip.h` already forces shuffles to width 32 (logical 32-lane warp = half wavefront).
- **Upstream's real fix (#3172→10715d85) was to *gate out* q35** (`if(NOT STRATA_HIP_GFX906)`), not to map the names; that gate is what a gfx906 q35 build must remove.
- **The 122B has never been run on gfx906 by anyone** — only on NVIDIA CUDA (#3574: A100 80GB 64 t/s, L4 24GB ~7.4 t/s), and upstream says 122B support is not planned for the next release.
- **Ruled out for gfx906**: fettliu (qwen4exp only), PolyStrata (own engine, no gfx906), VlDubr (keeps the q35 gate out), webzone (keeps the q35 gate out).

## Acceptance (one line per fork; qwen35-on-gfx906 verdict + stub-vs-fixed)

- **xxDoman** — q35 **RUNS** on gfx906 (evidence: `docs/engines/0.2.3.md` `--families = qwen4exp qwen35moe`; Ornith-35B measured). Fixed: E1–E5, E7 (real), DFlash2 names (real), rocBLAS reader wiring (real); stubbed: E6 `f16kq` (`covers()`→false — correct, it *is* a gfx11-only kernel).
- **webzone** — q35 **does NOT run** on gfx906 (evidence: `docs/GFX906.md:392` "strata_qwen35 … is not built on gfx906"; keeps upstream gate). Commit e31ba87b is a real, correct **macro shim** (2 cuBLAS names → hipblas), not a stub, but dormant since q35 is gated out.
- **fettliu** — q35 **does NOT run** (evidence: no `src/qwen35/` dir; `git ls-files`). It is a qwen4exp/pack port on `STRATA_ENABLE_HIP` with its own virtual-warp32 shims (real fix, different backend than `STRATA_HIP_GFX906`).
- **PolyStrata** (simplexai-labs) — q35 **RUNS but NOT on gfx906** (evidence: README model table; Qwen3.6/Ornith on NVIDIA + AMD RDNA beta; no MI50/gfx906 target, and a separate engine, not `q36_engine.cu`).
- **VlDubr** — q35 **does NOT run** on gfx906 (evidence: `CMakeLists.txt:982 if(NOT STRATA_HIP_GFX906)` retained; cublas shim present but dead). It is a qwen4exp + GLM-5.3 decode-speed/layer-split fork.

### Concrete code changes to compile `src/qwen35/q36_engine.cu` on gfx906 (attributed)

1. **Map cuBLAS names** in `include/strata/platform/hip_compat/cublas_v2.h`: `cublasSgemm`→`hipblasSgemm`, `cublasGemmStridedBatchedEx`→`hipblasGemmStridedBatchedEx` (webzone `e31ba87b`; xxDoman E5c also mapped `cublasSgemmStridedBatched` for 0.1.45-era Metal parity).
2. **Remove the `if(NOT STRATA_HIP_GFX906)` gate** around `add_library(strata_qwen35 …)` / `STRATA_HAVE_QWEN35=1` in `CMakeLists.txt` (undo upstream `10715d85`; done by xxDoman).
3. **Attention buffer sizing** in `q36_engine.cu`: replace `kAttScoreFloats = 64<<20` with geometry-sized buffers + margin + 512-row warmup (xxDoman E1).
4. **`ident`/`rinv` slack**: allocate +128 ints for the MMQ `ids_dst` over-read (xxDoman E2).
5. **`upload_f32`** accept Q4_K(12)/Q6_K(14) via `dequantize_q4_K`/`q6_K` (xxDoman E3).
6. **`STRATA_D_FMTS`** add `X(12)` (Q4_K) in both branches of `src/kernels/cuda/iq_kernels.cu` (xxDoman E4; independently upstream open PR #5595; #3574 adds X(18)/X(21) for the 122B's IQ3_XXS/IQ3_S downs).
7. **W4A4 target**: gate the NVFP4 `mmq_nvfp4_w4a4` TU out on gfx906 or add `GGML_USE_HIP` (xxDoman E5a; upstream `10715d85` chose `GGML_USE_HIP`).
8. **`f16kq` link**: compile `src/prefill/moe_f16_kq.cu` for gfx906 (it is the `covers()→false` stub there) (upstream `10715d85`/`#3271`; xxDoman E6).
9. **`nextn_predict_layers` optional** in the qwen35moe loader (xxDoman E7).
10. **(0.2.3+) DFlash2 stream names** in `strata_hip.h`: `cudaDeviceGetStreamPriorityRange`/`cudaStreamCreateWithPriority`→`hip*` (xxDoman 0.2.3; also flagged in #3172 tail for 0.2.6).
11. **(ROCm 7/GCC 16 only)** `#undef __noinline__` in the gfx906 compat header (issue #3271).

Not required: a wave64 kernel rewrite — `strata_hip.h`'s width-32 shuffle/ballot shims already make the q36 kernels' 32-lane-warp assumptions correct on gfx906 (Q504).

### 122B-on-gfx906 verdict

**No public fork, issue, PR or release shows the 122B running on gfx906.** The only 122B-on-q36 evidence is NVIDIA CUDA (#3574). Nothing in xxDoman/webzone/fettliu/PolyStrata/VlDubr claims a 122B gfx906 run; xxDoman's q36 measurements are Ornith-1.5-**35B**-A3B and Qwen3.6-**35B**-A3B.
