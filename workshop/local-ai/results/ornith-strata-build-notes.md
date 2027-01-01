# Strata q36 on gfx906 — build record (session 8a58a5 / b65633, 2026-11-09)

Reproducible record of what had to change to compile the `qwen35`/`q36` engine for `gfx906`. Every item is a
compile-time fact observed in this tree, not a plan.

## Provenance

| | |
|---|---|
| Base source | `Niko1221/Strata`, **engine commit `99866a47`** — the commit the `xxdoman/strata-mi50` 0.2.9 image was built from (`codeload` tarball) |
| Work tree | `~/src/strata-ornith-9986` |
| Build image | `strata-gfx906-builder` = `rocm/dev-ubuntu-24.04:7.2.1` + `cmake`, `ninja-build`, `hipblas-dev`, `rocblas-dev` (committed once; the base image has hipcc but **no** CMake, Ninja, hipBLAS or rocBLAS) |
| Configure | `cmake -S . -B build-gfx906 -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_QWEN35_GFX906=ON -DCMAKE_PREFIX_PATH=/opt/rocm-7.2.1` |
| llama.cpp pin | `3cf03257` (ggml 0.24.0), from the configure log |

## Source changes, in the order the compiler demanded them

| # | File | Change | Why |
|---|---|---|---|
| 1 | `src/kernels/cuda/iq_kernels.cu:850,852` | `STRATA_D_FMTS` gains `X(18) X(21)` (IQ3_XXS, IQ3_S) in both branches | without it `d_qk(18) == 0` and the model is refused: *"experts are IQ3_XXS/IQ3_XXS, which the native expert kernels do not take"* |
| 2 | `include/strata/kernels/cpu/native_expert.hpp:19` | `kNativeHBytes` 1024 → **2048** | our FF is 1024, whose Q8_K row is **1168 B**; `native_expert.cpp:219` refuses a larger `h_bytes` |
| 3 | `include/strata/platform/hip_compat/cublas_v2.h` | `cublasSgemm` → `hipblasSgemm`, `cublasGemmStridedBatchedEx` → `hipblasGemmStridedBatchedEx` | the two entry points the compat layer did not map (the guard's own stated reason) |
| 4 | `CMakeLists.txt:890` | `option(STRATA_BUILD_QWEN35_GFX906 …)` + `if(NOT STRATA_HIP_GFX906 OR STRATA_BUILD_QWEN35_GFX906)` | upstream's gate; kept opt-in so an ordinary gfx906 build is unchanged |
| 5 | `include/strata/platform/hip_compat/strata_hip.h:134` | `cudaDeviceGetStreamPriorityRange` → `hipDeviceGetStreamPriorityRange`, `cudaStreamCreateWithPriority` → `hipStreamCreateWithPriority` | **found by the compiler**, not by reading: `src/core/dflash2.cpp:205-206` failed with "was not declared in this scope; did you mean 'hip…'" |

Item 5 is worth noting: it is the xxDoman "0.2.3 DFlash2 stream names" fix, and it is **required to link on
gfx906** in this commit — the DFlash2 drafter is compiled even when unused. The research list predicted it from
their release notes; the compiler confirmed it independently.

## What is verified so far

- `d_qk(18)` now returns non-zero and the down-kernel template instantiates: the build log shows
  `native_down_multi_kernel<18, …>` and `launch_down<18>` expanded from `STRATA_D_FMTS`/`STRATA_DOWN`
  (`iq_kernels.cu:4289-4290`, `:6487`). That is the "does the whitelist entry instantiate real code" question
  answered by the compiler rather than by reading.
- Configure completes with **166-target** ggml overlay, gfx906 arch, CPU backend AVX2 (no AVX-512), `ccache`
  absent (warnings only).

## Runtime plan

The built binary must run inside `xxdoman/strata-mi50` (it carries **312 gfx906 rocBLAS asset files** and gfx906
`TensileLibrary` objects under `/opt/rocm-7.2.1/lib/rocblas/library/`; stock ROCm ships none for gfx906). The arm
script does this by bind-mounting the binary over `/opt/strata/engine/strata` and recording `sha256sum` + `ldd`
into the run directory before any model is loaded.

## Status

Build in progress at the time of writing; the outcome (success or the next compile error) is appended here and in
`results/benchmarks.md` when known. **No performance number exists for this route and none may be quoted until the
greedy token gate against llama.cpp passes.**

## Result — build succeeded (2026-11-09 01:0x)

```
$ cmake --build build-gfx906 -j 12   -> exit=0
-rwxr-xr-x 44 333 232 B  build-gfx906/strata        sha256 c7b8736bb43d4bce…
-rwxr-xr-x 41 651 024 B  build-gfx906/strata-q36
```

Verified **without any GPU device attached**, by bind-mounting the binary over `/opt/strata/engine/strata` inside
`xxdoman/strata-mi50` (the runtime that carries the gfx906 rocBLAS assets):

| Check | Result |
|---|---|
| `sha256sum` inside the image | `c7b8736bb43d4bce…` — the file we built, not the shipped one |
| `strata --families` | **`qwen4exp qwen35moe`** |
| `strata --version` | `strata 0.1.55` |
| `ldd` ROCm libs | `libhipblas.so.3`, `libamdhip64.so.7`, `librocblas.so.5`, `libhipblaslt.so.1` — all resolve under `/opt/rocm/lib` |
| `ldd` missing | **0** |

That is the full no-GPU proof that the patched engine is loadable and self-consistent. What it does **not** prove:
that the model loads, that the numbers are right, and that IQ3_XXS downs compute correctly. Those three need the
correctness gate, which is the first GPU job in the queue.

Five of the six patches were needed to compile; the sixth (`STRATA_D_FMTS` + `X(18)`) is needed to *load*. The
compiler confirmed the instantiations: `native_down_multi_kernel<18, …>` and `launch_down<18>`, expanded from
`STRATA_D_FMTS`/`STRATA_DOWN` at `iq_kernels.cu:4289-4290,6487`.

## The split port (0004/0005) — done the reliable way

Hand-porting was the wrong tool. The published patches are **sequential and cut against `4b9e05a2`**, so they apply
cleanly *there*; the drift only matters when you move them forward. Measured, in order:

| Step | Result |
|---|---|
| `git apply --check 0001` at `4b9e05a2` | **applies** |
| `0002`, `0004`, `0005` at `4b9e05a2` **after** `0001` | all **apply** (they depend on the previous one — testing each in isolation was my earlier mistake) |
| `git rebase --onto 99866a47 4b9e05a2` | 4 commits rebased; **exactly one conflict**, in `STRATA_D_FMTS` |

The single conflict was the interesting one: upstream `0001` adds **`X(18) X(21) X(12)`** to `STRATA_D_FMTS` — the same
entry I had added by hand — plus `kNativeHBytes` 1024→2048, which is also exactly what the static analysis said was
required. Two independent sources agreeing on the same two lines is the strongest confirmation in this build.

Resolution: took the upstream side, because it is a strict superset (IQ3_XXS, IQ3_S **and** Q4_K). Then the remaining
gfx906 edits were re-applied on top (the qwen35 CMake option, the two cuBLAS maps, the two stream-priority maps).

Tree: `~/src/strata-ornith-split-git` (a copy of the git branch, so the build does not dirty the repo).

**Split build result — succeeded:**

```
$ cmake -S . -B build-gfx906 -G Ninja … -DSTRATA_BUILD_QWEN35_GFX906=ON   -> cfg=0
$ cmake --build build-gfx906 -j 12                                        -> build=0, 346 targets, 0 errors
build-gfx906/strata     44 341 808 B   sha256 f58a677abd0c0d2b…
build-gfx906/strata-q36 41 660 000 B
```

Verified with no GPU attached, inside `xxdoman/strata-mi50`: sha read back = ours, `--families` =
`qwen4exp qwen35moe`, **0** missing libs, and the new knobs are compiled in (`STRATA_Q36_SPLIT` ×4,
`STRATA_Q36_LOOKUP` ×3 in `strings`).

Commit chain, auditable end to end:
`99866a47` → 0001 → 0002 → 0004 → 0005 → `gfx906: qwen35 option, cuBLAS and stream-priority maps`.

**Default-off, verified in source:** `q36_engine.cu:87` —
`split_on() { static const bool on = std::getenv("STRATA_Q36_SPLIT") != nullptr && std::atoi(...) != 0; }`
— so with the variable unset the original code path runs with no extra allocation. Related knobs it carries:
`STRATA_Q36_SPLIT_FRAC` (default 0.5, auto-balances the pool's time against the copies' time per token),
`STRATA_Q36_SPLIT_CACHE_MB` (the stage becomes an LRU of `sp_nslots` experts), `STRATA_Q36_SPLIT_CHECK`
(self-check), and `STRATA_Q36_LOOKUP` for prompt-lookup drafting.

This is also why the earlier "draft a port by hand" plan was dropped: git resolved in one commit what would have been
an error-prone manual transcription, and it leaves an auditable commit chain (`4b9e05a2` → 0001 → 0002 → 0004 → 0005 →
99866a47 rebase → gfx906 edits).
