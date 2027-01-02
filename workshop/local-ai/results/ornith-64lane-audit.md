# 64-lane (wave64) audit — `src/qwen35`, upstream v0.2.9

Static analysis, no GPU. Tree: `Niko1221/Strata` tag `v0.2.9` (cloned to `~/src/strata-ornith-src`).
Files: `src/qwen35/q36_engine.cu`, `src/qwen35/q36_kernels.cuh`.

> **Correction (2026-11-09, after peer review).** The first version of this document called five
> `__shfl_xor_sync` sites in `q36_engine.cu` "unsafe, missing the width argument". **That was wrong.** The
> gfx906 compat layer supplies the missing width: `include/strata/platform/hip_compat/strata_hip.h:195-211` (the effective one)
> maps the no-argument form to `STRATA_SHFL_W_DEFAULT(...) 32`, and
> `include/strata/hip_compat/intrinsics.hpp:116` declares `int width = 32`. The xor offsets are `16…1`, which
> never cross a 32-lane boundary even at width 64. Adding `, 32` is harmless documentation, **not a fix**, and
> it is not needed. Nothing in the shuffle surface is a porting defect.

## Headline

**No warp-width defect was found.** `warpSize` appears 0 times in either file, `__ballot` 0, `__activemask` 0.
Reductions are 32-lane by construction, and the compat layer keeps them 32-lane on wave64 automatically.

**The real blocker for *our* file is a different one: expert tensor format.** See "Format support" below — that,
not lane arithmetic, is what decides whether the model loads.

## Site table

| # | File:line | Construct | Verdict |
|---|---|---|---|
| 1 | `q36_engine.cu:195` | `__shfl_xor_sync(0xffffffffu, acc, m)` no width | **safe** — compat default is 32; offsets 16…1 stay inside 32 lanes |
| 2 | `q36_engine.cu:221` | same | **safe**, same reason |
| 3 | `q36_engine.cu:655` | same (`sq`) | **safe** |
| 4 | `q36_engine.cu:726` | same (`sq_part`) | **safe** |
| 5 | `q36_engine.cu:820` | same (`sq`) | **safe** |
| 6 | `q36_kernels.cuh:27,32,349,350` | explicit `, 32` | **safe** — explicit form, identical on both vendors |

### Lane arithmetic — domain-dependent, not hardware-dependent

| Site | Construct | Verdict |
|---|---|---|
| `q36_engine.cu:183,211` | `warp = threadIdx.x/32; lane = threadIdx.x%32` | **safe.** A *logical* 32-thread group. On wave64 two logical groups share a wave; each still writes its own `part[]` slot |
| `q36_engine.cu:656,727,821` | `if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = …` | **safe**, same reason |
| `q36_kernels.cuh:139,173` | `warp = threadIdx.x>>5, lane = threadIdx.x&31` | **safe** |
| `q36_kernels.cuh:218,262` | `q8_store(…, threadIdx.x & 31)` | **launch-geometry question, not a lane question.** Needs a multiple of 32 threads per row; prove with `tools/qwen35/parity.py`, do not assume |
| `q36_kernels.cuh:353` | `if ((expert & 31) == lane)` | **safe** — both sides < 32 |

## The cuBLAS surface (what the compat layer must map)

Five symbols, one file, one handle:

| Symbol | Sites | hipBLAS equivalent | Note |
|---|---|---|---|
| `cublasCreate`, `cublasSetStream` | `q36_engine.cu:1364` | `hipblasCreate`, `hipblasSetStream` | handle only |
| `cublasSgemm` | `q36_engine.cu:1688` (line drift: 1556 in the older tag) | `hipblasSgemm` | `CUBLAS_OP_T/N` → `HIPBLAS_OP_T/N` |
| `cublasGemmStridedBatchedEx` | `q36_engine.cu:1962, 1976` | `hipblasGemmStridedBatchedEx` | `CUDA_R_16F` → `HIPBLAS_R_16F`; the `Ex` surface differs, so it must be tolerated, not merely renamed |
| status enum | `:1364`, `:1556` | `HIPBLAS_STATUS_SUCCESS` | — |

Both GEMMs are **dense prompt** work; decode never touches them (experts go through MMVQ/MMQ). That is why the
rocBLAS/hipBLAS shim affects prefill and not decode — a distinction worth keeping when reading any speed claim.

## Format support — the actual gate for this model

Facts about our file (`Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf`, read with `llama.cpp/gguf-py`):

| Property | Value |
|---|---|
| `general.architecture` | `qwen35moe` |
| `block_count` | **49** |
| `nextn_predict_layers` | **1** (the MTP block sits at `blk.48`) |
| `expert_feed_forward_length` | **1024** |
| `expert_used_count` | 8 |
| tensors | 517 |
| `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps` (all layers) | **IQ3_XXS / IQ3_XXS / IQ3_XXS** |
| dense | `attn_qkv`, `attn_gate`, `*_shexp`, `ssm_*` = Q8_0; norms = F32 |

Against the engine: `grep -rn 'IQ3\|kNativeHBytes' src/qwen35/` in **v0.2.9 returns nothing**, and
`q36_engine.cu:5` describes its own weight handling as "dense Q8_0 / K-quant matrices in their blocks (native
MMVQ)". IQ3_XXS experts are therefore **not in the v0.2.9 q36 path's documented set**, which is exactly why
kirinriki's note needs `STRATA_D_FMTS` entries for IQ3_XXS/IQ3_S/Q4_K plus `kNativeHBytes` 1024→2048 (FF 1024
needs 1168 B as Q8_K against 1024 B of scratch).

**Consequence:** whether the *shipped* 0.1.55 binary (engine commit `99866a47`, later than the tag) already
carries those formats is a separate, checkable question and is recorded in the results docs. If it does not, the
kirinriki change is mandatory in E2 and the correctness gate must run on the patched build, not the image.

## What this audit does not prove

- **Numerics.** Lane-correct code can still diverge through fp16/bf16 rounding, `fma` contraction, or fast-math
  (dropped on gfx906 at `CMakeLists.txt:646`). Only a greedy token-equality test settles it.
- **`q8_store` stride** under wave64 launch geometry — parity harness, not reading.
- **Anything about the `qwen4exp` pack path** — different engine.

## Addendum — is `X(18)` in `STRATA_D_FMTS` sufficient, or does it need a kernel?

Checked statically in `src/kernels/cuda/iq_kernels.cu` at engine commit `99866a47`. IQ3_XXS is **already fully
implemented as a kernel type**; only the down whitelist lacked the entry:

| Component | Location | Present for 18? |
|---|---|---|
| `Fmt<18>` with `qk / ipb / step` and a `dot()` | `:796-797` | **yes** |
| `Split<18>` (prompt split path) | `:1037` | **yes** |
| `dq_iq3_xxs` dequantiser + `case 18` dispatch | `:2968`, `:3299` | **yes** |
| `NibLoad<18>`, `NibBlk<18>`, the `TG == 18` staging branch | `:4646`, `:4989`, `:5141` | **yes** |
| `iq_row_bytes` case | `:5312` | **yes** |
| `is_iq(18)` | `:3362` | **yes** |
| `d_qk(18)` | `:3378-3384` over `STRATA_D_FMTS` | **NO** — the only gap |

So the change is a one-token whitelist addition that instantiates template code already written and used on the
gate/up path. The build log must still confirm the instantiation compiled (see the build report), and the greedy
gate must still confirm numerics — but this is not a stub, and it is not new kernel work.

Complementary dimensions for the same reason: `kNativeHBytes` is a *buffer size* (`1024` → `2048`), not a
format; the CPU pool's arithmetic for IQ3_XXS exists already (that is why the model's i-quants run at all).
