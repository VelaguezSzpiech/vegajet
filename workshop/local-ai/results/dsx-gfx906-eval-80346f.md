# dsx (lxe/dsx) on gfx906: build evaluation (2026-11-12, session 80346f)

Status: **REFERENCE**. Compile-only: no GPU work, no kernel launches, no model loads. Clone and build were
user-approved ("[quote removed]").

- Source: https://github.com/lxe/dsx, commit `60e9870b74509825f2f8de088306d82260f0fd87` (2026-11-03), MIT.
  Cloned to `~/src/dsx`.
- Build: container `strata-gfx906-builder:latest` (ROCm 7.2.1, hipcc / clang 22), with the host Rust 1.99.1
  toolchain mounted read-only. The cargo build ran capped at 3 GB RAM and `-j 4`, not `-j 6`, because the
  host had only 2.4 GB free next to a peer's 44 GB `strata-host`.
- Logs: `~/src/dsx/build-gfx906.log` (cargo) and `~/src/dsx/build-gfx906-kernels.log` (bare hipcc).
- Patch: `~/src/dsx/gfx906-80346f.patch`.

## Verdict: **BLOCKED** for gfx906. Not worth porting as an engine. Mine it for parts.

dsx contains two unrelated runners. Neither fits our box:

| Runner | What it is | Why it does not run here |
|---|---|---|
| `amd/` (dsx-amd, HIP) | One MI325X, the **whole model in one device's HBM** (271.6 GB, `FINDINGS-AMD.md` §2). Own MXFP4 + 3-bit-codebook export, FP8 dense weights | gfx942-only math in every weight kernel. It drives a single device (`amd/src/hip.rs:126` `hipSetDevice(0)`) and has no RAM/CPU expert tier. It cannot read the ISTA Coder GGUF |
| `nvidia/` (dsx, CUDA) | 2× 3090 + CPU experts in RAM. **This is the architecture we would want** | CUDA-only (cudarc driver API, cuBLAS, `mma.sync`, `cp.async`, warp-32 masks). It cannot drive HIP devices, so no 3070+MI50 mix. It also cannot load our Coder pack (IQ1_M, 192 experts) |

### Build result (measured, this machine, compile-only)

1. **gfx942 build: OK.** The host code compiles and links against ROCm 7.2.1 `libamdhip64` and `libhipblas`.
   Built `target-gfx906/debug/dsx-amd`, which carries gfx942 kernels, so it is useless on MI50s; it was not run.
2. **gfx906 build: FAILS** in `amd/build.rs:27` (kernel compile). The first hard error:
   `kernels/dsxa.hip:1385: '__builtin_amdgcn_cvt_pk_fp8_f32' needs target feature fp8-conversion-insts`.
3. **Diagnostic build with stubs: OK.** I replaced the five gfx940+ builtins with wrong-result stubs
   (`~/src/dsx/gfx906-diagnostic-stub-80346f.h`, force-included, **not** a fix). With them, `dsxa.hip` compiles
   cleanly for gfx906 (630 KB hsaco).

**So the only compile blockers are those five builtins.** Wave64 reductions (DPP `row_mirror`/`half_mirror` +
`__shfl_xor` 16/32, `common.h:45-70`), `v_perm` (`common.h:18`), agent-scope atomics and LDS sizes all compile
for gfx906. The code is wave64-native, written for CDNA, so there are no wave32 masks to fix.

### Blocker list (file:line)

| # | Blocker | Where | Size of fix |
|---|---|---|---|
| B1 | FP8 MFMA `mfma_f32_16x16x32_fp8_fp8` | `amd/kernels/common.h:14`. Used by every decode GEMV wave: `gemv.h:41,88,149,280,324,401` (`wave_fp8`, `wave_mxfp4`, `wave_cb`, `wave_x1`, `wave_fp8g`, `wave_x1g`); prefill `prefill.h:103,184` (`mm`), `prefill.h:839` (`mm2`); verify `verify.h:48-815` | **Rewrite** of all weight kernels as dot4/FMA GEMVs. Emulating MFMA across lanes would compile but be far below bandwidth. Not trivial |
| B2 | BF16 MFMA `mfma_f32_16x16x16bf16_1k` | `common.h:16`. Used at `gemv.h:196,448`; attention `prefill.h:987-1047` (`attn_core`); indexer `prefill.h:438`, `batch.h:160`, `dsxa.hip:1006` (`idx_score`) | Same: rewrite |
| B3 | FP8 conversions `cvt_pk_fp8_f32`, `cvt_f32_fp8`, `cvt_pk_f32_fp8` (FNUZ e4m3) | `common.h:31-39`, `dsxa.hip:782-783,839-843,1385,1437` | Small: a software e4m3 encode/decode (Strata's `ds4_numerics.cuh:18-61` already has one, per `dsv41-gfx906-port-audit-80346f.md` row 11) |
| B4 | Weights in FP8/MXFP4/3-bit codebook, packed for MFMA tiles; own export only | `amd/src/load.rs:57,161`, `amd/src/export.rs`, `amd/src/ck.rs:11` | Format redesign |
| B5 | Single GPU, everything in HBM; ensures free HBM for drafts | `hip.rs:126`; `main.rs:620`; README "Requirements" (`amd/README.md:120`) | Multi-GPU layer split plus a host tier: an architecture change |
| B6 | Coder pack's IQ1_M (ggml type 29; about half the expert tensors, port audit §"tensor types") is unknown to the shared GGUF reader | `core/src/gguf.rs:101-120` (`_ => bail!("unsupported ggml type")`); no IQ1_M kernel anywhere (grep) | Add type + CPU/GPU dot (S) |
| B7 | Router top-k hard-wired to 384 experts in the CUDA runner; the Coder has 192 | `nvidia/src/kernels/dsx.cu:847` | Small, but only matters if the CUDA runner is used |
| B8 | NVIDIA runner is CUDA-only: `cudarc` (`nvidia/Cargo.toml`), `cuStreamWaitValue32` ×5, `cuMemHostRegister` ×3, cuBLAS GemmEx/StridedBatched, `mma.sync` int8/bf16, `ldmatrix`, `cp.async`, 99× `0xffffffff` warp masks, 32× `__shfl_xor_sync` (`nvidia/src/kernels/*.cu*`, `handoff.rs`, `gpu.rs`) | — | Full hipify of ~20 K lines plus cudarc→HIP bindings, then a wave64 rework of the warp-32 kernels: weeks (L) |

Formats the shared reader does accept (`core/src/gguf.rs:58-90`): IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ3_XXS, Q2_K, Q3_K,
Q5_K, Q6_K, Q8_0, IQ4_NL, BF16, PTQ1_0, T16. The CUDA runner has GPU and CPU expert paths for IQ2_XXS, IQ1_S,
IQ2_XS, IQ2_S, Q2_K, IQ3_XXS and T16 (`nvidia/src/experts.rs:138-141,240,314`), plus Q5_K dense
(`nvidia/src/gpumodel.rs:35,350`). Only IQ1_M blocks the Coder pack on the reader side.

Other facts:
- **DSpark exists only in the HIP runner** (`amd/src/dspark.rs:1-7`). The CUDA runner's "spec" is prompt-lookup
  drafting (`nvidia/src/spec.rs:1-4`). "DSpark on the 3070" therefore has no ready code in dsx.
- **Mixing a CUDA 3070 with HIP MI50s: no.** The two runners are separate binaries with separate model formats.

## What is worth porting INTO Strata's dsv41 instead (all MIT)

| Item | Source (file:line) | Why for us |
|---|---|---|
| Whole-token HIP graph capture; per-shape verify/batch graph caches | `amd/src/decode.rs:1631` (`capture`), `1184-1189,1432` (`record*`), `341-361` (graph maps); `amd/src/hip.rs:339-350` | Engine technique #3 (launch overhead 3–6 ms/token, INFERENCE). The API calls are gfx906-agnostic |
| Shared k-split rule: about 2048 waves per GEMV launch | `amd/src/decode.rs:94-95,1023`; rationale in `FINDINGS-AMD.md` §5 (8192→2048 waves: 107→114 t/s, EXTERNAL MI325X) | Retune for 60 CUs; a cheap knob |
| Cross-block hand-off without fences: relaxed agent-scope atomics | `amd/kernels/common.h:98-107`; per-block fence cost 80 µs vs 2.2 µs (`FINDINGS-AMD.md` §1, EXTERNAL) | Compiles on gfx906 (diagnostic build) |
| Wave64 DPP reductions | `amd/kernels/common.h:45-70` | Drop-in for gfx906 (verified to compile) |
| Histogram top-k (4096 bins + block suffix scan) for the CSA2 indexer | `amd/kernels/dsxa.hip:1038-1061` (`topk_hist`, `topk_scan`); 150→7 µs per query block (`FINDINGS-AMD.md` §5, EXTERNAL) | Engine technique #9. MFMA-free, so it ports directly |
| CPU-expert hand-off: GPU writes ids and input to mapped host memory and raises a flag; CPU worker computes and flags back; aux GPUs `StreamWaitValue32` on the same flag | `nvidia/src/handoff.rs:1-60,181` (`CpuWorker::spawn`); `DESIGN.md` "Decode" (~6 µs round trip, EXTERNAL) | Engine technique #6 (the 6–7 GB cold tail). `hipStreamWaitValue32` exists in HIP; whether it works on gfx906 is **UNVERIFIED** |
| `--defer-rank`: cold CPU experts land one layer late | `nvidia/src/handoff.rs:61,103` | Engine technique #13. Changes the math; needs a KL gate |
| AVX2/FMA CPU dot kernels for IQ2_XXS / IQ2_XS / IQ1_S with runtime ISA dispatch | `nvidia/src/cpu/qdot.rs:323-326` (AVX2 base; VNNI optional) | The 1920X (Zen 1) has AVX2 but no VNNI, so the base path applies. Speed on the 1920X is **UNVERIFIED** |
| Engram persistent gather threads + `madvise(WILLNEED)` prefetch at token start | `nvidia/src/engram_gather.rs:1-20,138-160,189` | Engine technique #7 (dsx: 6.2→0.6 ms/token, EXTERNAL Q1222) |
| Adaptive expert cache with decayed usage, bounded host arena | `nvidia/src/hostcache.rs:1-30`, `handoff.rs:170` (`decay`); `DESIGN.md` "Decode" | Only if a RAM tail exists. It **lost** on a 5090 rig (Q1222), so A/B it |
| GPU DSpark: draft layers through the prompt path, a 6-position verify, commit of the accepted prefix | `amd/src/dspark.rs:1-12`; verify GEMVs `amd/kernels/verify.h` (MFMA, B1) | Design reference for DSpark; the kernels need B1 rewrites |
| **CPU reference model + DSpark reference** (correctness oracle) | `core/src/model.rs` (`matvec` :336, `hc_*_pub` :843-913, `fp8_e4m3_to_f32` :1276); `core/src/dspark.rs` | Gate Strata's dsv41 gfx906 outputs layer by layer. Needs B6 (IQ1_M) before it can read the Coder pack |

## Next concrete step

Do not pursue dsx as our engine. Keep the Strata dsv41 route (`dsv41-gfx906-port-audit-80346f.md`). Next CPU-only,
no-GPU step:
1. Add IQ1_M (type 29) to `core/src/gguf.rs` and `core/src/formats.rs`, using the `iq1s_grid` already in
   `core/src/iqgrid.rs:102`.
2. Teach the CPU reference that the expert count is 192 (it reads `expert_count` from the GGUF,
   `core/src/model.rs:167`; check that nothing else assumes 384).
3. Run dsx's CPU reference on the Coder IQ2_XXS pack for a few tokens to get golden per-layer activations for the
   Strata gfx906 bring-up.

That needs RAM headroom: the Coder pack is 66 GB on a 62 GiB box, so the reference reads mmap'd experts from NVMe
(slow but fine for a few tokens). Wait until the peer's 44 GB `strata-host` is gone.

In parallel, lift the graph capture, the 2048-wave k-split and the histogram top-k into Strata's HIP path.
