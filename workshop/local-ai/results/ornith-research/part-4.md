# Ornith-122B-A10B → ≥40 t/s: alternate engines, quants, expert residency, drafters (Q530–Q539)

Sub-agent `SweepAltRunners` sweep. Primary sources read directly (GitHub README/source/PR HTML, arXiv API). No GPU access, no benchmarks run. All external numbers are labelled with their owner's hardware.

**Q530** `ik_llama.cpp: ROCm build, hybrid CPU/GPU MoE, MTP/NextN, gfx906 notes` — 1 repo README + feature list
- `USED` ROCm is **explicitly unsupported**: README note "Please do not enter issues related to ROCm, Vulkan, Metal, old Nvidia GPUs… they will not get resolved" and "the only fully functional and performant compute backends are CPU (AVX2 or better…) and CUDA (Turing or newer)". No gfx906 path, no HIP target. — https://github.com/ikawrakow/ik_llama.cpp
- `USED` MoE features present: "MoE: dynamic expert cache and on-demand tensor reload" (dynamic MoE expert cache PR #2644); split mode `graph` for graph-parallel multi-GPU. — https://github.com/ikawrakow/ik_llama.cpp/pull/2644
- `USED` Speculative decoding present: "MTP, DFlash and self-speculation"; DFlash arrived with the Laguna XS 2.1 draft (PR #2124). MTP + DFlash are ik_llama features, not a `NextN` flag per se. — https://github.com/ikawrakow/ik_llama.cpp/pull/2124
- `USED` Architecture: `Qwen3.5-MoE` supported (PR #1288, the `qwen35moe` arch that Ornith-1.5-122B-A10B uses) and `Qwen3-Next` (PR #1266); the 122B-A10B (49-layer) config is the same arch but unverified as a shipped target. — https://github.com/ikawrakow/ik_llama.cpp/pull/1288
- `DEAD` for gfx906: no ROCm/HIP backend at all; the only GPU offload is CUDA, so it can only use the NVIDIA card, not the MI50.
- `DERIVED` ik_llama.cpp's value on this box is **CPU-only AVX2** (its faster SOTA quants + MoE cache + MTP/DFlash) or **NVIDIA-only** via the 8 GB second GPU; it cannot drive the MI50.

**Q531** `KTransformers: CPU expert backends (AMX/AVX2/Zen1), ROCm support` — 1 README + 2 docs
- `USED` CPU kernels are AMX + AVX512/AVX2 for INT4/INT8/BF16/FP8. "AMX/AVX Acceleration: Intel AMX and AVX512/AVX2 optimized kernels for INT4/INT8"; the flagship path is AMX (Sapphire Rapids+), AMX 21.3 TFLOPS / 3.9× vs PyTorch native. — https://github.com/kvcache-ai/ktransformers
- `USED` An **AVX2-only CPU backend** for kt-kernel shipped 2026-03-26 ("Support AVX2-only CPU backend for KT-Kernel inference"). Hardware floor: "x86-64 + AVX2 + FMA (Intel Haswell 2013+ / AMD Zen+)". Supported precisions: BF16, FP8, GPTQ_INT4, RAWINT4. GPU requirement in that doc: NVIDIA 24GB+. — https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/AVX2-Tutorial.md
- `USED` ROCm is **Beta**, "tested and developed using EPYC 9274F and AMD Radeon 7900xtx" (RDNA3/gfx1100). A Hygon DCU path lists `PYTORCH_ROCM_ARCH=gfx936`. Known limits: "Marlin operations not supported on ROCm", Q8 linear reduced performance. **No gfx906/Vega mention anywhere.** — https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/ROCm.md
- `DERIVED` Zen1 (original Ryzen/Threadripper 1920X, AVX2+FMA, no AVX512/VNNI/AMX) falls at/below the documented floor ("AMD Zen+"), the AMX path is inapplicable, and the GPU side is CUDA-first with ROCm untested on gfx906 → KTransformers is effectively **DEAD for MI50 + Zen1** as an engine; its only relevance is the AVX2 CPU-kernel idea.

**Q532** `SGLang-kt published t/s for ~100B MoE on non-AVX512 CPUs` — 1 official blog
- `USED` The canonical hybrid number is **DeepSeek-R1-0528 (FP8, 671B MoE)**: 227.85 total / 87.58 output tok/s at 8-way concurrency on **8× NVIDIA L20 + Xeon Gold 6454S** (AMX). Single-GPU+CPU baselines ran on **dual Xeon Platinum 8452Y** (AMX) + A100 40GB / RTX 4080 16GB: prefill up to 20×, decode up to 4× vs CPU-only baselines. — https://lmsys.org/blog/2025-10-22-KTransformers/
- `USED` Hardware requirements for SGLang-kt: "Modern Intel Xeon with AMX (Sapphire Rapids+)" for max CPU throughput, CUDA 12.1+, DDR5 to hold weights. — https://lmsys.org/blog/2025-10-22-KTransformers/
- `DEAD` No published t/s for any ~100B MoE (or any model) on an **AVX2-only, non-AMX/non-AVX512** CPU: the AVX2 backend postdates the blog (Mar 2026 vs Oct 2025) and has no benchmark table, only launch commands.
- `DERIVED` On this box SGLang-kt would be limited to the AVX2 CPU path (untested) with a ROCm GPU path that doesn't exist for gfx906; every published figure is AMX-class Intel server + NVIDIA — not transferable.

**Q533** `ExLlamaV3 / exllamav3 on ROCm: MoE expert offload, published numbers` — 1 README
- `USED` ExLlamaV3 supports **Qwen 3.5 MoE** (`Qwen3_5MoeForConditionalGeneration`) and Qwen 3.5 dense, plus "CPU offloading — allows large MoE models to run with limited GPU resources. AVX2 and AVX512 support." EXL3 quant is QTIP-based; tensor-parallel + expert-parallel. — https://github.com/turboderp-org/exllamav3
- `DEAD` **No ROCm**: install is CUDA-only ("PyTorch CUDA 12.4 or later", `cu124`…`cu132` extras, prebuilt `+cu128` wheels); the extension is a CUDA/Triton build. No HIP flavor, no gfx906. — https://github.com/turboderp-org/exllamav3
- `DEAD` No published t/s for any model on ROCm (it has no ROCm build to measure); no MoE-offload decode numbers quoted in the README itself.
- `DERIVED` ExLlamaV3 is **DEAD for gfx906**; it could only ever run on the 8 GB NVIDIA card (far below the 24GB+ MoE-offload sweet spot), so it contributes nothing to the 40 t/s target.

**Q534** `llama.cpp --moe-cache-mib (PR #29887) and SLRU (#30637)` — 2 merged PRs read in full
- `USED` #29887 (merged 2026-10-07) = port of qvac-fabric MoE cache: host-resident experts get a GPU LRU; only misses are uploaded; small batches only (≤32). Author: ~10% of total expert size is a good cache size; **"anything below a 75% cache hit rate is not helpful on a slow PCIe4 box"**. — https://github.com/ggml-org/llama.cpp/pull/29887
- `USED` Measured (external): Qwen3.8-Flash-Next Q4_0, RTX 4090 25.0→39.4 t/s (1.57×, 72% hit); RTX 5090 30.8→54.5 (1.77×) and 67.8 with `-cmoe` (2.20×, 89% hit) — EPYC 7742, PCIe 4.0 x16. — https://github.com/ggml-org/llama.cpp/pull/29887
- `USED` **HIP-tested** (LeoBorcherding): gfx1201 Radeon AI PRO R9700 32GB, Qwen3.8-Flash-Next IQ1_M, `-cmoe`: 11.0 → 14.5 t/s (1.3×, 33% cached) → 27.6 t/s (2.5×, 67% cached). Author flags the HIP miss-upload goes through pageable mmap (staged per copy) unlike Strata's pinned staging buffer. — https://github.com/ggml-org/llama.cpp/pull/29887
- `USED` #30637 (merged 2026-10-19) replaces LRU with a **50/50 SLRU**, ~1–5% better. Author's later analysis: below ~1× cache size it thrashes (decode bound by RAM/PCIe), LRU beats SLRU while "small", SLRU wins above ~1.4–1.8×; a GLM-5.3-Flash user saw 15→12.5 t/s regression at 4500 MiB (too small). — https://github.com/ggml-org/llama.cpp/pull/30637
- `DERIVED` On this box (PCIe 3.0, ~13 GB/s) the 75%-hit-rate floor is harder to clear with only ~10 GB of spare MI50 VRAM, so `--moe-cache-mib` alone is unlikely to reach 40 t/s; it is the cheap, already-merged knob to try first alongside `--n-cpu-moe`.

**Q535** `llama.cpp #30594 (concurrent CPU+GPU miss compute) and expert prefetch/predictor successors` — 1 open PR + 2 linked PRs
- `USED` #30594 "hybrid MoE expert cache with profile prefilling and zero-upload inference" (OPEN, not merged) is exactly the missing concurrent CPU+GPU miss compute: `--moe-cache-hybrid` keeps hot experts on GPU while the **CPU computes misses from host RAM in parallel**; misses don't wait for PCIe upload. Uses a CUDA mailbox kernel (`mailbox.cu`). — https://github.com/ggml-org/llama.cpp/pull/30594
- `USED` Measured (external, author): RTX 4060 Laptop 8GB, Qwen3.5-35B-A3B Q6_K: 22.5→**37.7 t/s (1.7×)**; L4 + IQ4_XS: 33.5→**45.9 (1.4×)**. "The further the model is beyond the VRAM, the more it gains." Known limitation: hybrid path is **1-token batches only**, so MTP/speculative decode don't benefit yet. — https://github.com/ggml-org/llama.cpp/pull/30594
- `USED` Review blocked it as a too-large multi-backend PR (new public `ggml-mailbox.h`, `GGML_TENSOR_FLAG_NO_SYNC`, audit/telemetry) needing an RFC/split; CUDA mailbox + `NO_SYNC` race caveats flagged. **No HIP path demonstrated.** — https://github.com/ggml-org/llama.cpp/pull/30594
- `USED` Adjacent successor work: #30112 "MoE cache over multiple GPUs" **merged**; #30059 "LLama-wackMall-fusion expert cache" still **open**; #29949 asks for cache decisions/copies inside the compute graph. No merged "predictor/prefetch" yet — the prefetch idea lives only as comments (bjude's lagged-async-copy suggestion on #29887). — https://github.com/ggml-org/llama.cpp/pull/30112
- `DERIVED` #30594 is the single most on-target llama.cpp improvement for this box, but it is **CUDA-only and unmerged** → DEAD until a HIP port lands; if it did, the CPU-computes-misses-in-parallel design is precisely what lifts a PCIe-3.0/weak-CPU split.

**Q536** `GGML_BACKEND_DL / RPC backend: multi-vendor-in-one-process` — local source + 3 upstream docs
- `USED` `GGML_BACKEND_DL` builds backends as `.so` loaded at runtime "to use the same llama.cpp binary on different machines with different GPUs"; requires `BUILD_SHARED_LIBS`. docs/build.md: "it is possible to build and use multiple backends at the same time (e.g. CUDA + Vulkan)" and select with `--device`. — https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- `USED` **CUDA and HIP cannot coexist in one binary**: the HIP backend (`ggml/src/ggml-hip/CMakeLists.txt`) compiles the *same* `../ggml-cuda/*.cu` sources as the CUDA backend with `GGML_USE_HIP` added and (non-DL) `GGML_USE_CUDA` on `ggml`; both register the same backend. `GGML_BACKEND_DL` does not resolve this — it's the same backend source compiled two ways. — https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hip/CMakeLists.txt
- `USED` The supported multi-vendor route is the **RPC backend**: a separate `ggml-rpc-server` process (built with its own vendor, e.g. CUDA) is connected from the main process via `--rpc host:port`; the diagram explicitly mixes CUDA / Metal / CPU across hosts. Still "proof-of-concept, fragile and insecure", TCP/RDMA transport. — https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md
- `DERIVED` To add the 8 GB NVIDIA GPU as an expert device beside the MI50: run a CUDA `ggml-rpc-server` on the NVIDIA card and attach it to a HIP llama.cpp via `--rpc` (cross-process, loopback). In-one-process mixed AMD+NVIDIA is **not supported** (same-backend symbol collision). Published mixed-vendor decode numbers: none found — DEAD as a measured path, LEAD as a build recipe.

**Q537** `CPU matvec kernels IQ3_XXS/IQ3_S/IQ2 on Zen1 (AVX2, no AVX512/VNNI); repack; fastest quant per byte` — local repack source + docs
- `USED` llama.cpp CPU repack (`--repack`, default on unless `--no-extra-bufts`; `--numa distribute|isolate|numactl`; `--cpu-mask/-C`, `--cpu-mask-batch/-Cb`) repacks weights to row-interleaved blocks for faster GEMV/GEMM. — https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp
- `USED` Repacked kernel set (`ggml/src/ggml-cpu/repack.h`): **q1_0, q4_0 (4x4/4x8/8x8), q8_0 (4x4/4x8), q2_K/q4_K/q5_K/q6_K (8x4/8x8), q8_K (4x4), iq4_nl, mxfp4**. There are **no repacked kernels for IQ3_XXS / IQ3_S / IQ2_XXS / IQ2_S** — those stay on the slower scalar/lookup-table `ggml_vec_dot` paths. — https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.h
- `USED` The x86 repack kernels use AVX2 `_mm256_maddubs_epi16`; VNNI (`_mm256_dpbusd_epi32` via `__AVXVNNI__`/`__AVX512VNNI__`) is opt-in and absent on Zen1, so Zen1 takes the maddubs fallback (slower than VNNI but functional). — https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/repack.cpp
- `USED` ik_llama's fast IQK quants are AVX-512-only (`HAVE_FANCY_SIMD`); without those flags a vanilla build "silently falls back to the AVX2 path"; its trellis `IQ1_KT/IQ2_KT/IQ3_KT/IQ4_KT` keep "CPU performance reasonable" via an integer trellis. — https://github.com/ikawrakow/ik_llama.cpp
- `DERIVED` On Zen1 the **fastest bytes-per-second** are the AVX2-repacked Q4_0 / Q4_K / Q8_0 dot-product kernels; IQ3_XXS/IQ3_S/IQ2 trade speed for density and get *no* repack benefit. Since decode here is CPU-compute-bound (≈12.6 GB/s, Q402), switching IQ3_XXS→Q4_0 cuts bytes/token ~36% (Q4_0 ≈4.5 bpw vs 3.3) but raises per-byte throughput — net effect is ambiguous and must be measured; IQ quants are not the fastest *per byte*, only the smallest.

**Q538** `Smaller/better quants of Qwen3.5-122B-A10B and REAP-style expert pruning` — arXiv API + ik_llama README + prior log
- `USED` Smaller quants of the family exist: prior sweep logged `UD-IQ2_XXS` ≈42 GB (lapadat's file, Q404) and `IQ3_XXS/IQ3_S/Q2_K_XL` variants; ik_llama adds 2-bit/ternary options for MoE (`Q2_0` PR #2659/#2785, `PQ2_0`/`PTQ1_0` Prism ternary PR #2550, `IQ1_KT/IQ2_KT` trellis). — https://github.com/ikawrakow/ik_llama.cpp/pull/2659
- `USED` REAP = **Router-weighted Expert Activation Pruning**, a training-free MoE expert-pruning method; named and built on in REAM (2026-04) and applied at 25%/50% expert removal in a 2026-11 study (four MoE models, Lithuanian vs English calibration). — https://arxiv.org/abs/2604.04356 and https://arxiv.org/abs/2611.07654
- `USED` Broader pruning/compression literature for SMoE: "Not All Experts are Equal" (2024-05), SHAPE, HOPE, RAZOR, OptEP, AIMER, Generic TB-Coverage — all training-free expert removal, none validated on Qwen3.5-122B-A10B. — https://arxiv.org/abs/2402.14800
- `DEAD` **No published expert-pruned Ornith/Qwen3.5-122B-A10B checkpoint or GGUF** exists; REAP-style pruning is a research recipe requiring a re-quantization/calibration pass, not a drop-in lever.
- `DERIVED` A pruned-then-re-quantized 122B-A10B would cut CPU expert bytes and directly raise decode, but is unmeasured and requires building+validating a new GGUF (out of scope, needs user approval) — a LEAD, not a lever we can pull today.

**Q539** `EAGLE / DFlash / Medusa drafters for qwen35moe usable with llama.cpp or Strata` — local speculative.cpp + ik_llama README
- `USED` llama.cpp `--spec-type` set (local `common/speculative.cpp`): `none, draft-simple, draft-eagle3, draft-mtp, draft-dflash, draft-dspark, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache`. **EAGLE-3, MTP, DFlash and DSpark are all present; Medusa is absent** (removed). — https://github.com/ggml-org/llama.cpp/blob/master/common/speculative.cpp
- `USED` MTP for `qwen35moe`/`qwen35moe` is merged (PR #22673) and Ornith's GGUF exposes `qwen35moe.nextn_predict_layers=1`, block 48 (prior Q403) — so `--spec-type draft-mtp` is the one drafter that works for Ornith out of the box. — https://github.com/ggml-org/llama.cpp/pull/22673
- `USED` DFlash + DSpark + EAGLE-3 need a **model-specific drafter head / draft model** that Ornith-1.5-122B does not ship; ik_llama's DFlash/MTP are CUDA/CPU-only (no ROCm). — https://github.com/ikawrakow/ik_llama.cpp/pull/2124
- `USED` Prior sweep measured MTP gains elsewhere: Strix Halo 19.14→26.86 t/s (1.4×); offloaded MTP weak on a 5090 (45.2→37.8, a regression). — https://github.com/ggml-org/llama.cpp/pull/22673
- `DERIVED` MTP is the only viable drafter today (already merged, already in the sweep's untested flag set); EAGLE-3/DFlash/Medusa are DEAD for Ornith until someone ships a matching drafter, and on this compute-bound CPU verify-batches cost linearly in tokens so the ceiling is ≤1.4× (Q403).

## Summary

1. **#30594 hybrid (CPU computes misses in parallel)** — the highest-ceiling llama.cpp change for this box (1.4–1.7× measured on RTX 4060-Laptop/L4), but CUDA-only and still **unmerged**; DEAD until a HIP port lands.
2. **Strata gfx906 route (peer SweepStrataForks) + MTP** — the only measured path near 40 t/s on this CPU class (34–41 t/s external), unchanged from Q404.
3. **`--moe-cache-mib` + SLRU** — merged and HIP-tested (gfx1201 11→27.6 t/s at 67% cached) but the 75%-hit floor is hard on PCIe 3.0 + ~10 GB spare VRAM; cheap to try, unlikely to reach 40 alone.
4. **`--n-cpu-moe`/`-t`/`--cpu-mask`/NUMA tuning + correct `--spec-type draft-mtp`** — free, expected 17.6→~20–25 t/s (Q404).

Definitively ruled out for gfx906: **ik_llama.cpp** (no ROCm backend), **KTransformers / SGLang-kt** (AMX/AVX512 CPU + ROCm only Beta on RDNA3, no gfx906), **ExLlamaV3** (CUDA-only), **in-one-process AMD+NVIDIA** (CUDA/HIP share one backend source). REAP pruning and EAGLE-3/DFlash/Medusa are research-only, no Ornith artifact.

## Ranked levers (this box: MI50 32GB gfx906 + 12c Zen1 AVX2 + 62GB RAM + 100W)

| Lever | Expected decode effect on this box | Evidence quality | gfx906 verdict |
|---|---|---|---|
| Strata gfx906 port (peer scope) + MTP | 17.6 → ~34–41 t/s (the only 40 t/s-class path) | measured external (lapadat 4c 39–41; Abyss 34–38) | compatible (partial port exists, 35B-only) |
| #30594 hybrid CPU+GPU miss compute | +40–70% if it worked | measured external (RTX 4060-L/ L4) | **dead today** — CUDA-only, unmerged |
| `--moe-cache-mib` + SLRU (#29887/#30637) | +30%–2.5× but 75%-hit floor hard on PCIe3 | measured external (gfx1201, 4090/5090) | compatible (HIP-tested) |
| `-t`/`--cpu-mask`/NUMA + `--n-cpu-moe` + MTP | 17.6 → ~20–25 t/s | inference + external MTP (Strix Halo 1.4×) | compatible |
| Smaller quant (UD-IQ2_XXS 42GB) | ~−36% CPU bytes/token, quality unquantified | claimed (lapadat file) | compatible |
| ik_llama.cpp (CPU-AVX2 or NVIDIA-only) | CPU faster quants; no MI50 offload | claimed (README) | **dead** — no ROCm |
| KTransformers / SGLang-kt | n/a (AMX/AVX512 + NVIDIA/ROCm-RDNA3 only) | measured external (AMX Xeon) | **dead** — no gfx906, Zen1 below floor |
| ExLlamaV3 (MoE CPU offload) | n/a | claimed (README) | **dead** — CUDA-only |
| 2nd NVIDIA GPU via RPC (`ggml-rpc-server`) | +30–40% on CPU term (Q404) | inference (no published mixed numbers) | compatible only cross-process |
| REAP expert pruning of Ornith | large if re-quantized pruned GGUF existed | claimed (arXiv, other MoEs) | **dead as drop-in** — no artifact |
| EAGLE-3 / DFlash / Medusa | MTP ≤1.4×; others need missing drafters | claimed/external | MTP yes; EAGLE/DFlash/Medusa **dead** (no Ornith drafter) |
