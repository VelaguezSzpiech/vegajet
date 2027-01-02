# Ornith-1.5-122B on this box — ranked setups (2026-11-09)

Box: 1× MI50 32 GB (gfx906, PCIe 3.0, **100 W cap**) + 12-core Zen1 1920X (AVX2, no AVX-512) + 62 GiB DDR4
+ idle RTX 3070 8 GB. Model: zephel01 `Ornith-1.5-122B-IQ3_XXS-B` (51.7 GB, 3.32 bpw, 49 blocks, 256 experts/layer, NextN at
blk.48). Baseline measured here: **17.59 t/s** decode at `--n-cpu-moe 22` (VRAM 31.4/32 GB), GPU load 24–34 %.

Labels: **measured-ours** / **external** (someone else's hardware, named) / **derived** / **inference**.

## The ranking

| # | Setup | Expected here | Evidence | Verdict |
|---|---|---|---|---|
| 1 | **Strata q36 on gfx906 + our two patches + MTP** | the only 40 t/s-class route | external: lapadat 39–41 t/s (**RX 7900 XTX, gfx1100**), Abyss 34–38 t/s at 57–115 K (**R9700 + 8060S**) | **pursue.** Nobody has run the 122B on gfx906 — this would be first |
| 2 | llama.cpp: real MTP + thread count + `--moe-cache-mib` | 17.6 → **~20–25 t/s** | inference from external MTP gains (Strix Halo 1.4×) + the CPU-bound arithmetic | cheap, same binary, do it |
| 3 | `--moe-cache-mib` + SLRU (#29887/#30637) | +30 %–2.5× **if** hit rate clears 75 % | external: gfx1201 11.0→27.6 t/s at 67 % cached | try, but ~2 GB spare VRAM caps the cache |
| 4 | RTX 3070 as a second expert device | +30–40 % on the CPU term | inference; no published mixed-vendor numbers | **open**: CUDA+HIP in one process is dead (shared `ggml-cuda` source), but **HIP+Vulkan** in one process is fine (`-DGGML_HIP=ON -DGGML_VULKAN=ON`, or `GGML_BACKEND_DL` with separate `.so`s), as is cross-process `ggml-rpc-server` |
| 5 | Smaller quant (UD-IQ2_XXS ~42 GB) | −36 % CPU bytes/token | claimed by the file's packer; quality unquantified for Ornith | needs a ~42 GB download + approval |
| 6 | ik_llama.cpp | CPU-side only | README: no ROCm backend | **dead** for the MI50 |
| 7 | KTransformers / SGLang-kt | n/a | AMX/AVX-512 CPU kernels; ROCm only Beta on RDNA3 | **dead**: Zen1 below the floor, no gfx906 |
| 8 | ExLlamaV3 | n/a | CUDA-only | **dead** |
| 9 | REAP pruning, EAGLE-3/DFlash/Medusa | large if artefacts existed | no pruned Ornith GGUF, no Ornith drafter | **dead as drop-in** |

## What makes route 1 credible *and* risky

Credible: the family is already compiled for gfx906 in a shipped binary (`--families` = `qwen4exp qwen35moe`),
the wave64 compatibility layer keeps shuffles at 32 lanes by construction, and decode never touches the two
unmapped cuBLAS entry points (they are dense prompt GEMMs).

Risky, with the specific reason for each:

1. **The shipped binary refuses our file.** `native_expert_supported()` requires `d_qk(d_type) > 0`, and
   `STRATA_D_FMTS` has no `X(18)`, so `d_qk(IQ3_XXS) == 0` → "experts are IQ3_XXS/IQ3_XXS, which the native
   expert kernels do not take". Second refusal: `kNativeHBytes = 1024` vs our FF 1024 needing **1168 B** as a
   Q8_K row. Both fixed by two one-line edits (applied in `~/src/strata-ornith-9986`).
2. **Numerics are unproven.** xxDoman's own words: "token equality not proven". Nobody has published a greedy
   comparison for this path on this card, so a **token gate against llama.cpp must precede every speed number**.
3. **The 40 t/s analogue is on faster silicon.** lapadat's 39–41 t/s is gfx1100 with 2–3× the memory bandwidth
   and no 100 W cap; Abyss is a Radeon AI PRO. Copying their number to an MI50 at 100 W is exactly the mistake
   AGENTS.md tells us to avoid.

## Two numbers that must never be borrowed for this model

| Quoted figure | What it actually is | Source |
|---|---|---|
| **68.0 t/s** "Ornith on the q36 path, MI50" | **Ornith-1.5-35B-A3B** Q4_K_M, **two** gfx906 cards, 225 W, 2 229-token prompt (56.0 at 8.7 K) | `xxDoman docs/engines/0.2.3.md:76-77` |
| **70.2 t/s** MTP sweep on an MI50 | **Ornith-1.0-35B-A3B**, not the 122B | `ORNITH-122B-MI50-REPORT.md` §13 item 5 |

Both are 35B-A3B figures (3 B active) attached to a 122B-A10B question (10 B active). The honest 122B evidence
is: A100 80 GB **64 t/s** (all experts resident), L4 24 GB **7.4–8.1 t/s**, our MI50 **17.59 t/s**.
