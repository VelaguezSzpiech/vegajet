# Model picks for 2× MI50 — 2026-11-12, 80346f

Research only. Hardware and free space are the user's supplied current inventory; no model downloads, loads or benchmarks performed. Q-ids refer to `results/research-log-mi50.md`. **E = external report; I = inference; LEAD = unverified on this machine.** Artifact bytes/hashes below are external publisher metadata, not local verification. GB is decimal, GiB binary. Rankings prioritize long-context coding plus attainable speed, rather than benchmark score alone.

## Recommended pick

**Keep ISTA Flash-Next Coder IQ1_M on Strata `qwen4exp` as the first choice.** It has the closest evidence to the requested speed: E, another rig with **2× MI50 16 GB, Xeon E5-2666 v3, 32 GB DDR4, 85 W/card** achieved **50.1 t/s at 4K, 47.8 at 32K, 45.7 at 128K**, median of three, populated fresh prompts, with MTP and layer splitting (Q620). The larger cards buy residency headroom, not an automatic doubling of decode. Existing local legacy observations corroborate feasibility, but are not new standardized measurements (START-HERE §6).

**DeepSeek-V4.1-Flash-1017 is worth retaining as a quality experiment, not promising as a 40–50 t/s deployment.** Its pruned Coder fits this disk; the unpruned ISTA ladder does not. Public fast gfx906 support remains the central blocker (Q301, Q409, Q412–Q414).

## Ranked top four

All speed ranges below are **I / LEAD**, single-stream decode on the supplied pair, not measured results or guarantees. Methods follow below. Each model individually fits the supplied **217 GB** budget; these are alternatives, not a combined download plan.

| Rank | Exact choice | Download bytes | 4K decode t/s | ~64K populated decode t/s | Decision |
|---|---|---:|---:|---:|---|
| 1 | ISTA Qwen3.8-Flash-Next GSQ-RCO **Coder IQ1_M** | 58,408,584,928 | 40–50 | 38–48 | Best evidence for target; Strata gfx906 already established (Q227, Q620) |
| 2 | AtomicChat **Ornith-1.5-122B AD-IQ3_XXS-IQ2_S** | 47,643,074,624 | 25–40 | 20–35 | Quality-focused alternative; fully resident pair replaces CPU expert offload (Q410, Q411) |
| 3 | Unsloth **Qwen3-Coder-30B-A3B-Instruct Q4_K_M** | 18,556,689,568 | 45–65 | 30–45 | Simple fast fallback; can use one card, with second available for another worker (Q272) |
| 4 | ISTA **DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder IQ2_XXS** | 182,718,858,272 | 15–30 | 12–28 | Experimental; ranges assume a working optimized gfx906 engine, not stock performance (Q409, Q413) |

### 1. Flash-Next Coder: fastest defensible main agent

**Placement/engine:** main shard split over MI50s; n-gram shard in host RAM or row-cached from NVMe. Native Strata packs contain **25,146,163,200 B** of expert data; reserve space for the pack in addition to the GGUFs. A full extra main-shard-sized copy still keeps the total below **89 GB** (I upper planning allowance, Q227). Host table **26.82 GiB** fits the supplied host budget. Strata 0.2.12 `qwen4exp` is established locally; the dual-card configuration is externally demonstrated. llama.cpp HIP/Vulkan can load the family but does not inherit Strata's speed. No new port required for the established Strata family (Q227, Q620; GOLDEN G-EN-05).

**Quality:** E, publisher evaluation at xhigh effort: **79.20 SWE-bench Verified / 87.43 LiveCodeBench v6**, versus **82.80 / 87.43** base. This supersedes the old “91% / 99% retained” claim. Pruning sacrifices broader capabilities; long agent trajectories on this exact quant remain unvalidated here (Q227).

**Speed math:** layer split executes cards sequentially, so use effective bandwidth near one card, not their sum. At the supplied peak **1,000 GB/s**, an assumed **3 GB/token** active stream gives a bandwidth-only ceiling **333 t/s**; observed **50.1 t/s = 19.96 ms/token**, leaving roughly **17 ms** for non-streaming costs at that ideal bandwidth. That assumed traffic is only an illustration, not profiling. Practical prediction instead discounts Q620 by up to **20%** for topology/build/workload differences: **50.1×0.8 ≈40**, and brackets 64K between the external 32K/128K observations with the same allowance. No linear two-card speedup claimed (I, Q620, Q629).

**Risks:** MTP acceptance, packing/version compatibility, recurrent-state cache behavior and prefix invalidations. Cold long-context prefill is not included in decode t/s. Two separate workers can improve throughput but not one agent's decode rate (Q227, Q620; community corpus §§91–95).

### 2. Ornith-122B: prioritize coding quality

**Placement/engine:** **44.37 GiB** weights (I: bytes/2^30) entirely across the pair, leaving roughly **19.6 GiB** raw for cache/workspace. No Engram table or host expert store needed. Exact 64K allocation still needs validation. llama.cpp HIP is established for `qwen35moe`; Vulkan is an available backend, not a speed equivalence. Local Strata q36 trees compile but are ungated; stock gfx906 Strata excludes this family. Do not present the patched engine as proven (Q410; GOLDEN G-EN-02/03, G-NO-03).

**Quality:** E, Ornith vendor table: **84.5 SWE-bench Verified / 76.9 Pro / 81.2 Terminal-Bench 2.1**. The compared Flash-Next Pro score differs across harnesses; no independent reproduction was found. AtomicChat reports quant KL **0.130**, top-1 **86.05%**, not a quantized SWE-bench result (Q292–Q297, Q410). Thus strong quality candidate, with substantial evaluation uncertainty.

**Speed math:** I, **10B active × approximately 3 bpw / 8 ≈3.75 GB/token**; at **700 GB/s effective serial bandwidth** (external profiling anchor Q616), ideal weight time **5.4 ms**, ceiling **187 t/s**. Realistic assumed total **25–40 ms/token** gives **25–40 t/s**; adding **4–10 ms** of depth costs gives roughly **20–35 t/s**. These overhead assumptions are LEAD, not measured. Removing CPU offload should help versus the existing local baseline, but cannot establish the magnitude (Q410–Q411). Target speed requires new evidence, especially for Strata/MTP.

### 3. Qwen3-Coder-30B: fast, straightforward fallback

**Placement/engine:** fit weights on one MI50; optionally layer split for cache capacity. llama.cpp HIP or Vulkan supports `qwen3_moe`; D=128 matches the specialized gfx906 fork's attention restriction (Q603). No Strata-family or vLLM-gfx906 validation established for this exact artifact. The [official model card](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) describes coding/tool training and native long context; its linked [evaluation post](https://qwenlm.github.io/blog/qwen3-coder/) is publisher evidence, not a quantized or independent agentic comparison. **LEAD:** exact Q4_K_M long-trajectory quality relative to the other picks; no comparable score verified in this pass.

**Memory/math:** I from [official config](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/raw/main/config.json): FP16 KV at 64K = **48 layers × 4 KV heads × 128 × 2 K/V × 2 bytes × 65,536 = 6 GiB**. Quantized KV is smaller. Weights **17.28 GiB** plus KV fit one card before workspace. Extra KV scanned between 4K and 64K is **5.625 GiB**, ideally **8.6 ms** at **700 GB/s**. Q272's E single-MI50 Q4_K_M report is **66.1 t/s** (short-context depth not established). Starting from **15.1 ms/token**, plus that ideal KV scan gives **42 t/s**; allow inefficiency for **30–45 t/s** at depth. Short range discounts that external result to **45–65**. Pair splitting buys capacity, not twice the speed. Power and kernel differences remain LEAD.

### 4. DeepSeek Coder: strongest reason to experiment, largest blocker

**Do not confuse variants:** the base has **763.2B total / 551.9B transformer** parameters; Coder keeps **192/384 experts**, **280.1B transformer parameters** (E, [publisher card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)). “1-bit” counts removed experts as zero; retained weights are not truly one-bit kernels. Unpruned ISTA IQ1_M + Engram + DSpark needs approximately **239.3 GB**, exceeding the supplied disk budget (Q301).

**Placement:** Coder backbone **67.17 GiB**, already above the pair's raw **64 GiB**. Budget approximately **55–59 GiB** GPU weights, **8–12 GiB** host weights, then workspace/cache (I). Engram **103.00 GiB** stays NVMe-backed with a bounded row cache, not entirely in RAM. The optional DSpark drafter adds approximately **8 GB** plus workspace (Q409/Q412); it worsens residency. Baseline download list below excludes the drafter and vision projector. Pack duplication could exceed the disk budget: streaming or selective packing must be checked before committing.

**Engine:** llama.cpp ≥b11870 understands the checkpoint; the exact Coder gfx906 combination remains untested. Fast `strata-dsv41` is a separate engine, not `qwen4exp`; upstream gfx906 port is missing, while another owner's private patches ran the unpruned model. vLLM-gfx906/WMMA-based paths are not proven substitutes (Q409, Q412–Q414). New [Pascal PR #5713](https://github.com/Niko1221/Strata/pull/5713), posted Nov 10, explicitly leaves HIP unchanged; it does not solve this blocker.

**Quality:** E, publisher Coder scores **77.0 SWE-bench Verified / 88.57 LCB v6**, base **81.2 / 89.71**, effort **50** (Q409). These cannot be ranked numerically against Flash Coder's xhigh harness as if controlled. General/multilingual degradation remains a risk.

**Speed math:** I/LEAD, assume **16B active × 2/8 ≈4 GB/token**, including the simplification that mixed dense precision is ignored. With **15%** of active bytes in the host tier, **0.6 GB/token / 6–10 GB/s usable transfer = 60–100 ms** if moved each token: only **10–17 t/s** before GPU work. CPU execution, caching and overlap change that model; hence the conditional **15–30 t/s** optimized-engine range, not a forecast of stock llama.cpp. At depth assume another **3–15 ms**, giving roughly **12–28**. Q413's E **23 t/s**, one MI50 + 62 GB RAM at **7.5K**, uses private patches/DSpark and reduced expert count; it does not prove correctness or 64K speed for this Coder. No evidence justifies promising the target.

## Download manifests

Only the listed quant, not whole repositories. Short revisions are published Git commit prefixes. Hashes are SHA256 of file contents, not Xet hashes. Metadata API access was incomplete; raw LFS pointers and HF file pages supplied the available identities. No bytes/hashes are invented.

**Flash Coder:** [repo/folder, revision `d1d9467`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/main/IQ1_M). Prefix all filenames with `IQ1_M/`.

| Filename | Bytes (E, Q227 + HF pointers) | SHA256 (E, linked pointer) |
|---|---:|---|
| Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf | 29,608,446,496 | [bfa3644db4adfff072fc946c20994f2909d2cf89879d83f80a4c811d4016c211](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/raw/main/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf) |
| Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf | 28,800,138,432 | [316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/raw/main/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf) |

Strata additionally needs its native pack and compatible MTP tensors; reuse the established local assets. A clean install's MTP extraction references BF16 revision `de4b8e4d43b917e7706784d8bb445c9af86a3540`, **31 tensors / 5.21 GB**, not an invitation to download the whole checkpoint (Q227). Clean-install exact standalone MTP download manifest remains **LEAD**.

**Ornith:** [AtomicChat/Ornith-1.5-122B-GGUF](https://huggingface.co/AtomicChat/Ornith-1.5-122B-GGUF), file revision `513a383` (Q410 previously read repo revision `98907d89`). One file `Ornith-1.5-122B-AD-IQ3_XXS-IQ2_S.gguf`, **47,643,074,624 B** (existing STATUS download record), SHA256 **`f6285e9a98a7cebcbafdbd4cc89d05f47999e7fce3cf9be74a32b7da6aace4ea`** ([HF file identity](https://huggingface.co/AtomicChat/Ornith-1.5-122B-GGUF/blob/main/Ornith-1.5-122B-AD-IQ3_XXS-IQ2_S.gguf)). No vision projector required for text coding.

**Qwen3-Coder:** [unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/tree/main), repo revision `b17cb02`. One file `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf`, **18,556,689,568 B**, SHA256 **`fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad`** ([raw pointer](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/raw/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf)).

**DeepSeek Coder:** [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/tree/main), repo revision **`54229d38d588a66d1c6cff08af7b281b9326c656`** ([API](https://huggingface.co/api/models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF?blobs=true)); weight-file commit `0b1d5da`. For rows 1–5, full name is `IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-0000N-of-00006.gguf`.

| N/file | Bytes (E) | SHA256 (E, raw HF pointer) |
|---|---:|---|
| 1 | 5,780,704 | [108e63d27240da2d99846250727a7b282e05a7fdf2448435e81904b9a98d8a4a](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/raw/main/IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf) |
| 2 | 19,776,064,960 | [75079999eb3a492ad695f3466fd6a068a1cf1920980eac1c7f51406363fadf7a](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/raw/main/IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00002-of-00006.gguf) |
| 3 | 19,939,989,696 | [ea964e525922f36d3b984299c1a5bb8d896f50b9c2942364cd221c37863331f2](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/raw/main/IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00003-of-00006.gguf) |
| 4 | 19,682,533,472 | [2d95806d186597cb0ea32635c92f0b66a9a6afae1a399ff74b13aebaa4ac7a52](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/raw/main/IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00004-of-00006.gguf) |
| 5 | 12,719,198,624 | [3665b48c3bd46330780caf286ee40a087ac11499e5b7df8c943b098d10f426d4](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/raw/main/IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00005-of-00006.gguf) |
| DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf | 110,595,290,816 | [3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/raw/main/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf) |

I sum: backbone **72,123,567,456 B**, total **182,718,858,272 B**. Shard 6 must be a link to Engram using the Coder shard-6 filename, not a second copy ([publisher instructions](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)). No DSpark speedup assumed for this manifest.

## What changed since the previous research / exclusions

- New **Nov 10** Strata Pascal PR #5713 is real but CUDA-specific; it does not make DeepSeek gfx906-ready. [Primary PR](https://github.com/Niko1221/Strata/pull/5713).
- **Session-cache PR #5500 remains open**; it reports large returning-conversation savings on an AMD card, but not an MI50 decode improvement. Treat as an agent-latency LEAD, not a model speed multiplier. [Primary PR](https://github.com/Niko1221/Strata/pull/5500).
- Rechecked HF trees and exact pointers; did not find a verified new gfx906 model/engine combination overturning Q620. This is a bounded search result, not proof no obscure build exists.
- Unpruned Flash-Next UD-IQ3_XXS remains the best near-miss if broader capabilities matter: **83,626,438,426 B** total (I sum of Q610 components), main **51.07 GiB** on GPUs, table in host RAM. Strata requires compatible repacking; Q620's Coder speed cannot simply be assigned to this larger quant. Prior inference **~25 t/s** is more conservative than Q630's summary headline (Q610/Q620/Q628). It does not displace Coder for this speed-first request.
- Nemotron-3.5-Super-VL-120B IQ3_XXS remains **LEAD**: fit plausible, exact gfx906 architecture/kernel validation missing, approximately twice Flash's active parameters, prior inference **15–20 t/s** at depth. Q624's official GGUF existence is not proof of gfx906 execution. Qwen3.8-27B's external **20.4 t/s at 64K** likewise misses target without workload-dependent MTP (Q619/Q624).
- DeepSeek REAP192 is larger than Coder, with no demonstrated quality/speed advantage; Ornith-122B REAP was not found in prior research. Xolotl's attractive Flash quant and CUDA speed do not establish a gfx906 port (Q276/Q409/Q410). Keep these as LEAD, not deployable winners.
- Do not add the display 3070 to the main decode path by default: mixed CUDA/HIP serving and extra transfers remain engine-dependent; no demonstrated gain for these exact choices (Q411). No firmware, clock or power changes are proposed.

## Validation and limits

Only this report was edited; session registration, research-log appends and document-map edits were omitted under the explicit one-file restriction. `PYTHONDONTWRITEBYTECODE=1 python3 scripts/check_all.py --session 80346f` ran: runs, research-log and both documentation audits passed; golden live-state audit failed on seven existing hardware/service observations. Those include the documented link change and unavailable driver/service introspection. No repair was attempted, and this report uses the user's supplied current hardware as its capacity premise. No new local measured performance is claimed.
