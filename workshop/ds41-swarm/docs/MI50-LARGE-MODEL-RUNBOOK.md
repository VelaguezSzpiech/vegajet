# 3× MI50 (~91.5 GiB HBM2) Large-Model Architecture & Efficiency Runbook

> **Hardware envelope**: 3× AMD Instinct MI50 (`gfx906`, Vega 20, 32 GiB HBM2 each ≈ **91.5 GiB** usable after runtime/KV headroom), ~700–840 GB/s/GPU effective streaming bandwidth (`2.1–2.5 TB/s` aggregate), native `v_dot4_i32_i8`, `v_dot8_i32_i4`, and `v_dot2_f32_f16`, PCIe BAR0 P2P AllReduce.  
> **Safety gates**: 200 W/card cap, 75 °C HBM stop, 0 UE/DE ECC policy, `vj_hsaco_gate` (0 spills, ≤ 64 VGPRs), `vj_isa_scan` (`lds_dword=0`, `s_bfe_i64=0`, `buffer_wbinvl1=0`), `hidden_block_count_x == kernarg_bytes`.

---

## The 5-Lever Methodology (120B–550B+ Models on 3× MI50)

| # | Lever | What It Changes | Why It Works on 3× MI50 (~91.5 GiB HBM2) | Projected / Reference Speed Impact | Verification Status on This Rig |
|---|---|---|---|---|---|
| **1** | **High-Sparsity + Linear-Hybrid Backbones** *(e.g., Ling-3.2-Air, Qwen3.8-Flash-Next, Ornith-122B)* | Total params set VRAM fit; active params + linear attention (KDA/GDN) + `hc=1` set decode speed. | Fits 120B–150B models 100% in HBM2 at crisp 4-bit while streaming only **~0.75–1.15 GB/GPU/tok** instead of Hy4-Flash's **3.57 GB/GPU/tok**. | **~180–230+ tok/s** raw M=1 *(vs. 81.0 tok/s measured on Hy4-AD-IQ2)* | 🟡 **Bandwidth math verified** (`Ling-3.2-Air`: ~0.75 GB/GPU/tok ≈ 1.1 ms HBM floor); live TP=3 bring-up in progress. |
| **2** | **Native `v_dot8_i32_i4` / `v_dot4_i32_i8` Formats Only** *(W4A4\_dot8 & zero-LUT `VJ_Q2`/`VJ_Q3_DOT8`)* | Replaces GGUF IQ2/IQ3 lookup tables with bit-plane layouts built for MI50's INT4/INT8 dot-product units. | Cuts dequant ALU cost from ~12 VALU/byte down to **0.41–1.48 VALU/byte**, lifting effective streaming from ~150 GB/s toward **550–680+ GB/s**. | **2×–4×** faster GEMV/MoE on 220B–280B models (HY4, ERNIE-5.5, DS-V4) | 🟢 **Partially proven**: Q8/W4/3-bit dense + `v_dot4` MoE lifted HY4 from 14.9 → **81.0 tok/s**; IQ2 LUTs confirmed ALU-bound. |
| **3** | **Register-Tiled M=4..8 Verify + Native Drafters** *(`nextn` MTP, DFly2, DSpark, Suffix)* | Stages activation `x` once in LDS and dots 4 rows × M tokens in VGPRs so multi-token verify reads weights once. | Amortizes both HBM2 weight reads and all 80+ PCIe BAR0 AllReduces across 3–5 accepted tokens per step. | **~340–600+ tok/s** single-stream on linear-hybrid (`nextn` MTP ~0.11–0.24 ms/draft); **~160–220+ tok/s** ceiling on HY4-IQ2 | 🟡 **Mixed**: HY4 `VJ_HY4_FAST_BATCH=1` verified bit-exact (`52.6 ms` M=6 verify); DFly2-B6 external 3L drafter is 13.5 ms on 1 GPU (`tau` depends heavily on `no_think` vs `<think>`). Built-in `blk.42` `nextn` on Ling-3.2-Air projected at **0.24 ms** (**0.11 ms** w/ 32K shortlist). |
| **4** | **FWHT Rotation + Nucleus (Top-p) Routing + MLArc** | Orthogonal Hadamard rotation erases outliers for clean 2.5–3 bpw; Top-p skips low-weight tail experts; MLArc contracts in latent space. | Lets 250B–280B models stay near-lossless inside 91.5 GiB while cutting active MoE bytes by 30–50% and KV traffic 10×–32×. | Keeps 262K–1M context flat and avoids quality collapse at 2–3 bpw | 🟡 **Offline / partial**: Hadamard + NF4/Q5 sensitivity verified offline (23.8–35.1% payload cut on 289 tensors); MLA absorbed latent space verified live; Nucleus top-p routing is lossy/experimental and unmeasured end-to-end. |
| **5** | **Hot-Expert HBM2 Cache + CPU/PCIe Miss Split** *(for 320B–550B+ overflow models)* | Pins dense trunk, KV, routers, and top ~70–80% Zipf hot experts in HBM2; splits cold misses across CPU AVX2 + pinned PCIe DMA. | Prevents Linux `mmap` page-cache thrashing and keeps cold-expert stalls from freezing all 3 GPUs. | **~35–62 tok/s** raw / **~55–105 tok/s** spec on 320B–550B models *(vs. ~1.5–15 tok/s stock)* | 🔵 **Unmeasured / future**: Architectural pattern for models exceeding 91.5 GiB; not yet implemented or benchmarked on this rig. |

---

## Practical Model-Selection Checklist for This 3× MI50 Rig

When evaluating any new model to run on this workstation, check these **6 numbers first** (all readable in 2 seconds via `vegajet inspect`):

1. **Total VRAM Fit (`<= 84 GiB` weights for comfortable KV headroom)**:
   - Divide total GGUF size by 3 (TP=3). Target `<= 28 GiB/GPU` so KV cache + scratch + BAR0 buffers fit cleanly inside 32 GiB HBM2.
   - *Example*: `Ling-3.2-Air-Q4_K_M` = 75 GiB total → **~25 GiB/GPU** (fits 100% in HBM2 with zero offloading).
2. **Active Bytes per Token per GPU (`< 1.2 GB/GPU` for 150–250+ tok/s raw M=1)**:
   - Compute `(active_moe_bytes + dense_bytes + lm_head_bytes) / 3`.
   - Divide by `700 GB/s` (effective MI50 HBM2) to get the **hard HBM latency floor**, then add `~2–3 ms` for BAR0 AllReduces + launch overhead.
   - *Example*: `Hy4-Flash-AD-IQ2` = `3.57 GB/GPU` (floor `~5.1 ms`, live `12.6 ms` = `81 tok/s`); `Ling-3.2-Air-Q4_K_M` = `~0.75 GB/GPU` (floor `~1.1 ms`).
3. **Quantization Compatibility with gfx906**:
   - **Best**: `Q4_K`, `Q4_0`, `Q6_K`, `Q8_0` (repack cleanly to `v_dot4_i32_i8` / `v_dot8_i32_i4` with low ALU/byte).
   - **Avoid for max speed**: `IQ2_XXS` / `IQ2_S` / `IQ3_*` (heavy LUT/bit-unpack ALU tax caps effective bandwidth well below HBM2 peak).
4. **Sub-Wave Geometry Check (`K / TP`)**:
   - Whenever an inner reduction dimension per GPU is small (`K <= 512`, e.g., `Ling-3.2-Air` `ffn_down` has `d_ff = 768 → K = 256` per GPU = 1 Q4\_K superblock), **never** assign 64 lanes to 1 output row (56/64 lanes sit idle!). Use **sub-wave row packing** (8 or 16 lanes/row) so all 64 lanes stay 100% utilized.
5. **Built-in `nextn` MTP vs. External Drafter**:
   - **Built-in 1-layer `nextn`** (e.g., Ling `blk.42`, DeepSeek-V3/R1, Qwen3-Next): ~0.11–0.25 ms/draft, minimal VRAM, huge net multiplier even at `tau = 2.0–2.5`.
   - **External multi-layer drafter** (e.g., Hy4 `DFly2-B6`, 3.94 GiB, 3 layers + 5× LM-head): only wins big when **both** (a) drafter LM-head is TP=3 sharded (`< 2 ms`) and (b) verify `M=6` is `< 20 ms` and (c) prompt class has high acceptance (`no_think` vs `<think>`).
6. **Attention Backbone for Long Context**:
   - Linear/hybrid (KDA/GDN + periodic MLA) keeps KV cache tiny and decode latency flat at 32K–262K+ context.
   - Pure GQA/MHA blows up KV cache bandwidth at long context unless paired with MLA latent compression.

---

## Calibrated 3× MI50 Decode Simulator (Validated Within 0.1%–4.1% of Real Silicon)

A reusable, silicon-calibrated roofline simulator is saved at `/srv/dev-bulk/builds/vj-ds41-1214/calibrated_ds41_sim.py` (with exact tensor-by-tensor byte accounting in `/srv/dev-bulk/builds/vj-ds41-1214/calc_ds41_roofline.py`). Run it before committing to any new 100B–550B+ model or quant recipe.

### Calibration Regimes (Fitted to Real 3× MI50 Silicon Runs)
- **Pre-Genesis v2 (Dec 8, Qwen4 X-Ray R4):** `bw_native = 460 GB/s`, `fixed_us_layer = 192 µs/L`, `host = 0.60 ms`
- **Current Genesis v2 (Dec 14, Hy4 live):** `bw_native = 560 GB/s`, `bw_iq2 = 345 GB/s`, `fixed_us_layer = 66 µs/L`, `host = 0.55 ms`
- **Genesis v2 + PW-24 Full Overlap (measured mockup):** `bw_native = 620 GB/s`, `fixed_us_layer = 52 µs/L`, `host = 0.45 ms`

### Validation Proof Against 5 Real Measured Silicon Runs
| Real Measured Run on This 3× MI50 Rig | Measured | Predicted | Error |
|---|---:|---:|---:|
| Qwen4-35B-A3B `M=1` (Dec 8, 40L, 0.68 GB/GPU) | 9.80 ms | 9.76 ms | **-0.4%** |
| Qwen4-35B-A3B `M=2` + MTP (Dec 8, 40L, 0.96 GB/GPU) | 12.11 ms | 12.12 ms | **+0.1%** |
| Hy4-Flash-AD-IQ2 `M=1` (Genesis v2, 41L, 3.57 GB/GPU) | 12.35 ms | 12.86 ms | **+4.1%** |
| Hy4-Flash-AD-IQ2 `M=6` verify (`VJ_HY4_FAST_BATCH=1`) | 52.60 ms | 52.87 ms | **+0.5%** |
| Hy4-Flash `PW-24` optimized (41L + real BAR0 AR) | 7.68 ms | 7.66 ms | **-0.2%** |

### Calibrated Projection: `DeepSeek-V4.1-Flash-1214` (Recipe B: 160/384 experts, 77.93 GiB HBM2, 2.36 GB/GPU active)
- **Raw `M=1`:** **`~130 tok/s`** (`7.72 ms`) on current Genesis v2 → **`~154 tok/s`** (`6.49 ms`) with PW-24 overlap + 50% Engram host-RAM LRU cache.
- **DSpark `M=6` (`tau = 3.5–4.0`):** **`~180–205 tok/s`** on current Genesis v2 → **`~232–265 tok/s`** with PW-24 + 32K draft-head shortlist + Engram LRU (**`~298 tok/s`** at `tau = 4.5`).

### Mandatory Closed-Loop Calibration Rule (All Future Sessions)
- After **every** real 3× MI50 silicon benchmark run (any model, quant, or engine upgrade), **compare the measured `ms/tok` and `tok/s` against `calibrated_ds41_sim.py`**, append the new real run to its validation table, and **re-fit/adjust the simulator's bandwidth and per-layer overhead parameters** whenever prediction error exceeds ±5% so the simulator gets continuously more accurate over time.
