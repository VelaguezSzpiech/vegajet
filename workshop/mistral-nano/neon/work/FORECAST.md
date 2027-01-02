# Mistral 5 Nano (NemoChonk-Nano 95B A7B) — Speed Forecast & Optimization Analysis on 3× MI50 (VegaJet)

**Date:** 2026-12-21  
**Target Hardware:** 3× AMD Instinct MI50 32 GB (`gfx906`, HBM2, 200 W cap, 1140 MHz MCLK, PCIe BAR0 P2P, no XGMI, card `<pci-45>` behind PCIe Gen3 x8 switch uplink)  
**Target Model:** `sh0wie` Q8_0-MXFP4-MTP GGUF (`inputs/gguf_tensors.tsv`: **1,075 tensors**, **98.4927B params**, **55.1636 GB** / **51.375 GiB**; ggml types `0=F32`, `8=Q8_0`, `39=MXFP4`). Experts stay **native lossless MXFP4** (no lossy re-quantization).  
**Reproducibility:** Every table and number below is reproduced deterministically by [forecast.py](file:///srv/dev-bulk/builds/m5n/neon/work/forecast.py), [build_nemochonk_spec.py](file:///srv/dev-bulk/builds/m5n/neon/work/build_nemochonk_spec.py), and [run_iron_rule_checks.py](file:///srv/dev-bulk/builds/m5n/neon/work/run_iron_rule_checks.py).

> **Provenance Labels (mandatory on every number):**
> - **`[measured]`**: Observed on this exact 3× MI50 rig (sealed in [3x_mi50_gfx906.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/specs/hw/3x_mi50_gfx906.json), [RIG_POLICY.md](file:///srv/dev-bulk/builds/m5n/neon/work/inputs/RIG_POLICY.md), [moonshot_g123_live_silicon_20261221.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/catalogs/moonshot_g123_live_silicon_20261221.json), [rung1_q2_streamer_live_silicon_20261221.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/catalogs/rung1_q2_streamer_live_silicon_20261221.json), [BENCHMARKS.md](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/docs/BENCHMARKS.md), or VegaJet's [SCORECARD_TP3.md](file:///srv/dev/projects/vegajet-m5n/docs/qualification/SCORECARD_TP3.md) / [EXPERIMENT_LOG.md](file:///srv/dev/projects/vegajet-m5n/docs/qualification/EXPERIMENT_LOG.md)).
> - **`[derived]`**: Computed algebraically from `inputs/gguf_tensors.tsv`, `inputs/params.json`, `inputs/gguf_metadata.json`, and `[measured]` hardware constants.
> - **`[assumed]`**: Modeled parameter not yet measured on NemoChonk silicon (e.g., MTP acceptance rate `p`, kernel HBM/DP4A efficiency `eta`, unfused glue time). **There is no measured NemoChonk-Nano baseline on silicon; every NemoChonk throughput number in this report is a forecast, never a measurement.**

---

## Executive Summary & Verdict on Owner Goals

| Workload | Owner Goal | Tier 1: Hard Physics Bound `[derived]` | Tier 2: Well-Optimized Engine `[derived+assumed]` | Tier 3: Likely First Working `[derived+assumed]` | Verdict |
|---|---|---:|---:|---:|---|
| **Raw `M=1` decode** (`L=2048`) | **200–300 tok/s** | **396.5 tok/s** (HBM-only) / **293.0–302.6 tok/s** (+73 BAR0 syncs, 0 launch/glue) | **202.6–219.3 tok/s** (even TP=3) / **188.0 tok/s** (if stuck on 3:2:3) | **90.8–111.3 tok/s** (3:2:3, unfused) | **300 tok/s: NO (physically blocked). 200 tok/s: YES, at razor edge (~203–219 tok/s) ONLY with all 5 top levers.** |
| **MTP depth-3 decode** (`K=3`, `p=0.70` `[assumed]`) | **> raw (>200–300)** | **480.5 tok/s** (`K=3`, 32k shortlist) | **326.7–351.4 tok/s** (32k shortlist, **1.60–1.61× raw**) / **284.8 tok/s** (full 262k head) | **161.4–180.7 tok/s** (`K=2..3`) | **YES — clears 300+ tok/s well-optimized (~327–351 tok/s at `p=0.70`), but shortlist head is mandatory.** |
| **Prefill** (`M=512`, `L=2048`) | **~1,500 tok/s** | **6,002–7,623 tok/s** (component roofline + x8 PCIe) | **1,982–2,821 tok/s** (`M=512`; **2,301 tok/s** at `L=32K`) | **495 tok/s** (`M=8` fallback) / **821–1,218 tok/s** (first batched `M=128..512`) | **YES — solidly achievable (~2.0K–2.8K tok/s) with tiled Q8 GEMM + grouped MXFP4 MoE + chunkwise WY GDP + star/INT8 BAR0.** |

---

## 0. Audit of Prior Forecast (`inputs/ceiling.py` & `ceiling.txt`) and Rebuilt Spec

Auditing [ceiling.py](file:///srv/dev-bulk/builds/m5n/neon/work/inputs/ceiling.py) and [ceiling.txt](file:///srv/dev-bulk/builds/m5n/neon/work/inputs/ceiling.txt) against the real tensor table [gguf_tensors.tsv](file:///srv/dev-bulk/builds/m5n/neon/work/inputs/gguf_tensors.tsv) and [INTERFACES.md](file:///srv/dev-bulk/builds/m5n/neon/work/inputs/INTERFACES.md) uncovered **six concrete errors** that made the prior forecast overly optimistic:

1. **Critical-rank `M=1` active traffic understated by `+298 MB` (`+16.3%`) even / `+283 MB` (`+13.9%`) 3:2:3 `[derived]`:**
   `ceiling.py` assumed every trunk tensor was `Q8_0` (`1.0625 B/param`) and divided the entire sum (including replicated tensors and single-head KV cache) by `TP=3`. Exact delta on even 32-aligned TP=3 (`1.820 GB` in `ceiling.py` vs **`2.118 GB`** real GGUF):
   | Discrepancy vs `inputs/ceiling.py` | Delta on Critical Card `[derived]` | Cause |
   |---|---:|---|
   | Router gate (`blk.N.ffn_gate_inp.weight`, 28 layers) | **+160.56 MB** | Real GGUF is **F32** (`6.29 MB/layer = 176.16 MB`) and **replicated**, not Q8_0/3 (`15.60 MB`). |
   | Latent projections (`ffn_latent_down` + `ffn_latent_up`, 28 layers) | **+93.59 MB** | `140.38 MB` total is replicated unless `latent_up` rides shared-expert AR (which still leaves `+46.79 MB`). |
   | Sparse attn `wk/wv` + `indexer.*` (8 layers) | **+20.32 MB** | `n_kv_heads=1` + 1-key indexer (`30.47 MB`) must be replicated, not `/3`. |
   | Sparse attn `wq/wo` (`16` Q heads) | **+8.91 MB** | `16` heads do not divide by 3 -> `6/5/5` gives heavy rank `6/16 = 37.5%`, not `33.3%`. |
   | GDP `ssm_conv1d` F32 weight + conv1d state R+W | **+6.49 MB** | `conv1d.weight` is F32 (`8.65 MB`), and `ceiling.py` omitted conv1d state read+write (`4.33 MB/card`). |
   | Sparse KV cache (`top-2048`, `1` KV head, 8 layers) | **+5.59 MB** | Every rank reads all `8.39 MB` FP8 KV (1 KV head), not `8.39 / 3 = 2.80 MB`. |
   | MoE + shared hidden dim `4096` (`32`-element quant block alignment) | **+4.39 MB** | `4096/32 = 128` blocks -> closest 32-aligned split is `1376/1376/1344` (`43/128 = 33.594%`), not `1/3`. |
   | Norms, Hyper-Connections (`hc_*`), router biases (F32) | **+1.60 MB** | Replicated F32 (`1.60 MB`), omitted/divided by 3 in `ceiling.py`. |
   | **Total critical-rank understatement** | **+297.9 MB** (`1.820 -> 2.118 GB`) | `+301.4 MB` itemized above minus `3.5 MB` minor rounding/param-count diffs in `ceiling.py`. |

2. **Collective count understated (`73` mandatory collectives, NOT `45`) `[derived]`:**
   - `ceiling.py` assumed `45` collectives (`40 mixers + 4 dense FFNs + 1 head`), claiming routed MoE rides the mixer all-reduce via linear `up_proj(partials)`.
   - **Dataflow correction:** Per [params.json](file:///srv/dev-bulk/builds/m5n/neon/work/inputs/params.json) (`"expert_latent_rms_norm": true`) and [INTERFACES.md](file:///srv/dev-bulk/builds/m5n/neon/work/inputs/INTERFACES.md), `out = up(RMSNorm(latent)) + shared(x_post)`. Because `RMSNorm(latent)` is **non-linear**, you must all-reduce `latent[768]` **before** `RMSNorm`, not apply `up_proj` to partials. Fortunately, `shortcut_moe_pos1: true` reads routed MoE input before the mixer writes, so `latent_partial[768]` **can still ride the mixer collective** as a concatenated `3840`-element all-reduce (`3072 + 768 = 7.68 KB` FP16).
   - **Missing 28 shared-expert collectives:** In all 28 MoE blocks, `shared_experts` reads `x_post` **after** the mixer all-reduce. Because `shared_experts` (`26.74 MB/layer`) is TP-sharded (confirmed net-positive by Iron Rule `dense_shard_audit` below: `+14.35 µs/layer` at `eta=0.782`), its `w2` partial **requires its own collective**: `40 mixers + 4 dense FFNs + 28 shared experts + 1 head argmax = 73 collectives` (`+28 × 12.8 µs = +0.358 ms/tok` omitted by `ceiling.py`).
   - **Bonus optimization unlocked by Collective #2:** `ffn_latent_up` (`768 -> 3072`, `70.19 MB`) can be input-sharded (`256/256/256`) and summed locally into `shared_partial[3072]` before Collective #2, riding it for **0 extra collectives** (`-46.79 MB/card`, `-0.071 ms/tok` free).

3. **Packer `VJ_E2M1_G32` FP16-scale `+5.88%` tax `[derived]`:**
   Real GGUF type 39 (`MXFP4`) stores **17 B per 32 elements** (`4.25 bpw = 0.53125 B/param`, 1-byte `UE8M0` scale). The packer spec in [INTERFACES.md](file:///srv/dev-bulk/builds/m5n/neon/work/inputs/INTERFACES.md) (`VJ_E2M1_G32`) uses **FP16 scales** (`18 B / 32 = 4.5 bpw = 0.5625 B/param`), inflating routed-expert traffic by **`+5.88%`** (`+18.5 MB/card` at `M=1`, `+74 MB/card` at `M=4` verify, `+947 MB/card` at `M=512` prefill). Keeping native 1-byte `UE8M0` scales is lossless and free.

4. **Prefill PCIe Gen3 x8 bottleneck (`<pci-45>` at `6.85 GB/s` `[measured]`) completely absent from `ceiling.py`:**
   While `M=1` payloads (`6–7.7 KB`) are latency-dominated (`12.8 µs`), at `M=512` prefill `72` FP16 collectives move `248.5 MB` (star/tree `1.0×` lower bound) to `497.0 MB` (naive all-to-all `2.0×`) across card `45`'s `6.85 GB/s` x8 uplink — costing **`37.1–73.7 ms`** of wire time alone!

5. **Component-wise prefill roofline vs lumped blob:**
   `ceiling.py` treated all `M=512` traffic as a single HBM blob (`15,533 tok/s`) and separate compute bound (`5,465 tok/s`). In reality, at `M=512`, dense trunk GEMMs are **compute-bound** (`440 MAC/B >> 31.9` gfx906 ridge point), while routed experts average only `512 × 10 / 512 = 10.0` tokens/expert (`18.8 MAC/B < 31.9` ridge point) and remain **HBM2-bound** — their times add sequentially rather than overlapping inside a single `max()`.

6. **Rebuilt & Resealed Iron Rule Spec (`nemochonk_nano_tp3`):**
   The prior [nemochonk_nano_tp3.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/specs/models/nemochonk_nano_tp3.json) was built from safetensors headers (wrongly marking `token_embd` as BF16 `1.61 GB`, `router` as Q8_0 `46.8 MB`, `wk/wv/indexer` as `tp_split=3`, and missing `by_role`/`tp_shard`/`backbone_per_gpu_bytes` needed by `vj-math offload` and `dense_shard_audit`). We rebuilt both [specs/models/nemochonk_nano_tp3.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/specs/models/nemochonk_nano_tp3.json) and [specs/plans/nemochonk_nano_tp3.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/specs/plans/nemochonk_nano_tp3.json) directly from `inputs/gguf_tensors.tsv` via [build_nemochonk_spec.py](file:///srv/dev-bulk/builds/m5n/neon/work/build_nemochonk_spec.py), resealed [LOCKFILE.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/specs/LOCKFILE.json), and pinned `LOCK_SHA256 = a49b87b84b41d754a4113464400fb0a90b651460320280a3bc46ec1ae985212e` in [registry.py](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/engine/registry.py) (`seal_specs.py --verify`: **PASS, 11 sealed files, rc=0**).

---

## 1. Per-Token Bytes, Compute, Inter-Card Traffic, Launches & VRAM (Derived from `inputs/gguf_tensors.tsv`)

### 1.1 Hardware Constants Used
| Constant | Value | Provenance | Source |
|---|---:|---|---|
| Min-card warm HBM2 read bandwidth | **839.709 GB/s** (`2,522.358 GB/s` agg) | `[measured]` | `3x_mi50_gfx906.json`, `RIG_POLICY.md` (1140 MHz, 200 W) |
| Per-card VRAM usable ceiling | **30.20 GiB** (`32,427,003,904 B`) | `[measured]` | `3x_mi50_gfx906.json` |
| Peak per-card DP4A / FP16 / FP32 | **26.8 TMAC/s** (`53.6 TOPS`) / **26.8 TFLOPS** / **13.4 TFLOPS** | `[derived]` | `3x_mi50_gfx906.json` (60 CUs × 4 SIMDs × 1.725 GHz) |
| Pure HBM2 stream / Q2 `dwordx4` / G1 FP8 / G1 T3 `eta` | **0.9722** / **0.9654** / **0.7818** / **0.4916** | `[measured]` | `rung1_q2_streamer_live_silicon`, `moonshot_g123_live_silicon` |
| BAR0 LL all-reduce `M=1` (sync floor / live G3 / W33) | **12.0 µs** / **12.80 µs** / **15.90 µs** | `[measured]` | `3x_mi50_gfx906.json`, `moonshot_g123_live_silicon` |
| BAR0 LL all-reduce `M=12` (live G3) | **111.04 µs** | `[measured]` | `moonshot_g123_live_silicon` |
| PCIe P2P bulk unidirectional (`0c<->48` x16 / touching `45` x8) | **12.98 GB/s** / **6.85 GB/s** | `[measured]` | `RIG_POLICY.md` (4 MiB verified copies) |
| AQL launch / G2 360-WG L2 epoch barrier (`p50`) / L1I overflow | **4.50 µs** / **1.44 µs** / **31.5 µs/mult/launch** | `[measured]` | `3x_mi50_gfx906.json`, `moonshot_g123`, `equations.py` |

### 1.2 Trunk + Head Per-Component Bytes & Compute (`M=1`, `L=2048`) `[derived]`
Block topology from `gguf_tensors.tsv`: **40 trunk blocks** (`32` GDP mixers, `8` Sparse-Attn mixers; `28` MoE FFNs, `4` Dense FFNs, `8` mixer-only) + **1 MTP block** (`blk.40`: Sparse-Attn + MoE + `nextn.eh_proj`).

| Component (Count) | GGUF Dtype | Sharding Policy (Even 32-aligned) | Stored (MB) | Active Full (MB) | Even Crit Card (MB) | 3:2:3 Crit Card (MB) | Active Full (GMAC) | Even Crit (GMAC) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **GDP mixers** (32 blks) | `Q8_0`, `F32` | 24 heads -> `8/8/8` (`1/3`) | 2,104.50 | 2,104.50 | **701.50** | 789.19 | 1.9724 | 0.6575 |
| **Routed experts** (28 blks, top-10/512) | `MXFP4` | `4096` -> `1376/1376/1344` (`43/128`) | 47,915.73 | 935.85 | **314.39** | 350.95 | 1.7616 | 0.5918 |
| **LM head** (`output.weight`, 262k) | `Q8_0` | rows -> `87392/87392/87360` | 855.64 | 855.64 | **285.25** | 320.86 | 0.8053 | 0.2685 |
| **Shared experts** (28 blks) | `Q8_0` | `4096` -> `1376/1376/1344` (`43/128`) | 748.68 | 748.68 | **251.51** | 280.76 | 0.7046 | 0.2367 |
| **Router gate** (`ffn_gate_inp`, 28 blks) | **`F32`** | **Replicated** (`1.0×`) | 176.16 | 176.16 | **176.16** | 176.16 | 0.0440 | 0.0440 |
| **Dense FFN** (4 blks: 0,1,38,39) | `Q8_0` | `12288` -> `4096/4096/4096` (`1/3`) | 320.86 | 320.86 | **106.95** | 120.32 | 0.3020 | 0.1007 |
| **Sparse Attn Q/O** (8 blks) | `Q8_0` | 16 Q heads -> `6/5/5` (`6/16=3/8`) | 213.91 | 213.91 | **80.22** | 80.22 | 0.2013 | 0.0755 |
| **Latent down** (28 blks, `3072→768`) | `Q8_0` | **Replicated** (`1.0×`) | 70.19 | 70.19 | **70.19** | 70.19 | 0.0661 | 0.0661 |
| **Latent up** (28 blks, `768→3072`) | `Q8_0` | Replicated (`1/3` if riding shexp AR) | 70.19 | 70.19 | **70.19** *(23.40 opt)* | 70.19 | 0.0661 | 0.0661 |
| **DSA Indexer** (8 blks) | `Q8_0`, `F32` | **Replicated** (`1.0×`) | 17.11 | 17.11 | **17.11** | 17.11 | 0.0158 | 0.0158 |
| **Sparse Attn K/V** (8 blks, 1 KV head) | `Q8_0` | **Replicated** (`1.0×`) | 13.37 | 13.37 | **13.37** | 13.37 | 0.0126 | 0.0126 |
| **Norms, HC (3-stream), Router biases** | `F32` | **Replicated** (`1.0×`) | 1.60 | 1.60 | **1.60** | 1.60 | 0.0000 | 0.0000 |
| **Token embeddings** (262k, 1-row lookup) | `Q8_0` | Replicated in VRAM | 855.64 | 0.003 | **0.003** | 0.003 | 0.0000 | 0.0000 |
| **Dynamic state** (`L=2048`: GDP rec + conv + top-2048 FP8 KV) | `FP32`+`FP8` | GDP sharded, KV replicated | — | 71.70 | **29.49** | 32.13 | *(0.032 FP32+attn)* | *(0.014)* |
| **TRUNK + HEAD TOTAL (`M=1`)** | — | — | **53,363.57** | **5,599.76** | **2,117.92** *(2,071.13 opt)* | **2,323.04** | **5.9518** *(11.90 GOPS)* | **2.1352** *(4.27 GOPS)* |

### 1.3 MTP Block 40 Per-Draft-Step Active Bytes `[derived]`
Per [params.json](file:///srv/dev-bulk/builds/m5n/neon/work/inputs/params.json) (`mtp.dsa.fp8_kv_cache: false`) and [INTERFACES.md](file:///srv/dev-bulk/builds/m5n/neon/work/inputs/INTERFACES.md), MTP keeps its own **BF16** (`2 B/el`) sparse-attn KV cache (`2.097 MB` replicated at `L>=2048`):

- `blk.40` active weights (even crit): `nextn.eh_proj` `20.05 MB` + `routed_experts (top-10)` `11.23 MB` + `sattn_qo` `10.03 MB` + `shared_experts` `8.98 MB` + `router_gate (F32)` `6.29 MB` + `latent_down/up` `5.01 MB` + `indexer` `2.14 MB` + `sattn_kv` `1.67 MB` + `norms` `0.10 MB` + `BF16 KV` `2.10 MB` = **`67.61 MB`** (`69.96 MB` on `3:2:3`).
- **LM Head per draft step**: **`285.25 MB`** (full 262k vocab) = **80.8% of total draft traffic** (`352.86 MB/step`), vs **`35.66 MB`** with a **32k shortlist (`1/8` vocab)** (`103.26 MB/step`, **3.4× less draft HBM**).

### 1.4 Inter-Card BAR0 Traffic & Launch Counts per Token (`M=1` Trunk + Head) `[derived]`
| Component | Collectives (Opt) | Payload/Coll (FP16) | Wire/Rank (KB) | Tier 3 Launches (First Working) | Tier 2 Dispatches (Layer Engine v3) | Tier 2 G2 Barriers (`1.44 µs`) |
|---|---:|---:|---:|---:|---:|---:|
| GDP mixers (12 no-MoE blks) | 12 | 6,144 B (`3072`) | 73.73 | 48 | 12 | 24 |
| GDP mixers (20 blks + MoE `latent[768]`) | 20 | 7,680 B (`3840`) | 153.60 | 80 | 20 | 60 |
| Sparse Attn mixers (8 blks + MoE `latent[768]`) | 8 | 7,680 B (`3840`) | 61.44 | 40 | 8 | 40 |
| Dense FFN (4 blks) | 4 | 6,144 B (`3072`) | 24.58 | 12 | 0 *(fused)* | 8 |
| Routed experts (28 blks; rides mixer AR in Opt) | 0 *(28 in T3)* | 0 *(1,536 B in T3)* | 0.00 | 84 | 0 *(fused)* | 0 |
| Shared experts + col-sharded `latent_up` (28 blks) | 28 | 6,144 B (`3072`) | 172.03 | 56 | 0 *(fused)* | 28 |
| Embed + norms + LM head + argmax | 1 | 8 B (`val+idx`) | 0.01 | 20 | 1 | 0 |
| **TOTAL (Trunk + Head, `M=1`)** | **73** *(101 in T3)* | — | **485.38 KB** | **340** (`1.53 ms`) | **41** (`0.185 ms`) | **160** (`0.230 ms`) |

*MTP draft adds `3` collectives per draft step (`SATTN+latent`, `shared_expert`, `LM head argmax`; `4` in T3 unfused). Prefill `M=512` scales the `72` trunk collectives (`242,688 elems/tok`) to **`124.26 MB` (INT8 star 1.0×)**, **`331.35 MB` (FP16 ring 4/3×)**, or **`497.02 MB` (FP16 all-to-all 2.0×)** across card `45`'s `6.85 GB/s` x8 uplink.*

### 1.5 Per-Card VRAM Budget (Even 32-Aligned TP=3 vs `30.20 GiB` Ceiling) `[derived]`
Because 32 of 40 blocks are O(1)-state GDP mixers and the 8 Sparse-Attn + 1 MTP blocks have `n_kv_heads=1`, **all 512 experts fit 100% resident in VRAM with zero pruning and zero CPU offload, even at 1,048,576 context**:

| Context Length `L` | Worst-Rank Weights | KV + Indexer Cache | GDP State + 4× Snapshots | Arena + 128 MiB Reserve | Total Used / Ceiling | Headroom `[derived]` |
|---:|---:|---:|---:|---:|---:|---:|
| `4,096` | 18.03 GiB | 0.03 GiB | 0.05 GiB | 0.62 GiB | **18.73 / 30.20 GiB** | **+11.47 GiB** |
| `32,768` | 18.03 GiB | 0.20 GiB | 0.05 GiB | 0.62 GiB | **18.90 / 30.20 GiB** | **+11.30 GiB** |
| `131,072` | 18.03 GiB | 0.81 GiB | 0.05 GiB | 0.62 GiB | **19.51 / 30.20 GiB** | **+10.69 GiB** |
| `1,048,576` | 18.03 GiB | 6.45 GiB | 0.05 GiB | 0.38 GiB | **24.90 / 30.20 GiB** | **+5.30 GiB** |

*(Under `3:2:3` sharding, worst-rank weights rise by `+2.06 GiB` to `20.09 GiB`, still fitting comfortably with `+8.63 GiB` at 128K.)*

---

## 2. Three-Tier Speed Forecasts (Reproduced by `forecast.py`)

### 2.1 Raw `M=1` Decode (`L = 2048`)
| Tier | Configuration | Crit GB `[derived]` | `eta` | HBM (ms) | BAR0 (ms) | Disp/G2 (ms) | Glue (ms) | Total (ms) | **tok/s** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **T1a (Physics: HBM only)** | Verbatim GGUF, even TP=3, 0 colls, 0 disp | 2.118 | 1.000 `[derived]` | 2.52 | 0.00 | 0.00 | 0.00 | 2.52 | **396.5** |
| **T1b (Physics + BAR0)** | Max measured stream (`0.972`) + 73×`12.0 µs`, `latent_up` sharded | 2.071 | 0.972 `[measured]` | 2.54 | 0.88 | 0.00 | 0.00 | 3.41 | **293.0** |
| **T1c (Physics + BAR0 + BF16r)** | Same + lossless BF16 router (`-88.1 MB`) | 1.983 | 0.972 `[measured]` | 2.43 | 0.88 | 0.00 | 0.00 | 3.31 | **302.6** |
| **T2a (Well-Opt, G1 calibrated)** | Even TP=3, verbatim F32 router, G1 `eta=0.782`, 73×`12.8 µs`, Layer Engine v3 | 2.071 | 0.782 `[measured]` | 3.15 | 0.93 | 0.41 | 0.43 `[assumed]` | 4.94 | **202.6** |
| **T2b (Well-Opt Target)** | Even TP=3, BF16 router, `dwordx4` `eta=0.85` `[assumed]`, Layer Engine v3 | 1.983 | 0.850 `[assumed]` | 2.78 | 0.93 | 0.41 | 0.43 `[assumed]` | 4.56 | **219.3** |
| **T2c (Well-Opt on 3:2:3)** | Same as T2a, but stuck on packer's `3:2:3` layout | 2.323 | 0.782 `[measured]` | 3.54 | 0.93 | 0.41 | 0.43 `[assumed]` | 5.32 | **188.0** |
| **T3a (First Working, Mid)** | `3:2:3`, FP16-scale MXFP4, `eta=0.60`, 340 launches, 101×`15.9 µs` | 2.344 | 0.600 `[assumed]` | 4.65 | 1.61 | 1.53 | 1.20 `[assumed]` | 8.99 | **111.3** |
| **T3b (First Working, Low)** | Same, `eta=0.50` (DS41 T3-like), 450 launches, host sync | 2.344 | 0.500 `[assumed]` | 5.58 | 1.61 | 2.02 | 1.80 `[assumed]` | 11.01 | **90.8** |

*Calibration check:* DS4.1-Flash (`3.50 GB/card` -> `4.17 ms` HBM floor) reached `15.17 ms` (`66 tok/s`, **3.64× floor**) `[measured]`, and Qwen4-35B-A3B reached `9.60 ms` (`104.1 tok/s`, **~3.5× floor**) `[measured]`. Tier 3 (`8.99–11.01 ms`, **3.57–4.37×** of the `2.52 ms` floor) is squarely anchored to this rig's observed bringup efficiency.  
*Long-context sensitivity (T2a, replicated FP8 indexer scan):* `L=2K`: **202.6 tok/s** (`4.94 ms`); `L=32K`: **200.5 tok/s** (`4.99 ms`, `+34 MB` indexer); `L=128K`: **194.5 tok/s** (`5.14 ms`, `+134 MB` indexer).

### 2.2 MTP (Depth-3, `K=1..3`, `M=K+1`) Decode
**Acceptance assumption `[assumed]`:** Geometric per-step acceptance **`p = 0.70`** (baseline mid-case -> `E[accept] = 1 + 0.70 + 0.49 + 0.343 = 2.53` tok/step at `K=3`; `2.19` at `K=2`; `1.70` at `K=1`), with sensitivity at **`p = 0.55`** (`E = 2.02`, hard prose) and **`p = 0.85`** (`E = 3.19`, structured code).  
**Structural MoE scaling `[derived]`:** With 512 experts and top-10 routing, `E[unique(M)] = 512 × (1 - (502/512)^M)` = **`19.8` (`M=2`), `29.4` (`M=3`), `38.8` (`M=4`)** — nearly linear (`3.88×` routed expert bytes at `M=4`, jumping from `314 MB` to `1,221 MB/card`!).

| Tier | `K` (`M`) | `p` `[assumed]` | `E[acc]` | Head Mode | Draft (ms) | Verify (ms) | Step (ms) | **tok/s** | vs Raw |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **T1 (Hard Physics)** | 2 (3) | 0.70 | 2.19 | 32k shortlist (`1/8`) | 0.32 | 4.34 | 4.66 | **470.1** | 1.60× T1b |
| **T1 (Hard Physics)** | **3 (4)** | **0.70** | **2.53** | 32k shortlist (`1/8`) | 0.48 | 4.79 | 5.27 | **480.5** | **1.64× T1b** |
| **T2a (Well-Opt, G1 `0.782`)** | 2 (3) | 0.70 | 2.19 | 32k shortlist (`1/8`) | 0.47 | 6.36 | 6.82 | **321.0** | 1.58× T2a |
| **T2a (Well-Opt, G1 `0.782`)** | **3 (4)** | **0.70** | **2.53** | **32k shortlist (`1/8`)** | **0.70** | **7.05** | **7.75** | **326.7** | **1.61× T2a** |
| **T2a (Well-Opt, NO shortlist)** | 3 (4) | 0.70 | 2.53 | Full 262k head (`1.0`) | 1.84 | 7.05 | 8.89 | **284.8** | 1.41× T2a |
| **T2a (Sensitivity: low `p`)** | 3 (4) | 0.55 | 2.02 | 32k shortlist (`1/8`) | 0.70 | 7.05 | 7.75 | **260.4** | 1.29× T2a |
| **T2a (Sensitivity: high `p`)** | 3 (4) | 0.85 | 3.19 | 32k shortlist (`1/8`) | 0.70 | 7.05 | 7.75 | **411.0** | 2.03× T2a |
| **T2b (Well-Opt Target `0.85`+BF16r)** | **3 (4)** | **0.70** | **2.53** | **32k shortlist (`1/8`)** | **0.65** | **6.56** | **7.21** | **351.4** | **1.60× T2b** |
| **T3 (First Working, full head)** | 2 (3) | 0.70 | 2.19 | Full 262k head (`1.0`) | 1.95 | 11.52 | 13.47 | **162.6** | 1.46× T3a |
| **T3 (First Working, full head)** | 3 (4) | 0.70 | 2.53 | Full 262k head (`1.0`) | 2.92 | 12.77 | 15.69 | **161.4** | 1.45× T3a |
| **T3 (First Working + shortlist)** | 3 (4) | 0.70 | 2.53 | 32k shortlist (`1/8`) | 1.25 | 12.77 | 14.02 | **180.7** | 1.62× T3a |

*Key insight:* Without the 32k draft shortlist, `K=3` actually **regresses** below `K=2` in Tier 3 (`161.4` vs `162.6 tok/s`) and loses **42 tok/s** in Tier 2 (`284.8` vs `326.7 tok/s`), because running the full 262k LM head 3 times consumes `1.84–2.92 ms`!

### 2.3 Prefill (Chunk Sizes `M = 64, 128, 256, 512`, `L = 2048`)
**Component-wise physics `[derived]`:** At `M = 512`, dense trunk GEMMs (`1.28 GMAC/tok` crit -> `655 GMAC` vs `1.49 GB` weights -> `440 MAC/B`) are **DP4A compute-bound**, whereas routed experts (`512` unique experts = `16.08 GB/card` vs `10.0 tok/expert` -> `18.8 MAC/B < 31.9` MI50 ridge point) remain **HBM2-bound**, and `72` trunk collectives cross card `45`'s **`6.85 GB/s` x8 uplink** `[measured]`. MTP block 40 KV append (`eh_proj + attn_k/v + indexer_k`) is included.

| Tier (Calibration) | Chunk `M` | Dense (ms) | MoE (ms) | GDP (ms) | Attn+Idx (ms) | PCIe x8 (ms) | Aux/Quant (ms) | Disp (ms) | Total (ms) | **tok/s** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **T1a (Physics: INT8 star 1.0×)** | 128 | 6.0 | 17.6 | 0.3 | 1.0 | 5.4 | 0.0 | 0.0 | 30.3 | **4,227** |
| **T1a (Physics: INT8 star 1.0×)** | **512** | **23.9** | **19.2** | **1.2** | **3.8** | **19.0** | **0.0** | **0.0** | **67.2** | **7,623** |
| **T1b (Physics: FP16 star 1.0×)** | **512** | 23.9 | 19.2 | 1.2 | 3.8 | 37.1 | 0.0 | 0.0 | 85.3 | **6,002** |
| **T2a (Well-Opt: 28% DP4A, `0.60` MoE, INT8 star)** | 128 | 21.4 | 29.4 | 1.2 | 3.8 | 5.5 | 3.8 | 1.4 | 66.4 | **1,928** |
| **T2a (Well-Opt: 28% DP4A, `0.60` MoE, INT8 star)** | 256 | 42.8 | 31.7 | 2.4 | 7.7 | 10.0 | 7.5 | 1.4 | 103.4 | **2,475** |
| **T2a (Well-Opt Target: INT8 star 1.0×)** | **512** | **85.5** | **40.4** | **4.8** | **15.4** | **19.1** | **15.0** | **1.4** | **181.5** | **2,821** |
| **T2b (Well-Opt Conservative: 22% DP4A, FP16 ring)** | **512** | **108.8** | **51.4** | **6.0** | **19.2** | **49.3** | **22.0** | **1.5** | **258.3** | **1,982** |
| **T3a (First Batched: 15% DP4A, `0.30` MoE, FP16 a2a)** | 128 | 45.2 | 69.5 | 2.3 | 6.4 | 19.3 | 11.2 | 2.0 | 155.9 | **821** |
| **T3a (First Batched: 15% DP4A, `0.30` MoE, FP16 a2a)** | 512 | 180.8 | 84.1 | 9.0 | 25.6 | 73.7 | 45.0 | 2.0 | 420.3 | **1,218** |
| **T3b (First Verify-Fallback: `M=8`, serial GDP)** | 8 | 4.3 | 7.3 | 0.3 | 0.4 | 2.3 | 0.0 | 1.5 | 16.2 | **495** |

*Calibration check:* On this exact 3× MI50 rig, VegaJet measured **709 / 1,002.6 tok/s** (`M=128 / 512`) on Flint Q8_0, **487.5 / 924.5 tok/s** on Qwen4-35B-A3B (`M=128 / 512`), and **181–218 tok/s** on DS4.1-Flash unbatched fallback `[measured]`. Tier 3 (`495` fallback / `821–1,218` first batched) aligns directly with measured rig history.  
*Long-context prefill sensitivity (T2a, `M=512`):* `L=2K`: **2,821 tok/s**; `L=32K`: **2,301 tok/s** (`attn+idx = 56.4 ms`); `L=128K`: **1,481 tok/s** (`attn+idx = 179.5 ms`).

---

## 3. Clear Verdict on Owner Goals

1. **Raw `M=1` Decode — `200–300 tok/s`:**
   - **`300 tok/s` (`<= 3.33 ms/tok`): NOT ACHIEVABLE.** Even at the maximum HBM2 stream rate ever measured on MI50 (`eta = 0.972`, `816.4 GB/s`) with 73 mandatory BAR0 syncs (`12.0 µs`) and **zero** launch or compute overhead, verbatim GGUF hits `3.41 ms` (`293.0 tok/s`). Breaking 300 tok/s raw requires either lossy trunk re-quantization (Q4 trunk, disallowed) or XGMI hardware.
   - **`200 tok/s` (`<= 5.00 ms/tok`): ACHIEVABLE, AT THE RAZOR EDGE (`202.6–219.3 tok/s` well-optimized).** Crossing 200 tok/s is **binary-sensitive** to five mandatory engineering decisions: (1) abandon `3:2:3` in favor of even 32-aligned TP=3 (`+15.7 tok/s`), (2) persistent Layer Engine dispatch + G2 `1.44 µs` barriers (`+29.5 tok/s`), (3) `dwordx4` weight-streaming Q8/native-UE8M0-MXFP4 kernels hitting `eta >= 0.78–0.85` (`+25–42 tok/s`), (4) fuse routed `latent[768]` onto the mixer AR + col-shard `latent_up` onto the shared-expert AR + live G3 `12.8 µs` LL-BAR0 (`+21 tok/s`), and (5) pack the F32 router back to its native BF16 (`+7 tok/s`). Missing *any one* of (1)–(4) leaves raw decode stuck at **140–188 tok/s**.
2. **MTP Depth-3 Decode (`> raw`):**
   - **ACHIEVABLE (`327–351 tok/s` well-optimized at assumed `p=0.70`, `~1.60×` raw; `411 tok/s` at `p=0.85`).** Requires a **32k shortlist LM head** on the drafter (otherwise the 262k head eats `1.84 ms` across 3 draft steps, dropping speed to `285 tok/s`) and grouped `M=4` weight-once verify with per-row GDP snapshots.
3. **Prefill — `~1,500 tok/s`:**
   - **SOLIDLY ACHIEVABLE (`1,982–2,821 tok/s` at `M=512`, `L=2K`; `2,301 tok/s` at `L=32K`).** However, a naive bringup without batched grouped MXFP4 MoE, tiled DP4A Q8 GEMM, chunkwise WY GDP, and PCIe-x8-aware star/INT8 BAR0 will land at **`495–1,218 tok/s`** and miss 1,500.

---

## 4. Ranked Optimization Levers & Executed Iron Rule Proof Outputs

### 4.1 What the Iron Rule Can and Cannot Prove Right Now
- **CANNOT prove yet (fail-closed by design):** Promoting any NemoChonk wall-time speedup proposal to `PROVED` (`rc=0`) requires a **sealed, silicon-measured NemoChonk baseline** (`step_ms`, per-kernel MRI buckets, packet counts, measured VRAM ledger). Running `vj-math prove --model nemochonk_nano_tp3` today **fails closed with exit code `3` (`TAMPERED_SPEC`)** because `w33_anchors` is bound to `ds41_giga_fitq_tp3`. Fabricating a modeled baseline would violate the Iron Rule.
- **CAN prove / compute / enforce right now (executed below via [run_iron_rule_checks.py](file:///srv/dev-bulk/builds/m5n/neon/work/run_iron_rule_checks.py), full JSON in [iron_rule_outputs.json](file:///srv/dev-bulk/builds/m5n/neon/work/iron_rule_outputs.json)):**
  1. Cryptographic lock integrity of the rebuilt GGUF `nemochonk_nano_tp3` model + resident plan (`rc=0`).
  2. Exact VRAM residency & host-offload disproof (`vj-math offload --model nemochonk_nano_tp3`, `rc=0`).
  3. Exact lossless TP-sharding break-even verdicts on every replicated site in `nemochonk_nano_tp3` (`engine.bounded.dense_shard_audit`).
  4. Sealed `gfx906` static kernel occupancy, L1I cliff (`16 KiB` gate), and roofline bounds (`vj-math verify-code` + `engine.equations.calc_occupancy` / `calc_kernel_time_us`, `rc=0` / `rc=2`).
  5. Live `vj-math prove` (`rc=0` `PROVED` / `rc=2` `DISPROVED`) on the **sealed 3× MI50 DS4.1 rig baseline** for shared VegaJet engine mechanisms (explicitly labeled `[rig DS41 proxy, NOT NemoChonk baseline]`).

### 4.2 Raw `M=1` Waterfall (First Working `111.3 tok/s` → Well-Optimized `219.3 tok/s`) `[derived]`
| Step | Cumulative Change | Step (ms) | Delta (ms) | **tok/s** | Gain |
|---|---|---:|---:|---:|---:|
| 0 | First working baseline (`3:2:3`, FP16-scale MXFP4, `eta=0.60`, 340L, 101C) | 8.99 | — | **111.3** | — |
| 1 | **Lever 1:** Persistent Layer Engine v3 + fused glue (`340L→41L + 160 G2`, glue `1.20→0.43 ms`) | 7.10 | **−1.88 ms** | **140.8** | **+29.5 tok/s** |
| 2 | **Lever 2:** Weight-streaming Q8/MXFP4 kernels (`eta 0.60 → 0.782` G1 measured) | 6.02 | **−1.08 ms** | **166.0** | **+25.3 tok/s** |
| 3 | **Lever 3:** Fuse routed `latent[768]` onto mixer AR + live G3 LL-BAR0 (`101C@15.9 → 73C@12.8`) | 5.35 | **−0.67 ms** | **186.9** | **+20.8 tok/s** |
| 4 | **Lever 4:** Even 32-aligned TP=3 (`8:8:8`, `1376/1376/1344`) + native `UE8M0` MXFP4 + shard `latent_up` | 4.94 | **−0.42 ms** | **202.6** | **+15.7 tok/s** |
| 5 | **Lever 5:** `dwordx4` Q8/MXFP4 (`eta 0.782 → 0.850`) + BF16 router (`176.2 → 88.1 MB`) | 4.56 | **−0.38 ms** | **219.3** | **+16.7 tok/s** |

### 4.3 Ranked Optimization Levers with Executed Iron Rule Commands & Outputs

#### Rank 1 — Persistent Layer Engine Dispatch + Fused Glue + Strict `<= 16 KiB` L1I Cap (`−1.88 ms`, `+29.5 tok/s` Raw M=1)
Template-cache the 40-layer AQL ring (zero per-layer host rebuild, zero per-layer host sync), replace `340` individual `4.5 µs` AQL launches with `41` persistent dispatches + `160` G2 `1.44 µs` intra-GPU epoch barriers, and keep every kernel `.text <= 16,384 B` (v5 live silicon proved `30,324 B` incurs `+1.07 ms` L1I refill penalty).
- **Iron Rule negative control (NemoChonk monolithic megakernel `.text = 30,324 B` -> [proposals/m5n_k3_l1i_violation.json](file:///srv/dev-bulk/builds/m5n/neon/work/proposals/m5n_k3_l1i_violation.json)):**
  ```bash
  python3 math_engine/vj-math verify-code --proposal proposals/m5n_k3_l1i_violation.json \
    --actual-vgpr 62 --actual-spills 0 --actual-dispatches 40 --actual-grid 360 --actual-text-bytes 30324
  ```
  **Exit code: `2` (`DISPROVED`)** — `{"ok":false,"status":"DISPROVED","verdict":"DISPROVED","violations":["L1I"]}`. Sealed `calc_kernel_time_us` computes **`t_l1i_us = 1,071.5 µs` (`+1.07 ms`)** L1I penalty `[derived from measured v5 law]`.
- **Iron Rule rig proof `[rig DS41 proxy, NOT NemoChonk baseline]` (`fusion_chain` -> [fusion_gu_m12_act_repeat128.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/radical_examples/fusion_gu_m12_act_repeat128.json)):**
  ```bash
  python3 math_engine/vj-math prove --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 \
    --proposal math_engine/radical_examples/fusion_gu_m12_act_repeat128.json
  ```
  **Exit code: `0` (`PROVED`)** — `291.9 -> 294.6 tok/s (+0.95%)`, `eliminated_launches=40`, `eliminated_aql_us=360.0`, `roundtrip_us=12.32`, `lock_verified=true`.

#### Rank 2 — Weight-Streaming `dwordx4` Q8_0 (GDP/Trunk) & Native `UE8M0` MXFP4 Routed-Expert Kernels (`−1.08` to `−1.34 ms`, `+25–42 tok/s` Raw M=1)
GDP (`701.5 MB/card`, 33% of active bytes; `wk 9216×3072` is the largest trunk matrix) + routed experts (`314.4 MB/card`) + LM head (`285.2 MB/card`) = **62% of active bytes**. Use `global_load_dwordx4` (`<=40 VGPR` -> 6 waves/SIMD -> `occ_eta=0.95` for Q8_0; `<=48 VGPR` -> 5 waves/SIMD -> `occ_eta=0.92` for E2M1 `v_perm_b32` + `v_dot4_i32_i8` with native `UE8M0` scales). Write every kernel with runtime `M` (`M=1..4` weight-once for decode/MTP).
- **Iron Rule proposal JSONs:** [proposals/m5n_k1_gdp_stream.json](file:///srv/dev-bulk/builds/m5n/neon/work/proposals/m5n_k1_gdp_stream.json) and [proposals/m5n_k2_mxfp4_expert.json](file:///srv/dev-bulk/builds/m5n/neon/work/proposals/m5n_k2_mxfp4_expert.json).
- **Fail-closed prove check on unmeasured NemoChonk model:**
  ```bash
  python3 math_engine/vj-math prove --hw 3x_mi50_gfx906 --model nemochonk_nano_tp3 \
    --proposal proposals/m5n_k1_gdp_stream.json
  ```
  **Exit code: `3` (`TAMPERED_SPEC`)** — `{"ok":false,"status":"TAMPERED_SPEC","error":"wrong baseline role or bundle identity"}` (proves Iron Rule refuses unmeasured NemoChonk promotion until a live baseline is sealed).
- **Static kernel gate & sealed gfx906 physics (`verify-code` + `calc_occupancy`/`calc_kernel_time_us`):**
  ```bash
  python3 math_engine/vj-math verify-code --proposal proposals/m5n_k1_gdp_stream.json \
    --actual-vgpr 38 --actual-spills 0 --actual-dispatches 32 --actual-grid 240 --actual-text-bytes 9216
  python3 math_engine/vj-math verify-code --proposal proposals/m5n_k2_mxfp4_expert.json \
    --actual-vgpr 46 --actual-spills 0 --actual-dispatches 28 --actual-grid 240 --actual-text-bytes 12288
  ```
  **Exit codes: `0` (`DIAGNOSTIC_ONLY`, `violations=[]`) for both.** Sealed gfx906 physics:
  - `vj_m5n_gdp_q8_dx4_stream`: `6.0 waves/SIMD`, `occ_eta=0.95`, `HBM=0.88 ms`, `VALU=0.03 ms`, `L1I=0.00 ms`, `limiting_bound=HBM`.
  - `vj_m5n_moe_mxfp4_ue8m0_stream`: `5.0 waves/SIMD`, `occ_eta=0.92`, `HBM=0.41 ms`, `VALU=0.02 ms`, `L1I=0.00 ms`, `limiting_bound=HBM`.

#### Rank 3 — Collective Consolidation (`101 → 73` BAR0 Collectives), Live G3 `12.8 µs` LL-BAR0 & Async Overlap (`−0.67 ms`, `+20.8 tok/s` Raw M=1)
Concatenate routed-MoE `latent_partial[768]` onto the mixer all-reduce (`3840` FP16 elems = `7.68 KB`, zero extra collectives because `shortcut_moe_pos1` runs in parallel with the mixer, while respecting non-linear `RMSNorm(latent)` afterwards). Upgrade BAR0 from W33 (`15.9 µs`) to G3 LL-BAR0 (`12.8 µs`), and overlap BAR0 wire behind local compute where possible.
- **Iron Rule rig proof `[rig DS41 proxy, NOT NemoChonk baseline]` (`async_bar0_overlap` -> [async_bar0_wob_ar_repeat128.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/radical_examples/async_bar0_wob_ar_repeat128.json)):**
  ```bash
  python3 math_engine/vj-math prove --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 \
    --proposal math_engine/radical_examples/async_bar0_wob_ar_repeat128.json
  ```
  **Exit code: `0` (`PROVED`)** — `291.9 -> 299.5 tok/s (+2.61%)`, `overlap_savings_us=1012.0`, epoch ordering protocol verified.
- **Iron Rule negative control (disproving bad EP3/uncompensated dispatch explosion):**
  ```bash
  python3 math_engine/vj-math prove --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 \
    --proposal math_engine/examples/disproved_ep3_120_dispatches.json
  ```
  **Exit code: `2` (`DISPROVED`)** — rejects `+120` uncompensated dispatches (`dispatch delta 120 <= 0`).

#### Rank 4 — Even 32-Aligned TP=3 Sharding (`8:8:8`, `1376/1376/1344`), Native `UE8M0` MXFP4, & Iron Rule `dense_shard_audit` (`−0.42 ms`, `+15.7 tok/s` Raw M=1)
Switch the packer from `3:2:3` (which penalizes cards `0` and `2` by `+12.5%` on every sharded weight = `+205 MB/card` = `+0.31 ms` for zero latency benefit at `M=1`!) to **even 32-aligned TP=3**, keep native `UE8M0` MXFP4 (`-18.5 MB/card` vs `VJ_E2M1_G32`), and col-shard `ffn_latent_up` onto the shared-expert all-reduce (`-46.8 MB/card`).
- **Executed Iron Rule `engine.bounded.dense_shard_audit` on rebuilt & sealed `nemochonk_nano_tp3` (`12.80 µs` LL-BAR0, `839.7 GB/s`, break-even = `16.12 MB/layer` at `eta=1.0`, `12.61 MB/layer` at `eta=0.782`):**

| Replicated Site in `nemochonk_nano_tp3` | Bytes/Layer | Saving/L (`µs`) | Coll/L (`µs`) | Net/L (`µs`) | Net/Token (ms) | Iron Rule Verdict |
|---|---:|---:|---:|---:|---:|---|
| `blk.N.ffn_gate_inp.weight` (F32 router, 28L, own AR, `eta=1.0` / `0.782`) | 6.29 MB | 4.99 / 6.39 | 12.80 | −7.81 / −6.41 | −0.219 / −0.180 | **`NET_NEGATIVE`** (keep replicated!) |
| `blk.N.ffn_latent_down.weight` (Q8_0, 28L, own AR) | 2.51 MB | 1.99 | 12.80 | −10.81 | −0.303 | **`NET_NEGATIVE`** (keep replicated!) |
| `blk.N.ffn_latent_up.weight` (Q8_0, 28L, own AR) | 2.51 MB | 1.99 | 12.80 | −10.81 | −0.303 | **`NET_NEGATIVE`** |
| `blk.N.ffn_latent_up.weight` (**riding shared-expert AR, 0 extra colls**) | 2.51 MB | **1.99** *(2.54 @ 0.782)* | **0.00** | **+1.99** | **+0.056** *(+0.071)* | **`NET_POSITIVE`** (DO THIS!) |
| `sattn_kv + indexer` (8L, own AR) | 3.81 MB | 3.02 | 12.80 | −9.78 | −0.078 | **`NET_NEGATIVE`** (keep replicated!) |
| `shared_experts` (counterfactual, 28L, `eta=1.0` / `0.782`) | 26.74 MB | 21.23 / 27.15 | 12.80 | +8.43 / +14.35 | +0.236 / +0.402 | **`NET_POSITIVE`** (proves sharding pays!) |
| `mtp.nextn.eh_proj` (1L, `eta=1.0` / `0.782`) | 20.05 MB | 15.92 / 20.36 | 12.80 | +3.12 / +7.56 | +0.003 / +0.008 | **`NET_POSITIVE`** (`+22.7 µs` over `K=3`!) |

#### Rank 5 — 32k Draft LM-Head Shortlist + Adaptive `K` for MTP (`−1.14 ms/step`, `+41.9 tok/s` MTP: `284.8 → 326.7 tok/s`)
The full 262k LM head is `285.2 MB/card` (`80.8%` of each draft step). Shortlisting to 32k (`1/8` vocab, `35.7 MB/card`, already proven on VegaJet DS41 via `VJ_DS41_LMHEAD_SHORTLIST_FAST`) cuts `K=3` draft time from `1.84 ms` to `0.70 ms` (lossless after trunk verification!). Pair with `AdaptiveK` (`K=2` when `p < 0.65`, `K=3` when `p >= 0.70`).
- **Iron Rule rig proof `[rig DS41 proxy, NOT NemoChonk baseline]` (`phrase_mtp` -> [phrase_mtp_prose64_M4.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/radical_examples/phrase_mtp_prose64_M4.json)):**
  ```bash
  python3 math_engine/vj-math prove --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 \
    --proposal math_engine/radical_examples/phrase_mtp_prose64_M4.json
  ```
  **Exit code: `0` (`PROVED`)** — `74.6 -> 89.8 tok/s (+20.37%)`, exact incremental routed-expert + BAR0 verify cost priced (`+1.237 ms`).

#### Rank 6 — Prefill Quartet: Tiled Q8 DP4A GEMM + CSR-Grouped MXFP4 MoE + Chunkwise WY GDP + Star/INT8 BAR0 (`495 → 2,821 tok/s`)
- **Tiled Q8_0 × Q8_1 DP4A GEMM (`M=512`):** Adapt VegaJet's existing [vj_prefill_gemm_q8.hip](file:///srv/dev/projects/vegajet-m5n/ops/kernels/vj_prefill_gemm_q8.hip) (`64×64` tile, `<=64 VGPR`, `0` spill). Proposal: [proposals/m5n_k4_prefill_q8_gemm.json](file:///srv/dev-bulk/builds/m5n/neon/work/proposals/m5n_k4_prefill_q8_gemm.json).
  ```bash
  python3 math_engine/vj-math verify-code --proposal proposals/m5n_k4_prefill_q8_gemm.json \
    --actual-vgpr 60 --actual-spills 0 --actual-dispatches 160 --actual-grid 1024 --actual-text-bytes 8192
  ```
  **Exit code: `0` (`DIAGNOSTIC_ONLY`, `violations=[]`)**. Sealed `calc_kernel_time_us`: `4.0 waves/SIMD`, `VALU=23.82 ms`, `HBM=2.04 ms`, **`limiting_bound=VALU`** (confirming compute-bound dense prefill).
- **Star/Tree Topology Rooted on `0c`/`48` + INT8 Quantized Bulk AllReduce (`−30.2` to `−54.6 ms` at `M=512`):** Because `0c ↔ 48` runs at `12.98 GB/s` while `<pci-45>` is capped at `6.85 GB/s` `[measured]`, have card `45` send `1.0×` partial to `0c`, reduce `0c ↔ 48` over x16, and return `1.0×` sum to `45` (cutting `45`'s traffic `2×` vs all-to-all), and quantize bulk prefill activations to INT8 (`1 B/elem`), slashing `M=512` PCIe wire time from **`73.7 ms` → `19.1 ms`** (`+840 tok/s`!).
- **CSR-Grouped MXFP4 MoE + Chunkwise WY GDP + Exact Indexer Grid Trimming:** Reuse VegaJet's grouped MoE CSR and WY chunked recurrence patterns, and trim sparse-attn indexer grids to active `L` (never launch `max_ctx=1M` empty WGs — **Iron Rule rig proof `[rig DS41 proxy]`** [proved_prefill_grid_trim.json](file:///srv/dev-bulk/builds/m5n/neon/work/math_engine/examples/proved_prefill_grid_trim.json): **Exit code `0` (`PROVED`)**, `39.0 -> 98.4 tok/s`, `+152.55%`).

#### Rank 7 — BF16 Router Packing (`−88.1 MB/card`, `−0.13 ms`, `+5–7 tok/s`) & 100% HBM2 Residency Proof (Zero Offload)
- **BF16 Router (`ffn_gate_inp.weight`):** Source weights in Mistral 5 Nano are BF16 (`INTERFACES.md`), upcast to F32 in the GGUF (`176.16 MB/card` replicated). Storing router weights in BF16 cuts `88.1 MB/card` (`−0.134 ms` at `eta=0.782`; Q8_0 would cut `129.4 MB/card` = `−0.197 ms` subject to a strict top-10 routing parity gate).
- **Executed Iron Rule `vj-math offload` proof on rebuilt & sealed `nemochonk_nano_tp3` (confirming zero offload is strictly optimal):**
  ```bash
  python3 math_engine/vj-math offload --hw 3x_mi50_gfx906 --model nemochonk_nano_tp3 --mode cpu_moe --offload-frac 0.0 --batch 1
  python3 math_engine/vj-math offload --hw 3x_mi50_gfx906 --model nemochonk_nano_tp3 --mode cpu_moe --offload-frac 0.1 --batch 1
  python3 math_engine/vj-math offload --hw 3x_mi50_gfx906 --model nemochonk_nano_tp3 --mode pcie_stream --offload-frac 0.1 --batch 1
  ```
  - `f=0.0` (100% HBM2): **Exit code `0` (`OK`)**, `vram_used_gib_per_gpu=[18.026, 18.012, 17.645] <= 30.2`, `pure_gpu_ms=2.481`, `tok_s=403.1`, `bottleneck=HBM2_BOUND`.
  - `f=0.1` `cpu_moe`: **Exit code `0` (`OK`)**, drops to `222.0 tok/s` (`−45%`).
  - `f=0.1` `pcie_stream`: **Exit code `0` (`OK`)**, drops to `157.3 tok/s` (`−61%`, `bottleneck=PCIE_H2D_BOUND`).

---

## Appendix — Reproduction & Artifacts Created in This Workspace
1. [build_nemochonk_spec.py](file:///srv/dev-bulk/builds/m5n/neon/work/build_nemochonk_spec.py) — Rebuilds `math_engine/specs/{models,plans}/nemochonk_nano_tp3.json` from `inputs/gguf_tensors.tsv`.
2. [forecast.py](file:///srv/dev-bulk/builds/m5n/neon/work/forecast.py) → [forecast_results.json](file:///srv/dev-bulk/builds/m5n/neon/work/forecast_results.json) — Reproduces every component, VRAM, audit, waterfall, and 3-tier number in this document.
3. [run_iron_rule_checks.py](file:///srv/dev-bulk/builds/m5n/neon/work/run_iron_rule_checks.py) → [iron_rule_outputs.json](file:///srv/dev-bulk/builds/m5n/neon/work/iron_rule_outputs.json) — Runs every Iron Rule CLI command (`seal_specs.py --verify`, `vj-math list`, `vj-math offload`, `vj-math prove`, `vj-math verify-code`) and Python API audit (`dense_shard_audit`, `calc_occupancy`, `calc_kernel_time_us`).
4. NemoChonk proposal JSONs: [proposals/m5n_k1_gdp_stream.json](file:///srv/dev-bulk/builds/m5n/neon/work/proposals/m5n_k1_gdp_stream.json), [proposals/m5n_k2_mxfp4_expert.json](file:///srv/dev-bulk/builds/m5n/neon/work/proposals/m5n_k2_mxfp4_expert.json), [proposals/m5n_k3_l1i_violation.json](file:///srv/dev-bulk/builds/m5n/neon/work/proposals/m5n_k3_l1i_violation.json), [proposals/m5n_k4_prefill_q8_gemm.json](file:///srv/dev-bulk/builds/m5n/neon/work/proposals/m5n_k4_prefill_q8_gemm.json).
