# Neon Lane — Route to >= 250 tok/s RAW (<= 4.0 ms/step) on 3x MI50 (TP=3)

Model: `unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL` (lossless native `Q8_0` dense, `Q4_K`/`Q5_K`/`Q6_K` experts, `Q6_K` LM head, `BF16` PLE/indexer, `Q5_K` MTP dense, host `IQ4_NL` embed + `Q8_0` PLE table).
Hardware: 3x AMD Instinct MI50 (`gfx906`, 32 GB HBM2, 840 GB/s peak HBM, 60 CUs/card, PCIe Gen4: cards 0 & 2 x16 = 12.98 GB/s BAR0, card 1 `<pci-45>` x8 = 6.85 GB/s BAR0).
Iron Rule status: `qwen4_35b_a3b_udq4kxl_tp3` and `qwen4_35b_a3b_udq4kxl_replica` are sealed in `gate/math_engine/specs/models/` (exact 32-aligned sharding `6/5/5` QK & Full-Q heads, `12/10/10` V heads, `192/160/160` FF, `82784/82784/82752` vocab); `iron-rule inspect` currently exits 3 (`wrong baseline role or bundle identity`) until a measured card baseline is sealed. All numbers below are derived directly from the sealed `qwen4_35b_a3b_udq4kxl_tp3.json` byte tables, `3x_mi50_gfx906.json` hardware constants, and measured MI50 anchors from `COMMON.md` UPDATE 1 & UPDATE 11.

---

## 1. Exact Active Bytes per Card on TP=3 (`M = 1`, Rank 0 Critical Path)

Rank 0 sits on a PCIe x16 card and holds the larger 32-aligned shard (`6/16` QK & Full-Q heads, `12/32` V heads, `192/512` FF, `82,784/248,320` vocab). Rank 1 sits on PCIe x8 (`<pci-45>`) with the lighter shard (`5/10/160`), so Rank 1 finishes compute slightly early and starts pushing BAR0 cells across the slower x8 link before Rank 0 arrives.

| Component | Exact Bytes on Rank 0 | Source | Notes |
|---|---:|---|---|
| Linear attn (`30L`: `qkv+z+a+b`, `ssm_out`, Q8_0) | 402.7 MB | DERIVED (`qwen4_35b_a3b_udq4kxl_tp3.json`) | 10.08 + 3.34 MB/L |
| Linear GDN state `S` (`30L`: `12 x 128 x 128 x 4B` R+W) | 47.2 MB | DERIVED (model geometry) | 1.57 MB/L R+W |
| Full attn (`10L`: `q+k+v`, `attn_o` Q8_0 + `idx_qk` BF16) | 148.7 MB | DERIVED (`qwen4_35b_a3b_udq4kxl_tp3.json`) | + ~1 MB KV at short ctx, +42 MB at 2k ctx |
| Hyper-Connections (`81` sites: `down_inject` + `up`, Q8_0, replicated) | 363.8 MB | DERIVED (`qwen4_35b_a3b_udq4kxl_tp3.json`) | 4.49 MB/site (replicated avoids 81 extra ARs = +0.81 ms) |
| Routed experts (`40L`, top-8, `FF=192`: Q4_K/Q5_K up, Q5_K/Q6_K down) | 250.6 MB | DERIVED (`qwen4_35b_a3b_udq4kxl_tp3.json`) | 273.7 MB incl. K-quant scale/hi-bit planes |
| Shared expert (`40L`, `FF=192`, Q8_0) | 50.1 MB | DERIVED (`qwen4_35b_a3b_udq4kxl_tp3.json`) | 1.25 MB/L |
| Router (`40L`, `256 x 2048`) | 83.9 MB (F32) / 41.9 MB (BF16) | DERIVED (`qwen4_35b_a3b_udq4kxl_tp3.json`) | Sealed spec models BF16 (41.9 MB); F32 verified first |
| PLE (`blk.1`: `ple_key` + `ple_value` BF16) | 41.9 MB | DERIVED (`qwen4_35b_a3b_udq4kxl_tp3.json`) | 1 site only |
| LM Head (`82,784 x 2048`, Q6_K) | 139.1 MB | DERIVED (`qwen4_35b_a3b_udq4kxl_tp3.json`) | Local 64-WG top-2 argmax, 0 logit transfer |
| **Total Active Bytes / Token (Rank 0)** | **1,528 MB** (1,486 MB w/ BF16 router) | **DERIVED** (matches sealed `M1 = 1.4863 GB` + 47 MB GDN state) | **HBM floor: 1.82 ms @ 840 GB/s, 2.09 ms @ 730 GB/s** |

---

## 2. Why Baseline `build_v6` Alone Is ~5.5 ms (~180 tok/s) — And Exact Route to <= 3.7 ms (>= 270 tok/s RAW)

### Measured / Derived Timing Anchors
- **AQL dispatch gap**: `4.0 us/launch` (**MEASURED**, `COMMON.md` UPDATE 11, claude build2 MI50; also consistent with `m5n` MEASURED `4.2 us`).
- **Large GEMV HBM BW**: `730 GB/s` (**MEASURED**, `COMMON.md` UPDATE 11 output head).
- **Short low-occupancy GEMV BW**: `240–350 GB/s` (**MEASURED**, `COMMON.md` UPDATE 11) — caused by `< 2 WGs/CU` (e.g. `hc_down_inject` 65 WGs, `hc_up_mix` 64 WGs, TP=3 `moe_up` only 54 WGs on rank 0 / 45 WGs on ranks 1–2!).
- **On-chip 60-WG L2 sense-reversing barrier** (all 60 WGs resident on 60 CUs at <=40 VGPR): `~0.5 us` (**ESTIMATE**, to be measured directly on MI50).
- **Self-validating 8-byte BAR0 cell exchange (`ar_cells<2>`, 1024 cells = 2048 fp16)**: `~10.0 us` standalone (**DERIVED** from `m5n` MEASURED `11.5–12.8 us` flag-based AR minus the 2nd flag roundtrip; `~6.0 us` net when producer GEMV pushes cells directly into BAR0 as WGs finish).

### Step-by-Step Optimization Ladder (Each in Its Own Commit & Measured Independently)

| Step | Optimization (Files) | Launches Removed | Bytes / BW Gain | Forecast Delta (ms) | Cumulative Raw Step (ms / tok/s) |
|---|---|---:|---|---:|---:|
| **Base (`e4c3a42`)** | Unified engine `build_v6`: 73 strict-gated kernels, fused `ar_hc_combine`, `gemv_set`, `lin_conv+L2`, `hc_down_epi+hc_up_mix` (`ops/kernels/q4/*.hip`, `tools/q4/q4_runtime.hpp`) | 597 launches, 80 ARs | 1,528 MB @ ~600 GB/s eff (2.55 ms HBM + 2.39 ms launch + 0.80 ms BAR0) | — | **5.74 ms (174 tok/s)** FORECAST |
| **Opt 1 (Occupancy + Wide Loads)** | (a) `vj_q4_gemv_m1_q8_k2k`: pre-stage `K<=2048` in LDS (0 barriers in loop) + 2-tile wide prefetch; (b) `vj_q4_hc_down_4w`: 1 row/WG = 260 WGs (17 waves/CU vs 4.3); (c) `vj_q4_hc_up_mix_q8`: 4-stream prefetch before first wait; (d) `vj_q4_moe_up_m1_hiocc`: `grid=(ff/8, 9)` = 216 WGs (14.4 waves/CU vs 3.6!) writing 7 KB L2-hot f32 + quantize in `moe_down` (`vj_q4_gemv.hip`, `vj_q4_hc_ple.hip`, `vj_q4_kquant.hip`) | 0 | Raises short-GEMV BW from ~300 to ~650+ GB/s (`hc_down` -0.25 ms, `hc_up` -0.15 ms, `moe_up` -0.25 ms) | **-0.65 ms** (ESTIMATE) | **5.09 ms (196 tok/s)** FORECAST |
| **Opt 2 (Fused Conv+GDN + FullPrep+Pool + IdxQK)** | (a) `vj_q4_lin_conv_gdn_m1`: each V-head WG computes its `Q[hk], K[hk], V[hv]` conv1d+SiLU+L2 in 1.5 KB LDS right into GDN; (b) merge `idx_q`+`idx_k` into `[640,2048]` `idx_qk` (launched concurrently w/ `full_qkv`); (c) fuse `idx_pool` into `vj_q4_full_prep` (`vj_q4_lin_attn.hip`, `vj_q4_full_attn.hip`, `q4_gguf_load.hpp`) | **-50 launches** (547 left) | -50 × 4.0 us (-0.20 ms) + eliminates 30 `qkv` HBM roundtrips (-0.05 ms) | **-0.25 ms** (DERIVED) | **4.84 ms (207 tok/s)** FORECAST |
| **Opt 3 (Fused Router+TopK + BF16 Router)** | `vj_q4_router_fused_m1`: 65 WGs compute logits + `sh_gate`, last WG (via L2 atomic counter) runs softmax + top-8 directly from L2 cache. Optional BF16 router (`-42 MB` after real-weight top-8 parity check) (`vj_q4_moe.hip`, `q4_gguf_load.hpp`) | **-40 launches** (507 left) | -40 × 4.0 us (-0.16 ms) + -42 MB HBM (-0.06 ms) | **-0.22 ms** (DERIVED) | **4.62 ms (216 tok/s)** FORECAST |
| **Opt 4 (Fused `Out + Direct BAR0 Push + AR + HC Combine + Next Norm + HC Down`)** | Resident 60-WG kernel (`vj_q4_out_ar_hc_down_m1`, 256 threads/WG, <=40 VGPR): WGs compute `lin_out`/`full_o`/`moe_down` AND push `ar_cells<2>` directly over BAR0 as tiles finish -> 0.5 us L2 sync -> 4 WGs poll `ar_cells` (PCIe transit overlapped with GEMV tail!), run `hc_combine` + `next_norm` -> 0.5 us L2 sync -> all 60 WGs run `hc_down_inject` from L2-hot `xq[8192]`! (`ops/kernels/q4/vj_q4_tp3_fused.hip`, `q4_runtime.hpp`) | **-160 launches** (347 left) | -160 × 4.0 us (-0.64 ms) + 80 × 3.5 us overlapped BAR0 push (-0.28 ms) + 160 × 0.5 us L2 sync (+0.08 ms) + L2-hot `xq` (-0.04 ms) | **-0.88 ms** (DERIVED/ESTIMATE) | **3.74 ms (267 tok/s)** FORECAST |
| **Opt 5 (Merge `hc_up_mix` into Resident 60-WG `hc_site` or `qkv`/`router`)** | Extend resident 60-WG `vj_q4_out_ar_hc_down_m1` with `hc_up_mix` (or separate fused `hc_down + sync + hc_up` for layer 0 / PLE / head) if VGPR <= 40 stays clean (`ops/kernels/q4/vj_q4_tp3_fused.hip`) | **-80 launches** (267 left) | -80 × 4.0 us (-0.32 ms) + 80 × 0.5 us sync (+0.04 ms) | **-0.28 ms** (ESTIMATE) | **3.46 ms (289 tok/s)** FORECAST |

---

## 3. Forecasts for Raw, MTP, Prefill, and Multi-Chat (FORECAST — NOT MEASURED)

| Workload | Topology | Forecast | Key Drivers |
|---|---|---:|---|
| **Raw decode (1 chat, short ctx)** | TP=3 (`--ranks 3`) | **3.5–3.8 ms/step (263–285 tok/s)** | 1.49 GB/card @ ~680 GB/s (2.19 ms) + 267–347 launches (0.95–1.10 ms) + 80 overlapped BAR0 ARs (0.48 ms) |
| **MTP decode (1 chat, depth=3 + DraftGate)** | TP=3 (`--ranks 3`) | **390–450 tok/s** | 1 MTP draft = ~0.35 ms (1 full+MoE Q5_K layer + Q6_K head); 4-row verify = ~5.2 ms (+1.5 ms for ~22 extra experts/L); at 65–75% acceptance (~2.3–2.6 tok/step) over ~5.8 ms = **~400–450 tok/s** |
| **Prefill (512 / 2048 / 8000, `chunk = 32`)** | TP=3 (`--ranks 3`) | **3,500–5,000 tok/s** | `chunk=32` uses `TM=16` dense Q8 (`gemv_m16_q8`, `gemv_set_m16_q8`: reads 1.21 GB dense only 2x!) + Grouped-by-Expert MoE (`moe_up_grp`/`moe_dn_grp`, 5.59 GB/card) + in-register GDN (`32x` less state HBM). Per 32-tok chunk: ~8.5 ms HBM + ~1.0 ms launch/AR ≈ **9.5 ms -> ~3,370 tok/s** (and with `TM=32` or `chunk=16` tuning up to ~4,500 tok/s). Note: strictly `chunk <= 32` per card 45 safety policy. |
| **Multi-chat 4 chats** | TP=3 vs DP=3 | **~750–850 tok/s total** (TP=3, ~200 tok/s/chat) | TP=3 wins at B=4 (`2.26 GB/card` vs `5.1 GB/card` on 1 card) |
| **Multi-chat 8 / 16 / 24 chats** | **DP=3** (`3 x ranks=1`) | **8c: ~1,050 / 16c: ~1,550 / 24c: ~2,000–2,300 tok/s total** (85–95 tok/s/chat) | Zero BAR0 overhead; `TM=8` Q8 dense (`gemv_m8_q8`, `gemv_set_m8_q8`, `hc_up_mix_m8_q8`, `lm_head_m8_q6k`) streams dense & head weights **ONCE** for 8 chats/card (24 total!) + Grouped MoE streams unique experts once! |

---

## 4. What Would Refute This Plan (Falsifiable Checkpoints)

1. **HBM efficiency ceiling**: If `Opt 1` (260-WG `hc_down`, 4-stream prefetch `hc_up`, 216-WG `moe_up`, barrier-free `K<=2048` Q8 GEMV) measures `< 580 GB/s` aggregate effective BW on card 0 `--profile` (making HBM > 2.65 ms on TP=3), then 250 tok/s cannot be reached without cutting active bytes (e.g. further weight-layout or K-quant inner-loop optimization) or eliminating even more launches.
2. **BAR0 x8 tail latency**: If `ar_cells<2>` on card 1 (`<pci-45>`, PCIe x8) measures `> 13 us` even when overlapped with GEMV tail (`80 × 13 us = 1.04 ms`), total step would exceed `4.0 ms` unless fewer BAR0 roundtrips or tighter rank-1/rank-0 compute skew is used (e.g. giving card 1 `4` heads / `128` FF if x8 stalls).
3. **Resident 60-WG L2 barrier overhead or VGPR spill**: If `vj_q4_out_ar_hc_down_m1` exceeds 48 VGPRs (failing `vj_strict_gate.py`) or if 60-WG L2 sense-reversing barrier measures `> 1.5 us` on `gfx906` (e.g. L2 thrashing between WGs), we fall back to separate `out_ar` + `hc_combine_down` kernels and verify via `--profile` whether 60-WG fusion wins.
4. **BF16 router quality check**: If converting F32 router weights to BF16 changes top-8 expert selection on >1% of tokens or degrades perplexity vs `UD-Q4_K_XL` llama.cpp, we keep F32 router (costs +0.06 ms, still well under 4.0 ms).

---

## 5. File Ownership Map (for Final Merge)

- `ops/kernels/q4/q4_abi.hpp`, `ops/kernels/q4/q4_dev.hiph`: shared ABI, SRD helpers, zero-mul32 Q4_K/Q5_K/Q6_K/Q8/Q4 dot primitives, DPP quantizer.
- `ops/kernels/q4/vj_q4_gemv.hip`: `TM=1/4/8/16` Q8/Q4 GEMV & merged `gemv_set` kernels (+ Opt 1 `K<=2048` barrier-free wide-prefetch path).
- `ops/kernels/q4/vj_q4_hc_ple.hip`: HC norm/down/up/combine, PLE dilated conv, 64-WG LM head + argmax, `ar_hc_combine`, `rollback_conv` (+ Opt 1 260-WG `hc_down` & 4-stream prefetch `hc_up`).
- `ops/kernels/q4/vj_q4_lin_attn.hip`: fused `lin_conv+L2`, in-register GDN + zero-copy MTP replay (+ Opt 2 fused `lin_conv_gdn_m1`).
- `ops/kernels/q4/vj_q4_full_attn.hip`: Q/K norm + partial IMRoPE, QSA block pool + binary-search top-512, Flash GQA (+ Opt 2 fused `full_prep_pool`).
- `ops/kernels/q4/vj_q4_moe.hip`, `vj_q4_kquant.hip`, `vj_q4_moe_grp.hip`: lossless Q4_K/Q5_K/Q6_K/BF16 GEMV/MoE/LM-head, Grouped-by-Expert MoE (+ Opt 1 216-WG `moe_up`, Opt 3 fused `router_topk`).
- `ops/kernels/q4/vj_q4_tp3_fused.hip` (Opt 4/5): resident 60-WG `out + direct BAR0 ar_cells + hc_combine + next_norm + hc_down` kernel.
- `tools/q4/{q4_gguf_repack.hpp,q4_gguf_load.hpp,q4_runtime.hpp,vj_q4_engine.cpp}`: 8-thread lossless GGUF loader, unified TP=3 / DP=3 / 1-card HSA runtime, exact MTP `spec_decode` loop, `--suite` & `--profile`.
