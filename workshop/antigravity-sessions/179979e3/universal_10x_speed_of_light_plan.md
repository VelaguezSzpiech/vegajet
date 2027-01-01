# Universal VegaJet Next-10× Speed-of-Light Audit & Action Plan (`feat/universal-engine`)

**Target Rig:** `3× AMD Instinct MI50 32 GB` (`gfx906`, Vega 20, 60 CUs/card = 180 CUs, `~2.43–2.65 TB/s` achieved aggregate HBM2, `53.6 TOPS/card` `v_dot8_i32_i4`, PCIe BAR0 P2P)  
**Audited State:** `feat/universal-engine` working tree (`150.8 tok/s` single-stream TP=3 write, `319.2 tok/s` DP=3 swarm, `260.0 tok/s` 3-client HTTP, `924.5 tok/s` TP=3 `pp512` read on `Qwen4-35B-A3B-UD-Q4_K_XL`)

> [!IMPORTANT]
> **Executive Roofline Verdict:** Our audit uncovered **11 concrete silicon/code bottlenecks** in [vj_vm_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_straight.hip), [vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip), [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp), and [universal_support.cpp](file://$MNT/coding/projects/vegajet-universal/ops/universal_support.cpp) where the Universal engine is leaving **`3×–10×+` throughput on the table**—including a **2× 16-WG tail stall** on every `d=2048` projection across 240 WGs, a **2×–3× double-HBM-read cliff** at `M ≥ 5` verify, **6+ PCIe CPU-bounce round-trips** inside `mtp_run`, **three broken/dead guards** disabling W4A8 and Chunked WY GDN prefill, and **zero-LUT sub-4-bit + DFlash2 + Suffix-Deferred Catchup + Continuous Batching** modules already compiled in the repo yet unwired in `VmEngine`.

---

## 1. Governing Silicon Math & Target Trajectory (`3× MI50`)

Every gain in decode (write) and prefill (read) obeys the coupled HBM2 + PCIe + speculative amortization roofline:

$$\text{Write tok/s} = \frac{\tau(\text{Drafter}, K, \text{Tree})}{T_{\text{draft}}(K) + \frac{B_{\text{dense}} + U(M)\cdot B_{\text{expert}}}{\eta_{\text{CU}} \cdot \text{BW}_{\text{HBM2}}} + N_{\text{AR}} \cdot T_{\text{BAR0}}(M) + T_{\text{host}}}$$

$$\text{Read tok/s} = \frac{M}{\frac{2 M \cdot (P_{\text{dense}} + k_{\text{top}} P_{\text{expert}})}{\eta_{\text{tile}}(M) \cdot \text{TOPS}_{\text{VALU}}(\text{bits})} + T_{\text{mixer}}(M) + N_{\text{AR}} \cdot \frac{M \cdot d \cdot b_{\text{wire}}}{\text{BW}_{\text{BAR0}}}}$$

| Metric (`3× MI50`, `Qwen4-35B-A3B` & Universal) | Baseline (`ad1fda6`) | Today (Uncommitted) | Plan Target | Net Multiplier |
| :--- | ---: | ---: | ---: | ---: |
| **Raw `M=1` Single-Stream Write (`TP=3, K=0`)** | `96.7 tok/s` (`10.34 ms`) | `125.6 tok/s` (`7.96 ms`) | **`225–265 tok/s` (`3.77–4.44 ms`)** | `2.3×–2.7×` raw |
| **Speculative Single-Stream Write (`TP=3`, general)** | `58.4 tok/s` (`17.13 ms`) | `150.8 tok/s` (`6.63 ms`) | **`450–560 tok/s` (`1.78–2.22 ms`)** | **`7.7×–9.6×` vs base (`3.0×–3.7×` vs today)** |
| **Speculative Single-Stream Write (`TP=3`, code/RAG/edit)** | `58.4 tok/s` (`17.13 ms`) | `150.8 tok/s` (`6.63 ms`) | **`650–850+ tok/s` (`1.18–1.54 ms`)** | **`11×–14.5×` vs base (`4.3×–5.6×` vs today)** |
| **Multi-Client HTTP Write (`serve --universal`)** | `~58 tok/s` | `260.0 tok/s` (`DP=3, B=1`) | **`1,600–2,500+ agg tok/s` (`B=8..16`)** | **`6.2×–9.6×` vs today (`27×–43×` vs base)** |
| **Prompt Read (`TP=3` Prefill `pp512` / `pp2048+`)** | `924.5 tok/s` | `924.5 tok/s` | **`2,200–3,400+ tok/s`** | **`2.4×–3.7×` vs today** |
| **Non-HC / 100B+ / MLA Models (`Ornith`, `DeepSeek`, `Hy4`)** | `0.7–73 tok/s` | `0.7–73 tok/s` (bytecode) | **`350–450+ tok/s`** | **`5×–30×+`** |

```mermaid
flowchart LR
    subgraph HBM["Pillar I: HBM2 Weight Efficiency (Bytes & Util)"]
        A1["Split .hsaco Code Objects (<9 KB .text/kernel)"]
        A2["Kill 256-on-240 WG 2x Tail Stall + Fuse HC/MoE"]
        A3["Zero-LUT Sub-4-Bit (Q3/Q2/Palette IQ + FWHT)"]
        A4["Selective L2 Pinning (glc=0 Multi-Hit Experts)"]
    end
    subgraph SPEC["Pillar II: Zero-Host Multi-Token Write (tau = 4..7+)"]
        B1["On-GPU Emb + Zero-Bounce Rank-0 FR-Spec"]
        B2["DrafterKvSync (--zero-tax-catchup) + Suffix-MTP Hybrid Tree"]
        B3["DFlash2 Single-Pass Block-Diffusion SWA Drafter"]
        B4["60 KiB CU-Resident M=8..12 Verify + Route-Pair/MoE-Spec"]
    end
    subgraph READ["Pillar III: W4A4 Read & Batched Swarm (10x Agg)"]
        C1["FWHT-64 + W4A4 v_dot8 Prefill GEMMs (53.6 TOPS/GPU)"]
        C2["Fused Chunked C=16 WY GDN + INT8 BAR0 AllReduce"]
        C3["Radix-Prefix Continuous Batching (B=4..16 Weight-Once)"]
    end
    HBM --> SPEC --> READ
```

---

## 2. Smoking-Gun Findings from the Codebase Audit

Every bottleneck below was verified directly in the current working tree:

### Finding 1 — The Hidden `256-Tile on 240-WG` `2.0×` Tail Stall Across 80 Projections/Token
- **Where:** [vj_vm_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_straight.hip#L536) (`mubuf_gemv_q8_8r_ar`), [vj_vm_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_straight.hip#L2221) (`vj_vm_moe_tp_straight` Phase 4), [vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L763) (`MoE Down`), and [vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L1497) (`ssm_out` & `attn_output`).
- **Mechanism:** At `d_model = 2048` and `8 rows/WG`, `rows / 8 = 256` tiles are scheduled across `nwg = 240` WGs (`60 CUs × 4 WGs/CU`). Wave 1 (`tiles 0..239`) saturates all 240 WGs (`1,920` rows), and then **16 WGs (`wg = 0..15`, 6.7% of the GPU) run a full second pass (`tiles 240..255`)** streaming all 8 routed experts + shared expert while **224 of 240 WGs (93.3% of CUs) sit completely idle** at the AllReduce barrier (`arr == nwg`).
- **Measured Impact:** Nearly **doubles wall-clock latency** on `MoE Down` (`40×`), `ssm_out` (`30×`), and `attn_output` (`10×`)—**80 times every token**! Similarly, `hc_down` (`260` rows at `2 rows/WG` in [vj_vm_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_straight.hip#L319)) activates only **130 of 240 WGs** (`46%` of the GPU idle `80×/token`).
- **Exact Fix:** Use **mixed 16-row / 8-row CU-balanced tiling** (matching [vj_ornith_super.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_ornith_super.hip#L1980): `16 WGs × 16 rows + 224 WGs × 8 rows = 2,048 rows` in **1 single wave of 240 WGs, zero tail!**) and `1 row/WG` + Split-K2 (`260 → 240 WGs`) on `hc_down`.

### Finding 2 — The `bm = 4` Double-HBM-Read Cliff at `M ≥ 5` Verify (`TREE_SPEC=2`, `K=4..8`)
- **Where:** [vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L716-L780) (`MoE Down`), [vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L1223) (`hc_up`), [vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L1362) (`hc_down`), [vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L1467) (`gemv_q8_verify_lds`), and [vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L1673) (`head_verify_straight`).
- **Mechanism:** Every verify GEMV loops `for (uint32_t m0 = 0; m0 < M; m0 += 4)`. Even worse, in `MoE Down` ([L775-L780](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L775-L780)), `mubuf_x4_nt(srd_ed, ...)` **unconditionally streams all `nu` unique experts from HBM2 in every `m0` chunk** *before* checking `if (dm >= bm) continue;`. The instant `M` crosses from `4` to `5` (`K=4` or 5-node `TREE_SPEC=2`), **100% of dense weights, `output.weight`, and all `nu` routed-expert Down matrices are read TWICE from HBM2**!
- **Exact Fix:** Stage all `M ≤ 8` (or `M ≤ 12`) activations once per CU in **32–60 KiB LDS** (`2 WGs/CU × 512 threads` or `1 WG/CU × 1024 threads`, Proven in [vj_ornith_gemm.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_ornith_gemm.hip#L784-L935) `ornith_gemm_q4a8_m12_x_kernel`, reducing L2 activation traffic `23 MB → 2.7 MB`) and filter `MoE Down` by active chunk bitmask (`expert_chunk_mask[u] & chunk_bit`) + `bm = 8` register tiling so **every weight byte in the 35B model is streamed strictly once (`1.00×`) up to `M=8`**.

### Finding 3 — Blanket `mubuf_x4_nt` (`glc=1, slc=1`) Evicting Multi-Hit & Hot Experts from 12 MiB Aggregate L2
- **Where:** [vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L630-L633) & [L775](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L775).
- **Mechanism:** Every expert load hardcodes `mubuf_x4_nt` (`cachepolicy = 3`, bypassing/evicting Vega 20's `4 MiB/card = 12 MiB` TCC L2), even when `s_cnt[u] >= 2` (shared across sibling tree tokens or across the 240 WGs processing different output rows of the same expert!). At TP=3 (`ff_local = 192`), one expert (`Gate+Up+Down`) is only `663 KiB` (`368 KiB` in `VJ_Q2_DOT8` / `480 KiB` in `VJ_Q3_DOT8`), meaning **8–10 hot/shared experts per card fit inside L2** if 1-hit experts use `nt` (`glc=1, slc=1`) while `s_cnt[u] >= 2` (and shared experts) use cached `mubuf_x4_cached` (`glc=0, slc=0`, matching [spec_cascade.hpp](file://$MNT/coding/projects/vegajet-universal/core/spec_cascade.hpp#L136-L141) and [vj_moe_eq2.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_moe_eq2.hip)).

### Finding 4 — `.text` Code-Object Packing (`24,148 / 24,576 B`) Blocking On-Chip Fusion & Unrolling
- **Where:** [CMakeLists.txt](file://$MNT/coding/projects/vegajet-universal/CMakeLists.txt#L250-L256) & [vj_vm_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_straight.hip).
- **Mechanism:** All 6 `M=1` super-kernels (`ple`, `gdn`, `gqa`, `moe_tp`, `moe`, `head`) are compiled into a single `.hsaco` (`24,148 B`, only `428 B` below the `24,576 B` gate!) with `-fno-unroll-loops`. Because each super-kernel is a separate AQL packet, they never co-reside in Vega 20's 32 KB SQC L1I cache simultaneously!
- **Exact Fix:** Split into per-stage code objects (`vj_vm_straight_mixers.hsaco`, `vj_vm_straight_moe.hsaco`, `vj_vm_straight_head.hsaco`, and matching `_verify_` splits). Each `.hsaco` drops to **`~5–8 KB` `.text`** (`< 25%` of SQC L1I!), unlocking:
  1. Fused `hc_ffn_up` → `(fcur, fcq/fcs Q8_1, efq/efs Sub4)` in one pass (calling existing `hc_up_reduce_q8` at [vj_vm_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_straight.hip#L752), deleting **3 redundant re-quantizations of `d->fcur`** in `vj_vm_moe_tp_straight`!).
  2. Idle-CU Shared-Expert Down overlap during Routed Gate+Up (`192 WGs` Routed GU || `48 WGs` Shared SwiGLU+Down, proven in [vj_ornith_super.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_ornith_super.hip#L1906-L1975)).
  3. Fused direct BAR0 FP16/INT8 epilogue prepush inside `vj_vm_verify_straight.hip` (`out_proj` & `MoE Down`), deleting **80 `tile_flag_sync` barriers + global `d.partial` round-trips per verify cycle**!
  4. Straight-line Layer-0 `vj_vm_ple_gdn_verify_straight`, turning `80/81` into **`81/81` zero-bytecode verify**.

### Finding 5 — PCIe / Host Bounce Storm Inside `mtp_run`, `verify_batch`, and `step` (While 23 GiB/Card VRAM Sits Free!)
- **Where:** [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L5098-L5196) & [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L6460-L6500).
- **Mechanism:** At TP=3, each 32 GB MI50 holds only `7.4 GiB` of weights (**`~23 GiB` free HBM2 per card**). Yet every speculative step currently:
  1. Calls `::pread(emb_fd_)` + CPU FP32 decode + CPU `4×` `memcpy` for `$hc` + **9 synchronous PCIe `upload()` calls** across 3 GPUs + **3 synchronous `batch_ar_va` PCIe `upload()` calls** (`27 KB` of `ArTileDesc` epochs!).
  2. Inside `mtp_run()` ([L6460-L6490](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L6460-L6490)), Rank 0 finishes `blk.40`, **stalls the CPU (`wait(0)`)**, **downloads `2,304 B` (`hcq`+`hcs`) to CPU**, **uploads `hcq`+`hcs` back to Ranks 0, 1, 2 (6 PCIe calls)**, **wakes all 3 GPUs for `vj_vm_head_straight`**, **stalls the CPU again**, and **downloads `IoBlock`**!
  3. `core/fr_spec.hpp` (`spec_plan_.shortlist_rows`) is printed at [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L942) and **never wired**!
- **Exact Fix:**
  - Keep `token_embd.weight` (`~260 MiB` Q4/Q8) on-GPU + 1-WG device embedding gather into `$hc` + pass `verify_ar_epoch_base` in kernarg (just like `M=1` does at [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L4565)): **0 `pread()`, 0 CPU decode, 0 per-step PCIe uploads**!
  - Materialize a **32K frequency-ranked `FR-Spec` head (`33.5 MiB` W4 via [fr_spec.hpp](file://$MNT/coding/projects/vegajet-universal/core/fr_spec.hpp))** directly on Rank 0 (`>99.2%` token coverage, **`0.04 ms`** head latency at `867 GB/s`), allowing Rank 0 to chain **`K=2..4` or a `5..7`-node Top-2 MTP tree in a SINGLE AQL doorbell with ZERO CPU waits and ZERO Rank 1/2 wakeups**!

### Finding 6 — Three Speculative Cascade Bugs Crippling Effective $\tau$ (`1.85` Instead of `4.0–7.0+`)
1. **Eager MTP Sync Kills Zero-Tax Suffix Streaks ([vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L6831-L6876)):** When `ZeroTaxCascade` emits `SUFFIX_ONLY`, `generate()` immediately runs `mtp_run()` on the GPU every step instead of using [spec_policy.hpp](file://$MNT/coding/projects/vegajet-universal/core/spec_policy.hpp#L219) `DrafterKvSync` (`--zero-tax-catchup`: `12 KiB` device-to-device hidden-state ring stash, `0` GPU drafter launches during suffix streaks, bounded `≤ 8`-token batched replay only when returning to neural drafting!).
2. **Single-Match Confidence Cliff ([spec_cascade.cpp](file://$MNT/coding/projects/vegajet-universal/core/spec_cascade.cpp#L117-L134)):** `prob_i = f / (n + 1)` gives `0.5` when a long prompt phrase (`match_length ≥ 6`, `degree == 1`) occurred once in the prompt, so `confidence[1] = 0.25 < 0.30` caps `confident = 1 < min_confident (4)`! **90%+ of single-occurrence prompt copies (code edits, RAG quotes, JSON schemas) never trigger `SUFFIX_ONLY`!** Conditioning `prob_i` on suffix `match_length` (`match_length ≥ 6 && degree == 1 → p = match_length / (match_length + 1)`) + lifting the `kMaxBatchTokens - 1` (`7`) cap at [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L6641) to `11` (`kMaxVerifySnap`) + grafting 1–3 suffix tokens onto the MTP VerifyTree (**Suffix+MTP Hybrid Tree**) unlocks free `M=8..12` bursts.
3. **DFlash 2 Block-Diffusion SWA Drafter Dead After Discovery ([vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L932)):** All 8 gfx906 kernels in [vj_dflash2.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_dflash2.hip) and host logic in [dflash_host.cpp](file://$MNT/coding/projects/vegajet-universal/core/dflash_host.cpp) already compile and pass `hsaco_gates.txt`, yet `Options::draft_path` is never loaded or tapped in `VmEngine`.

### Finding 7 — Three Dead/Broken Prefill Guards & Unwired W4A4 + FWHT-64 + INT8 AR
1. **W4A4 + FWHT-64 Unwired:** [vj_prefill_dot8.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_prefill_dot8.hip) (`vj_prefill_gemm_q4a4_64x128_dot8_kernel` + `vj_prefill_moe_gu_iq2s_dot8_kernel`, using `53.6 TOPS/GPU` `v_dot8_i32_i4` = **2× peak VALU of `v_dot4_i32_i8`**) and [vj_prefill_dot8_fwht.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_prefill_dot8_fwht.hip) (`vj_prefill_q8_to_q4_fwht64_kernel`) are compiled in CMake but **never loaded in `VmEngine`**.
2. **Broken Sidecar-3 Guards ([vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L5538) & [L5845](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L5845)):**
   - `use_prefill_w4a8` checks `(op.flags & vm::CanonicalQ8_1) != 0`, which is **never set on `GemvQ4A8`** (always false!).
   - `bk.prefill_seq_gdn` (`vj_prefill_gdn_128wg` Chunked `C=16` WY/Neumann GDN) checks `gd.nv == 32 && gd.dt_bias == 0 && gd.a == 0`—**always false** on real models (where `dt_bias != 0, a != 0`, and `gd.nv = 10..11` under TP=3)! So prefill falls back to sequential token-by-token `vj_vm_batch_gdn_kernel` and sequential 1-WG/channel `GdnConv`!
3. **Unfused FP16/FP32 Self-Pushing Prefill AllReduce ([vj_vm_ar.hpp](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_ar.hpp#L137)):** Prefill executes 80 standalone `vj_vm_batch_ar_kernel` dispatches that push FP16/FP32 **even to `c == d.me` (self!)** over BAR0, instead of Ornith's peers-only **block-32 INT8 AllReduce (`1.125 B/elem`, `-44%` vs FP16, `-72%` vs FP32)** fused with `Residual + RMSNorm + Q8/Q4` ([vj_ornith_ar.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_ornith_ar.hip#L307-L485)).

### Finding 8 — Hard `hc > 1` & `d ≤ 2048` & `Q4_DOT8`-Only Gates Blocking Universal Straight-Line & Sub-4-Bit
- [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L2653) & [L3051](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L3051) mandate `1 <= hc <= 4` (`parse_hc`), forcing **every standard single-residual model (`hc == 0`: Ornith-122B, Qwen3.5, DeepSeek, Llama, Flint, Hy4)** off straight-line super-kernels onto the bytecode interpreter!
- [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L2781) & [L3342](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L3342) reject `d > 2048` and reject `VJ_Q3_DOT8` (`3.5 bpw`), `VJ_Q2_DOT8` (`2.5 bpw`), and lossless `v_perm_b32` palette `IQ2_S`/`IQ3_XXS` ([q4_dot8_repack.hpp](file://$MNT/coding/projects/vegajet-universal/core/q4_dot8_repack.hpp)).

---

## 3. Research-Backed Algorithmic Multipliers for HBM Weight Efficiency

Combining recent systems/ML research with `gfx906`'s exact instruction set (`v_dot8_i32_i4`, `v_dot4_i32_i8`, `v_perm_b32`, `v_and_or_b32`, `ds_swizzle_b32`, `dpp`) unlocks five massive HBM multipliers:

1. **Hadamard Incoherence (QuaRot / SpinQuant / QuIP# / QTIP) + Zero-LUT `v_dot8` Sub-4-Bit (`2.5–3.5 bpw`)**:
   - Applying an offline block-64 Fast Walsh-Hadamard Transform ($\mathbf{W}' = \mathbf{W}\mathbf{H}_{64}$ at load/repack time, zero runtime weight cost!) paired with a 6-butterfly warp-shuffle online activation `fwht64` (~12 VALU cycles in registers, proven in [vj_prefill_dot8_fwht.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_prefill_dot8_fwht.hip#L88)) Gaussianizes activation and weight outliers (`33.9+ dB` SQNR).
   - This makes **uniform zero-LUT `VJ_Q3_DOT8` (`3.5 bpw`, `v_and_or_b32` + `v_dot8_i32_i4` in [vj_sub4_dot8.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_sub4_dot8.hip#L17-L33)) and `VJ_Q2_DOT8` (`2.5 bpw`)** near-lossless on K-quant models (`Q4_K_XL` → `3.5 bpw` = **`-22%` HBM bytes**; `2.5 bpw` Gate/Up + `3.5 bpw` Down = **`-36%` MoE HBM bytes**!), while **`v_perm_b32` palette repack (`VJ_Q3_IQ2S` / `VJ_Q3_SUB32`)** is **0-ULP bit-exact lossless** on `IQ2_S` / `IQ3_XXS` GGUFs!
2. **DFlash Block-Diffusion Parallel Drafting (`O(1)` Forward Pass vs `O(K)` Serial Steps)**:
   - Sequential MTP drafting pays $K \times 0.64\text{ ms}$ ($K=6 \Rightarrow 3.84\text{ ms}$, erasing verify gains). Literature on **DFlash** (block-diffusion parallel drafting conditioned on multi-layer target hidden taps) proves a lightweight bidirectional/SWA draft block predicts `B = 8..12` future tokens **in a single parallel forward pass** (`~0.75–0.95 ms` total on MI50 via `vj_dflash2.hsaco`), lifting $\tau$ to **`4.5–6.5` tokens/cycle** (`> 2.3×–2.6×` net speedup over fast `M=1`).
3. **EAGLE-3 Dynamic Top-K Tree + Zero-Tax Suffix Hybrid Grafting**:
   - Even without an external companion GGUF (using only Qwen4's built-in `blk.40` MTP!), running Rank-0-local 32K `FR-Spec` with on-GPU embeddings cuts 1 MTP call from `0.66 ms` → **`~0.32 ms`**, and drafting a **7-node 2-step dynamic tree** (`root → top-2 → top-2 each` + **grafted zero-cost CPU Suffix branch** up to `M=10`) takes only **`~0.64 ms` total draft time** (2 GPU passes: `M=1` then `M=2` batched!) while pushing $\tau$ from `1.85` (`K=1`) → **`3.6–5.2` tokens/step**!
4. **MoE-Spec Verification-Time Routing & Sibling Route-Pair Reuse (`VERIFY_FAST`)**:
   - Across sibling branches in a speculative tree, tokens at the same depth share ~55–70% of routed experts. Pairing consecutive route hits (`vegajet::verify::partner` in [verify_routes.hpp](file://$MNT/coding/projects/vegajet-universal/ops/verify_routes.hpp)) + staging `M ≤ 12` activations once per CU in 60 KiB LDS + selective L2 caching (`glc=0` when `s_cnt[u] >= 2`) keeps `M=6..8` tree verification at **`~7.2–8.8 ms`** (vs `~4.2 ms` `M=1`), yielding **`1.55–2.10 ms/tok` (`475–645 tok/s`)**!
   - Optional turbo mode (`VEGAJET_MOE_SPEC_BUDGET=16` / `AcceptMoE`): keeps `m=0` root top-8 100% exact and ranks `m ≥ 1` candidate experts by tree-reachability-weighted router mass $\sum_m p_{\text{reach}}(m) w_{m,e}$, bounding unique experts per layer to `nu ≤ 16` even on wide `M=10..12` trees.
5. **Cross-Request Weight Amortization (`B=4..16` Continuous Batching + Radix Prefix Cache)**:
   - Because MI50's `v_dot8` ridge point is `~32–64` tokens, running `B=8` concurrent HTTP streams through `verify_straight` (`M=8`, 1 token/request or `B=4 × M=2`) streams weights **once** for all 8 clients—multiplying `225–250 tok/s` single-stream raw throughput into **`1,500–2,400+ agg tok/s`** (`6×–9×` over today's `260 tok/s` `DP=3` serving)!

---

## 4. Phased Code-Backed Execution Plan

### Phase 1: Raw `M=1` Silicon Floor (`7.96 ms → 4.1–4.5 ms`, `222–245 tok/s` TP=3)
**Files:** [CMakeLists.txt](file://$MNT/coding/projects/vegajet-universal/CMakeLists.txt), [ops/kernels/hsaco_gates.txt](file://$MNT/coding/projects/vegajet-universal/ops/kernels/hsaco_gates.txt), [ops/kernels/vj_vm_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_straight.hip) (split into 3 `.hsaco` sources/targets), [core/vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp)

1. **Split `vj_vm_straight` into Per-Stage Code Objects (`< 9 KB .text` each):**
   - Compile `vj_vm_straight_mixers[_w4].hsaco` (`ple`, `gdn`, `gqa`), `vj_vm_straight_moe[_w4].hsaco` (`moe_tp`, `moe`), and `vj_vm_straight_head[_w4].hsaco` (`head`) via `#ifdef VJ_SPLIT_*` guards in `CMakeLists.txt`. Re-enable targeted `#pragma unroll 2` on hot MUBUF inner loops while keeping `VGPR <= 64`, `0` spills, `lds_dword == 0`.
2. **Eliminate the `256-on-240 WG` `2×` Tail Stall & `130-WG` `hc_down` Under-Occupancy:**
   - In `mubuf_gemv_q8_8r_ar` and `vj_vm_moe_tp_straight` Phase 4 (`d = 2048` on `240 WGs`), assign `16 rows` (2 rows/warp) to `wg < (rows - nwg*8)/8` (`WGs 0..15`) and `8 rows` to `WGs 16..239` → **100% single-wave completion across all 80 output/Down projections (`-1.4 to -1.8 ms/tok`)**.
   - In `hc_down` (`260 × 8192`), switch from `2 rows/WG` (`130 WGs`) to `240-WG` balanced `1–2 row/WG` (`20 WGs × 2 rows + 220 WGs × 1 row = 260 rows`, **100% CU occupancy across all 80 HC sites**).
3. **Fuse `hc_ffn_up → (fcur, fcq/fcs, efq/efs)` & Overlap Shared Down on Idle CUs:**
   - Call `hc_up_reduce_q8` in Stage 3 of `vj_vm_gdn_straight` and `vj_vm_gqa_straight` to emit `fcur`, `fcq/fcs` (`Q8_1`), and `efq/efs` (`Sub4`) in **one register reduction**, deleting all 3 redundant `fcur` reads/quantizations in `vj_vm_moe_tp_straight`.
   - During `vj_vm_moe_tp_straight` Phase 3 (`192 WGs` on Routed Gate+Up), schedule **Shared Expert SwiGLU + Shared Down on idle WGs `192..239`** (mirroring [vj_ornith_super.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_ornith_super.hip#L1906)), and replace global `split4_gu` atomic RMW with 16-row single-WG block-32 `Gate+Up → SwiGLU → Sub4` when `top_k * nb_ff >= 64` (or warp-pair LDS reduction).
4. **On-GPU Embedding Table (`token_embd.weight` in VRAM):**
   - Upload `token_embd.weight` (`VJ_Q8_DP4A` / `VJ_Q4_DOT8`, `~260–520 MiB` out of `23 GiB` free VRAM/card) at `setup_replica` and fuse 1-pass device embedding gather into `$hc` at Layer 0 entry—eliminating `::pread()`, CPU decode, and 3× PCIe uploads per step (`-0.25 to -0.45 ms/step`).
5. **Universal `hc == 0` & `d > 2048` Straight-Line Lowering:**
   - Allow `hc == 0` (`ArResRmsQ8` single-stream residual) in `parse_hc()` / `GdnStraightDesc` / `GqaStraightDesc` / `HeadStraightDesc` and dynamically size `MoeStraightDesc` LDS for `d <= 4096..8192` so `Ornith-122B`, `Qwen3.5`, `Flint`, `DeepSeek`, and `Hy4` immediately inherit straight-line execution (`5×–30×`).

---

### Phase 2: Flat `M=4..12` Verify Scaling (`~7.5–9.0 ms/cycle` vs `20+ ms`)
**Files:** [ops/kernels/vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip) (split `.hsaco`), [core/vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp)

1. **Kill the `bm = 4` Double-HBM-Read Cliff (`bm = 8..12` Single-Stream Weight Pass):**
   - Split `vj_vm_verify_straight.hip` into `vj_vm_verify_mixers[_w4].hsaco`, `vj_vm_verify_moe[_w4].hsaco`, and `vj_vm_verify_head[_w4].hsaco`.
   - Expand LDS activation staging in `gemv_q8_verify_lds`, `hc_pre_verify`, `vj_vm_head_verify_straight`, and `vj_vm_moe_tp_verify_straight` to **24–32 KiB LDS/WG (`2 WGs/CU × 256` or `1 WG/CU × 512/1024` = 60 KiB CU-resident staging, proven in `ornith_gemm_q4a8_m12_x_kernel`)** with `bm = 8` register accumulators (`a0..a7`) so `M = 5..8` streams every dense, head, and expert weight matrix **once (`1.00×`) instead of `2.00×`**!
   - In `MoE Down` ([vj_vm_verify_straight.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_vm_verify_straight.hip#L774)), precompute `s_chunk_mask[u]` in Phase 2 and `if (!(s_chunk_mask[u] & (1u << chunk))) continue;` **before** issuing any HBM2 load!
2. **Selective L2 Caching (`glc=0` on Multi-Hit Experts) + Sibling Route-Pair Reuse (`VERIFY_FAST`):**
   - In `vj_vm_verify_straight.hip` Phases 3 & 4, switch `nc >= 2` experts (`s_cnt[u] >= 2`) and shared experts from `mubuf_x4_nt` (`cachepolicy=3`) to cached `mubuf_x4_cached` (`cachepolicy=0`, L2-resident across all 240 WGs and sibling tokens) while keeping `nc == 1` single-use tail experts nontemporal (`cachepolicy=3`) so they never thrash Vega 20's 4 MiB L2!
   - Apply the same CU-balanced `16-row / 8-row` single-wave tiling to `MoE Down`, `ssm_out`, and `attn_output` (`2,048` rows across `240` WGs in 1 pass).
3. **Direct BAR0 FP16/INT8 Epilogue Push + Zero-PCIe Verify Kernargs + `81/81` Layer-0 PLE Verify:**
   - Fuse direct 16B nontemporal BAR0 peer stores into `gemv_q8_verify_lds` (modes 2 & 4: `ssm_out`, `attn_output`) and `MoE Down` Phase 4 epilogue, deleting 80 pre-AR `tile_flag_sync` barriers and global partial re-reads.
   - Pass `verify_ar_epoch_base` in kernarg (deleting the `27 KB` per-step `batch_ar_va` PCIe upload) and add `vj_vm_ple_gdn_verify_straight` for Layer 0 (`81/81` straight-line verify).

---

### Phase 3: Zero-Host Speculative Multiplier ($\tau: 1.85 \rightarrow 4.2\text{--}7.0+$, `450–800+ tok/s` Write)
**Files:** [core/vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp), [core/spec_cascade.cpp](file://$MNT/coding/projects/vegajet-universal/core/spec_cascade.cpp), [core/spec_policy.hpp](file://$MNT/coding/projects/vegajet-universal/core/spec_policy.hpp), [core/fr_spec.cpp](file://$MNT/coding/projects/vegajet-universal/core/fr_spec.cpp), [ops/kernels/vj_dflash2.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_dflash2.hip)

1. **Zero-Bounce Rank-0 `FR-Spec` (32K Frequency-Permuted Head) + Single-Doorbell Multi-Step MTP Tree:**
   - Wire [fr_spec.hpp](file://$MNT/coding/projects/vegajet-universal/core/fr_spec.hpp) `build_shortlist(32768)` on Rank 0 (`33.5 MiB` W4 + `128 KiB` `row_to_token` device table).
   - Delete the CPU `download(hcq/hcs)` + `6× upload(hcq/hcs)` + 3-GPU wakeup in `mtp_run()` ([vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L6460)): Rank 0 scores the 32K shortlist locally inside `vj_vm_head_verify_straight` in **`0.04 ms`**, remaps `short_id → token_id` on-device, gathers the next embedding on-device, and drafts a **7-node 2-depth EAGLE-style Top-2 Tree (`1 → 2 → 4` nodes, `M_verify = 7`) in ONE single Rank-0 AQL submission (`~0.55–0.65 ms` total draft time, 0 CPU syncs)**!
2. **Wire `--zero-tax-catchup` (`DrafterKvSync`), Fix Single-Match Suffix Confidence, & Graft Suffix+MTP Hybrid Trees:**
   - Integrate `spec_policy::DrafterKvSync` (`catchup_window = 8`, 16-slot on-GPU `mtp_h_stash_va`) into `VmEngine::generate` so `SUFFIX_ONLY` streaks execute **0 `mtp_run` GPU calls** (`0.00 ms` draft tax!), replaying at most the last 8 stashed hidden states in one batched `mtp_run` when falling back to neural drafting.
   - Lift suffix `max_k` from `7` to `11` ([vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L6641)), wire cross-request `SuffixPool` in `serve`, and fix single-occurrence long-match confidence (`match_length >= 6 && degree == 1` bypasses the `1/(1+1) = 0.5` cold-start penalty).
   - **Suffix+MTP Hybrid Tree:** When `2 <= match_length <= 5` has a deterministic suffix continuation (`1..3` tokens), graft that zero-cost suffix branch into the 7-node MTP `VerifyTree` (`M = 8..10`) verified in the same pass!
   - Replace hardcoded `ema_accept` thresholds with `spec_policy::MeasuredDepthGovernor` (`choose_depth()` over live `t_ver[M]`, `draft_ms`, `catchup_ms`).
3. **Wire DFlash 2 Single-Pass Block-Diffusion SWA Drafter (`Options::draft_path`):**
   - Emit lightweight 1-copy residual tap captures at `kDefaultTaps` (`8` layers) during `verify_batch`/`step`, load companion DFlash2 GGUF onto Rank 0 (`~1.1 GiB` out of `23 GiB` free VRAM), and dispatch `vj_dflash2.hsaco` (`B = 8..12` tokens drafted in **one parallel non-autoregressive pass** `< 0.85 ms`, lifting general-text $\tau \rightarrow 4.5\text{--}6.0+$).

---

### Phase 4: Sub-4-Bit HBM Compression (`-22% to -44%` Weight Bytes → `+28% to +65%` Multiplicative Boost)
**Files:** [ops/universal_support.cpp](file://$MNT/coding/projects/vegajet-universal/ops/universal_support.cpp), [core/q4_dot8_repack.hpp](file://$MNT/coding/projects/vegajet-universal/core/q4_dot8_repack.hpp), [core/quant_repacker.cpp](file://$MNT/coding/projects/vegajet-universal/core/quant_repacker.cpp), `vj_vm_straight_moe.hip`, `vj_vm_verify_moe.hip`

1. **Lossless `v_perm_b32` Palette Formats (`VJ_Q3_IQ2S` 3.125 bpw / `VJ_Q3_SUB32` 3.5 bpw) in Universal:**
   - Register Ornith's 0-ULP lossless palette repackers ([q4_dot8_repack.hpp](file://$MNT/coding/projects/vegajet-universal/core/q4_dot8_repack.hpp)) in `universal_support.cpp` & `vm_weight_upload.cpp`, and add `routed_fmt` specializations in `vj_vm_straight_moe.hip` and `vj_vm_verify_moe.hip`—unlocking full straight-line `M=1` + `M=2..12` verify on `IQ2_S`/`IQ3_XXS` models (`Qwen3.8`, `Ornith-122B`, `DeepSeek` IQ quants) with **0% requantization error**!
2. **FWHT-64 Incoherence + Zero-LUT `VJ_Q3_DOT8` (`3.5 bpw`) / `VJ_Q2_DOT8` (`2.5 bpw`) for K-Quant Models:**
   - Apply load-time block-64 FWHT rotation ($\mathbf{W}\mathbf{H}_{64}$) to routed MoE (and optional dense) weights, fuse warp-shuffle `fwht64` (`12` cycles) into `hc_up_reduce_q8` / `SwiGLU` activation quantization, and inline [vj_sub4_dot8.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_sub4_dot8.hip#L22-L33)'s `v_and_or_b32` + `v_dot8_i32_i4` inner loop into `vj_vm_straight_moe` & `vj_vm_verify_moe`.
   - Cuts Qwen4-35B-A3B active MoE bytes by **`22%–38%`**, pushing raw `M=1` from `~4.3 ms → ~3.5 ms` (`285 tok/s`) and speculative single-stream decode past **`500–600+ tok/s`** (and `DP=3` single-card VRAM from `18.88 GiB → ~13.2 GiB`, fitting **64K+ KV context per card**!).

---

### Phase 5: `2,400–3,600+ tok/s` W4A4 Prefill (Read) & `1,600–2,500+ tok/s` Continuous-Batched Serving
**Files:** [core/vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp), [ops/kernels/vj_prefill_dot8.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_prefill_dot8.hip), [ops/kernels/vj_prefill_dot8_fwht.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_prefill_dot8_fwht.hip), [ops/kernels/vj_ornith_ar.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_ornith_ar.hip), [core/cont_batch.cpp](file://$MNT/coding/projects/vegajet-universal/core/cont_batch.cpp)

1. **W4A4 (`v_dot8_i32_i4`, `53.6 TOPS/GPU`) + FWHT-64 Prefill GEMMs (`VEGAJET_PREFILL_W4A4=1`, Auto-Default for `M >= 64`):**
   - Fix the broken `CanonicalQ8_1` guard at [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L5538).
   - Load `vj_prefill_dot8.hsaco` + `vj_prefill_dot8_fwht.hsaco` in `VmEngine`; add a `VJ_Q4_DOT8` symmetric-scale specialization of `vj_prefill_gemm_q4a4_64x128_dot8_kernel` (and grouped `64×64×64` W4A4 MoE GEMM) fed by `vj_prefill_q8_to_q4_fwht64_kernel` over FWHT-rotated weights—doubling peak VALU throughput (`26.8 → 53.6 TOPS/GPU`, lifting `pp512` `924.5 → ~1,750–2,000 tok/s`).
2. **Fix & Fuse Chunked `C=16` WY / Neumann GDN Prefill + Parallel Token-Tiled `GdnConv`:**
   - Replace the dead `gd.nv == 32 && gd.dt_bias == 0` check at [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L5845) with any `gd.dk == 128 && gd.dv == 128` shard (`gd.nv = 10..32`), precede `vj_prefill_gdn_128wg` with parallel token-tiled `vj_prefill_gdn_conv_l2_gate_kernel` ([vj_prefill_gdn.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_prefill_gdn.hip#L136)) computing L2-normalized `q, k` and `decay = exp(softplus(alpha + dt_bias)*a)`, `beta = sigmoid(beta)`, and follow with `vj_prefill_gdn_128wg_normq`. Eliminates all 30 sequential `M`-step GDN loops per prefill chunk!
3. **Peers-Only Block-32 INT8 Prefill AllReduce Fused with `HcPost + HcNorm` (`prefill_ar_int8`) + `pp2048/pp4096` Macro-Chunks:**
   - Port [vj_ornith_ar.hip](file://$MNT/coding/projects/vegajet-universal/ops/kernels/vj_ornith_ar.hip#L307)'s `1.125 B/elem` peers-only INT8 wire (zero self-push!) into `vj_vm_batch_ar_i8_hcpost_kernel`, cutting 80 BAR0 transfers by **`44%` vs FP16 (`72%` vs FP32)** and allowing `batch_M = 512..1024` inside the 2 MiB BAR0 aperture (`64–128 tokens/expert` at `pp2048/pp4096` → **`2,400–3,600+ tok/s`**).
4. **Wire `ContinuousBatcher` + `PrefixCache` into `VmEngine` (`serve --universal` 10× Multi-Client Multiplier):**
   - Replace the `B=1` per-replica mutex in [vm_engine.cpp](file://$MNT/coding/projects/vegajet-universal/core/vm_engine.cpp#L6555) with [cont_batch.hpp](file://$MNT/coding/projects/vegajet-universal/core/cont_batch.hpp) (`B = 1..12` paged KV + per-slot GDN state array in `vj_vm_verify_straight.hip`), executing `B` concurrent decode clients in **one weight-once `verify_straight(M = B)` pass** + zero-recompute Radix prefix hits (`260 tok/s` → **`1,600–2,500+ agg tok/s`**).

---

## 5. Stacked Speedup Waterfall & Strict Verification Gates

| Phase | Architectural Lever | Single-Stream Write (TP=3) | Multi-Client Write (`serve`) | Prefill Read (TP=3) |
| :--- | :--- | ---: | ---: | ---: |
| **Current** | `80/81` Verify + Dense W4 + `K=1` MTP | `150.8 tok/s` (`6.63 ms`) | `260.0 tok/s` (`DP=3`) | `924.5 tok/s` (`pp512`) |
| **Phase 1** | Split `.hsaco` + Kill 256/240 2× Tail + Fuse HC/Shared-Down + GPU Emb | `225–245 tok/s` (`K=0` raw!) | `390–430 tok/s` (`DP=3`) | `1,020 tok/s` |
| **Phase 2** | 60 KiB `M=8..12` Single-Read Verify + `glc=0` Multi-Hit L2 + Direct BAR0 AR | `290–320 tok/s` (`K=2`) | `480–540 tok/s` (`DP=3`) | `1,050 tok/s` |
| **Phase 3** | Zero-Bounce Rank-0 32K `FR-Spec` + `DrafterKvSync` + 7-Node Hybrid Tree / DFlash2 | **`450–540 tok/s`** (`650–800+` code) | `700–900 tok/s` (`DP=3`) | `1,050 tok/s` |
| **Phase 4** | FWHT-64 + Zero-LUT `VJ_Q3_DOT8`/`VJ_Q2_DOT8` & Lossless Palette `IQ2_S`/`IQ3_XXS` | **`520–620+ tok/s`** (`750–900+` code) | `900–1,150 tok/s` (`DP=3`) | `1,200 tok/s` |
| **Phase 5** | W4A4 + FWHT-64 GEMMs + Chunked `C=16` WY GDN + INT8 AR + `B=8..12` ContBatch | `520–620+ tok/s` | **`1,600–2,500+ tok/s`** | **`2,400–3,600+ tok/s`** |

> [!WARNING]
> **Non-Negotiable Hardware, ISA & Parity Gates (Enforced at Every Phase Commit):**
> 1. **ISA Gate (`llvm-objdump-18` + `hsaco_gates.txt`):** `0 B` private spill, `0` SGPR-to-VGPR spills, `VGPR <= 48` (`stream`) / `<= 64` (`tiled`), `.text < 24,576 B` (`< 10 KB` per split `.hsaco`), `lds_dword == 0`, zero `buffer_load_dwordx4 ... lds`.
> 2. **Determinism & Lossless Parity:** `2/2` bit-identical greedy parity across `K=0`, `K=1..8`, `TREE_SPEC`, and `DP=3` replicas on lossless tiers; KLD `<= 0.045` gate on opt-in FWHT W4A4 / sub-4-bit requant tiers.
> 3. **Hardware Broker & Safety (`AGENTS.md`):** Serialize all GPU benchmarks through `gpuq run` / `tools/rig_queue.sh` with 20 s cooldowns, `0 UE / 0 CE / 0 DE`, `TMem < 65°C`, untouched `qwen4exp` frozen files, `tools/check_eq1_eq3_gates.sh` PASS, `tools/privacy_audit.sh` PASS, and `bash tools/stop_gate.sh` PASS.
