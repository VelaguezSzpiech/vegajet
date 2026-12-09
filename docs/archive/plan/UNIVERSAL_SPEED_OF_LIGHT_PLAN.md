# Universal Engine Speed-of-Light & HBM2 Efficiency Plan (`feat/universal-engine`)

**Date:** 2026-12-07  
**Target Hardware:** `3× AMD Instinct MI50 32 GB` (`gfx906`, Vega 20, `1,024 GB/s` theoretical HBM2 per card = `3,072 GB/s` aggregate, PCIe BAR0 P2P, no xGMI)  
**Baseline Locked At:** `feat/universal-engine` @ `ad1fda6` (`Qwen4-35B-A3B` raw `M=1` = `99.6–104.1 tok/s` / `9.60–10.04 ms/tok`; `K=1` spec verify = `64.6 tok/s` / `15.47 ms/tok`; `Flint Q8_0` raw `M=1` = `73.1 tok/s` / `13.69 ms/tok`; specialized `ornith` reference = `177.56 tok/s` / `5.63 ms/tok` raw, `190.83 tok/s` hybrid).

---

## 1. North Star & Governing Equation

**Goal:** Deliver **`+300% to +400%` (`4×–5×`)** universal inference speedup across any architecture (Dense GQA like Qwen-27B / Flint, Sparse MoE like Qwen MoE, Hybrid GDN/GQA, MLA like DeepSeek / GLM-5.3 / Hy4) by attacking **both** sides of the inference roofline simultaneously:

$$\text{tok/s} = \frac{\text{Achieved HBM2 Bandwidth (GB/s)}}{\text{Bytes Pulled from HBM2 per Output Token}}$$

### Hard Engineering Rules (Anti-Spinning-Wheels Policy)
1. **Ban `< 5%` micro-optimizations:** Do not spend sessions on `+0.1 tok/s` or `+0.9 µs` tweaks (e.g., LM-head split policies on `<1%` of bytes, minor barrier/flag micro-tweaks) while multi-millisecond structural gaps remain open.
2. **Measure before & after:** Every change must be justified by measured `s_memrealtime` / hardware counter data and verified against strict parity (`0 UE / 0 CE / 0 DE`).
3. **Fix universal primitives, not per-model hacks:** Every win must live in the universal execution/lowering/kernel layer so new models inherit it plug-and-play.
4. **Hardware safety:** Never alter power caps, clocks, `pp_table`, VBIOS, or `amdgpu` parameters; serialize GPU runs via `tools/rig_queue.sh`.

---

## 2. Pillar A — Maximize Raw & Effective HBM2 Saturation (Numerator: Push Toward `1,024 GB/s` / Card)

### A1. Close the `840 GB/s` vs `1,024 GB/s` Raw HBM2 Gap
- `doctor --bench` currently measures `841.2 / 746.3 / 839.7 GB/s` across the 3 MI50 cards (`2,427 GB/s` vs `3,072 GB/s` spec — ~`645 GB/s` aggregate gap).
- **Investigation targets:**
  - Verify whether the gap is kernel access pattern (MUBUF `dwordx4` vector width, `glc`/`slc` nontemporal streaming, wave occupancy, outstanding VMEM requests / `s_waitcnt` scheduling, bank/channel stride, memory-controller interleaving) vs fixed hardware limits (HBM2 refresh, ECC overhead, `150 W` board power cap throttling `mclk`/`sclk`).
  - Address **Card 1 straggler imbalance** (`746 GB/s` vs `841 GB/s`, ~12% slower): weight/tile sharding (`TP=3`) must be bandwidth-proportional rather than equal 1/3 splits so Cards 0 and 2 do not sit idle every layer.

### A2. Close the `9.60 ms → 5.63 ms` (`4.0 ms/tok`) Raw `M=1` Gap (`Universal` vs `ornith`)
- `vj_vm_straight.hip` and `vj_ornith_super.hip` share the same 3-stage structure (`gdn`, `gqa`, `moe`), yet `ornith` runs in **`5.63 ms`** (`177.56 tok/s`) while Universal runs in **`9.60 ms`** (`104.1 tok/s`).
- On `Qwen4-35B-A3B` (`~1.7–2.0 GB` active weights/token), `9.60 ms` means effective HBM2 utilization is only **~200 GB/s total (~70 GB/s/card)** — over **80% of the frame is non-HBM stall/overhead**:
  - `81` kernel launches/token, `494` `bar_glc` barriers/token, `80` PCIe BAR0 AllReduce syncs/token.
  - Inner-loop GEMV/MoE memory-level parallelism (MLP), prefetching, VGPR/LDS pressure, and weight layout.
- **Target:** Close Universal raw `M=1` down to `≤ 5.5 ms/tok` (`≥ 180 tok/s`) on Qwen4-35B-A3B, and eliminate multi-hundred-launch Aux fallbacks on Hy4 (`587` launches/tok) / Flash-Next / DeepSeek / GLM-5.3.

---

## 3. Pillar B — Maximize Mathematical & Algorithmic Efficiency per HBM2 Byte (Denominator: `3×–5×` More Tokens per Byte)

Once HBM2 controllers are saturated, the only way to beat the `M=1` speed-of-light wall is to **produce multiple tokens per weight byte read** and **shrink bytes per weight**:

### B1. Multi-Token Matrix Amortization — Fused `M=2..8` Speculative Verify (`2.5×–4×`, 100% Lossless)
- MI50’s `v_dot8`/`v_dot4` compute-to-HBM2 ridge point is `~32–64` tokens. Reading a weight matrix **once** from HBM2 for `M=5..8` draft tokens costs nearly the same time as `M=1`, and amortizes all `80` PCIe BAR0 AllReduce syncs across `M` tokens.
- **Current blocker:** `vj_vm_verify.hip` has a **`2.4×` overhead** (`15.47 ms` at `K=1` vs `9.60 ms` raw `M=1`), turning speculation into a slowdown (`64.6 tok/s` vs `104.1 tok/s`).
- **Target:** Fuse `M=2..8` verify into straight-line weight-once super-kernels (`~1.1–1.2×` of `M=1` step latency) + high-acceptance universal drafting (MTP / DFlash / Suffix / EAGLE-3).

### B2. Incoherence Processing (FWHT) + Hardware-Native Sub-4-Bit Packing (`2×–3.5×` Fewer Bytes)
- Use Fast Walsh-Hadamard Transform (FWHT) outlier suppression + hardware-native `Q4_DOT8` / `IQ2` / `IQ3` / `Sub4` tiles decoded directly in VGPRs into `v_dot8_i32_i4` / `v_dot4_i32_i8` with zero extra HBM2 round-trips.

### B3. Expert-Union Deduplication (`EQ2`) + Dynamic Mass Pruning (`AutoCut` / EVICT) (`1.3×–2×` Fewer MoE Bytes)
- Across `M` draft tokens (or batched requests), load the union of activated experts **once** from HBM2, and prune tail experts below the router mass threshold.

### B4. Zero-HBM-Roundtrip Fusion & Algebraic Absorption
- Absorb RMSNorm diagonals into linear weights at load time; keep intermediate norms, RoPE, quantize, SiLU, and AllReduce epilogues strictly in VGPRs/LDS/L2.

---

## 4. Stacked Target Math (`3× MI50`)

| Workload | Current (`ad1fda6`) | Stacked Target | Multipliers |
| :--- | ---: | ---: | :--- |
| **Qwen4-35B-A3B** (lossless) | `104 tok/s` (`9.6 ms`) | **`400–500+ tok/s`** (`+300–400%`) | Raw `M=1` (`9.6 → ~5 ms`, `1.9×`) × Fused Spec Verify (`2.3–2.6×`) |
| **Dense 27B–30B** (`Flint` / `Qwen-27B`) | `73 tok/s` (`Q8_0`) | **`350–420+ tok/s`** (`+380–475%`) | `W4A8`/Sub4 (`~2×`) × Fused Spec Verify (`2.5–3×`) |
| **Hy4-flash / DeepSeek / GLM-5.3** | `0.7–2.8 tok/s` | **`10×–30×`** (`+900–2,900%`) | Kill 587-launch Aux fallback + straight-line + `sdot8` + Spec Verify |

---

## 5. Live Execution Status & Measured Progress (`feat/universal-engine`)

### Completed & Hardware-Verified (3× MI50 TP=3, Qwen4-35B-A3B-UD-Q4_K_XL)

| Milestone | Status | Measured Hardware Impact |
| :--- | :--- | :--- |
| **A1. Raw HBM2 & GEMV Silicon Probe (GPU 0)** | **DONE** | Probed GPU 0 true ceiling: **`955.38 GB/s`** pure stream (`wgs=480`), **`867.70 GB/s`** `Q4_DOT8` GEMV (`M=1`), **`3,176 GB/s`** effective (`M=4`, `+9%` step time), **`4,813 GB/s`** effective (`M=8`, `+44%` step time). Verified GPU 0/2 `mclk=1140 MHz` vs GPU 1 `1000 MHz` (asymmetric `tp_weights`: `34.6%/30.7%/34.7%`). |
| **B1a. Fixed 4 Critical Pre-Existing Spec-Verify Parity & Rollback Bugs** | **DONE** | Fixed `verify_ple_gate` (missing `signed_sqrt`), `verify_flash_gqa` (`gated_q` stride), `verify_gdn_delta` (`beta` stride) in `vj_vm_verify.hip`, and `gdn_conv_ring` `K` vs `K-1` LumoTree snapshot stride in `core/vm_engine.cpp:1043`. Restored 100% `2/2` deterministic parity across `K=1..4` and lifted `K=1` acceptance from `0.25–0.50` → **`0.94–1.00`** (`K=2`: `0.73`, `K=3`: `0.64`). |
| **B1b + B3. Full 80/81 Straight-Line `M=1..12` Verify Super-Kernels (`vj_vm_verify_straight.hip`, Passes 1–4c)** | **DONE** | Replaced 80/81 bytecode verify launches (`MoE40`, `GDN29`, `GQA10`, `Head`) with 0-spill straight-line super-kernels (`max vgpr_count=64, 0 SGPR spills, 0 B private spill, max code=22,360 B, lds_dword=0`): weight-once M-token streaming, deduplicated MoE expert-union with `O(1)` LDS `s_emap[256]`, 240-WG `hc_down`, 240-WG `hc_up`, 79/80 240-WG bit-exact deterministic `HcPost+HcNorm`, fused `qkvz+GdnConv+LumoTree snap`, wait-free L2 `tile_flag_sync`, and fused `mtp_sync + draft_0` (`0.00 ms` `mtp_sync`). |
| **B1c. Pareto-Tuned Live `K` Acceptance Governor** | **DONE** | Tuned `core/vm_engine.cpp` auto-governor to Pass 4c measured step-time frontier (`130.5 tok/s` prose, `115.4 tok/s` C++ code, `106.8 tok/s` SuffixTrie code-edit, all `2/2` token-identical). |
| **B1d. 3-Dispatch Persistent Straight-Line `blk.40` MTP Drafter + FR-Spec (`VEGAJET_FR_SPEC_ROWS`)** | **DONE** | Lowered `blk.40` MTP from 42 bytecode dispatches (`1.35 ms/call`) to 3 straight-line dispatches (`GQA + MoE + Tropical Head`, Top-2 output); with `VEGAJET_FR_SPEC_ROWS=32768` + Dense W4, `mtp_draft` dropped to **`0.64–0.69 ms/call`** (`-50%`). |
| **B1e. Multi-Branch Top-2 Tree Speculation (`VEGAJET_TREE_SPEC=1/2`)** | **DONE** | Wired `step_tree` + GPU KV compaction (`memcpy_u32`) + PLE/GDN tree history across `vj_vm_verify.hip`, `vj_vm_verify_straight.hip`, and `vm_engine.cpp`. Lifted C++64 acceptance **`0.70 → 0.91`** (`30/33`, `2/2` token-identical). |
| **B2 + B3b. Dense W4 XOR-8 (`VEGAJET_DENSE_W4=1`, `4.5 bpw` `VJ_Q4_DOT8 × Q8_1`) + DEP Pruning (`VEGAJET_DEP_RATIO`)** | **DONE** | Added `-DVJ_DENSE_W4=1` gated `.hsaco`s (`vj_vm_straight_w4.hsaco`, `vj_vm_verify_w4.hsaco`, `vj_vm_verify_straight_w4.hsaco` — all `0` SGPR spills, `0 B` private spill, `max vgpr=63`, `lds_dword=0`) using flat unrolled XOR-8 `dot32_u4_a8_ptr` + `perm_sum_lds_w4` (zero quarter-rate `v_mul_lo_u32`). Shrank weights `24.47 → 22.20 GiB` (TP=3) / `20.21 → 18.88 GiB` (TP=1) and pushed TP=3 single-stream C++64 `K=1` to **`150.8 tok/s`** (`6.63 ms/tok`) and raw `M=1` to **`125.6 tok/s`** (`7.96 ms/tok`). |
| **DP=3 Multi-Replica Zero-AR Swarm & Live HTTP Serving (`--tp 1 --dp 3`)** | **DONE** | Fixed `TP=1` `verify_straight` matching (`80/81` + `81/81` `straight_m1` + `3-dispatch` MTP), fixed per-replica `active_sessions_` MTP gating in `core/vm_engine.cpp`, and wired multi-replica `--dp` pooling in `cli/serve_cmd.cpp`. Single MI50 card hit **`109.4–114.2 tok/s`** (`9.14–8.75 ms/tok`, `18.88 GiB/card`); 3× MI50 `run --tp 1 --dp 3` hit **`319.2 agg tok/s`** (`3/3` replicas bit-identical, **`5.36×` / `+436%` over baseline**); live 3-client concurrent HTTP `serve --universal --tp 1 --dp 3` hit **`260.0 agg tok/s`** end-to-end (including prefill + HTTP/JSON, all 3 clients coherent). |
| **Phase 6. Rank-0 Local FR-Spec MTP + Fused 4-Wave AR/HcPost/SS + 16-Way Split-KV GQA + W4A4 `v_dot8_i32_i4` Prefill** | **DONE** | Added fused Rank-0 local FR-Spec Top-2 head (`last_top2_only`, `mtp_draft` `0.68 → 0.61 ms/call`, zero cross-card PCIe hop), batch `MADV_WILLNEED` PLE prefaulting (`emb` `1.58 → 0.12 ms`), deferred MTP catchup + `max_k=11` on `SUFFIX_ONLY` streaks, single-occurrence long-match confidence fix in `spec_cascade.cpp`, 4-wave parallel fused `ar_tile_hcpost_ss_verify_m` + L1-cached `gemv_q8_verify_m` (`hc_down`), L2-cached `MoE Down` + 3-bit chunk-activity skip mask, **16-Way Multi-WG Split-KV GQA** in `vj_vm_gqa_verify_straight` (using dead `hc_attn.xn` scratch, slashing `ctx=884` `verify` from **`21.85 → 13.29 ms/step`** and lifting `ctx=884` decode from **`76.6 → 122.8 tok/s` (`+60.3%`)**!), `vj_vm_gemm_w4a4_lds_kernel` (`VEGAJET_PREFILL_W4A4=1`, 32×64 `v_dot8_i32_i4` with zero weight unpacking), and LDS-cached Q/K L2-norm in `vj_vm_batch_gdn_kernel`. All `.hsaco`s pass `vj_hsaco_gate` + `vj_isa_scan` (`0 B` spill, `0` SGPR spills, `VGPR <= 64`, `.text < 24,576 B`, `lds_dword=0`). |

**Measured 3× MI50 Progression (`Qwen4-35B-A3B-UD-Q4_K_XL`, `VEGAJET_FR_SPEC_ROWS=32768` where applicable):**

| Configuration (`3× MI50`) | Decode Latency | Warm Throughput | Speedup vs Baseline | Parity |
| :--- | ---: | ---: | ---: | :--- |
| Clean `ad1fda6` baseline (`TP=3, K=1` bytecode) | `16.46–17.13 ms/tok` | `58.4–60.8 tok/s` | `1.00×` | `1/2` FAIL |
| Q8 Raw `M=1` (`TP=3, K=0`) | `10.34 ms/tok` | `96.7 tok/s` | `1.62×` | `2/2` PASS |
| Q8 Pass 4c (`TP=3, K=1`) | `7.50 ms/tok` | `133.3 tok/s` | `2.23×` | `2/2` PASS |
| **Dense W4 XOR-8 Raw `M=1` (`TP=3, K=0`, Golden)** | **`7.96 ms/tok`** | **`125.6 tok/s`** | **`2.11×`** | **`2/2` PASS** |
| **Dense W4 XOR-8 (`TP=3, K=1`, Golden)** | **`6.73 ms/tok`** | **`148.6 tok/s`** | **`2.49×`** | **`2/2` PASS** |
| **Dense W4 XOR-8 (`TP=3, K=1`, C++64)** | **`6.63 ms/tok`** | **`150.8 tok/s`** | **`2.53×`** | **`2/2` PASS** |
| **Dense W4 XOR-8 (`TP=3, TREE_SPEC=1`, C++64)** | `7.91 ms/tok` | `126.5 tok/s` (`0.91` acc) | `2.12×` | `2/2` PASS |
| **Dense W4 XOR-8 (`TP=1` Card 0, `K=1`, C++64)** | **`8.75–9.14 ms/tok`** | **`109.4–114.2 tok/s`** | `1.84–1.92×` (1 card) | **`2/2` PASS** |
| **Dense W4 XOR-8 Live HTTP `serve --tp 1 --dp 3` (3 clients, 128 tok)** | `~11.5 ms/tok/client` | **`260.0 tok/s` agg** (incl. prefill+HTTP) | **`4.36×` (`+336%`)** | **3/3 coherent** |
| **Dense W4 XOR-8 Swarm `run --tp 1 --dp 3` (3× MI50)** | **`9.40 ms/tok/card`** | **`319.2 tok/s` agg** | **`5.36×` (`+436%`)** | **3/3 IDENTICAL** |

---

### Phase 6 Diagnostic Audit — Read (`pp512`/`pp2048`) & Write (`M=2`, `M=5`, `DP=3`) Hardware Breakdown (`2026-12-08`)

Live hardware audit on `3× MI50` (`Qwen4-35B-A3B-UD-Q4_K_XL`, `VEGAJET_DENSE_W4=1 VEGAJET_FR_SPEC_ROWS=32768`, `gpu-gate/vegajet`) to quantify the exact bottlenecks blocking **`2,000+ tok/s` Read** and **`450–550+ tok/s` Write**:

#### A. Read (Prefill) Measured Baseline & Per-Dispatch Profile (`VJ_VM_BATCH_SYNC=1`)

| Configuration | Prompt | Warm Prefill | Throughput | Key Finding |
| :--- | ---: | ---: | ---: | :--- |
| `TP=3` default (`W4A8`) | `545 tok` | `673.0 ms` | **`810 tok/s`** | `1,436` dispatches / 512-tok chunk; asymmetric `tp_weights` (`34.6%/30.7%/34.7%`) already active |
| `TP=3` `VEGAJET_PREFILL_W4A4=1` | `545 tok` | `901.9 ms` | **`604 tok/s`** | **-25% regression** (`+34%` slower) — do NOT default-enable as-is |
| `TP=3` default (`W4A8`) | `2,041 tok` | `2,214.3 ms` | **`921.7 tok/s`** | `553.5 ms` / 512-tok chunk (`2.17×` below `2,000 tok/s`) |
| `TP=1` default (`W4A8`, 1 card) | `511 tok` | `729.4 ms` | **`700.6 tok/s`** | `TP=3` scales only **`1.31×`**; `DP=3` aggregate is already **`~2,102 tok/s`** |

Per-dispatch `pp511` breakdown (`1,436` dispatches, `475.7 ms` GPU kernel sum + `~78 ms` host/sync chunk overhead = `553.5 ms`/chunk):
- **Dense `W4A8`/`Q8` GEMMs (`502` dispatches):** **`171.6 ms` (36.1%)** — includes **`65.5 ms`** on low-grid HC projections (`grid=(5,16)` = `44.3 ms`, `grid=(128,16)` = `21.2 ms`).
- **MoE `grouped_moe_q4_lds` (`120` dispatches):** **`97.0 ms` (20.4%)** — `grid=(3,256)` gate/up (`70.1 ms`) + `grid=(32,256)` down (`26.9 ms`).
- **Sequential `vj_vm_batch_gdn_kernel` (`30` dispatches):** **`70.5 ms` (14.8%)** — `grid=(320,1)` token-by-token recurrence (`2.35 ms/layer`).
- **FP32 `batch_ar` PCIe BAR0 AllReduce (`80` dispatches):** **`56.1 ms` (11.8%)** — uncompressed FP32 P2P (`~334 MB` / 512-tok chunk).
- **Quant / Norm / HC glue (`653` dispatches):** **`~46.0 ms` (9.7%)**.
- **GDN/PLE Conv (`30` dispatches, `grid=(10,1)`):** **`23.6 ms` (5.0%)** — only `10` WGs on `60` CUs (`83%` idle).
- **`batch_fa2` (`10` dispatches, `grid=(5,128)`):** **`10.5 ms` (2.2%)** — not a bottleneck at `pp512`.

#### B. Write (Decode & Verify, C++64) Measured Scaling & Bottlenecks

| Configuration | Decode | Warm Throughput | Verify / Step | Breakdown |
| :--- | ---: | ---: | ---: | :--- |
| `TP=3` `K=1` (`M=2`) | `472.8 ms` | **`135.4 tok/s`** | `12.55 ms` | `gpu=12.12`, `emb=0.14`, `up=0.14`, `mtp=0.58 ms`, `acc=0.78` |
| `TP=3` `K=4` (`M=5`) | `676.5 ms` | **`94.6 tok/s`** | `21.19 ms` | `gpu=19.83` (**`+7.7 ms` / `+64%`**), `emb=0.61`, `up=0.37`, `mtp=2.16 ms`, `acc=0.30` |
| `DP=3` (`--tp 1 --dp 3`, `K=1`) | `520.2 ms` | **`123.0 tok/s/card`** (**`~369 agg tok/s`**) | `~14.8 ms` | `TP=3` scales only **`1.10×`** over `TP=1` despite `2.89×` HBM2 |

**Critical Diagnostic Conclusions:**
1. **MoE Expert-Union Explosion:** On 256-expert top-8 MoE, `M=2 → M=5` grows unique active experts from `~14` to `~30–36`/layer, jumping verify GPU time `+64%` (`12.12 → 19.83 ms`). Even a 0-ms, 100%-acceptance `K=4` drafter caps at `5.0 / 0.0212 s = 236 tok/s` unless the base verify floor (`12.1 → ~6.5 ms`) and MoE expert bytes (`DEP` + `IQ2`/`IQ3`) are cut simultaneously.
2. **Fastest Path to `550–700+ tok/s` Write (`+ 2,100+ tok/s` Read):** `DP=3` (`--tp 1 --dp 3`, zero PCIe AR) is already at **`~369 agg tok/s`** at `B=1`/card. Wiring Continuous Batching (`core/cont_batch.hpp`, `B=2..4` concurrent sequences/card) into `VmEngine` multiplies `DP=3` throughput by `1.5×–1.9×` → **`550–700+ agg tok/s` Write**.

**Detailed 3-Track Implementation Plans:** See [PHASE7_EXECUTION_PLANS.md](PHASE7_EXECUTION_PLANS.md) (Track 1: `DP=3` Continuous Batching → `550–700+` [COMPLETE], Track 2: `TP=3` Read → `2,000+`, Track 3: Single-Stream `TP=3` Verify Floor + MoE Union Bound + DFlash2 → `450–550+`).

---

### Phase 7 Track 1 — `DP=3` Continuous Batching Live `3× MI50` Results (`2026-12-08`, COMPLETE)

Shipped true multi-sequence weight-once continuous batching (`batch_seq_mode`) across `core/vm_engine.hpp`, `core/vm_engine.cpp`, `ops/kernels/vj_vm_verify.hip`, `ops/kernels/vj_vm_verify_straight.hip`, and `cli/universal_cmd.cpp` (`--batch N` and `serve --universal --slots N`). All 60 `.hsaco` code objects pass `vj_hsaco_gate` + `vj_isa_scan` (`0 B` spill, `0` SGPR spills, `VGPR <= 64`, `lds_dword = 0`), `tools/check_eq1_eq3_gates.sh` PASS (`25/25` kernels + privacy audit), and `ctest --test-dir build-cpu` has `0` regressions (`332/336`).

**Live `3× MI50` Hardware Measurements (`Qwen4-35B-A3B-UD-Q4_K_XL`, `VEGAJET_DENSE_W4=1 VEGAJET_FR_SPEC_ROWS=32768`, `n=64` C++20 LIS prompt):**

| Configuration | Streams | Prefill | Max Decode | Aggregate Write | Parity vs `B=1` | Plan Target |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `1× MI50` (`--tp 1 --batch 1`, `step_decode_batch`) | 1 | — | `689.7 ms` | `92.8 tok/s` | Reference | — |
| `1× MI50` (`--tp 1 --batch 2`) | 2 | `322.8 ms` | `868.9 ms` | **`147.3 agg tok/s`** | **EXACT MATCH (2/2)** | — |
| `1× MI50` (`--tp 1 --batch 4`) | 4 | `633.3 ms` | `1241.2 ms` | **`206.3 agg tok/s`** | **EXACT MATCH (4/4)** | `190–240 tok/s` ✅ |
| `1× MI50` (`--tp 1 --batch 6`) | 6 | `940.8 ms` | `1668.9 ms` | **`230.1 agg tok/s`** | **EXACT MATCH (6/6)** | `190–240 tok/s` ✅ |
| `1× MI50` (`--tp 1 --batch 8`) | 8 | `1250.7 ms` | `2062.3 ms` | **`248.3 agg tok/s`** | **EXACT MATCH (8/8)** | `190–240 tok/s` ✅ **EXCEEDED** |
| **`3× MI50` (`--tp 1 --dp 3 --batch 4`)** | **12** | `654.0 ms` | `1267.9 ms` | **`605.7 agg tok/s`** | **EXACT MATCH (12/12)** | `550–700+` ✅ |
| **`3× MI50` (`--tp 1 --dp 3 --batch 6`)** | **18** | `975.8 ms` | `1696.4 ms` | **`679.1 agg tok/s`** | **EXACT MATCH (18/18)** | `550–700+` ✅ |
| **`3× MI50` (`--tp 1 --dp 3 --batch 8`)** | **24** | `1300.4 ms` | `2091.6 ms` | **`734.4 agg tok/s`** | **EXACT MATCH (24/24)** | `550–700+` ✅ **EXCEEDED** |
| **Live HTTP `serve --universal --tp 1 --dp 3 --slots 12`** (`n=128`, 12 clients) | **12** | incl. | `3.171 s` e2e | **`469.3 agg tok/s` e2e** (`~590` decode-only) | **12/12 IDENTICAL** | `n=256` / `slots=18` paused for handoff |

See [PHASE7_TRACK1_HANDOFF.md](PHASE7_TRACK1_HANDOFF.md) for the complete Track 1 handoff, architecture notes, and next-session resume instructions.

---

### Phase 7 Track 3 — Single-Session `TP=3` Write/Decode Optimization Results (`2026-12-08`)

Focused strictly on single-session `TP=3` (`3× MI50`, `Qwen4-35B-A3B-UD-Q4_K_XL`, `VEGAJET_DENSE_W4=1 VEGAJET_FR_SPEC_ROWS=32768`) without companion DFlash2 drafter weights on disk.

**Shipped Structural Kernel & Governor Upgrades (`ops/kernels/vj_vm_verify_straight.hip`, `core/vm_engine.cpp`):**
- **`hc_up` 8-threads/row (`t8 = sub & 7, s = sub >> 3`, `256` tiles):** Eliminated 50% idle lanes and cut wave tail `2.13× → 1.07×` across all 78 `hc_up` sites.
- **Pre-permuted W4 `hc.xq` (`quant_q8_32_w4`) + `float4` shift/mask `HcNorm`:** Eliminated 20,280 redundant `perm_x16_for_w4()` calls and 4× fewer L2 loads across all 78 `HcNorm`/`hc_down` sites.
- **Fused `GatedNorm + Q8` onto 16th WG/head (`fuse_gn`):** Deleted 29 full-chip `tile_flag_sync(5u)` barriers in `vj_vm_gdn_verify_straight`.
- **2× Block Prefetch (`b += 64u`) across all 78 dense GEMVs** (`qkvz+GdnConv||ba`, `ssm_out`, `Q||K||V`, `attn_out`) + **overlapped `ug`/`uu` loads in MoE Phase 1** + **`mubuf_x4_nt` in MoE Phase 4**.
- **`split4_gu` in `vj_vm_moe_tp_verify_straight` Phase 3:** Split 32-row expert blocks across 4 WGs (`~78 → 240` active WGs = 100% CU saturation streaming `eg_w`+`eu_w`).
- **Pareto-tuned Auto-K Acceptance Governor (`core/vm_engine.cpp`):** Initial `ema_accept=0.70` and `K=1→2` threshold `0.94` (preventing premature `K=2` thrashing).
- **Measured & Rejected Hypotheses (Anti-Spinning-Wheels):** Direct BAR0 epilogue push (`+0.05..0.21 ms` slower due to 240-WG atomic contention + uncoalesced 1-thread stores vs 16-WG coalesced bursts) and 2-row/WG `hc_down` (`+0.11 ms` slower due to 130 vs 240 WGs) were measured and reverted.

**Live `3× MI50` Single-Session `TP=3` Measurements (C++20 LIS prompt):**

| Workload (`TP=3` Single-Session) | Before Track 3 | After Track 3 | Delta / Parity |
| :--- | ---: | ---: | :--- |
| **`M=2` (`K=1`) GPU Verify Step** | `12.14 ms` (`GDN29=5.24, GQA10=1.92, MoE40=5.50`) | **`10.55 ms`** (`GDN29=4.76, GQA10=1.82, MoE40=5.36`) | **`-1.59 ms/step` (`-13.1%`)** |
| **`M=3` (`K=2`) GPU Verify Step** | `14.45 ms` | **`12.97 ms`** | **`-1.48 ms/step` (`-10.2%`)** |
| **`K=1` (`n=64`)** | `138.7 tok/s` (`461.6 ms`) | **`155.7 tok/s`** (`411.1 ms`, `acc=0.85`) | **`+17.0 tok/s` (`+12.3%`)** |
| **Default Auto-K (`n=64`, 0 env overrides)** | `~125 tok/s` | **`150.8 tok/s`** (`424.3 ms`, `acc=0.71`) | **`2/2 BIT-EXACT`** |
| **Default Auto-K (`n=128`, 0 env overrides)** | `121.5 tok/s` (`1,053.6 ms`) | **`146.5 tok/s`** (`873.8 ms`, `acc=0.67`) | **`+25.0 tok/s` (`+20.6%`)** |

**Verification Gates:** All 60/60 GPU `.hsaco` targets PASS (`vj_vm_verify_straight_w4.hsaco`: `max vgpr=63`, `0` SGPR spills, `0 B` spill, `24,512 B < 24,576 B`, `lds_dword=0`), `tools/check_eq1_eq3_gates.sh` PASS (`25/25` kernels + `PRIVACY AUDIT: PASS`).

**Structural Ceiling Note:** Without a companion multi-token parallel drafter (e.g. DFlash2 GGUF — not present on disk) or Sub-4-bit (`IQ2`/`IQ3`) weight re-quantization, single-session `TP=3` non-repetitive decode is now bounded by `~10.55 ms` verify (`~60%` replicated `hc=4` Hyper-Connections + PCIe BAR0 sync latency across 79 sites + MoE expert-union) and `blk.40` 1-layer MTP (`K=1` `0.7–0.85` acceptance). Ready to move to **Track 2 (Single-Session `TP=3` Read/Prefill → `2,000+ tok/s`)**.

---

### Future Headroom (Beyond Current `150.8 tok/s` TP=3 / `369 tok/s` DP=3)

1. **A2 — Close Remaining `M=1` (`7.96 ms → ~5.6 ms`) & Verify Floor (`11.10 ms → ~8.0 ms`) Gap:**
   - Fuse PCIe BAR0 AllReduce directly into `out_proj` / `MoE Down` epilogues in `vj_vm_verify_straight.hip` (mirroring `vj_vm_straight.hip:mubuf_gemv_q8_8r_ar`) to cut 80 `tile_flag_sync` barriers + global round-trips.
   - Lower Layer 0 (`PLE+GDN`, currently `1/81` bytecode fallback) into straight-line verify (`81/81`).
2. **B2 — Sub-4-Bit / FWHT Quantization (`IQ2`/`IQ3`) for Dense & MoE:**
   - Shrink active weight bytes further for both single-stream TP=3 (`150.8 → 200+ tok/s`) and DP=3 (`319.2 → 400+ tok/s`).
3. **Kill Remaining Aux Bytecode Fallbacks on `Hy4-flash` / `DeepSeek` / `GLM-5.3`:**
   - Extend `GemvF32` / straight-line lowering to non-Qwen4 architectures.
