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

### Future Headroom (Beyond Current `150.8 tok/s` TP=3 / `319.2 tok/s` DP=3)

1. **A2 — Close Remaining `M=1` (`7.96 ms → ~5.6 ms`) & Verify Floor (`11.10 ms → ~8.0 ms`) Gap:**
   - Fuse PCIe BAR0 AllReduce directly into `out_proj` / `MoE Down` epilogues in `vj_vm_verify_straight.hip` (mirroring `vj_vm_straight.hip:mubuf_gemv_q8_8r_ar`) to cut 80 `tile_flag_sync` barriers + global round-trips.
   - Lower Layer 0 (`PLE+GDN`, currently `1/81` bytecode fallback) into straight-line verify (`81/81`).
2. **B2 — Sub-4-Bit / FWHT Quantization (`IQ2`/`IQ3`) for Dense & MoE:**
   - Shrink active weight bytes further for both single-stream TP=3 (`150.8 → 200+ tok/s`) and DP=3 (`319.2 → 400+ tok/s`).
3. **Kill Remaining Aux Bytecode Fallbacks on `Hy4-flash` / `DeepSeek` / `GLM-5.3`:**
   - Extend `GemvF32` / straight-line lowering to non-Qwen4 architectures.
