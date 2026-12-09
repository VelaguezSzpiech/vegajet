# HBM2 Efficiency & First-Principles Speed-of-Light Execution Plan (`TP=3` Single-Session)

**Date:** 2026-12-08  
**Branch:** `feat/universal-engine`  
**Target Hardware:** `3× AMD Instinct MI50 32 GB` (`gfx906`, Vega 20, `60` CUs/card, **`8,192 KiB` L2 cache/card** verified via KFD sysfs, `1,024 GB/s` peak / `840 / 746 / 840 GB/s` practical HBM2 streaming, `867.7 GB/s` proven `Q4_DOT8` GEMV silicon probe, PCIe BAR0 P2P)  
**Target Model:** `Qwen4-35B-A3B-UD-Q4_K_XL` (`VEGAJET_DENSE_W4=1 VEGAJET_FR_SPEC_ROWS=32768`, asymmetric `tp_weights = 34.6% / 30.7% / 34.7%`)  
**Locked Baseline (Pre-Plan):** `M=2` (`K=1`) GPU verify = **`10.55 ms`** (`L0=0.19, GDN29=4.76, GQA10=1.79, MoE40=5.46, Head=0.23`), `K=1` (`n=64`) = **`155.7 tok/s`**, Default Auto-K (`n=128`) = **`146.5 tok/s`**, Raw `M=1` (`K=0`) = **`7.96 ms` (`125.6 tok/s`)**.

---

## 1. Governing Roofline Proof (Why `10.55 ms` Is Only `11.8%` HBM2 Efficiency)

For any rank $r$ with sustained streaming bandwidth $\text{BW}_r = 840\text{ GB/s}$ (bottleneck ranks `GPU0`/`GPU2`, `34.7%` shard):

$$T_{\text{HBM2\_floor}} = \frac{\sum B_r}{\text{BW}_r}, \qquad \eta_{\text{HBM2}} = \frac{T_{\text{HBM2\_floor}}}{T_{\text{actual}}}$$

| Bucket (per step, bottleneck rank) | Bytes (`M=1`) | Bytes (`M=2`) | HBM2 Floor (`M=2`) | Live Measured (`M=2`) | Achieved BW | HBM2 Eff. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **80× HC Sites** (`hc_down`+`hc_up`, replicated W4) | `181.4 MB` | `181.4 MB` | `0.22 ms` | *(inside GDN/GQA)* `~2.3 ms` | `~79 GB/s` | **`9.4%`** |
| **30× GDN** (`qkvz`+`out`+F32 state RW, sharded) | `229.8 MB` | `229.8 MB` | `0.27 ms` | `GDN29 = 4.76 ms` (incl. 58 HC) | `78 GB/s` | **`9.3%`** |
| **10× GQA** (`Q`+`O` sharded, `KV` replicated) | `58.1 MB` | `58.1 MB` | `0.07 ms` | `GQA10 = 1.79 ms` (incl. 20 HC) | `58 GB/s` | **`6.9%`** |
| **40× MoE** (F32 router `80 MB` + shared + `8`/`14` exp) | `290.8 MB` | `431.3 MB` | `0.51 ms` | `MoE40 = 5.46 ms` | `79 GB/s` | **`9.4%`** |
| **1× Head** (sharded W4) | `94.7 MB` | `94.7 MB` | `0.11 ms` | `Head = 0.23 ms` | `412 GB/s` | `49.0%` |
| **TOTAL** | **`854.7 MB`** | **`995.3 MB`** | **`1.24 ms`** | **`10.55 ms` (`M=2`) / `7.96 ms` (`M=1`)** | **`94–107 GB/s`** | **`11.8–13.4%`** |

### Live Hardware `SUBPROF` (`s_memrealtime`, `GPU2`, `M=1` Q8) Breakdown
- **Zero-byte dead time (`3.38 ms`):**
  - `80×` PCIe BAR0 AllReduce (`GDN 30×13.8 µs` + `GQA 10×16.5 µs` + `MoE 40×18.6 µs`) = **`1.323 ms`** (`320 KB` wire payload).
  - `80×` AQL inter-dispatch bubbles (`gap_gdn0_moe0 = 5.6 µs × 80`) = **`0.448 ms`**.
  - Barrier / under-occupied glue stages (`< 2%` HBM2 BW): `norm0` (`0.526 ms`), `post_norm` (`0.236 ms`), `GQA qknorm+flash` (`0.358 ms`), `MoE topk` (`0.268 ms`), `MoE quant` (`0.224 ms`) = **`1.612 ms`**.
- **Under-saturated weight-streaming kernels (`13%–36%` HBM2 BW vs `867.7 GB/s` silicon probe):**
  - `MoE down`: **`115.0 GB/s` (`13.7%`)**
  - `MoE gate_up`: **`155.1 GB/s` (`18.5%`)**
  - `GDN delta`: **`71.7 GB/s` (`8.5%`)**
  - `hc_up`: **`166.3 GB/s` (`19.8%`)**
  - `ssm_out` / `o_proj`: **`207–218 GB/s` (`25%`)**
  - `qkvz_ba`: **`280.1 GB/s` (`33.3%`)**
  - `MoE router` (`F32`, replicated `80 MB`): **`303.9 GB/s` (`36.2%`)**

---

## 2. Actionable Execution Plan (Strict ROI Order)

All edits must preserve:
1. **ISA & Code-Object Gates:** All 60 `.hsaco`s pass `vj_hsaco_gate` + `vj_isa_scan` (`max vgpr <= 64`, `0` SGPR spills, `0 B` private spill, `.text < 24,576 B`, `lds_dword = 0`).
2. **EQ1/EQ3 & Privacy Gates:** `tools/check_eq1_eq3_gates.sh` PASS (`25/25` kernels + `PRIVACY AUDIT: PASS`).
3. **Strict Token Parity:** `2/2` bit-identical greedy tokens vs baseline (zero silent drift), serialized on hardware via `VJ_ALLOW_GPU=1 tools/rig_queue.sh --rig -- ...`.
4. **Measure & Keep/Revert:** Every step is benchmarked live on `3× MI50`; any regression is reverted immediately.

---

### Step 1 (Fix 2) — Kill the `256`-on-`240` (`2.00×`) Wave-Tail Cliff + `MLP = 1` Across `235` GEMV Phases/Step
- **Target Win:** **`-1.80 to -2.60 ms`** on `M=2` (`100%` Lossless)
- **Mathematical Law:**
  $$\text{WallTime}(N_{\text{tiles}}, 240) = \left\lceil \frac{N_{\text{tiles}}}{240} \right\rceil t_{\text{tile}}$$
  Since $240 = 2^4 \cdot 3 \cdot 5 \nmid 2048$, every $8$-row/WG projection ($N_{\text{tiles}} = 256$) executes Wave 2 with **`16/240 = 6.7%` active CUs (`93.3%` idle = `2.00×` wall time!)**.
  Little's Law on MI50 requires $840\text{ GB/s} \times 250\text{ ns} = 210\text{ KB}$ in flight; `nb_ff = 6 < 8` (`MoE Down`) and `nb_k = 8` (`hc_up`) currently run **1 loop iteration (`MLP = 1`)** per weight fetch with separate scalar `uint16_t` scale loads.
- **Concrete Code Changes (`ops/kernels/vj_vm_verify_straight.hip`):**
  1. **`MoE Phase 4 Down` (`40×` layers, `vj_vm_moe_tp_verify_straight`):**
     - Change row tiling from `8` rows/WG (`256` tiles → `2.00×` tail) to **`2` rows/WG (`1024` tiles → `ceil(1024/240) = 5` vs `4.27` = `1.17×` tail)** or **`1` row/WG (`2048` tiles → `9` vs `8.53` = `1.05×` tail)**, splitting unique experts `u` across the extra waves/subgroups so all `240` WGs stay active for `85%–95%` of the kernel.
     - Prefetch `2` experts (`u` and `u + stride`) in flight where VGPRs permit (`<= 64`, `0 B` spill) and avoid `25%` dead lanes when `nb_ff = 6`.
  2. **`hc_up` (`78×` sites, `hc_pre_verify<true>`):**
     - Change from `8` ch/WG (`256` tiles → `2.00×` tail, `MLP = 1`) to **`2` ch/WG (`1024` tiles → `1.17×` tail)** or **`4` ch/WG with 2-row/lane prefetch (`MLP = 2..4`)**, eliminating the `16`-WG Wave-2 cliff.
  3. **`ssm_out` (`29×`) & `GQA o_proj` (`10×`, `gemv_q8_verify_lds<2u/4u>`):**
     - Change from `8` rows/WG (`256` tiles → `2.00×` tail) to **`2` rows/WG (`1024` tiles → `1.17×` tail, `128` threads/row = `4` blocks/thread)** or **`1` row/WG (`2048` tiles → `1.05×` tail, `256` threads/row)** so Wave 2 never idles `93.3%` of CUs.
  4. **`hc_down` (`78×` sites, `gemv_q8_verify_m`):**
     - Eliminate the `260`-on-`240` (`20`-WG = `2.00×`) tail by mapping `260` rows across `1` wave/row (`64` threads/row, `4` blocks/thread → `MLP = 4`) with `Split-K = 3` (`780` waves ≤ `960` waves on chip = **`1.00×`, zero tail**), or dynamic tile balancing.
- **Verification:** Rebuild `gpu-gate/vegajet`, check `vj_hsaco_gate`, measure `verify_prof` / `verify_split` + `K=1` & Auto-K tok/s + `2/2` parity.

---

### Step 2 (Fix 1) — Scale-Invariant `RMSNorm + Q8` Absorption into `ar_tile_hcpost_ss`
- **Target Win:** **`-0.70 to -0.90 ms`** (`100%` Exact)
- **Mathematical Identity:**
  $$\text{QuantQ8}\!\left(\frac{x_b \odot w_b}{\text{rms}(x)}\right) \equiv \text{QuantQ8}(x_b \odot w_b), \qquad s'_b = \frac{s_b}{\text{rms}(x)}$$
- **Concrete Code Changes (`ops/kernels/vj_vm_verify_straight.hip`, `core/vm_engine.cpp`):**
  1. Pass the next site's `(hc.norm_w, hc.xq, hc.xd)` pointers into `ar_tile_hcpost_ss_verify_m` (or store them in `GdnStraightDesc` / `GqaStraightDesc` / `MoeStraightDesc`).
  2. Inside `ar_tile_hcpost_ss_verify_m`, right after `hc4[hi4] = h`, multiply `h * nw` in VGPRs and immediately call `quant_q8_32_w4` (or `quant_q8_32`) to write `hc.xq` + unscaled `hc.xd`, while still accumulating `ss_va[row * 8 + seg]`.
  3. Skip Stage A (`norm0` / `post_norm`) and its `tile_flag_sync(phase0)` completely across all `78` sites!
  4. In `gemv_q8_verify_m` (`hc_down`), compute `inv[s] = rsqrtf(ss[s]/2048 + eps)` for $s \in \{0..3\}$ once at kernel entry and scale each block's `xs` by `inv[b >> 6]`.
  5. In `hc_up`, read `hc_buf` directly and multiply by `inv[s] * nw[row]`, deleting `hc.xn` HBM2 writes entirely.
- **Verification:** `2/2` bit-exact parity + `verify_split` + ISA gate.

---

### Step 3 (Fix 3) — Hide `472 MB` of Weights Inside MI50's `8 MB` L2 Cache During `80×` PCIe BAR0 Spin-Waits
- **Target Win:** **`-0.70 to -1.10 ms`** (`100%` Exact)
- **Hardware Math (`8,192 KiB` L2/card verified):**
  - During `ar_tile_hcpost_ss_verify_m`, only `tiles = 8 × M = 16` WGs push/poll PCIe BAR0 (`14–18 µs`); **`224` WGs (`93.3%` of CUs) sit 100% idle**.
  - `224` WGs × `15 µs` @ `840 GB/s` can fill up to `12.6 MB` — easily prefetching **`hc_ffn` (`2.27 MB`) + `router` (`2.0 MB`) + `shared` (`0.59 MB`) = `4.86 MB < 8 MB L2`** behind GDN/GQA AR, and the next layer's **`hc_attn` (`2.27 MB`) + `qkvz_ba` (`4.68 MB`) = `6.95 MB < 8 MB L2`** behind MoE AR!
- **Concrete Code Changes (`ops/kernels/vj_vm_verify_straight.hip`, `core/vm_engine.cpp`):**
  1. Add `uint64_t l2_pf_va, uint32_t l2_pf_bytes` (or 2 prefetch ranges) to `ar_tile_hcpost_ss_verify_m` for WGs `wg >= tiles`.
  2. While `wg < tiles` pushes/polls PCIe BAR0, `wg >= tiles` streams `mubuf_x4_cached` (L2-allocating, non-`slc`) over the next stage's weights (`hc_ffn.down_w` + `hc_ffn.up_w` after GDN/GQA AR; next layer's `hc_attn.down_w` + `hc_attn.up_w` after MoE AR) with a lightweight volatile sink so the compiler preserves the loads.
  3. Switch `hc_down` / `hc_up` weight loads from `mubuf_x4_nt` (bypassing L2!) to `mubuf_x4_cached` so they hit the warm **8 MB L2 (`>2 TB/s`)**!
- **Verification:** Live `3× MI50` measurement of `GDN29`, `GQA10`, `MoE40` before vs after; verify L2 hit win.

---

### Step 4 (Fix 4) — FP16/Q8 MoE Router (`80 MB → 40/21 MB`) + `GDN Delta` Occupancy & State-Snap Fix
- **Target Win:** **`-0.35 to -0.55 ms`** (Verify `100%` top-8 parity)
- **Concrete Code Changes (`core/vm_engine.cpp`, `ops/kernels/vj_vm_verify_straight.hip`):**
  1. Convert `blk.*.ffn_gate_inp.weight` (`256 × 2048` F32 = `2.0 MB/layer × 40 = 80 MB`) to **FP16** (`1.0 MB/layer = 40 MB`, `uint4` = 8 FP16s/load = `2×` MLP) at load time (gated by `VEGAJET_ROUTER_F16`, default ON once `2/2` parity verified).
  2. In `vj_vm_gdn_verify_straight` (`GDN Delta`), eliminate the `176/240` (`27%` idle CU) under-occupancy and skip unnecessary snapshot writes when `M == 1` or `tree_kind == 0 && !save_snaps`.

---

### Step 5 (Fix 5) — Persistent Multi-Layer Megakernel (`81 → ~4` Dispatches)
- **Target Win:** **`-0.35 to -0.45 ms`** (`100%` Exact)
- **Concrete Code Changes (`ops/kernels/vj_vm_verify_straight.hip`, `core/vm_engine.cpp`):**
  1. Fuse consecutive `(GDN + MoE)` and `(GQA + MoE)` launches into a persistent descriptor-array loop kernel (keeping `.text < 24,576 B` per code object via helper functions / separate `.hsaco` if needed), eliminating `~75 × 5.6 µs = 0.42 ms` of AQL inter-dispatch bubbles and `80` `buffer_wbinvl1` L1D flushes.

---

## 3. Target Progression & Tracking Log (Live `3× MI50` Verified)

| Milestone | `M=2` Verify (`gpu` / `verify_split`) | `K=1` (`n=64` warm wall / decode) | Parity | Verdict |
| :--- | :--- | :--- | :---: | :--- |
| **Baseline (Pre-Plan)** | `10.65 ms` (`GDN29=4.73, GQA10=1.81, MoE40=5.39`) | `574.8 ms` wall (`418.6 ms` dec = `152.9 tok/s`, `spec=28/36`) | `2/2` | Reference |
| **Step 1 (Fix 2: Cyclic Wave-Tail + MLP)** | `10.73 ms` (`GDN29=4.82, GQA10=1.75, MoE40=5.54`) | `553.2 ms` (`spec=30/34`, 1-ULP reduction drift) | Drift | **Reverted** — leaving half-WG slots idle cut active waves/CU (`16 → 8`) and divergent expert-per-subgroup `global_load_dwordx4` hurt `MoE40` (`+0.15 ms`). |
| **Step 2 (Fix 1: Norm+Q8 Absorption in AR)** | `10.73 ms` (`GDN29=5.14, GQA10=1.83, MoE40=5.38`, `hc_ffn`-only) | Coherent (`Hello! How can I help you today?`, `spec=4/5`) | Exact (`hc_ffn`) | **Reverted** — moving `norm+quant` from `240` WGs onto `16` AR WGs serialized it on the critical path (`GDN29 +0.41 ms`) and `ss_va` `glc` / uncoalesced `norm_w` loads added overhead. |
| **Step 3 (Fix 3: 8 MB L2 Prefetch in BAR0)** | `12.21 ms` (`GDN29=5.12, GQA10=1.88, MoE40=5.39`) | `630.1 ms` wall (`spec=28/36`) | `2/2` | **Reverted** — switching `hc_down`/`hc_up` to `mubuf_x4_cached` evicted `hc.xq` (16 KB) from L1D, and 224-WG L2 prefetch contended with PCIe BAR0 traffic on the Data Fabric (`+1.56 ms`). |
| **Step 4 (Fix 4: FP16 Router + L1D `fcur`)** | Default lossless: `10.67 ms` (`MoE40=5.33 ms`, `-0.06 ms`); Opt-in `VEGAJET_ROUTER_F16=1`: `10.65 ms` (`MoE40=5.25 ms`, **`-0.14 ms`**) | Default: `574.4 ms` (`418.8 ms` dec, `spec=28/36`); `ROUTER_F16=1`: `587.3 ms` (`spec=27/37`) | Default: **`2/2` BIT-EXACT** (`28/36`) | **Kept** — lossless L1D-cached `fcur` enabled by default (`-0.06 ms` `MoE40`); FP16 router (`80 → 40 MB`, `-0.14 ms` `MoE40`) kept opt-in (`VEGAJET_ROUTER_F16=1`) due to 1-step borderline routing flip (`28/36 → 27/37`). |
| **Step 5 (Fix 5: Persistent Multi-Layer Mega)** | Blocked by `< 24,576 B` SQC L1I gate | — | — | **Deferred** — `vj_vm_gdn_verify_straight` (`22,764 B`) + `vj_vm_moe_tp_verify_straight` (`20,392 B`) = `43.2 KB`, exceeding Vega 20's `24,576 B` L1I gate (and `noinline` >32-VGPR helpers spill callee-saved VGPRs to private stack). |

### Key Verified Hardware Insights (`3× MI50` `gfx906`)
1. **Occupancy vs Wave-Tail Trade-off:** On MI50, keeping all `256` threads (`4` waves/WG × `4` WGs/CU = `16` waves/CU) active beats cyclic 1-pass layouts that leave 44%–50% of waves idle to avoid a small Wave-2 tail.
2. **16-WG AR Critical Path:** Any extra work placed on the `16` AR WGs (`wg < tiles`) runs at `1/15`th chip parallelism and directly stretches the post-AR barrier; `240`-WG Stage A (`hc_norm_q8`) is faster than `16`-WG fused quant.
3. **16 KB L1D Isolation & DF Contention:** `hc_down`/`hc_up` must stay nontemporal (`mubuf_x4_nt`, `glc=1 slc=1`) so `16 KB` `hc.xq` stays resident in L1D; hammering HBM2/L2 with `224` prefetch WGs during PCIe BAR0 spin-waits stalls BAR0 Data Fabric transactions (`+1.56 ms`).
4. **Real Next Structural Lever:** Breaking past `10.65 ms` on `M=2` without violating `< 24,576 B` SQC L1I requires reducing the **`1.32 ms` PCIe BAR0 RTT** (e.g., `DP=3` continuous batching already hits **`734.4 agg tok/s`** with zero AR) or **higher speculative acceptance (`K=2..4`)** via a companion DFlash2/DFly2 drafter to amortize the `10.65 ms` verify step across 3–5 accepted tokens (`280–450+ tok/s`).
