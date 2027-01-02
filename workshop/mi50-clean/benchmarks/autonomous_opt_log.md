# Autonomous Roofline Kernel Optimization Log — `Qwen3.8-Flash-Next-UD-IQ3_XXS` on `2× MI50 (gfx906)`

**Workspace:** `$MNT/coding/projects/mi50-clean/`  
**Target Model:** `Qwen3.8-Flash-Next-UD-IQ3_XXS` (`176.94 B` total, `A3B` active, `qwen4exp`: 48 layers = 36 GDN + 12 QSA Attn, 512 experts top-10 + 1 shared, 4-stream Hyper-Connections, Layer-1 PLE `27 GiB` `IQ4_NL`)  
**Hardware:** `2× AMD Instinct MI50 32 GB` (`gfx906`, Wave64, `<pci-45>` @ `1080 MHz`, `<pci-48>` @ `1140 MHz`, `150 W` cap, `925 mV`, ECC enabled)  
**Roofline Analysis (`2× MI50` combined `1,720 GB/s` HBM2):**
- Active bytes read per decode token: **`5.18 GB`** (dense projections + top-10 routed experts + `108 MiB` GDN states; `token_embd` & `27 GiB` PLE lookup on host RAM)
- **100% HBM2 Roofline:** **`332.0 tok/s`** (`3.01 ms/token`)
- **80% HBM2 Roofline Target:** **`265.0 tok/s`** (`3.77 ms/token`)

---

## Stage 1 — AMD HRX Loom Probe Summary
- **Report:** [stage1_loom_probe_report.md](file://$MNT/coding/projects/mi50-clean/logs/stage1_loom_probe_report.md)
- **Result:** `hrx-loom==0.2.0` (`ROCm/hrx-system`) hard-rejects `gfx906` (`AMDGPU target 'gfx906' is not supported`) and `loom-fun/unsloth-Qwen3.8-Flash-Next-loom` targets single-device Wave32 RDNA3.5 (`gfx1151`).
- **Action:** Pivoted immediately to our verified bare-metal `/dev/kfd` HSA AQL engine (`kfd-engine/`), importing Loom's register-resident zero-`SOLVE_TRI` GDN recurrence (5-FMA Horner decay), 4-stream HC fusion, pinned staging PLE `IQ4_NL` lookup, and fused MoE `gate+up+SwiGLU`.

---

## Stage 2 — Running Benchmark & Optimization Table

| Iter | Engine / Change | `tg128` (tok/s) | `pp2048` (tok/s) | Roofline % | Token Parity vs Golden | Peak `TMem` / ECC |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **0 (Baseline)** | `llama-qwen4exp-mtp` (`-sm layer`, `SOLVE_TRI` CPU fallback) | **28.39** | **186.99** | 8.6% | Reference Golden | `44 °C` / `0 UE` |
| **1 (M1 Bare-Metal)** | `kfd-engine/qwen4exp_runner` (`TP=2`, 48L, zero `SOLVE_TRI`, unopt byte-load GEMVs) | **20.77** | — | 6.3% | **82/96** (`32/32` simple, `32/32` code, `18/32` math FP32-act tiebreak) | `38 °C` / `0 UE` |
| **2 (Planar Q8/IQ4 + MADV)** | Planar `Q8_0`/`IQ4_NL`, merged `QKVZ`/`AB`/`QKV`, `MADV_DONTNEED` PLE (`4.94→0.10 ms`), `glc slc` on all sub-fields (regressed MoE +10 ms) | **22.92** | — | 6.9% | **82/96** | `41 °C` / `+0 CE / 0 UE` |
| **3 (L1 Headers + Fusion + FP16 AR)** | Fused `hc_down+inject` 2-wave Split-K, 16-lane `hc_up_mix`, 1-Wave64 zero-barrier `router_top10`, LDS IQ tables + L1-coalesced headers, 16-lane 16B-LDS `moe_down`, fused FP16-wire AllReduce+`hc_combine` | **36.73** | — | 11.1% | **82/96** (`32/32` simple, `32/32` code, `18/32` math) | `40 °C` / `+0 CE / 0 UE` |
| **4 (Lever 2 Split-MTYPE AR)** | `COHERENT-WC 2MiB-HUGETLB` payload + `MTYPE_UC` flags + 2-slot ping-pong + Phase-0 fused AR+HC (`8 KiB`: `25.4→6.36 µs`, `INT8`: `3.91 µs`) | **66.97** | — | 20.2% | **96/96** | `41 °C` / `0 UE` |
| **5 (Step 2+1+3a/b/c Persistent)** | Q6_K→Q8_0 128-bit DP4A repack, 240-WG 60-CU persistent super-kernels (`595→103` launches), 40-WG Norm, 80-WG `hc_inject`, `v_exp_f32` RoPE, Split-3 MoE Down | **91.92** | — | 27.7% | **96/96** (exact) | `43 °C` / `0 UE` |
| **6 (Step 4 MTP+EVICT Baseline)** | Built-in TP=2 Q4_0 MTP (`K=4`), 6-slot FP32 GDN ring O(1) rollback, EVICT grouped MoE, chunked WY/Neumann GDN prefill (`0 SOLVE_TRI`) | **112.29** (`112.60` tg512) | — | 33.8% | **96/96** (lossless) | `44 °C` / `0 UE` |
| **7 (Pass 1A)** | Parallel `M`-WG fused AR, 1-pass 164-WG `hc_mix_batch_fused`, 2-row/wave `gemm_q8_128_batch_m5`, fused `Router\|\|ShGU` | **130.13** (`121.28` tg512) | — | 39.2% | **96/96** (lossless) | `45 °C` / `0 UE` |
| **8 (Pass 2A+2B)** | Persistent 192-WG `gdn_body_batch_super` (768-wave 1-pass, 59 VGPRs) & `qsa_body_batch_super`, fused `Router\|\|ShGU+Top10`, 240-WG Split-3 `moe_down_iq4nl_grouped`, persistent TP=2 MTP super-kernels + single-submit catchup | **141.97** | — | 42.8% | **96/96** (lossless) | `46 °C` / `0 UE` |
| **9 (Pass 2C+3 + Lever 5 Soak)** | Coalesced 128-bit PCIe burst `eh_norm_cat`, 160-WG `mtp_moe_super` (63 VGPRs), pure `hwmon` telemetry, `200 W / 1025 mV` V/f fix, `buffer_wbinvl1` + `s_waitcnt` barrier hardening, 64B-isolated `MTYPE_UC` flags (`checkpoint/pre-vbios-levers1-5`) | **143.5** (`125.91` tg512, `155.12` code) | **207.54** (`215.5` pp512) | 43.2% | **96/96** + **168/168** 10-min soak PASS | `58 °C` / `0 UE / 0 DE` |

### Iteration 3 Profile Breakdown (`27.23 ms/tok` unsynced / `35.47 ms` synced)
- `MoE Experts (G/U/D)`: `11.70 ms` | `Hyper-Connections`: `6.40 ms` | `GDN Projections`: `5.19 ms` | `QSA Attention`: `3.40 ms` | `MoE Router+Top10`: `3.14 ms` | `TP=2 AllReduce (96×)`: `3.08 ms` | `GDN Conv+Recurrence`: `1.55 ms` | `Vocab Head Q6_K`: `0.89 ms` | `Host Emb+PLE`: `0.09 ms`.

### Iteration 1 Profile Breakdown (`48.15 ms/tok` decode, `61.12 ms` synchronized profile)
- **Hyper-Connections (`hc_down`/`hc_up`/`hc_norm`):** `19.93 ms` (**#1 bottleneck — 35% of wall, only ~4% of HBM2 roofline!**)
- **MoE Experts (`gate+up+SwiGLU` + `down`):** `16.02 ms` (**#2 bottleneck — 29% of wall, only ~4% of HBM2 roofline!**)
- **GDN Projections (`q/k/v/z/a/b` + `ssm_out`):** `7.56 ms` (**#3 bottleneck — 14% of wall!**)
- **Host Emb+PLE lookup:** `0.01 ms` warm / `4.94 ms` cold NVMe page fault
- **QSA Attention (12 layers):** `3.89 ms`
- **TP=2 AllReduce (`96×` FP32 USERPTR):** `3.27 ms` (`34 µs` each)
- **MoE Router+Top10 (48 layers):** `2.76 ms`
- **GDN Conv+Recurrence (36 layers, zero `SOLVE_TRI`!):** `1.49 ms`
- **Vocab Head `Q6_K` (`124,160` rows/GPU):** `1.23 ms`
