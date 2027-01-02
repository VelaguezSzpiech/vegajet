# VegaJet Decode X-Ray — Complete Readouts Across All Runs

This file consolidates every readout captured across all four live 3× MI50 `vj_xray` runs in chronological order:
1. **Run 1 — Baseline (v1, before adaptive `split_k`)**
2. **Run 2 — After Adaptive `split_k` (v1 + before/after diff & 64/64 exact parity)**
3. **Run 3 — Full 81-Launch & ISA Audit (v2, deep ledger)**
4. **Run 4 — Inner-Loop `gfx906` ISA + Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (v3, brief + full deep ledger)**

---

# RUN 1: Baseline (v1, before `split_k`)

# VegaJet Decode X-Ray Brief (TP=3, M=2, DenseW4=True)

## 1. Headline & Wall-to-GPU Accounting
- **Throughput:** `163.08 tok/s` (`64` toks in `392.4 ms`, `mean_accept=0.97`, `1.97 tok/step`, `U=15` unique experts/layer)
- **Step Wall (`11.95 ms`) =** GPU Verify `10.91 ms` + MTP `0.59 ms` + Emb/PLE `0.14 ms` + Upload `0.14 ms` + Download `0.05 ms` + Rollback `0.00 ms` + Other `0.11 ms`
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `732.9 MB/step` → floor `0.87 ms` vs actual `10.91 ms` = **`67.2 GB/s` (`8.0%` HBM2 efficiency)**
- **Structural Buckets:** Replicated 3× work (`hc` + `router` + `shared`): **`4.27 ms` (`113.2 MB`)** | 80× AR+HcPost: **`1.90 ms`** | 80× AQL gaps: **`0.31 ms`** | Host+MTP+Rollback: **`1.03 ms`**

## 2. Hard Silicon Constraints (Production `.hsaco` — Do NOT Violate)
- Gate: `hsaco gate PASS: /srv/dev-bulk/vj-universal/gpu-gate/hsaco/vj_vm_verify_straight_w4.hsaco | 4 kernels, 0 waived, max vgpr_count=63, max sgpr_spills=0, max code=24060 B, 0 B spill`
  - `vj_vm_gdn_verify_straight`: `22764 B` / `24576 B` (`1812 B` L1I left)
  - `vj_vm_gqa_verify_straight`: `24060 B` / `24576 B` (`516 B` L1I left) **BOXED**
  - `vj_vm_head_verify_straight`: `14364 B` / `24576 B` (`10212 B` L1I left)
  - `vj_vm_moe_tp_verify_straight`: `20392 B` / `24576 B` (`4184 B` L1I left)

## 3. Top 12 Bottlenecks Ranked by Recoverable `wasted_ms`
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags | Code Location |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|:---|
| 1 | `moe.p23_topk_gu` | 2.77 | 0.26 | **2.51** | 221.3 | 80 | 9.5% | VGPR_CAPPED(63/64), LOW_HBM_EFF, EXPERT_UNION(U=15) | `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)` |
| 2 | `moe.p4_down` | 1.23 | 0.14 | **1.09** | 118.0 | 96 | 11.4% | VGPR_CAPPED(63/64), LOW_HBM_EFF, EXPERT_UNION(U=15) | `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)` |
| 3 | `gdn.qkvz_conv_ba` | 1.19 | 0.16 | **1.03** | 133.4 | 112 | 13.3% | VGPR_CAPPED(63/64), LOW_HBM_EFF | `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>` |
| 4 | `moe.p5_ar_hcpost` | 0.96 | 0.01 | **0.95** | 5.9 | 6 | 0.7% | PCIE_BAR0_WAIT, RANK2_SKEW, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)` |
| 5 | `moe.p1_rtr_sh` | 1.04 | 0.12 | **0.93** | 98.6 | 94 | 11.2% | REPLICATED_3X, VGPR_CAPPED(63/64), LOW_HBM_EFF | `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)` |
| 6 | `gdn.ar_hcpost` | 0.78 | 0.01 | **0.77** | 4.4 | 6 | 0.7% | PCIE_BAR0_WAIT, RANK0_SKEW, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m` |
| 7 | `gdn.delta_gnorm` | 0.80 | 0.05 | **0.75** | 39.3 | 49 | 5.9% | VGPR_CAPPED(63/64), LOW_HBM_EFF | `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)` |
| 8 | `host.mtp_draft` | 0.59 | 0.00 | **0.59** | 0.0 | 0 | 0.0% | MTP_SERIAL | `core/vm_engine.cpp:mtp_run(blk.40)` |
| 9 | `gdn.hc_attn_up` | 0.50 | 0.00 | **0.50** | 0.0 | 0 | 0.0% | REPLICATED_3X, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)` |
| 10 | `gdn.hc_attn_norm` | 0.50 | 0.01 | **0.50** | 4.9 | 10 | 1.2% | REPLICATED_3X, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage A norm)` |
| 11 | `gdn.hc_ffn_norm` | 0.47 | 0.01 | **0.47** | 4.9 | 10 | 1.2% | REPLICATED_3X, RANK0_SKEW, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage A ffn)` |
| 12 | `gdn.hc_ffn_up` | 0.45 | 0.00 | **0.45** | 0.0 | 0 | 0.0% | REPLICATED_3X, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)` |

## 4. Per-Rank Skew (GPU 0 vs GPU 1 vs GPU 2)
- **GPU 0:** GDN=`5.63 ms`, GQA=`1.79 ms`, MoE=`5.65 ms`, AQL_gaps=`0.29 ms`
- **GPU 1:** GDN=`5.30 ms`, GQA=`1.78 ms`, MoE=`5.79 ms`, AQL_gaps=`0.31 ms`
- **GPU 2:** GDN=`5.16 ms`, GQA=`1.76 ms`, MoE=`5.85 ms`, AQL_gaps=`0.28 ms`

## 5. Hardware Health (Post-Run)
- `card0`: power=`? W`, TMem=`40.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras_umc=`ue: 0; ce: 0; de: 0`
- `card1`: power=`? W`, TMem=`42.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras_umc=`ue: 0; ce: 0; de: 0`
- `card3`: power=`? W`, TMem=`44.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras_umc=`ue: 0; ce: 0; de: 0`


---

# RUN 2: After Adaptive `split_k` (v1)

# VegaJet Decode X-Ray Brief (TP=3, M=2, DenseW4=True)

## 1. Headline & Wall-to-GPU Accounting
- **Throughput:** `165.87 tok/s` (`64` toks in `385.9 ms`, `mean_accept=0.97`, `1.97 tok/step`, `U=15` unique experts/layer)
- **Step Wall (`12.01 ms`) =** GPU Verify `11.00 ms` + MTP `0.59 ms` + Emb/PLE `0.14 ms` + Upload `0.14 ms` + Download `0.05 ms` + Rollback `0.00 ms` + Other `0.11 ms`
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `732.9 MB/step` → floor `0.87 ms` vs actual `11.00 ms` = **`66.6 GB/s` (`7.9%` HBM2 efficiency)**
- **Structural Buckets:** Replicated 3× work (`hc` + `router` + `shared`): **`4.28 ms` (`113.2 MB`)** | 80× AR+HcPost: **`1.89 ms`** | 80× AQL gaps: **`0.32 ms`** | Host+MTP+Rollback: **`1.03 ms`**

## 2. Hard Silicon Constraints (Production `.hsaco` — Do NOT Violate)
- Gate: `hsaco gate PASS: /srv/dev-bulk/vj-universal/gpu-gate/hsaco/vj_vm_verify_straight_w4.hsaco | 4 kernels, 0 waived, max vgpr_count=63, max sgpr_spills=0, max code=24060 B, 0 B spill`
  - `vj_vm_gdn_verify_straight`: `22764 B` / `24576 B` (`1812 B` L1I left)
  - `vj_vm_gqa_verify_straight`: `24060 B` / `24576 B` (`516 B` L1I left) **BOXED**
  - `vj_vm_head_verify_straight`: `14364 B` / `24576 B` (`10212 B` L1I left)
  - `vj_vm_moe_tp_verify_straight`: `20376 B` / `24576 B` (`4200 B` L1I left)

## 3. Top 12 Bottlenecks Ranked by Recoverable `wasted_ms`
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags | Code Location |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|:---|
| 1 | `moe.p23_topk_gu` | 2.59 | 0.26 | **2.33** | 221.3 | 85 | 10.1% | VGPR_CAPPED(63/64), LOW_HBM_EFF, EXPERT_UNION(U=15) | `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)` |
| 2 | `moe.p4_down` | 1.27 | 0.14 | **1.13** | 118.0 | 93 | 11.1% | VGPR_CAPPED(63/64), LOW_HBM_EFF, EXPERT_UNION(U=15) | `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)` |
| 3 | `gdn.qkvz_conv_ba` | 1.18 | 0.16 | **1.02** | 133.4 | 113 | 13.5% | VGPR_CAPPED(63/64), LOW_HBM_EFF | `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>` |
| 4 | `moe.p1_rtr_sh` | 1.03 | 0.12 | **0.91** | 98.6 | 96 | 11.4% | REPLICATED_3X, VGPR_CAPPED(63/64), LOW_HBM_EFF | `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)` |
| 5 | `gdn.ar_hcpost` | 0.86 | 0.01 | **0.86** | 4.4 | 5 | 0.6% | PCIE_BAR0_WAIT, RANK0_SKEW, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m` |
| 6 | `moe.p5_ar_hcpost` | 0.86 | 0.01 | **0.86** | 5.9 | 7 | 0.8% | PCIE_BAR0_WAIT, RANK2_SKEW, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)` |
| 7 | `gdn.delta_gnorm` | 0.85 | 0.05 | **0.81** | 39.3 | 46 | 5.5% | VGPR_CAPPED(63/64), LOW_HBM_EFF | `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)` |
| 8 | `host.mtp_draft` | 0.59 | 0.00 | **0.59** | 0.0 | 0 | 0.0% | MTP_SERIAL | `core/vm_engine.cpp:mtp_run(blk.40)` |
| 9 | `gdn.hc_attn_up` | 0.51 | 0.00 | **0.51** | 0.0 | 0 | 0.0% | REPLICATED_3X, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)` |
| 10 | `gdn.hc_attn_norm` | 0.51 | 0.01 | **0.50** | 4.9 | 10 | 1.1% | REPLICATED_3X, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage A norm)` |
| 11 | `gdn.hc_ffn_norm` | 0.47 | 0.01 | **0.47** | 4.9 | 10 | 1.2% | REPLICATED_3X, RANK0_SKEW, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage A ffn)` |
| 12 | `gdn.hc_ffn_up` | 0.45 | 0.00 | **0.45** | 0.0 | 0 | 0.0% | REPLICATED_3X, VGPR_CAPPED(63/64) | `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)` |

## 4. Per-Rank Skew (GPU 0 vs GPU 1 vs GPU 2)
- **GPU 0:** GDN=`5.70 ms`, GQA=`1.79 ms`, MoE=`5.41 ms`, AQL_gaps=`0.32 ms`
- **GPU 1:** GDN=`5.41 ms`, GQA=`1.79 ms`, MoE=`5.57 ms`, AQL_gaps=`0.29 ms`
- **GPU 2:** GDN=`5.24 ms`, GQA=`1.78 ms`, MoE=`5.64 ms`, AQL_gaps=`0.31 ms`

## 5. Hardware Health (Post-Run)
- `card0`: power=`36.0 W`, TMem=`40.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras_umc=`ue: 0; ce: 0; de: 0`
- `card1`: power=`42.0 W`, TMem=`41.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras_umc=`ue: 0; ce: 0; de: 0`
- `card3`: power=`36.0 W`, TMem=`44.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras_umc=`ue: 0; ce: 0; de: 0`


## Run 1 → Run 2 Diff (`vj_xray.py diff`)

# VegaJet X-Ray v2 Diff (Before vs After)

- **Token Parity:** `EXACT MATCH (64/64 tokens)`
- **Throughput:** `163.08` → **`165.87 tok/s`** (`+2.79 tok/s`, `+1.7%`)
- **Step Wall:** `11.95` → **`12.01 ms`** (`+0.07 ms`)
- **GPU Verify:** `10.91` → **`11.00 ms`** (`+0.09 ms`)
- **Barrier Wait:** `0.00` → **`0.00 ms`** (`+0.00 ms`)
- **PCIe Peer Wait:** `0.00` → **`0.00 ms`** (`+0.00 ms`)
- **HBM2 Efficiency:** `8.0%` (`67.2 GB/s`) → **`7.9%` (`66.6 GB/s`)**

## Per-Phase Delta (Sorted by |Δ ms|)
| Phase | Before ms | After ms | Δ ms | Before GB/s | After GB/s |
|:---|---:|---:|---:|---:|---:|
| `moe.p23_topk_gu` | 2.771 | 2.592 | **-0.179** | 80 | 85 |
| `moe.p5_ar_hcpost` | 0.960 | 0.864 | **-0.096** | 6 | 7 |
| `gdn.ar_hcpost` | 0.778 | 0.864 | **+0.086** | 6 | 5 |
| `gdn.delta_gnorm` | 0.797 | 0.854 | **+0.057** | 49 | 46 |
| `moe.p4_down` | 1.229 | 1.267 | **+0.038** | 96 | 93 |
| `gdn.qkvz_conv_ba` | 1.190 | 1.176 | **-0.014** | 112 | 113 |
| `sys.aql_gaps` | 0.307 | 0.320 | **+0.013** | 0 | 0 |
| `moe.p1_rtr_sh` | 1.043 | 1.030 | **-0.013** | 94 | 96 |
| `gdn.ssm_out` | 0.422 | 0.432 | **+0.010** | 105 | 102 |
| `gqa.qkv` | 0.307 | 0.299 | **-0.008** | 115 | 118 |
| `gqa.hc_attn_down` | 0.091 | 0.098 | **+0.007** | 2 | 2 |
| `gqa.hc_attn_norm` | 0.070 | 0.077 | **+0.007** | 23 | 21 |
| `gdn.hc_ffn_down` | 0.264 | 0.259 | **-0.005** | 2 | 2 |
| `gdn.hc_attn_norm` | 0.504 | 0.509 | **+0.005** | 10 | 10 |
| `gqa.hc_ffn_norm` | 0.146 | 0.141 | **-0.005** | 11 | 12 |
| `gqa.ar_hcpost` | 0.160 | 0.165 | **+0.005** | 9 | 9 |
| `gdn.hc_attn_up` | 0.504 | 0.509 | **+0.005** | 0 | 0 |
| `gqa.flash_gnorm` | 0.357 | 0.352 | **-0.005** | 4 | 4 |



---

# RUN 3: Full 81-Launch + ISA Audit (v2 Deep Ledger)

# VegaJet Decode X-Ray v2 Deep Recursive Ledger (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `164.66 tok/s` (`64` toks in `388.7 ms`, `mean_accept=0.97`, `1.97 tok/step`)
- **Wall Step (`12.06 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`8.50 ms`** (`70.5%`) vs HBM2 Roofline **`1.14 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`1.50 ms`** (`12.5%`) — GDN=0.54, GQA=0.13, MoE=0.81, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.63 ms`** (`5.2%`) — GDN=0.20, GQA=0.07, MoE=0.35
  - GPU AQL Inter-Dispatch Gaps (78 gaps): **`0.25 ms`** (`2.1%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.02 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.16 ms`** (`9.7%`) — MTP=0.59, Emb=0.14, Up=0.14, Dl=0.05, Rb=0.00, Other=0.24
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `958.1 MB/step` → floor `1.14 ms` vs GPU `10.90 ms` = **`87.9 GB/s` (`10.4%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.36 ms`** (`299.4 MB`) | **MoE Unique Experts (40 layers):** mean=`12.62`, min=`8`, p95=`16`, max=`16` (L39)

## 2. gfx906 ISA Microarchitecture Audit (Production `.hsaco`)
- Gate: `hsaco gate PASS: /srv/dev-bulk/vj-universal/gpu-gate/hsaco/vj_vm_verify_straight_w4.hsaco | 4 kernels, 0 waived, max vgpr_count=63, max sgpr_spills=0, max code=24060 B, 0 B spill`
| Kernel / Helper | `.text` B (L1I left) | Insts | x4 NT | x4 Cached | Narrow (u16) | vmcnt(0) | Avg Burst (MLP) | Dot4/8 | QtrALU | Atomics | L1D Flush |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `helper:ar_tile_hcpost_ss_verify_m` | helper | 1642 | 0 | 5 | 22 (0) | 41 | **1.2** (max 3) | 0 | 26 | 4 | 8 |
| `helper:hc_post` | helper | 435 | 0 | 0 | 6 (0) | 8 | **1.5** (max 2) | 0 | 27 | 0 | 0 |
| `helper:perm_sum_lds_w4` | helper | 60 | 0 | 0 | 0 (0) | 1 | **0.0** (max 0) | 8 | 0 | 0 | 0 |
| `helper:tile_flag_sync` | helper | 68 | 0 | 0 | 1 (0) | 5 | **1.0** (max 1) | 0 | 0 | 1 | 0 |
| `vj_vm_gdn_verify_straight` | 22764 (1812) | 4505 | 8 | 8 | 40 (6) | 57 | **1.8** (max 6) | 48 | 67 | 2 | 2 |
| `vj_vm_gqa_verify_straight` | 24060 (516) | 4720 | 6 | 11 | 42 (6) | 53 | **1.7** (max 8) | 48 | 96 | 0 | 1 |
| `vj_vm_head_verify_straight` | 14364 (10212) | 2963 | 3 | 4 | 16 (3) | 23 | **1.5** (max 4) | 24 | 33 | 0 | 1 |
| `vj_vm_moe_tp_verify_straight` | 20376 (4200) | 4045 | 11 | 9 | 23 (8) | 57 | **1.5** (max 7) | 40 | 62 | 3 | 2 |

## 3. Recursive Bottleneck Findings (45 of 45 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.24 ms`):** All 3 GPUs redundantly compute 299.4 MB (3.36 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.74 ms`):** 1.96 ms vs 0.22 ms roofline (95 GB/s = 11.3% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`1.50 ms`):** Measured 1.50 ms/step (13.8% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.54, GQA=0.13, MoE=0.81, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-04` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.06 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.6 mean (min=8, p95=16, max=16 at L39), multiplying MoE HBM2 traffic by 1.58x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-05` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.80 ms`):** 0.92 ms vs 0.12 ms roofline (109 GB/s = 12.9% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-06` [HIGH] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.77 ms`):** 0.92 ms vs 0.15 ms roofline (140 GB/s = 16.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [HIGH] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.73 ms`):** 0.85 ms vs 0.12 ms roofline (116 GB/s = 13.8% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.63 ms`):** Measured 0.63 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.43 ms total AR+HcPost; remaining 0.80 ms is push+reduce+HcPost). Breakdown: GDN=0.20, GQA=0.07, MoE=0.35 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-09` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.59 ms`):** Host/serial phase `host.mtp_draft` takes 0.59 ms/step (4.9% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-10` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.51 ms`):** 0.56 ms vs 0.04 ms roofline (68 GB/s = 8.1% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-11` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24060 / 24576 B L1I (516 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-12` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.43 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 23 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-13` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gdn_verify_straight` (~`0.40 ms`):** `vj_vm_gdn_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4505, lds_ops=184, swappc_calls=22.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-14` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gqa_verify_straight` (~`0.40 ms`):** `vj_vm_gqa_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4720, lds_ops=188, swappc_calls=21.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-15` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_head_verify_straight` (~`0.40 ms`):** `vj_vm_head_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=2963, lds_ops=126, swappc_calls=10.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-16` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_moe_tp_verify_straight` (~`0.40 ms`):** `vj_vm_moe_tp_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4045, lds_ops=204, swappc_calls=10.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-17` [HIGH] `TILE_ATOMIC_FENCE` on `moe.p23_topk_gu` (~`0.35 ms`):** vj_vm_moe_tp_verify_straight emits 3 global_atomic ops and 2 L1D flushes; split_k>1 round-trips intermediate FP32 activations through d->efq + __threadfence() + atomic_add on every tile.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 3 split_k)`
  - *Surgery:* Fuse Gate+Up -> SiLU -> Sub4 inside a single WG per 32-row block (split_k=1) or split Phase 3 into its own <=48 VGPR kernel with 1-row/wave.
- **`BN-18` [HIGH] `HBM2_MLP_STARVED` on `gdn.ssm_out` (~`0.31 ms`):** 0.36 ms vs 0.05 ms roofline (120 GB/s = 14.2% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-19` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.30 ms`):** 0.34 ms vs 0.04 ms roofline (99 GB/s = 11.8% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-20` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_up` (~`0.29 ms`):** 0.33 ms vs 0.04 ms roofline (105 GB/s = 12.4% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-21` [HIGH] `HBM2_MLP_STARVED` on `gqa.qkv` (~`0.27 ms`):** 0.31 ms vs 0.04 ms roofline (115 GB/s = 13.6% HBM2). ISA (vj_vm_gqa_verify_straight): avg VMEM burst=1.7 loads before vmcnt(0) (53 stalls), x4_nt=6, x4_cached=11, narrow_loads=42 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-22` [MEDIUM] `AQL_DISPATCH_BUBBLE` on `sys.aql_gaps` (~`0.25 ms`):** Measured 0.25 ms/step across 78 consecutive AQL inter-dispatch gaps (3.22 us/gap).
  - *Where:* `core/vm_engine.cpp:verify_batch(81 AQL dispatches)`
  - *Surgery:* Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).
- **`BN-23` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_down` (~`0.24 ms`):** 0.28 ms vs 0.04 ms roofline (122 GB/s = 14.5% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-24` [MEDIUM] `HOST_SERIAL_TAX` on `host.other` (~`0.24 ms`):** Host/serial phase `host.other` takes 0.24 ms/step (2.0% of wall step).
  - *Where:* `core/vm_engine.cpp:generate(loop+cascade+detok)`
  - *Surgery:* Audit generate() loop: vector allocations in verify_batch (rows_x/rows_hc/bar_host/all_prows allocated fresh every step!).
- **`BN-25` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_down` (~`0.22 ms`):** 0.26 ms vs 0.04 ms roofline (135 GB/s = 16.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-26` [HIGH] `NARROW_SCALE_LOADS` on `moe.p4_down` (~`0.20 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 23 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-27` [MEDIUM] `RANK_STRAGGLER_SKEW` on `moe.p5_ar_hcpost` (~`0.20 ms`):** GPU 0 (0.82 ms) lags GPU 2 (0.62 ms) by 0.20 ms on `moe.p5_ar_hcpost` (per-rank ms: [0.82, 0.66, 0.62]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-28` [HIGH] `NARROW_SCALE_LOADS` on `gdn.qkvz_conv_ba` (~`0.19 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-29` [HIGH] `NARROW_SCALE_LOADS` on `moe.p1_rtr_sh` (~`0.18 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 23 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-30` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p23_topk_gu` (~`0.17 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-31` [MEDIUM] `HOST_SERIAL_TAX` on `host.emb_ple` (~`0.14 ms`):** Host/serial phase `host.emb_ple` takes 0.14 ms/step (1.2% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(emb+PLE)`
  - *Surgery:* Keep embedding + PLE rows pinned in GPU VRAM (or prefetch next likely MTP token rows on CPU while GPU runs verify).
- **`BN-32` [MEDIUM] `HOST_SERIAL_TAX` on `host.upload` (~`0.14 ms`):** Host/serial phase `host.upload` takes 0.14 ms/step (1.1% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(H2D upload)`
  - *Surgery:* Coalesce x/hc/pe/ar_host into a single pinned H2D upload (currently 4 separate uploads x 3 ranks = 12 PCIe H2D calls/step).
- **`BN-33` [HIGH] `NARROW_SCALE_LOADS` on `gdn.delta_gnorm` (~`0.13 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-34` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p5_ar_hcpost` (~`0.08 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-35` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p4_down` (~`0.08 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-36` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.qkvz_conv_ba` (~`0.08 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-37` [HIGH] `NARROW_SCALE_LOADS` on `gdn.ssm_out` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-38` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_up` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-39` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p1_rtr_sh` (~`0.07 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-40` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_up` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-41` [HIGH] `NARROW_SCALE_LOADS` on `gqa.qkv` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 42 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-42` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_down` (~`0.06 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-43` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_down` (~`0.05 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-44` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.delta_gnorm` (~`0.05 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-45` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.ar_hcpost` (~`0.04 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.

## 4. Measured Sub-Phase Table (All Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 1.96 | 0.22 | **1.74** | 186.2 | 95 | 11.3% | VGPR63, LOW_HBM_EFF |
| 2 | `moe.p5_ar_hcpost` | 0.82 | 0.01 | **0.81** | 5.9 | 7 | 0.9% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 3 | `moe.p4_down` | 0.92 | 0.12 | **0.80** | 100.4 | 109 | 12.9% | VGPR63, LOW_HBM_EFF |
| 4 | `gdn.qkvz_conv_ba` | 0.92 | 0.15 | **0.77** | 128.9 | 140 | 16.6% | VGPR63, LOW_HBM_EFF |
| 5 | `moe.p1_rtr_sh` | 0.85 | 0.12 | **0.73** | 98.6 | 116 | 13.8% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 6 | `host.mtp_draft` | 0.59 | 0.00 | **0.59** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 7 | `gdn.delta_gnorm` | 0.56 | 0.04 | **0.51** | 38.0 | 68 | 8.1% | VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.45 | 0.01 | **0.44** | 4.3 | 10 | 1.1% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `gqa.flash_gnorm` | 0.36 | 0.00 | **0.35** | 1.3 | 4 | 0.4% | L1I_BOXED(516B), VGPR63 |
| 10 | `gdn.hc_ffn_norm` | 0.33 | 0.01 | **0.32** | 4.8 | 15 | 1.7% | REPLICATED_3X, VGPR63 |
| 11 | `gdn.ssm_out` | 0.36 | 0.05 | **0.31** | 42.8 | 120 | 14.2% | VGPR63, LOW_HBM_EFF |
| 12 | `gdn.hc_attn_up` | 0.34 | 0.04 | **0.30** | 34.2 | 99 | 11.8% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 13 | `gdn.hc_ffn_up` | 0.33 | 0.04 | **0.29** | 34.2 | 105 | 12.4% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 14 | `gqa.qkv` | 0.31 | 0.04 | **0.27** | 35.4 | 115 | 13.6% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 15 | `sys.aql_gaps` | 0.25 | 0.00 | **0.25** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 16 | `gdn.hc_attn_down` | 0.28 | 0.04 | **0.24** | 34.7 | 122 | 14.5% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 17 | `host.other` | 0.24 | 0.00 | **0.24** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 18 | `gdn.hc_ffn_down` | 0.26 | 0.04 | **0.22** | 34.7 | 135 | 16.0% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 19 | `gdn.hc_attn_norm` | 0.19 | 0.01 | **0.19** | 4.8 | 25 | 2.9% | REPLICATED_3X, VGPR63 |
| 20 | `gqa.ar_hcpost` | 0.17 | 0.00 | **0.17** | 1.5 | 9 | 1.0% | PCIE_BAR0, RANK0_SKEW, L1I_BOXED(516B), VGPR63 |
| 21 | `gqa.hc_attn_up` | 0.17 | 0.01 | **0.15** | 11.8 | 71 | 8.4% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 22 | `gqa.qknorm_kv` | 0.15 | 0.00 | **0.15** | 0.2 | 2 | 0.2% | L1I_BOXED(516B), VGPR63 |
| 23 | `gqa.hc_ffn_up` | 0.15 | 0.01 | **0.14** | 11.8 | 76 | 9.1% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 24 | `host.emb_ple` | 0.14 | 0.00 | **0.14** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 25 | `gqa.o_proj` | 0.16 | 0.02 | **0.14** | 14.8 | 94 | 11.2% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 26 | `host.upload` | 0.14 | 0.00 | **0.14** | 0.0 | 0 | 0.0% | HOST_H2D |
| 27 | `gqa.hc_ffn_norm` | 0.14 | 0.00 | **0.14** | 1.6 | 12 | 1.4% | REPLICATED_3X, L1I_BOXED(516B), VGPR63 |
| 28 | `gqa.hc_attn_down` | 0.10 | 0.01 | **0.09** | 12.0 | 121 | 14.4% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 29 | `gqa.hc_ffn_down` | 0.09 | 0.01 | **0.08** | 12.0 | 133 | 15.8% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 30 | `gqa.hc_attn_norm` | 0.07 | 0.00 | **0.07** | 1.6 | 23 | 2.7% | REPLICATED_3X, L1I_BOXED(516B), VGPR63 |
| 31 | `host.download` | 0.05 | 0.00 | **0.05** | 0.0 | 0 | 0.0% | HOST_D2H |
| 32 | `head.lm_gemv` | 0.16 | 0.12 | **0.04** | 99.0 | 623 | 74.1% | VGPR63 |
| 33 | `head.hc_up` | 0.04 | 0.00 | **0.04** | 1.2 | 31 | 3.6% | REPLICATED_3X, VGPR63 |
| 34 | `sys.l0_bytecode` | 0.02 | 0.00 | **0.02** | 0.0 | 0 | 0.0% | BYTECODE_L0 |
| 35 | `head.hc_norm` | 0.01 | 0.00 | **0.01** | 0.2 | 20 | 2.3% | REPLICATED_3X, VGPR63 |
| 36 | `head.hc_down` | 0.01 | 0.00 | **0.01** | 1.2 | 128 | 15.2% | REPLICATED_3X, VGPR63 |
| 37 | `head.argmax` | 0.01 | 0.00 | **0.01** | 0.0 | 1 | 0.1% | VGPR63 |
| 38 | `host.rollback` | 0.00 | 0.00 | **0.00** | 0.0 | 0 | 0.0% | LUMOTREE_ROLLBACK |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`10.88 ms` (GDN=`3.86`, GQA=`1.81`, MoE=`4.39`, Head=`0.22`, AQL=`0.23`) | bar_wait=`1.50 ms`, pcie_wait=`0.63 ms`
- **GPU 1:** span=`10.87 ms` (GDN=`3.86`, GQA=`1.82`, MoE=`4.36`, Head=`0.21`, AQL=`0.24`) | bar_wait=`1.46 ms`, pcie_wait=`0.29 ms`
- **GPU 2:** span=`10.87 ms` (GDN=`3.88`, GQA=`1.80`, MoE=`4.36`, Head=`0.22`, AQL=`0.25`) | bar_wait=`1.43 ms`, pcie_wait=`0.29 ms`
- `card0`: power=`40.0 W`, TMem=`40.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`42.0 W`, TMem=`42.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`36.0 W`, TMem=`44.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`

## 6. Per-Layer MoE Unique Experts `U` (Layers 0..39)
`L0:14.4, L1:12.8, L2:13.0, L3:12.1, L4:12.8, L5:12.7, L6:11.8, L7:11.9, L8:12.5, L9:13.3, L10:12.6, L11:12.5, L12:13.4, L13:13.5, L14:13.1, L15:12.3, L16:12.5, L17:12.7, L18:13.4, L19:10.8, L20:11.5, L21:12.0, L22:12.6, L23:12.5, L24:11.5, L25:11.7, L26:13.1, L27:11.5, L28:11.9, L29:11.8, L30:12, L31:12.3, L32:12.8, L33:13.4, L34:13.2, L35:13.4, L36:13.2, L37:12.4, L38:13.3, L39:14.5`


---

# RUN 4A: Latest v3 Surgical Brief (Deduplicated Inner-Loop ISA + Per-Barrier Imbalance)

# VegaJet Decode X-Ray v3 Brief (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `163.84 tok/s` (`64` toks in `390.6 ms`, `mean_accept=0.97`, `1.97 tok/step`)
- **Wall Step (`12.11 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`8.60 ms`** (`71.0%`) vs HBM2 Roofline **`1.14 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`1.47 ms`** (`12.2%`) — GDN=0.54, GQA=0.13, MoE=0.78, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.58 ms`** (`4.8%`) — GDN=0.20, GQA=0.07, MoE=0.32
  - GPU AQL Inter-Dispatch Gaps (78 gaps): **`0.26 ms`** (`2.1%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.02 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.17 ms`** (`9.6%`) — MTP=0.60, Emb=0.14, Up=0.14, Dl=0.05, Rb=0.00, Other=0.24
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `958.1 MB/step` → floor `1.14 ms` vs GPU `10.94 ms` = **`87.6 GB/s` (`10.4%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.32 ms`** (`299.4 MB`) | **MoE Unique Experts (40 layers):** mean=`12.62`, min=`8`, p95=`16`, max=`16` (L39)

## 2. gfx906 ISA Microarchitecture Audit (Production `.hsaco`)
- Gate: `hsaco gate PASS: /srv/dev-bulk/vj-universal/gpu-gate/hsaco/vj_vm_verify_straight_w4.hsaco | 4 kernels, 0 waived, max vgpr_count=63, max sgpr_spills=0, max code=24060 B, 0 B spill`
| Kernel / Helper | `.text` B (L1I left) | Insts | x4 NT | x4 Cached | Narrow (u16) | vmcnt(0) | Avg Burst (MLP) | Dot4/8 | QtrALU | Atomics | L1D Flush |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `helper:ar_tile_hcpost_ss_verify_m` | helper | 1642 | 0 | 5 | 22 (0) | 41 | **1.2** (max 3) | 0 | 26 | 4 | 8 |
| `helper:hc_post` | helper | 435 | 0 | 0 | 6 (0) | 8 | **1.5** (max 2) | 0 | 27 | 0 | 0 |
| `helper:perm_sum_lds_w4` | helper | 60 | 0 | 0 | 0 (0) | 1 | **0.0** (max 0) | 8 | 0 | 0 | 0 |
| `helper:tile_flag_sync` | helper | 68 | 0 | 0 | 1 (0) | 5 | **1.0** (max 1) | 0 | 0 | 1 | 0 |
| `vj_vm_gdn_verify_straight` | 22764 (1812) | 4505 | 8 | 8 | 40 (6) | 57 | **1.8** (max 6) | 48 | 67 | 2 | 2 |
| `vj_vm_gqa_verify_straight` | 24060 (516) | 4720 | 6 | 11 | 42 (6) | 53 | **1.7** (max 8) | 48 | 96 | 0 | 1 |
| `vj_vm_head_verify_straight` | 14364 (10212) | 2963 | 3 | 4 | 16 (3) | 23 | **1.5** (max 4) | 24 | 33 | 0 | 1 |
| `vj_vm_moe_tp_verify_straight` | 20376 (4200) | 4045 | 11 | 9 | 23 (8) | 57 | **1.5** (max 7) | 40 | 62 | 3 | 2 |

## 2A. Inner-Loop `gfx906` ISA Forensics (Why Active Compute Only Hits 10% HBM2)
| Kernel | Loop PC | Kind | Insts | x4 NT/C | Narrow (u16) | vmcnt(0) | x4/wait (MLP) | Dot4/8 | QtrALU | Diagnosis |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| `vj_vm_moe_tp_verify_straight` | `0x8178..0x8558` | `WEIGHT_STREAM_DOT8` | 202 | 4/2 | 6 (4) | 9 | **0.7** | 0/16 | 0 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(4/iter), NARROW_LOADS(6/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9c08..0x9e0c` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfdb4..0x10228` | `WEIGHT_STREAM_DOT4` | 217 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x11fc0..0x123f8` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x17e98..0x182d0` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_head_verify_straight` | `0xbd40..0xc170` | `WEIGHT_STREAM_DOT4` | 219 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xf504..0xf7b0` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0x13900..0x13bac` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x14e20..0x150cc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x19710..0x199bc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc5a4..0xc83c` | `WEIGHT_STREAM_DOT4` | 122 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xd82c..0xdab4` | `WEIGHT_STREAM_DOT4` | 131 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9ea8..0xa06c` | `WEIGHT_STREAM_DOT4` | 89 | 1/0 | 1 (1) | 1 | **1.0** | 4/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `helper:perm_sum_lds_w4` | `0x2b38..0x2c50` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x1597c..0x15af0` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5b80..0x5cec` | `WEIGHT_STREAM_DOT4` | 73 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x15edc..0x162d8` | `FMA_STREAM_OR_GDN` | 193 | 0/0 | 4 (0) | 6 | **0.0** | 0/0 | 8 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(4/iter), QTR_ALU(8/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xebd8..0xeec8` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x10b6c..0x10d48` | `FMA_STREAM_OR_GDN` | 92 | 0/1 | 1 (0) | 4 | **0.2** | 0/0 | 1 | LOW_MLP(x4/wait=0.2), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x12fd4..0x132c4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |

## 2B. Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (Every `tile_flag_sync`)
| # | Barrier After Phase | Barrier Wait ms | Phase Total ms | Net Compute ms | Imbalance % | Net GB/s | Diagnosis |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p1_rtr_sh` | **0.450** | 0.850 | 0.400 | **52.9%** | 246 | `WG_IMBALANCE_SEVERE` |
| 2 | `gdn.delta_gnorm` | **0.233** | 0.550 | 0.317 | **42.4%** | 120 | `WG_IMBALANCE_SEVERE` |
| 3 | `moe.p23_topk_gu` | **0.208** | 1.995 | 1.787 | **10.4%** | 104 | `BARRIER_FIXED_TAX` |
| 4 | `moe.p4_down` | **0.071** | 0.954 | 0.883 | **7.4%** | 114 | `BARRIER_FIXED_TAX` |
| 5 | `gdn.hc_attn_norm` | **0.060** | 0.190 | 0.130 | **31.7%** | 36 | `WAVE_TAIL_OR_SKEW` |
| 6 | `gdn.qkvz_conv_ba` | **0.046** | 0.923 | 0.877 | **5.0%** | 147 | `BARRIER_FIXED_TAX` |
| 7 | `gdn.hc_ffn_norm` | **0.039** | 0.317 | 0.278 | **12.4%** | 17 | `BARRIER_FIXED_TAX` |
| 8 | `gdn.ssm_out` | **0.036** | 0.367 | 0.330 | **9.9%** | 129 | `BARRIER_FIXED_TAX` |
| 9 | `gdn.hc_attn_up` | **0.031** | 0.345 | 0.314 | **9.1%** | 109 | `BARRIER_FIXED_TAX` |
| 10 | `gdn.hc_attn_down` | **0.029** | 0.280 | 0.251 | **10.3%** | 138 | `BARRIER_FIXED_TAX` |
| 11 | `gdn.hc_ffn_down` | **0.028** | 0.257 | 0.229 | **10.7%** | 152 | `BARRIER_FIXED_TAX` |
| 12 | `head.lm_gemv` | **0.027** | 0.159 | 0.132 | **16.8%** | 750 | `BARRIER_FIXED_TAX` |

## 3. Recursive Bottleneck Findings (20 of 47 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.22 ms`):** All 3 GPUs redundantly compute 299.4 MB (3.32 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.77 ms`):** 2.00 ms vs 0.22 ms roofline (93 GB/s = 11.1% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`1.47 ms`):** Measured 1.47 ms/step (13.5% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.54, GQA=0.13, MoE=0.78, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-04` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.08 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.6 mean (min=8, p95=16, max=16 at L39), multiplying MoE HBM2 traffic by 1.58x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-05` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.83 ms`):** 0.95 ms vs 0.12 ms roofline (105 GB/s = 12.5% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-06` [HIGH] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.77 ms`):** 0.92 ms vs 0.15 ms roofline (140 GB/s = 16.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [HIGH] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.73 ms`):** 0.85 ms vs 0.12 ms roofline (116 GB/s = 13.8% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.60 ms`):** Host/serial phase `host.mtp_draft` takes 0.60 ms/step (4.9% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-09` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.58 ms`):** Measured 0.58 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.41 ms total AR+HcPost; remaining 0.83 ms is push+reduce+HcPost). Breakdown: GDN=0.20, GQA=0.07, MoE=0.32 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-10` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.51 ms`):** 0.55 ms vs 0.04 ms roofline (69 GB/s = 8.2% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-11` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24060 / 24576 B L1I (516 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-12` [CRITICAL] `WG_IMBALANCE_BARRIER` on `moe.p1_rtr_sh` (~`0.45 ms`):** 0.450 ms of 0.850 ms (52.9%) spent spinning in tile_flag_sync; net compute is only 0.400 ms (246 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-13` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.44 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 23 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-14` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gdn_verify_straight` (~`0.40 ms`):** `vj_vm_gdn_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4505, lds_ops=184, swappc_calls=22.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-15` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gqa_verify_straight` (~`0.40 ms`):** `vj_vm_gqa_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4720, lds_ops=188, swappc_calls=21.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-16` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_head_verify_straight` (~`0.40 ms`):** `vj_vm_head_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=2963, lds_ops=126, swappc_calls=10.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-17` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_moe_tp_verify_straight` (~`0.40 ms`):** `vj_vm_moe_tp_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4045, lds_ops=204, swappc_calls=10.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-18` [HIGH] `TILE_ATOMIC_FENCE` on `moe.p23_topk_gu` (~`0.35 ms`):** vj_vm_moe_tp_verify_straight emits 3 global_atomic ops and 2 L1D flushes; split_k>1 round-trips intermediate FP32 activations through d->efq + __threadfence() + atomic_add on every tile.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 3 split_k)`
  - *Surgery:* Fuse Gate+Up -> SiLU -> Sub4 inside a single WG per 32-row block (split_k=1) or split Phase 3 into its own <=48 VGPR kernel with 1-row/wave.
- **`BN-19` [HIGH] `HBM2_MLP_STARVED` on `gdn.ssm_out` (~`0.32 ms`):** 0.37 ms vs 0.05 ms roofline (117 GB/s = 13.9% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-20` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.30 ms`):** 0.34 ms vs 0.04 ms roofline (99 GB/s = 11.8% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.

## 4. Measured Sub-Phase Table (Top 15 Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 2.00 | 0.22 | **1.77** | 186.2 | 93 | 11.1% | VGPR63, LOW_HBM_EFF |
| 2 | `moe.p4_down` | 0.95 | 0.12 | **0.83** | 100.4 | 105 | 12.5% | VGPR63, LOW_HBM_EFF |
| 3 | `moe.p5_ar_hcpost` | 0.81 | 0.01 | **0.80** | 5.9 | 7 | 0.9% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 4 | `gdn.qkvz_conv_ba` | 0.92 | 0.15 | **0.77** | 128.9 | 140 | 16.6% | VGPR63, LOW_HBM_EFF |
| 5 | `moe.p1_rtr_sh` | 0.85 | 0.12 | **0.73** | 98.6 | 116 | 13.8% | REPLICATED_3X, WG_IMBALANCE(53%_bar), VGPR63, LOW_HBM_EFF |
| 6 | `host.mtp_draft` | 0.60 | 0.00 | **0.60** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 7 | `gdn.delta_gnorm` | 0.55 | 0.04 | **0.51** | 38.0 | 69 | 8.2% | WG_IMBALANCE(42%_bar), VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.44 | 0.01 | **0.44** | 4.3 | 10 | 1.2% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `gqa.flash_gnorm` | 0.36 | 0.00 | **0.36** | 1.3 | 4 | 0.4% | L1I_BOXED(516B), VGPR63 |
| 10 | `gdn.ssm_out` | 0.37 | 0.05 | **0.32** | 42.8 | 117 | 13.9% | VGPR63, LOW_HBM_EFF |
| 11 | `gdn.hc_ffn_norm` | 0.32 | 0.01 | **0.31** | 4.8 | 15 | 1.8% | REPLICATED_3X, VGPR63 |
| 12 | `gdn.hc_attn_up` | 0.34 | 0.04 | **0.30** | 34.2 | 99 | 11.8% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 13 | `gdn.hc_ffn_up` | 0.31 | 0.04 | **0.27** | 34.2 | 109 | 13.0% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 14 | `gqa.qkv` | 0.31 | 0.04 | **0.27** | 35.4 | 115 | 13.7% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 15 | `sys.aql_gaps` | 0.26 | 0.00 | **0.26** | 0.0 | 0 | 0.0% | AQL_BUBBLE |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`10.92 ms` (GDN=`3.87`, GQA=`1.81`, MoE=`4.41`, Head=`0.22`, AQL=`0.25`) | bar_wait=`1.47 ms`, pcie_wait=`0.58 ms`
- **GPU 1:** span=`10.90 ms` (GDN=`3.85`, GQA=`1.81`, MoE=`4.40`, Head=`0.21`, AQL=`0.25`) | bar_wait=`1.46 ms`, pcie_wait=`0.34 ms`
- **GPU 2:** span=`10.90 ms` (GDN=`3.86`, GQA=`1.79`, MoE=`4.41`, Head=`0.22`, AQL=`0.26`) | bar_wait=`1.42 ms`, pcie_wait=`0.27 ms`
- `card0`: power=`38.0 W`, TMem=`40.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`41.0 W`, TMem=`42.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`36.0 W`, TMem=`43.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`


---

# RUN 4B: Latest v3 Exhaustive Deep Ledger (All Inner Loops, All 24 Barriers, All 47 Findings, All Phases)

# VegaJet Decode X-Ray v3 Deep Recursive Ledger (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `163.84 tok/s` (`64` toks in `390.6 ms`, `mean_accept=0.97`, `1.97 tok/step`)
- **Wall Step (`12.11 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`8.60 ms`** (`71.0%`) vs HBM2 Roofline **`1.14 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`1.47 ms`** (`12.2%`) — GDN=0.54, GQA=0.13, MoE=0.78, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.58 ms`** (`4.8%`) — GDN=0.20, GQA=0.07, MoE=0.32
  - GPU AQL Inter-Dispatch Gaps (78 gaps): **`0.26 ms`** (`2.1%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.02 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.17 ms`** (`9.6%`) — MTP=0.60, Emb=0.14, Up=0.14, Dl=0.05, Rb=0.00, Other=0.24
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `958.1 MB/step` → floor `1.14 ms` vs GPU `10.94 ms` = **`87.6 GB/s` (`10.4%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.32 ms`** (`299.4 MB`) | **MoE Unique Experts (40 layers):** mean=`12.62`, min=`8`, p95=`16`, max=`16` (L39)

## 2. gfx906 ISA Microarchitecture Audit (Production `.hsaco`)
- Gate: `hsaco gate PASS: /srv/dev-bulk/vj-universal/gpu-gate/hsaco/vj_vm_verify_straight_w4.hsaco | 4 kernels, 0 waived, max vgpr_count=63, max sgpr_spills=0, max code=24060 B, 0 B spill`
| Kernel / Helper | `.text` B (L1I left) | Insts | x4 NT | x4 Cached | Narrow (u16) | vmcnt(0) | Avg Burst (MLP) | Dot4/8 | QtrALU | Atomics | L1D Flush |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `helper:ar_tile_hcpost_ss_verify_m` | helper | 1642 | 0 | 5 | 22 (0) | 41 | **1.2** (max 3) | 0 | 26 | 4 | 8 |
| `helper:hc_post` | helper | 435 | 0 | 0 | 6 (0) | 8 | **1.5** (max 2) | 0 | 27 | 0 | 0 |
| `helper:perm_sum_lds_w4` | helper | 60 | 0 | 0 | 0 (0) | 1 | **0.0** (max 0) | 8 | 0 | 0 | 0 |
| `helper:tile_flag_sync` | helper | 68 | 0 | 0 | 1 (0) | 5 | **1.0** (max 1) | 0 | 0 | 1 | 0 |
| `vj_vm_gdn_verify_straight` | 22764 (1812) | 4505 | 8 | 8 | 40 (6) | 57 | **1.8** (max 6) | 48 | 67 | 2 | 2 |
| `vj_vm_gqa_verify_straight` | 24060 (516) | 4720 | 6 | 11 | 42 (6) | 53 | **1.7** (max 8) | 48 | 96 | 0 | 1 |
| `vj_vm_head_verify_straight` | 14364 (10212) | 2963 | 3 | 4 | 16 (3) | 23 | **1.5** (max 4) | 24 | 33 | 0 | 1 |
| `vj_vm_moe_tp_verify_straight` | 20376 (4200) | 4045 | 11 | 9 | 23 (8) | 57 | **1.5** (max 7) | 40 | 62 | 3 | 2 |

## 2A. Inner-Loop `gfx906` ISA Forensics (Why Active Compute Only Hits 10% HBM2)
| Kernel | Loop PC | Kind | Insts | x4 NT/C | Narrow (u16) | vmcnt(0) | x4/wait (MLP) | Dot4/8 | QtrALU | Diagnosis |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3100..0x32c8` | `LDS_STAGE` | 92 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 7 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3100..0x331c` | `LDS_STAGE` | 109 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 7 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3104..0x3218` | `LDS_STAGE` | 56 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x31c4..0x3208` | `MEM_COPY_OR_NORM` | 14 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x327c..0x32bc` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x32d4..0x3318` | `MEM_COPY_OR_NORM` | 14 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x33c0..0x34d8` | `MEM_COPY_OR_NORM` | 55 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x33c0..0x35bc` | `MEM_COPY_OR_NORM` | 98 | 0/0 | 3 (0) | 2 | **0.0** | 0/0 | 3 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x33c4..0x34cc` | `MEM_COPY_OR_NORM` | 51 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3464..0x34c4` | `MEM_COPY_OR_NORM` | 18 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3520..0x35b8` | `MEM_COPY_OR_NORM` | 28 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x37ec..0x3930` | `SPIN_WAIT` | 72 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x37ec..0x3954` | `SPIN_WAIT` | 80 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3888..0x3918` | `SPIN_WAIT` | 32 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3a28..0x3b4c` | `LDS_STAGE` | 60 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3a28..0x3b6c` | `LDS_STAGE` | 67 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3a28..0x3c1c` | `LDS_STAGE` | 103 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 4 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3b18..0x3b48` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3be0..0x3c18` | `MEM_COPY_OR_NORM` | 13 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3cd0..0x3e4c` | `MEM_COPY_OR_NORM` | 79 | 0/0 | 4 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3cd0..0x3e70` | `MEM_COPY_OR_NORM` | 86 | 0/0 | 4 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3dd0..0x3e78` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3e00..0x3e40` | `MEM_COPY_OR_NORM` | 14 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3f78..0x4018` | `MEM_COPY_OR_NORM` | 33 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x40ec..0x414c` | `MEM_COPY_OR_NORM` | 20 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x43a8..0x44b8` | `SPIN_WAIT` | 63 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x440c..0x44a0` | `MEM_COPY_OR_NORM` | 34 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x440c..0x44ac` | `SPIN_WAIT` | 37 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x4420..0x4474` | `MEM_COPY_OR_NORM` | 20 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x456c..0x4658` | `MEM_COPY_OR_NORM` | 50 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x4570..0x46b4` | `MEM_COPY_OR_NORM` | 70 | 0/1 | 1 (0) | 2 | **0.5** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x4618..0x469c` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x4908..0x498c` | `MEM_COPY_OR_NORM` | 28 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x4bbc..0x4bf0` | `MEM_COPY_OR_NORM` | 13 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x4bbc..0x4c1c` | `SPIN_WAIT` | 22 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:hc_post` | `0x4df0..0x5090` | `FMA_STREAM_OR_GDN` | 131 | 0/0 | 3 (0) | 4 | **0.0** | 0/0 | 6 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(6/iter), BARRIER_IN_LOOP(2) |
| `helper:hc_post` | `0x4df0..0x50c8` | `FMA_STREAM_OR_GDN` | 142 | 0/0 | 3 (0) | 4 | **0.0** | 0/0 | 6 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(6/iter), BARRIER_IN_LOOP(2) |
| `helper:hc_post` | `0x4e64..0x4ec4` | `MEM_COPY_OR_NORM` | 20 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:hc_post` | `0x51e4..0x52cc` | `MEM_COPY_OR_NORM` | 47 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 7 | OK |
| `helper:hc_post` | `0x51e4..0x5418` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 3 (0) | 2 | **0.0** | 0/0 | 10 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(10/iter) |
| `helper:hc_post` | `0x52e0..0x5340` | `MEM_COPY_OR_NORM` | 20 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:perm_sum_lds_w4` | `0x2b38..0x2c50` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `helper:tile_flag_sync` | `0x2d04..0x2d38` | `MEM_COPY_OR_NORM` | 13 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:tile_flag_sync` | `0x2d04..0x2d64` | `SPIN_WAIT` | 22 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xe694..0xe780` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xe694..0xe898` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xe6d4..0xe700` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xe86c..0xea94` | `FMA_STREAM_OR_GDN` | 108 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xe86c..0xeaa8` | `FMA_STREAM_OR_GDN` | 111 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xebd8..0xee90` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0xebd8..0xeec8` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0xec98..0xeed4` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gdn_verify_straight` | `0xf150..0xf500` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xf150..0xf514` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xf214..0xf480` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0xf214..0xf494` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0xf504..0xf7b0` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xf5b0..0xf698` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xf684..0xf738` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf684..0xf764` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf688..0xf774` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf79c..0xf8b8` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf79c..0xf8e8` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfa9c..0xfd88` | `FMA_STREAM_OR_GDN` | 146 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xfa9c..0xfdc0` | `FMA_STREAM_OR_GDN` | 159 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xfb74..0xfd18` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xfb74..0xfd2c` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xfdb4..0x10228` | `WEIGHT_STREAM_DOT4` | 217 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfea8..0x10054` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10040..0x1017c` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x10040..0x101a8` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x10044..0x101b8` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x1021c..0x10284` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10224..0x102dc` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10534..0x10634` | `FMA_STREAM_OR_GDN` | 52 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x10534..0x10660` | `FMA_STREAM_OR_GDN` | 63 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x10534..0x1066c` | `FMA_STREAM_OR_GDN` | 66 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x106c0..0x10834` | `FMA_STREAM_OR_GDN` | 83 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x106c0..0x10854` | `FMA_STREAM_OR_GDN` | 91 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x106c0..0x10880` | `FMA_STREAM_OR_GDN` | 101 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x10b6c..0x10d48` | `FMA_STREAM_OR_GDN` | 92 | 0/1 | 1 (0) | 4 | **0.2** | 0/0 | 1 | LOW_MLP(x4/wait=0.2), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x11100..0x1122c` | `LDS_STAGE` | 61 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11100..0x11240` | `LDS_STAGE` | 66 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11118..0x11230` | `LDS_STAGE` | 58 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11118..0x11244` | `LDS_STAGE` | 63 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11e14..0x11f90` | `MEM_COPY_OR_NORM` | 78 | 0/1 | 1 (0) | 6 | **0.2** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11e14..0x11fd0` | `MEM_COPY_OR_NORM` | 94 | 0/1 | 1 (0) | 6 | **0.2** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11e80..0x11eb8` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11f00..0x11f38` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11fc0..0x123f8` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x12078..0x12224` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x12210..0x1234c` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x12210..0x12378` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x12214..0x12388` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x123ec..0x12454` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x123f4..0x124ac` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x12a88..0x12b74` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x12a88..0x12c8c` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x12ac8..0x12af4` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x12c60..0x12e90` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x12c60..0x12ea4` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x12fd4..0x1328c` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x12fd4..0x132c4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x13094..0x132d0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gdn_verify_straight` | `0x1354c..0x138fc` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x1354c..0x13910` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x13610..0x1387c` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0x13610..0x13890` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0x13900..0x13bac` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0x139ac..0x13a94` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x13a80..0x13b34` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x13a80..0x13b60` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x13a84..0x13b70` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x13b98..0x13cb4` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x13b98..0x13ce4` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x13fa8..0x14094` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x13fa8..0x141ac` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x13fe8..0x14014` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x14180..0x143b0` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x14180..0x143c4` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x144f4..0x147ac` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x144f4..0x147e4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x145b4..0x147f0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gqa_verify_straight` | `0x14a6c..0x14e1c` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x14a6c..0x14e30` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x14b30..0x14d9c` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x14b30..0x14db0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x14e20..0x150cc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x14ecc..0x14fb4` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x14fa0..0x15054` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14fa0..0x15080` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14fa4..0x15090` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x150b8..0x151d4` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x150b8..0x15204` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x153b8..0x156a4` | `FMA_STREAM_OR_GDN` | 146 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x153b8..0x156d4` | `FMA_STREAM_OR_GDN` | 158 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x15490..0x15634` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x15490..0x15648` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x157e0..0x1598c` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15978..0x15ab4` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x15978..0x15ae0` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x1597c..0x15af0` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x15b54..0x15bbc` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15b5c..0x15c14` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15edc..0x162d8` | `FMA_STREAM_OR_GDN` | 193 | 0/0 | 4 (0) | 6 | **0.0** | 0/0 | 8 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(4/iter), QTR_ALU(8/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x16078..0x160b0` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x16270..0x162bc` | `MEM_COPY_OR_NORM` | 15 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x162fc..0x16344` | `MEM_COPY_OR_NORM` | 16 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x164ec..0x165a8` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x164ec..0x165d4` | `MEM_COPY_OR_NORM` | 46 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x166e0..0x1671c` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x1696c..0x16bb8` | `MEM_COPY_OR_NORM` | 131 | 0/0 | 5 (0) | 6 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x16f6c..0x170fc` | `LDS_STAGE` | 75 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x16f6c..0x1712c` | `LDS_STAGE` | 84 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x17194..0x173a4` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x17194..0x173d8` | `FMA_STREAM_OR_GDN` | 115 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x179f4..0x17b84` | `LDS_STAGE` | 75 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x179f4..0x17bb4` | `LDS_STAGE` | 84 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x17cf8..0x17e68` | `MEM_COPY_OR_NORM` | 75 | 0/1 | 1 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17cf8..0x17ea8` | `MEM_COPY_OR_NORM` | 91 | 0/1 | 1 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17d60..0x17d98` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17ddc..0x17e14` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17e98..0x182d0` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x17f50..0x180fc` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x180e8..0x18224` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x180e8..0x18250` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x180ec..0x18260` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x182c4..0x1832c` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x182cc..0x18384` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x18890..0x1897c` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x18890..0x18a94` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x188d0..0x188fc` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x18a68..0x18c98` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x18a68..0x18cac` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x18de4..0x1909c` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x18de4..0x190d4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x18ea4..0x190e0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gqa_verify_straight` | `0x1935c..0x1970c` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x1935c..0x19720` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x19420..0x1968c` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x19420..0x196a0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x19710..0x199bc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x197bc..0x198a4` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x19890..0x19944` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x19890..0x19970` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x19894..0x19980` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x199a8..0x19ac4` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x199a8..0x19af4` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xada8..0xae94` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xada8..0xafac` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xade8..0xae14` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xaf80..0xb1b0` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_head_verify_straight` | `0xaf80..0xb1c4` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_head_verify_straight` | `0xb2f4..0xb5ac` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_head_verify_straight` | `0xb2f4..0xb5e4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_head_verify_straight` | `0xb3b4..0xb5f0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_head_verify_straight` | `0xb8a4..0xbc3c` | `FMA_STREAM_OR_GDN` | 175 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(1) |
| `vj_vm_head_verify_straight` | `0xb960..0xbbcc` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_head_verify_straight` | `0xb960..0xbbe0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_head_verify_straight` | `0xbd40..0xc168` | `WEIGHT_STREAM_DOT4` | 217 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xbd40..0xc170` | `WEIGHT_STREAM_DOT4` | 219 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xbd74..0xc020` | `WEIGHT_STREAM_DOT4` | 138 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbe20..0xbf08` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbef4..0xbfa8` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xbef4..0xbfd4` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xbef8..0xbfe4` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xc008..0xc140` | `FMA_STREAM_OR_GDN` | 63 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xc008..0xc158` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xc3fc..0xc43c` | `MEM_COPY_OR_NORM` | 12 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc470..0xc4b0` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc5a4..0xc830` | `WEIGHT_STREAM_DOT4` | 119 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc5a4..0xc83c` | `WEIGHT_STREAM_DOT4` | 122 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc5b8..0xc7f0` | `WEIGHT_STREAM_DOT4` | 102 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc5bc..0xc7d0` | `WEIGHT_STREAM_DOT4` | 95 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc5d0..0xc7b4` | `WEIGHT_STREAM_DOT4` | 84 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc620..0xc75c` | `WEIGHT_STREAM_DOT4` | 49 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xca98..0xcb7c` | `MEM_COPY_OR_NORM` | 51 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xca98..0xcb88` | `MEM_COPY_OR_NORM` | 54 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xca9c..0xcb44` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcab0..0xcb38` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcab4..0xcb20` | `MEM_COPY_OR_NORM` | 24 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcac8..0xcb00` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd618..0xd6a8` | `MEM_COPY_OR_NORM` | 29 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 3 | OK |
| `vj_vm_head_verify_straight` | `0xd6d4..0xd764` | `MEM_COPY_OR_NORM` | 28 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_head_verify_straight` | `0xd82c..0xdab4` | `WEIGHT_STREAM_DOT4` | 131 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xd8a8..0xd994` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd980..0xda34` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xd980..0xda60` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xd984..0xda70` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xda84..0xdc44` | `LDS_STAGE` | 102 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xda94..0xdc4c` | `LDS_STAGE` | 100 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xda94..0xdc80` | `LDS_STAGE` | 112 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xda9c..0xdb54` | `LDS_STAGE` | 40 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xda9c..0xdb88` | `LDS_STAGE` | 52 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xdaa8..0xdb34` | `LDS_STAGE` | 29 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xde8c..0xdf08` | `MEM_COPY_OR_NORM` | 26 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xde8c..0xdf18` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xe1dc..0xe2bc` | `LDS_STAGE` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xe1e8..0xe2d8` | `LDS_STAGE` | 53 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xe1fc..0xe2dc` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x575c..0x5900` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x575c..0x5914` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x59ec..0x5b90` | `MEM_COPY_OR_NORM` | 74 | 2/0 | 2 (2) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5b78..0x5c84` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5b78..0x5cd0` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5b80..0x5cec` | `WEIGHT_STREAM_DOT4` | 73 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5d10..0x5df8` | `LDS_STAGE` | 45 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d10..0x5e88` | `LDS_STAGE` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5f78..0x6204` | `LDS_STAGE` | 134 | 1/1 | 0 (0) | 2 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5f78..0x62b0` | `FMA_STREAM_OR_GDN` | 164 | 1/1 | 0 (0) | 2 | **1.0** | 0/0 | 2 | LOW_MLP(x4/wait=1.0), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_moe_tp_verify_straight` | `0x5fd8..0x6020` | `MEM_COPY_OR_NORM` | 16 | 1/0 | 0 (0) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6010..0x6068` | `MEM_COPY_OR_NORM` | 22 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6010..0x6094` | `MEM_COPY_OR_NORM` | 33 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6014..0x60a4` | `MEM_COPY_OR_NORM` | 36 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x648c..0x650c` | `MEM_COPY_OR_NORM` | 25 | 1/0 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x648c..0x65bc` | `FMA_STREAM_OR_GDN` | 67 | 1/2 | 0 (0) | 2 | **1.5** | 0/0 | 0 | LOW_MLP(x4/wait=1.5) |
| `vj_vm_moe_tp_verify_straight` | `0x64fc..0x6570` | `FMA_STREAM_OR_GDN` | 28 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x64fc..0x659c` | `FMA_STREAM_OR_GDN` | 39 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6510..0x65b8` | `FMA_STREAM_OR_GDN` | 41 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6608..0x6654` | `MEM_COPY_OR_NORM` | 16 | 1/0 | 0 (0) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6608..0x66e8` | `MEM_COPY_OR_NORM` | 52 | 1/1 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6644..0x669c` | `MEM_COPY_OR_NORM` | 22 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6644..0x66c8` | `MEM_COPY_OR_NORM` | 33 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6658..0x66e4` | `MEM_COPY_OR_NORM` | 35 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x73c0..0x74b0` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x73c0..0x74bc` | `LDS_STAGE` | 53 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x73c8..0x7484` | `LDS_STAGE` | 41 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x73e4..0x7504` | `LDS_STAGE` | 57 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x76fc..0x795c` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(4/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x76fc..0x79b4` | `FMA_STREAM_OR_GDN` | 131 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(4/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7afc..0x7d04` | `FMA_STREAM_OR_GDN` | 94 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7afc..0x7d24` | `FMA_STREAM_OR_GDN` | 101 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8178..0x8298` | `MEM_COPY_OR_NORM` | 62 | 4/0 | 4 (4) | 3 | **1.3** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8178..0x8558` | `WEIGHT_STREAM_DOT8` | 202 | 4/2 | 6 (4) | 9 | **0.7** | 0/16 | 0 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(4/iter), NARROW_LOADS(6/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8288..0x84e8` | `WEIGHT_STREAM_DOT8` | 117 | 0/2 | 2 (0) | 6 | **0.3** | 0/16 | 0 | LOW_MLP(x4/wait=0.3), NARROW_LOADS(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x829c..0x8554` | `WEIGHT_STREAM_DOT8` | 139 | 0/2 | 2 (0) | 6 | **0.3** | 0/16 | 0 | LOW_MLP(x4/wait=0.3), NARROW_LOADS(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8570..0x8658` | `LDS_STAGE` | 45 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8570..0x86d4` | `LDS_STAGE` | 67 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8b74..0x8df0` | `LDS_STAGE` | 117 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x9000..0x91f8` | `FMA_STREAM_OR_GDN` | 95 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9000..0x924c` | `FMA_STREAM_OR_GDN` | 110 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(4/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9464..0x94c8` | `MEM_COPY_OR_NORM` | 17 | 0/1 | 1 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x95a4..0x9748` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x95a4..0x975c` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x97ac..0x97e4` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x9828..0x9860` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x9ba8..0x9c24` | `MEM_COPY_OR_NORM` | 28 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x9c08..0x9dfc` | `WEIGHT_STREAM_DOT8` | 107 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9c08..0x9e0c` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9ea8..0x9f00` | `MEM_COPY_OR_NORM` | 19 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x9ea8..0xa06c` | `WEIGHT_STREAM_DOT4` | 89 | 1/0 | 1 (1) | 1 | **1.0** | 4/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9ef4..0xa024` | `WEIGHT_STREAM_DOT4` | 56 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9ef4..0xa050` | `WEIGHT_STREAM_DOT4` | 67 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9f04..0xa068` | `WEIGHT_STREAM_DOT4` | 69 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9f40..0x9fd4` | `WEIGHT_STREAM_DOT4` | 23 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0xa0d4..0xa184` | `LDS_STAGE` | 39 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0xa0e8..0xa1c8` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |

## 2B. Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (Every `tile_flag_sync`)
| # | Barrier After Phase | Barrier Wait ms | Phase Total ms | Net Compute ms | Imbalance % | Net GB/s | Diagnosis |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p1_rtr_sh` | **0.450** | 0.850 | 0.400 | **52.9%** | 246 | `WG_IMBALANCE_SEVERE` |
| 2 | `gdn.delta_gnorm` | **0.233** | 0.550 | 0.317 | **42.4%** | 120 | `WG_IMBALANCE_SEVERE` |
| 3 | `moe.p23_topk_gu` | **0.208** | 1.995 | 1.787 | **10.4%** | 104 | `BARRIER_FIXED_TAX` |
| 4 | `moe.p4_down` | **0.071** | 0.954 | 0.883 | **7.4%** | 114 | `BARRIER_FIXED_TAX` |
| 5 | `gdn.hc_attn_norm` | **0.060** | 0.190 | 0.130 | **31.7%** | 36 | `WAVE_TAIL_OR_SKEW` |
| 6 | `gdn.qkvz_conv_ba` | **0.046** | 0.923 | 0.877 | **5.0%** | 147 | `BARRIER_FIXED_TAX` |
| 7 | `gdn.hc_ffn_norm` | **0.039** | 0.317 | 0.278 | **12.4%** | 17 | `BARRIER_FIXED_TAX` |
| 8 | `gdn.ssm_out` | **0.036** | 0.367 | 0.330 | **9.9%** | 129 | `BARRIER_FIXED_TAX` |
| 9 | `gdn.hc_attn_up` | **0.031** | 0.345 | 0.314 | **9.1%** | 109 | `BARRIER_FIXED_TAX` |
| 10 | `gdn.hc_attn_down` | **0.029** | 0.280 | 0.251 | **10.3%** | 138 | `BARRIER_FIXED_TAX` |
| 11 | `gdn.hc_ffn_down` | **0.028** | 0.257 | 0.229 | **10.7%** | 152 | `BARRIER_FIXED_TAX` |
| 12 | `head.lm_gemv` | **0.027** | 0.159 | 0.132 | **16.8%** | 750 | `BARRIER_FIXED_TAX` |
| 13 | `gqa.qknorm_kv` | **0.021** | 0.154 | 0.133 | **13.3%** | 2 | `BARRIER_FIXED_TAX` |
| 14 | `gqa.qkv` | **0.018** | 0.308 | 0.290 | **5.8%** | 122 | `BARRIER_FIXED_TAX` |
| 15 | `gqa.hc_ffn_norm` | **0.014** | 0.137 | 0.123 | **10.0%** | 13 | `BARRIER_FIXED_TAX` |
| 16 | `gqa.hc_attn_norm` | **0.013** | 0.073 | 0.060 | **17.8%** | 27 | `BARRIER_FIXED_TAX` |
| 17 | `gqa.o_proj` | **0.012** | 0.156 | 0.144 | **7.7%** | 102 | `BARRIER_FIXED_TAX` |
| 18 | `gqa.hc_attn_down` | **0.010** | 0.094 | 0.084 | **10.9%** | 143 | `BARRIER_FIXED_TAX` |
| 19 | `gqa.hc_attn_up` | **0.009** | 0.166 | 0.158 | **5.1%** | 75 | `BARRIER_FIXED_TAX` |
| 20 | `gqa.hc_ffn_down` | **0.009** | 0.091 | 0.081 | **10.3%** | 147 | `BARRIER_FIXED_TAX` |
| 21 | `gqa.flash_gnorm` | **0.007** | 0.359 | 0.353 | **1.8%** | 4 | `BARRIER_FIXED_TAX` |
| 22 | `head.hc_up` | **0.006** | 0.039 | 0.033 | **15.2%** | 36 | `BARRIER_FIXED_TAX` |
| 23 | `head.hc_norm` | **0.001** | 0.009 | 0.007 | **16.5%** | 23 | `BARRIER_FIXED_TAX` |
| 24 | `head.hc_down` | **0.001** | 0.009 | 0.009 | **8.5%** | 139 | `BARRIER_FIXED_TAX` |

## 3. Recursive Bottleneck Findings (47 of 47 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.22 ms`):** All 3 GPUs redundantly compute 299.4 MB (3.32 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.77 ms`):** 2.00 ms vs 0.22 ms roofline (93 GB/s = 11.1% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`1.47 ms`):** Measured 1.47 ms/step (13.5% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.54, GQA=0.13, MoE=0.78, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-04` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.08 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.6 mean (min=8, p95=16, max=16 at L39), multiplying MoE HBM2 traffic by 1.58x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-05` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.83 ms`):** 0.95 ms vs 0.12 ms roofline (105 GB/s = 12.5% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-06` [HIGH] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.77 ms`):** 0.92 ms vs 0.15 ms roofline (140 GB/s = 16.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [HIGH] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.73 ms`):** 0.85 ms vs 0.12 ms roofline (116 GB/s = 13.8% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.60 ms`):** Host/serial phase `host.mtp_draft` takes 0.60 ms/step (4.9% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-09` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.58 ms`):** Measured 0.58 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.41 ms total AR+HcPost; remaining 0.83 ms is push+reduce+HcPost). Breakdown: GDN=0.20, GQA=0.07, MoE=0.32 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-10` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.51 ms`):** 0.55 ms vs 0.04 ms roofline (69 GB/s = 8.2% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-11` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24060 / 24576 B L1I (516 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-12` [CRITICAL] `WG_IMBALANCE_BARRIER` on `moe.p1_rtr_sh` (~`0.45 ms`):** 0.450 ms of 0.850 ms (52.9%) spent spinning in tile_flag_sync; net compute is only 0.400 ms (246 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-13` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.44 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 23 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-14` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gdn_verify_straight` (~`0.40 ms`):** `vj_vm_gdn_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4505, lds_ops=184, swappc_calls=22.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-15` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gqa_verify_straight` (~`0.40 ms`):** `vj_vm_gqa_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4720, lds_ops=188, swappc_calls=21.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-16` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_head_verify_straight` (~`0.40 ms`):** `vj_vm_head_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=2963, lds_ops=126, swappc_calls=10.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-17` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_moe_tp_verify_straight` (~`0.40 ms`):** `vj_vm_moe_tp_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4045, lds_ops=204, swappc_calls=10.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-18` [HIGH] `TILE_ATOMIC_FENCE` on `moe.p23_topk_gu` (~`0.35 ms`):** vj_vm_moe_tp_verify_straight emits 3 global_atomic ops and 2 L1D flushes; split_k>1 round-trips intermediate FP32 activations through d->efq + __threadfence() + atomic_add on every tile.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 3 split_k)`
  - *Surgery:* Fuse Gate+Up -> SiLU -> Sub4 inside a single WG per 32-row block (split_k=1) or split Phase 3 into its own <=48 VGPR kernel with 1-row/wave.
- **`BN-19` [HIGH] `HBM2_MLP_STARVED` on `gdn.ssm_out` (~`0.32 ms`):** 0.37 ms vs 0.05 ms roofline (117 GB/s = 13.9% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-20` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.30 ms`):** 0.34 ms vs 0.04 ms roofline (99 GB/s = 11.8% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-21` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_up` (~`0.27 ms`):** 0.31 ms vs 0.04 ms roofline (109 GB/s = 13.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-22` [HIGH] `HBM2_MLP_STARVED` on `gqa.qkv` (~`0.27 ms`):** 0.31 ms vs 0.04 ms roofline (115 GB/s = 13.7% HBM2). ISA (vj_vm_gqa_verify_straight): avg VMEM burst=1.7 loads before vmcnt(0) (53 stalls), x4_nt=6, x4_cached=11, narrow_loads=42 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-23` [MEDIUM] `AQL_DISPATCH_BUBBLE` on `sys.aql_gaps` (~`0.26 ms`):** Measured 0.26 ms/step across 78 consecutive AQL inter-dispatch gaps (3.31 us/gap).
  - *Where:* `core/vm_engine.cpp:verify_batch(81 AQL dispatches)`
  - *Surgery:* Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).
- **`BN-24` [MEDIUM] `HOST_SERIAL_TAX` on `host.other` (~`0.24 ms`):** Host/serial phase `host.other` takes 0.24 ms/step (2.0% of wall step).
  - *Where:* `core/vm_engine.cpp:generate(loop+cascade+detok)`
  - *Surgery:* Audit generate() loop: vector allocations in verify_batch (rows_x/rows_hc/bar_host/all_prows allocated fresh every step!).
- **`BN-25` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_down` (~`0.24 ms`):** 0.28 ms vs 0.04 ms roofline (124 GB/s = 14.7% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-26` [CRITICAL] `WG_IMBALANCE_BARRIER` on `gdn.delta_gnorm` (~`0.23 ms`):** 0.233 ms of 0.550 ms (42.4%) spent spinning in tile_flag_sync; net compute is only 0.317 ms (120 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-27` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_down` (~`0.21 ms`):** 0.26 ms vs 0.04 ms roofline (135 GB/s = 16.1% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-28` [HIGH] `NARROW_SCALE_LOADS` on `moe.p4_down` (~`0.21 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 23 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-29` [HIGH] `NARROW_SCALE_LOADS` on `gdn.qkvz_conv_ba` (~`0.19 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-30` [MEDIUM] `RANK_STRAGGLER_SKEW` on `moe.p5_ar_hcpost` (~`0.19 ms`):** GPU 0 (0.81 ms) lags GPU 2 (0.62 ms) by 0.19 ms on `moe.p5_ar_hcpost` (per-rank ms: [0.81, 0.73, 0.62]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-31` [HIGH] `NARROW_SCALE_LOADS` on `moe.p1_rtr_sh` (~`0.18 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 23 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-32` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p23_topk_gu` (~`0.18 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-33` [MEDIUM] `HOST_SERIAL_TAX` on `host.emb_ple` (~`0.14 ms`):** Host/serial phase `host.emb_ple` takes 0.14 ms/step (1.2% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(emb+PLE)`
  - *Surgery:* Keep embedding + PLE rows pinned in GPU VRAM (or prefetch next likely MTP token rows on CPU while GPU runs verify).
- **`BN-34` [MEDIUM] `HOST_SERIAL_TAX` on `host.upload` (~`0.14 ms`):** Host/serial phase `host.upload` takes 0.14 ms/step (1.1% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(H2D upload)`
  - *Surgery:* Coalesce x/hc/pe/ar_host into a single pinned H2D upload (currently 4 separate uploads x 3 ranks = 12 PCIe H2D calls/step).
- **`BN-35` [HIGH] `NARROW_SCALE_LOADS` on `gdn.delta_gnorm` (~`0.13 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-36` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p4_down` (~`0.08 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-37` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p5_ar_hcpost` (~`0.08 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-38` [HIGH] `NARROW_SCALE_LOADS` on `gdn.ssm_out` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-39` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.qkvz_conv_ba` (~`0.08 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-40` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_up` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-41` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p1_rtr_sh` (~`0.07 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-42` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_up` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-43` [HIGH] `NARROW_SCALE_LOADS` on `gqa.qkv` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 42 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-44` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_down` (~`0.06 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-45` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_down` (~`0.05 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-46` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.delta_gnorm` (~`0.05 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-47` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.ar_hcpost` (~`0.04 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.

## 4. Measured Sub-Phase Table (All Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 2.00 | 0.22 | **1.77** | 186.2 | 93 | 11.1% | VGPR63, LOW_HBM_EFF |
| 2 | `moe.p4_down` | 0.95 | 0.12 | **0.83** | 100.4 | 105 | 12.5% | VGPR63, LOW_HBM_EFF |
| 3 | `moe.p5_ar_hcpost` | 0.81 | 0.01 | **0.80** | 5.9 | 7 | 0.9% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 4 | `gdn.qkvz_conv_ba` | 0.92 | 0.15 | **0.77** | 128.9 | 140 | 16.6% | VGPR63, LOW_HBM_EFF |
| 5 | `moe.p1_rtr_sh` | 0.85 | 0.12 | **0.73** | 98.6 | 116 | 13.8% | REPLICATED_3X, WG_IMBALANCE(53%_bar), VGPR63, LOW_HBM_EFF |
| 6 | `host.mtp_draft` | 0.60 | 0.00 | **0.60** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 7 | `gdn.delta_gnorm` | 0.55 | 0.04 | **0.51** | 38.0 | 69 | 8.2% | WG_IMBALANCE(42%_bar), VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.44 | 0.01 | **0.44** | 4.3 | 10 | 1.2% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `gqa.flash_gnorm` | 0.36 | 0.00 | **0.36** | 1.3 | 4 | 0.4% | L1I_BOXED(516B), VGPR63 |
| 10 | `gdn.ssm_out` | 0.37 | 0.05 | **0.32** | 42.8 | 117 | 13.9% | VGPR63, LOW_HBM_EFF |
| 11 | `gdn.hc_ffn_norm` | 0.32 | 0.01 | **0.31** | 4.8 | 15 | 1.8% | REPLICATED_3X, VGPR63 |
| 12 | `gdn.hc_attn_up` | 0.34 | 0.04 | **0.30** | 34.2 | 99 | 11.8% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 13 | `gdn.hc_ffn_up` | 0.31 | 0.04 | **0.27** | 34.2 | 109 | 13.0% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 14 | `gqa.qkv` | 0.31 | 0.04 | **0.27** | 35.4 | 115 | 13.7% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 15 | `sys.aql_gaps` | 0.26 | 0.00 | **0.26** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 16 | `host.other` | 0.24 | 0.00 | **0.24** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 17 | `gdn.hc_attn_down` | 0.28 | 0.04 | **0.24** | 34.7 | 124 | 14.7% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 18 | `gdn.hc_ffn_down` | 0.26 | 0.04 | **0.21** | 34.7 | 135 | 16.1% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 19 | `gdn.hc_attn_norm` | 0.19 | 0.01 | **0.18** | 4.8 | 25 | 3.0% | REPLICATED_3X, VGPR63 |
| 20 | `gqa.ar_hcpost` | 0.16 | 0.00 | **0.16** | 1.5 | 9 | 1.1% | PCIE_BAR0, RANK0_SKEW, L1I_BOXED(516B), VGPR63 |
| 21 | `gqa.qknorm_kv` | 0.15 | 0.00 | **0.15** | 0.2 | 2 | 0.2% | L1I_BOXED(516B), VGPR63 |
| 22 | `gqa.hc_attn_up` | 0.17 | 0.01 | **0.15** | 11.8 | 71 | 8.4% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 23 | `host.emb_ple` | 0.14 | 0.00 | **0.14** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 24 | `gqa.hc_ffn_up` | 0.15 | 0.01 | **0.14** | 11.8 | 76 | 9.1% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 25 | `gqa.o_proj` | 0.16 | 0.02 | **0.14** | 14.8 | 94 | 11.2% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 26 | `host.upload` | 0.14 | 0.00 | **0.14** | 0.0 | 0 | 0.0% | HOST_H2D |
| 27 | `gqa.hc_ffn_norm` | 0.14 | 0.00 | **0.14** | 1.6 | 12 | 1.4% | REPLICATED_3X, L1I_BOXED(516B), VGPR63 |
| 28 | `gqa.hc_attn_down` | 0.09 | 0.01 | **0.08** | 12.0 | 128 | 15.2% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 29 | `gqa.hc_ffn_down` | 0.09 | 0.01 | **0.08** | 12.0 | 132 | 15.7% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 30 | `gqa.hc_attn_norm` | 0.07 | 0.00 | **0.07** | 1.6 | 22 | 2.7% | REPLICATED_3X, L1I_BOXED(516B), VGPR63 |
| 31 | `host.download` | 0.05 | 0.00 | **0.05** | 0.0 | 0 | 0.0% | HOST_D2H |
| 32 | `head.lm_gemv` | 0.16 | 0.12 | **0.04** | 99.0 | 624 | 74.2% | VGPR63 |
| 33 | `head.hc_up` | 0.04 | 0.00 | **0.04** | 1.2 | 30 | 3.6% | REPLICATED_3X, VGPR63 |
| 34 | `sys.l0_bytecode` | 0.02 | 0.00 | **0.02** | 0.0 | 0 | 0.0% | BYTECODE_L0 |
| 35 | `head.hc_norm` | 0.01 | 0.00 | **0.01** | 0.2 | 19 | 2.3% | REPLICATED_3X, VGPR63 |
| 36 | `head.hc_down` | 0.01 | 0.00 | **0.01** | 1.2 | 128 | 15.2% | REPLICATED_3X, VGPR63 |
| 37 | `head.argmax` | 0.01 | 0.00 | **0.01** | 0.0 | 1 | 0.1% | VGPR63 |
| 38 | `host.rollback` | 0.00 | 0.00 | **0.00** | 0.0 | 0 | 0.0% | LUMOTREE_ROLLBACK |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`10.92 ms` (GDN=`3.87`, GQA=`1.81`, MoE=`4.41`, Head=`0.22`, AQL=`0.25`) | bar_wait=`1.47 ms`, pcie_wait=`0.58 ms`
- **GPU 1:** span=`10.90 ms` (GDN=`3.85`, GQA=`1.81`, MoE=`4.40`, Head=`0.21`, AQL=`0.25`) | bar_wait=`1.46 ms`, pcie_wait=`0.34 ms`
- **GPU 2:** span=`10.90 ms` (GDN=`3.86`, GQA=`1.79`, MoE=`4.41`, Head=`0.22`, AQL=`0.26`) | bar_wait=`1.42 ms`, pcie_wait=`0.27 ms`
- `card0`: power=`38.0 W`, TMem=`40.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`41.0 W`, TMem=`42.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`36.0 W`, TMem=`43.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`

## 6. Per-Layer MoE Unique Experts `U` (Layers 0..39)
`L0:14.4, L1:12.8, L2:13.0, L3:12.1, L4:12.8, L5:12.7, L6:11.8, L7:11.9, L8:12.5, L9:13.3, L10:12.6, L11:12.5, L12:13.4, L13:13.5, L14:13.1, L15:12.3, L16:12.5, L17:12.7, L18:13.4, L19:10.8, L20:11.5, L21:12.0, L22:12.6, L23:12.5, L24:11.5, L25:11.7, L26:13.1, L27:11.5, L28:11.9, L29:11.8, L30:12, L31:12.3, L32:12.8, L33:13.4, L34:13.2, L35:13.4, L36:13.2, L37:12.4, L38:13.3, L39:14.5`

