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


---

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

