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
