# VegaJet Decode X-Ray v3 Brief (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `167.04 tok/s` (`64` toks in `383.1 ms`, `mean_accept=0.88`, `1.88 tok/step`)
- **Wall Step (`11.15 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`8.14 ms`** (`73.0%`) vs HBM2 Roofline **`1.16 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`0.85 ms`** (`7.6%`) — GDN=0.46, GQA=0.11, MoE=0.27, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.60 ms`** (`5.3%`) — GDN=0.21, GQA=0.07, MoE=0.33
  - GPU AQL Inter-Dispatch Gaps (80 gaps): **`0.36 ms`** (`3.2%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.02 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.19 ms`** (`10.6%`) — MTP=0.58, Emb=0.16, Up=0.14, Dl=0.05, Rb=0.00, Other=0.25
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `971.3 MB/step` → floor `1.16 ms` vs GPU `9.96 ms` = **`97.5 GB/s` (`11.6%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.12 ms`** (`304.5 MB`) | **MoE Unique Experts (40 layers):** mean=`12.65`, min=`8`, p95=`16`, max=`16` (L0)

## 2. gfx906 ISA Microarchitecture Audit (Production `.hsaco`)
- Gate: `hsaco gate PASS: /srv/dev-bulk/vj-universal/gpu-gate/hsaco/vj_vm_verify_straight_w4.hsaco | 5 kernels, 0 waived, max vgpr_count=63, max sgpr_spills=0, max code=24140 B, 0 B spill`
| Kernel / Helper | `.text` B (L1I left) | Insts | x4 NT | x4 Cached | Narrow (u16) | vmcnt(0) | Avg Burst (MLP) | Dot4/8 | QtrALU | Atomics | L1D Flush |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `helper:ar_tile_hcpost_ss_verify_m` | helper | 1642 | 0 | 5 | 22 (0) | 41 | **1.2** (max 3) | 0 | 26 | 4 | 8 |
| `helper:hc_post` | helper | 435 | 0 | 0 | 6 (0) | 8 | **1.5** (max 2) | 0 | 27 | 0 | 0 |
| `helper:perm_sum_lds_w4` | helper | 60 | 0 | 0 | 0 (0) | 1 | **0.0** (max 0) | 8 | 0 | 0 | 0 |
| `helper:tile_flag_sync` | helper | 68 | 0 | 0 | 1 (0) | 5 | **1.0** (max 1) | 0 | 0 | 1 | 0 |
| `vj_vm_gdn_verify_straight` | 22852 (1724) | 4569 | 8 | 8 | 40 (6) | 55 | **1.9** (max 6) | 48 | 67 | 2 | 2 |
| `vj_vm_gqa_verify_straight` | 24140 (436) | 4785 | 6 | 11 | 42 (6) | 51 | **1.8** (max 8) | 48 | 96 | 0 | 1 |
| `vj_vm_head_verify_straight` | 14364 (10212) | 2963 | 3 | 4 | 16 (3) | 23 | **1.5** (max 4) | 24 | 33 | 0 | 1 |
| `vj_vm_moe_tp_verify_straight` | 19524 (5052) | 3886 | 11 | 9 | 22 (8) | 54 | **1.6** (max 7) | 40 | 65 | 2 | 1 |
| `vj_vm_ple_verify_straight` | 6684 (17892) | 1324 | 2 | 2 | 21 (2) | 16 | **1.8** (max 4) | 16 | 19 | 0 | 2 |

## 2A. Inner-Loop `gfx906` ISA Forensics (Why Active Compute Only Hits 10% HBM2)
| Kernel | Loop PC | Kind | Insts | x4 NT/C | Narrow (u16) | vmcnt(0) | x4/wait (MLP) | Dot4/8 | QtrALU | Diagnosis |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| `vj_vm_moe_tp_verify_straight` | `0x7798..0x7b78` | `WEIGHT_STREAM_DOT8` | 202 | 4/2 | 6 (4) | 9 | **0.7** | 0/16 | 0 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(4/iter), NARROW_LOADS(6/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8db8..0x8fbc` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x110f0..0x11550` | `WEIGHT_STREAM_DOT4` | 212 | 2/0 | 2 (2) | 2 | **1.0** | 16/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x170c0..0x17520` | `WEIGHT_STREAM_DOT4` | 212 | 2/0 | 2 (2) | 2 | **1.0** | 16/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(2/iter) |
| `vj_vm_head_verify_straight` | `0xae40..0xb270` | `WEIGHT_STREAM_DOT4` | 219 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_ple_verify_straight` | `0x19318..0x1959c` | `WEIGHT_STREAM_DOT4` | 136 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19730..0x199b0` | `WEIGHT_STREAM_DOT4` | 135 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xe604..0xe8b0` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0x12a58..0x12d04` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x14020..0x142cc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x18960..0x18c0c` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb6a4..0xb93c` | `WEIGHT_STREAM_DOT4` | 122 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc92c..0xcbb4` | `WEIGHT_STREAM_DOT4` | 131 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9058..0x921c` | `WEIGHT_STREAM_DOT4` | 89 | 1/0 | 1 (1) | 1 | **1.0** | 4/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `helper:perm_sum_lds_w4` | `0x2038..0x2150` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf16c..0xf2e0` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14ba4..0x14d18` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5128..0x5294` | `WEIGHT_STREAM_DOT4` | 73 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5b48..0x5cc0` | `FMA_STREAM_OR_GDN` | 81 | 1/2 | 0 (0) | 4 | **0.8** | 0/0 | 0 | LOW_MLP(x4/wait=0.8) |
| `vj_vm_gqa_verify_straight` | `0x15104..0x15500` | `FMA_STREAM_OR_GDN` | 193 | 0/0 | 4 (0) | 6 | **0.0** | 0/0 | 8 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(4/iter), QTR_ALU(8/iter), BARRIER_IN_LOOP(2) |

## 2B. Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (Every `tile_flag_sync`)
| # | Barrier After Phase | Barrier Wait ms | Phase Total ms | Net Compute ms | Imbalance % | Net GB/s | Diagnosis |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 1 | `gdn.delta_gnorm` | **0.208** | 0.533 | 0.325 | **39.0%** | 121 | `WG_IMBALANCE_SEVERE` |
| 2 | `moe.p23_topk_gu` | **0.148** | 1.841 | 1.693 | **8.1%** | 110 | `BARRIER_FIXED_TAX` |
| 3 | `gdn.qkvz_conv_ba` | **0.071** | 0.880 | 0.808 | **8.1%** | 165 | `BARRIER_FIXED_TAX` |
| 4 | `gdn.hc_attn_norm` | **0.061** | 0.192 | 0.130 | **32.0%** | 38 | `WAVE_TAIL_OR_SKEW` |
| 5 | `moe.p1_rtr_sh` | **0.053** | 0.766 | 0.712 | **7.0%** | 138 | `BARRIER_FIXED_TAX` |
| 6 | `gdn.hc_ffn_norm` | **0.040** | 0.196 | 0.155 | **20.6%** | 32 | `WAVE_TAIL_OR_SKEW` |
| 7 | `moe.p4_down` | **0.039** | 0.904 | 0.865 | **4.3%** | 116 | `BARRIER_FIXED_TAX` |
| 8 | `gdn.hc_attn_up` | **0.030** | 0.366 | 0.337 | **8.1%** | 105 | `BARRIER_FIXED_TAX` |
| 9 | `gdn.hc_attn_down` | **0.029** | 0.283 | 0.255 | **10.1%** | 141 | `BARRIER_FIXED_TAX` |
| 10 | `head.lm_gemv` | **0.028** | 0.158 | 0.130 | **17.6%** | 760 | `BARRIER_FIXED_TAX` |
| 11 | `gdn.hc_ffn_down` | **0.027** | 0.267 | 0.239 | **10.3%** | 150 | `BARRIER_FIXED_TAX` |
| 12 | `gqa.qkv` | **0.027** | 0.300 | 0.273 | **9.1%** | 130 | `BARRIER_FIXED_TAX` |

## 3. Recursive Bottleneck Findings (20 of 48 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.08 ms`):** All 3 GPUs redundantly compute 304.5 MB (3.12 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.62 ms`):** 1.84 ms vs 0.22 ms roofline (101 GB/s = 12.1% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (54 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.01 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.7 mean (min=8, p95=16, max=16 at L0), multiplying MoE HBM2 traffic by 1.58x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-04` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`0.85 ms`):** Measured 0.85 ms/step (8.5% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.46, GQA=0.11, MoE=0.27, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-05` [HIGH] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.78 ms`):** 0.90 ms vs 0.12 ms roofline (111 GB/s = 13.2% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (54 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-06` [HIGH] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.72 ms`):** 0.88 ms vs 0.16 ms roofline (152 GB/s = 18.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.9 loads before vmcnt(0) (55 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [HIGH] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.65 ms`):** 0.77 ms vs 0.12 ms roofline (129 GB/s = 15.3% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (54 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.60 ms`):** Measured 0.60 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.26 ms total AR+HcPost; remaining 0.66 ms is push+reduce+HcPost). Breakdown: GDN=0.21, GQA=0.07, MoE=0.33 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-09` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.58 ms`):** Host/serial phase `host.mtp_draft` takes 0.58 ms/step (5.2% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-10` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24140 / 24576 B L1I (436 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-11` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.49 ms`):** 0.53 ms vs 0.05 ms roofline (74 GB/s = 8.8% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.9 loads before vmcnt(0) (55 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-12` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.41 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 22 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-13` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gdn_verify_straight` (~`0.40 ms`):** `vj_vm_gdn_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4569, lds_ops=184, swappc_calls=22.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-14` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gqa_verify_straight` (~`0.40 ms`):** `vj_vm_gqa_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4785, lds_ops=188, swappc_calls=21.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-15` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_head_verify_straight` (~`0.40 ms`):** `vj_vm_head_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=2963, lds_ops=126, swappc_calls=10.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-16` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_moe_tp_verify_straight` (~`0.40 ms`):** `vj_vm_moe_tp_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=3886, lds_ops=196, swappc_calls=9.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-17` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_ple_verify_straight` (~`0.40 ms`):** `vj_vm_ple_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=1324, lds_ops=37, swappc_calls=3.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_ple_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-18` [MEDIUM] `AQL_DISPATCH_BUBBLE` on `sys.aql_gaps` (~`0.36 ms`):** Measured 0.36 ms/step across 80 consecutive AQL inter-dispatch gaps (4.46 us/gap).
  - *Where:* `core/vm_engine.cpp:verify_batch(81 AQL dispatches)`
  - *Surgery:* Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).
- **`BN-19` [HIGH] `TILE_ATOMIC_FENCE` on `moe.p23_topk_gu` (~`0.32 ms`):** vj_vm_moe_tp_verify_straight emits 2 global_atomic ops and 1 L1D flushes; split_k>1 round-trips intermediate FP32 activations through d->efq + __threadfence() + atomic_add on every tile.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 3 split_k)`
  - *Surgery:* Fuse Gate+Up -> SiLU -> Sub4 inside a single WG per 32-row block (split_k=1) or split Phase 3 into its own <=48 VGPR kernel with 1-row/wave.
- **`BN-20` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.32 ms`):** 0.37 ms vs 0.04 ms roofline (97 GB/s = 11.5% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.9 loads before vmcnt(0) (55 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.

## 4. Measured Sub-Phase Table (Top 15 Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 1.84 | 0.22 | **1.62** | 186.6 | 101 | 12.1% | VGPR63, LOW_HBM_EFF |
| 2 | `moe.p4_down` | 0.90 | 0.12 | **0.78** | 100.6 | 111 | 13.2% | VGPR63, LOW_HBM_EFF |
| 3 | `gdn.qkvz_conv_ba` | 0.88 | 0.16 | **0.72** | 133.4 | 152 | 18.0% | VGPR63, LOW_HBM_EFF |
| 4 | `moe.p1_rtr_sh` | 0.77 | 0.12 | **0.65** | 98.6 | 129 | 15.3% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 5 | `moe.p5_ar_hcpost` | 0.65 | 0.01 | **0.64** | 5.9 | 9 | 1.1% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 6 | `host.mtp_draft` | 0.58 | 0.00 | **0.58** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 7 | `gdn.delta_gnorm` | 0.53 | 0.05 | **0.49** | 39.3 | 74 | 8.8% | WG_IMBALANCE(39%_bar), VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.43 | 0.01 | **0.43** | 4.4 | 10 | 1.2% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `gqa.flash_gnorm` | 0.36 | 0.00 | **0.36** | 1.3 | 4 | 0.4% | L1I_BOXED(436B), VGPR63 |
| 10 | `sys.aql_gaps` | 0.36 | 0.00 | **0.36** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 11 | `gdn.hc_attn_up` | 0.37 | 0.04 | **0.32** | 35.4 | 97 | 11.5% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 12 | `gdn.hc_ffn_up` | 0.34 | 0.04 | **0.30** | 35.4 | 105 | 12.4% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 13 | `gdn.ssm_out` | 0.33 | 0.05 | **0.28** | 44.2 | 132 | 15.7% | VGPR63, LOW_HBM_EFF |
| 14 | `gqa.qkv` | 0.30 | 0.04 | **0.26** | 35.4 | 118 | 14.0% | L1I_BOXED(436B), VGPR63, LOW_HBM_EFF |
| 15 | `host.other` | 0.25 | 0.00 | **0.25** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`9.94 ms` (GDN=`3.68`, GQA=`1.71`, MoE=`3.99`, Head=`0.22`, AQL=`0.31`) | bar_wait=`0.85 ms`, pcie_wait=`0.60 ms`
- **GPU 1:** span=`9.92 ms` (GDN=`3.69`, GQA=`1.71`, MoE=`3.98`, Head=`0.21`, AQL=`0.32`) | bar_wait=`0.84 ms`, pcie_wait=`0.33 ms`
- **GPU 2:** span=`9.93 ms` (GDN=`3.68`, GQA=`1.72`, MoE=`3.95`, Head=`0.22`, AQL=`0.36`) | bar_wait=`0.79 ms`, pcie_wait=`0.27 ms`
- `card0`: power=`39.0 W`, TMem=`38.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`41.0 W`, TMem=`41.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`36.0 W`, TMem=`41.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
