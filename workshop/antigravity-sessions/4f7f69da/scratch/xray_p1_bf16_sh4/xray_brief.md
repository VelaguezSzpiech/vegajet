# VegaJet Decode X-Ray v3 Brief (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `162.06 tok/s` (`64` toks in `394.9 ms`, `mean_accept=0.88`, `1.88 tok/step`)
- **Wall Step (`11.52 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`7.80 ms`** (`67.7%`) vs HBM2 Roofline **`1.16 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`1.35 ms`** (`11.7%`) — GDN=0.51, GQA=0.11, MoE=0.70, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.65 ms`** (`5.7%`) — GDN=0.22, GQA=0.06, MoE=0.38
  - GPU AQL Inter-Dispatch Gaps (80 gaps): **`0.38 ms`** (`3.3%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.04 ms`** (`0.4%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.19 ms`** (`10.3%`) — MTP=0.59, Emb=0.16, Up=0.14, Dl=0.05, Rb=0.00, Other=0.25
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `971.3 MB/step` → floor `1.16 ms` vs GPU `10.22 ms` = **`95.0 GB/s` (`11.3%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.24 ms`** (`304.5 MB`) | **MoE Unique Experts (40 layers):** mean=`12.65`, min=`8`, p95=`16`, max=`16` (L0)

## 2. gfx906 ISA Microarchitecture Audit (Production `.hsaco`)
- Gate: `hsaco gate PASS: /srv/dev-bulk/vj-universal/gpu-gate/hsaco/vj_vm_verify_straight_w4.hsaco | 5 kernels, 0 waived, max vgpr_count=63, max sgpr_spills=0, max code=24060 B, 0 B spill`
| Kernel / Helper | `.text` B (L1I left) | Insts | x4 NT | x4 Cached | Narrow (u16) | vmcnt(0) | Avg Burst (MLP) | Dot4/8 | QtrALU | Atomics | L1D Flush |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `helper:ar_tile_hcpost_ss_verify_m` | helper | 1642 | 0 | 5 | 22 (0) | 41 | **1.2** (max 3) | 0 | 26 | 4 | 8 |
| `helper:hc_post` | helper | 435 | 0 | 0 | 6 (0) | 8 | **1.5** (max 2) | 0 | 27 | 0 | 0 |
| `helper:perm_sum_lds_w4` | helper | 60 | 0 | 0 | 0 (0) | 1 | **0.0** (max 0) | 8 | 0 | 0 | 0 |
| `helper:tile_flag_sync` | helper | 68 | 0 | 0 | 1 (0) | 5 | **1.0** (max 1) | 0 | 0 | 1 | 0 |
| `vj_vm_gdn_verify_straight` | 22772 (1804) | 4505 | 8 | 8 | 40 (6) | 57 | **1.8** (max 6) | 48 | 67 | 2 | 2 |
| `vj_vm_gqa_verify_straight` | 24060 (516) | 4721 | 6 | 11 | 42 (6) | 53 | **1.7** (max 8) | 48 | 96 | 0 | 1 |
| `vj_vm_head_verify_straight` | 14364 (10212) | 2963 | 3 | 4 | 16 (3) | 23 | **1.5** (max 4) | 24 | 33 | 0 | 1 |
| `vj_vm_moe_tp_verify_straight` | 19796 (4780) | 3936 | 11 | 9 | 22 (8) | 58 | **1.6** (max 7) | 40 | 62 | 3 | 2 |
| `vj_vm_ple_verify_straight` | 6684 (17892) | 1324 | 2 | 2 | 21 (2) | 16 | **1.8** (max 4) | 16 | 19 | 0 | 2 |

## 2A. Inner-Loop `gfx906` ISA Forensics (Why Active Compute Only Hits 10% HBM2)
| Kernel | Loop PC | Kind | Insts | x4 NT/C | Narrow (u16) | vmcnt(0) | x4/wait (MLP) | Dot4/8 | QtrALU | Diagnosis |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| `vj_vm_moe_tp_verify_straight` | `0x7834..0x7c14` | `WEIGHT_STREAM_DOT8` | 202 | 4/2 | 6 (4) | 9 | **0.7** | 0/16 | 0 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(4/iter), NARROW_LOADS(6/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8ed4..0x90d8` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xefb4..0xf428` | `WEIGHT_STREAM_DOT4` | 217 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x111c8..0x11600` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x17098..0x174d0` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_head_verify_straight` | `0xaf40..0xb370` | `WEIGHT_STREAM_DOT4` | 219 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_ple_verify_straight` | `0x19218..0x1949c` | `WEIGHT_STREAM_DOT4` | 136 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19630..0x198b0` | `WEIGHT_STREAM_DOT4` | 135 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xe704..0xe9b0` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0x12b08..0x12db4` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x14020..0x142cc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x18910..0x18bbc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb7a4..0xba3c` | `WEIGHT_STREAM_DOT4` | 122 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xca2c..0xccb4` | `WEIGHT_STREAM_DOT4` | 131 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9174..0x9338` | `WEIGHT_STREAM_DOT4` | 89 | 1/0 | 1 (1) | 1 | **1.0** | 4/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `helper:perm_sum_lds_w4` | `0x2038..0x2150` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14b7c..0x14cf0` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x50dc..0x5248` | `WEIGHT_STREAM_DOT4` | 73 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5b04..0x5c7c` | `FMA_STREAM_OR_GDN` | 81 | 1/2 | 0 (0) | 4 | **0.8** | 0/0 | 0 | LOW_MLP(x4/wait=0.8) |
| `vj_vm_gqa_verify_straight` | `0x150dc..0x154d8` | `FMA_STREAM_OR_GDN` | 193 | 0/0 | 4 (0) | 6 | **0.0** | 0/0 | 8 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(4/iter), QTR_ALU(8/iter), BARRIER_IN_LOOP(2) |

## 2B. Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (Every `tile_flag_sync`)
| # | Barrier After Phase | Barrier Wait ms | Phase Total ms | Net Compute ms | Imbalance % | Net GB/s | Diagnosis |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p1_rtr_sh` | **0.529** | 0.829 | 0.299 | **63.9%** | 330 | `WG_IMBALANCE_SEVERE` |
| 2 | `gdn.delta_gnorm` | **0.243** | 0.549 | 0.306 | **44.2%** | 128 | `WG_IMBALANCE_SEVERE` |
| 3 | `moe.p23_topk_gu` | **0.133** | 1.966 | 1.832 | **6.8%** | 102 | `BARRIER_FIXED_TAX` |
| 4 | `moe.p4_down` | **0.095** | 0.798 | 0.703 | **11.9%** | 143 | `BARRIER_FIXED_TAX` |
| 5 | `gdn.hc_attn_norm` | **0.064** | 0.202 | 0.138 | **31.6%** | 36 | `WAVE_TAIL_OR_SKEW` |
| 6 | `gdn.qkvz_conv_ba` | **0.048** | 0.931 | 0.883 | **5.1%** | 151 | `BARRIER_FIXED_TAX` |
| 7 | `gdn.ssm_out` | **0.044** | 0.346 | 0.302 | **12.9%** | 147 | `BARRIER_FIXED_TAX` |
| 8 | `gdn.hc_ffn_norm` | **0.042** | 0.210 | 0.168 | **20.1%** | 29 | `WAVE_TAIL_OR_SKEW` |
| 9 | `gdn.hc_attn_down` | **0.033** | 0.279 | 0.246 | **11.8%** | 146 | `BARRIER_FIXED_TAX` |
| 10 | `gdn.hc_attn_up` | **0.029** | 0.380 | 0.351 | **7.6%** | 101 | `BARRIER_FIXED_TAX` |
| 11 | `gdn.hc_ffn_down` | **0.027** | 0.265 | 0.238 | **10.1%** | 151 | `BARRIER_FIXED_TAX` |
| 12 | `head.lm_gemv` | **0.027** | 0.159 | 0.132 | **17.2%** | 753 | `BARRIER_FIXED_TAX` |

## 3. Recursive Bottleneck Findings (20 of 48 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.16 ms`):** All 3 GPUs redundantly compute 304.5 MB (3.24 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.74 ms`):** 1.97 ms vs 0.22 ms roofline (95 GB/s = 11.3% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (58 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`1.35 ms`):** Measured 1.35 ms/step (13.2% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.51, GQA=0.11, MoE=0.70, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-04` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.02 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.7 mean (min=8, p95=16, max=16 at L0), multiplying MoE HBM2 traffic by 1.58x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-05` [HIGH] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.77 ms`):** 0.93 ms vs 0.16 ms roofline (143 GB/s = 17.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-06` [HIGH] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.71 ms`):** 0.83 ms vs 0.12 ms roofline (119 GB/s = 14.2% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (58 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [HIGH] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.68 ms`):** 0.80 ms vs 0.12 ms roofline (126 GB/s = 15.0% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (58 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.65 ms`):** Measured 0.65 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.30 ms total AR+HcPost; remaining 0.65 ms is push+reduce+HcPost). Breakdown: GDN=0.22, GQA=0.06, MoE=0.38 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-09` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.59 ms`):** Host/serial phase `host.mtp_draft` takes 0.59 ms/step (5.1% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-10` [CRITICAL] `WG_IMBALANCE_BARRIER` on `moe.p1_rtr_sh` (~`0.53 ms`):** 0.529 ms of 0.829 ms (63.9%) spent spinning in tile_flag_sync; net compute is only 0.299 ms (330 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-11` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.50 ms`):** 0.55 ms vs 0.05 ms roofline (72 GB/s = 8.5% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-12` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24060 / 24576 B L1I (516 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-13` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.44 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 22 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-14` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gdn_verify_straight` (~`0.40 ms`):** `vj_vm_gdn_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4505, lds_ops=184, swappc_calls=22.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-15` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gqa_verify_straight` (~`0.40 ms`):** `vj_vm_gqa_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4721, lds_ops=188, swappc_calls=21.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-16` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_head_verify_straight` (~`0.40 ms`):** `vj_vm_head_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=2963, lds_ops=126, swappc_calls=10.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-17` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_moe_tp_verify_straight` (~`0.40 ms`):** `vj_vm_moe_tp_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=3936, lds_ops=202, swappc_calls=8.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-18` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_ple_verify_straight` (~`0.40 ms`):** `vj_vm_ple_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=1324, lds_ops=37, swappc_calls=3.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_ple_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-19` [MEDIUM] `AQL_DISPATCH_BUBBLE` on `sys.aql_gaps` (~`0.38 ms`):** Measured 0.38 ms/step across 80 consecutive AQL inter-dispatch gaps (4.69 us/gap).
  - *Where:* `core/vm_engine.cpp:verify_batch(81 AQL dispatches)`
  - *Surgery:* Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).
- **`BN-20` [HIGH] `TILE_ATOMIC_FENCE` on `moe.p23_topk_gu` (~`0.35 ms`):** vj_vm_moe_tp_verify_straight emits 3 global_atomic ops and 2 L1D flushes; split_k>1 round-trips intermediate FP32 activations through d->efq + __threadfence() + atomic_add on every tile.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 3 split_k)`
  - *Surgery:* Fuse Gate+Up -> SiLU -> Sub4 inside a single WG per 32-row block (split_k=1) or split Phase 3 into its own <=48 VGPR kernel with 1-row/wave.

## 4. Measured Sub-Phase Table (Top 15 Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 1.97 | 0.22 | **1.74** | 186.6 | 95 | 11.3% | VGPR63, LOW_HBM_EFF |
| 2 | `gdn.qkvz_conv_ba` | 0.93 | 0.16 | **0.77** | 133.4 | 143 | 17.0% | VGPR63, LOW_HBM_EFF |
| 3 | `moe.p1_rtr_sh` | 0.83 | 0.12 | **0.71** | 98.6 | 119 | 14.2% | REPLICATED_3X, WG_IMBALANCE(64%_bar), VGPR63, LOW_HBM_EFF |
| 4 | `moe.p5_ar_hcpost` | 0.70 | 0.01 | **0.69** | 5.9 | 8 | 1.0% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 5 | `moe.p4_down` | 0.80 | 0.12 | **0.68** | 100.6 | 126 | 15.0% | VGPR63, LOW_HBM_EFF |
| 6 | `host.mtp_draft` | 0.59 | 0.00 | **0.59** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 7 | `gdn.delta_gnorm` | 0.55 | 0.05 | **0.50** | 39.3 | 72 | 8.5% | WG_IMBALANCE(44%_bar), VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.44 | 0.01 | **0.44** | 4.4 | 10 | 1.2% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `sys.aql_gaps` | 0.38 | 0.00 | **0.38** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 10 | `gqa.flash_gnorm` | 0.34 | 0.00 | **0.34** | 1.3 | 4 | 0.5% | L1I_BOXED(516B), VGPR63 |
| 11 | `gdn.hc_attn_up` | 0.38 | 0.04 | **0.34** | 35.4 | 93 | 11.1% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 12 | `gdn.hc_ffn_up` | 0.37 | 0.04 | **0.33** | 35.4 | 95 | 11.3% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 13 | `gdn.ssm_out` | 0.35 | 0.05 | **0.29** | 44.2 | 128 | 15.2% | VGPR63, LOW_HBM_EFF |
| 14 | `host.other` | 0.25 | 0.00 | **0.25** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 15 | `gqa.qkv` | 0.29 | 0.04 | **0.24** | 35.4 | 123 | 14.6% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`10.18 ms` (GDN=`3.80`, GQA=`1.69`, MoE=`4.09`, Head=`0.22`, AQL=`0.36`) | bar_wait=`1.35 ms`, pcie_wait=`0.65 ms`
- **GPU 1:** span=`10.16 ms` (GDN=`3.82`, GQA=`1.69`, MoE=`4.06`, Head=`0.21`, AQL=`0.35`) | bar_wait=`1.34 ms`, pcie_wait=`0.43 ms`
- **GPU 2:** span=`10.16 ms` (GDN=`3.85`, GQA=`1.70`, MoE=`4.00`, Head=`0.22`, AQL=`0.38`) | bar_wait=`1.33 ms`, pcie_wait=`0.24 ms`
- `card0`: power=`37.0 W`, TMem=`40.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`41.0 W`, TMem=`42.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`35.0 W`, TMem=`44.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
