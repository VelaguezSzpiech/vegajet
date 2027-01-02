# VegaJet Decode X-Ray v3 Brief (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `159.29 tok/s` (`64` toks in `401.8 ms`, `mean_accept=0.85`, `1.85 tok/step`)
- **Wall Step (`11.44 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`7.94 ms`** (`69.4%`) vs HBM2 Roofline **`1.15 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`1.33 ms`** (`11.7%`) — GDN=0.48, GQA=0.11, MoE=0.71, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.59 ms`** (`5.1%`) — GDN=0.20, GQA=0.08, MoE=0.32
  - GPU AQL Inter-Dispatch Gaps (80 gaps): **`0.35 ms`** (`3.1%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.02 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.20 ms`** (`10.5%`) — MTP=0.59, Emb=0.16, Up=0.14, Dl=0.05, Rb=0.00, Other=0.25
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `970.8 MB/step` → floor `1.15 ms` vs GPU `10.24 ms` = **`94.8 GB/s` (`11.3%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.21 ms`** (`304.5 MB`) | **MoE Unique Experts (40 layers):** mean=`12.63`, min=`8`, p95=`16`, max=`16` (L39)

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
| `vj_vm_moe_tp_verify_straight` | 19432 (5144) | 3867 | 11 | 9 | 22 (8) | 50 | **1.7** (max 7) | 40 | 70 | 2 | 2 |
| `vj_vm_ple_verify_straight` | 6684 (17892) | 1324 | 2 | 2 | 21 (2) | 16 | **1.8** (max 4) | 16 | 19 | 0 | 2 |

## 2A. Inner-Loop `gfx906` ISA Forensics (Why Active Compute Only Hits 10% HBM2)
| Kernel | Loop PC | Kind | Insts | x4 NT/C | Narrow (u16) | vmcnt(0) | x4/wait (MLP) | Dot4/8 | QtrALU | Diagnosis |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| `vj_vm_moe_tp_verify_straight` | `0x7768..0x7b3c` | `WEIGHT_STREAM_DOT8` | 199 | 4/2 | 6 (4) | 5 | **1.2** | 0/16 | 0 | LOW_MLP(x4/wait=1.2), USHORT_SCALES(4/iter), NARROW_LOADS(6/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8d58..0x8f5c` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xeeb4..0xf328` | `WEIGHT_STREAM_DOT4` | 217 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x110c8..0x11500` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x16f98..0x173d0` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_head_verify_straight` | `0xae40..0xb270` | `WEIGHT_STREAM_DOT4` | 219 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_ple_verify_straight` | `0x19118..0x1939c` | `WEIGHT_STREAM_DOT4` | 136 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19530..0x197b0` | `WEIGHT_STREAM_DOT4` | 135 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xe604..0xe8b0` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0x12a08..0x12cb4` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x13f20..0x141cc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x18810..0x18abc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb6a4..0xb93c` | `WEIGHT_STREAM_DOT4` | 122 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc92c..0xcbb4` | `WEIGHT_STREAM_DOT4` | 131 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8ff8..0x91bc` | `WEIGHT_STREAM_DOT4` | 89 | 1/0 | 1 (1) | 1 | **1.0** | 4/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `helper:perm_sum_lds_w4` | `0x2038..0x2150` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14a7c..0x14bf0` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x50e4..0x5250` | `WEIGHT_STREAM_DOT4` | 73 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5b00..0x5c78` | `FMA_STREAM_OR_GDN` | 81 | 1/2 | 0 (0) | 4 | **0.8** | 0/0 | 0 | LOW_MLP(x4/wait=0.8) |
| `vj_vm_gqa_verify_straight` | `0x14fdc..0x153d8` | `FMA_STREAM_OR_GDN` | 193 | 0/0 | 4 (0) | 6 | **0.0** | 0/0 | 8 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(4/iter), QTR_ALU(8/iter), BARRIER_IN_LOOP(2) |

## 2B. Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (Every `tile_flag_sync`)
| # | Barrier After Phase | Barrier Wait ms | Phase Total ms | Net Compute ms | Imbalance % | Net GB/s | Diagnosis |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p1_rtr_sh` | **0.557** | 0.820 | 0.262 | **68.0%** | 376 | `WG_IMBALANCE_SEVERE` |
| 2 | `gdn.delta_gnorm` | **0.226** | 0.545 | 0.319 | **41.5%** | 123 | `WG_IMBALANCE_SEVERE` |
| 3 | `moe.p23_topk_gu` | **0.132** | 1.822 | 1.690 | **7.3%** | 110 | `BARRIER_FIXED_TAX` |
| 4 | `moe.p4_down` | **0.080** | 1.077 | 0.997 | **7.4%** | 101 | `BARRIER_FIXED_TAX` |
| 5 | `gdn.hc_attn_norm` | **0.054** | 0.201 | 0.147 | **26.9%** | 33 | `WAVE_TAIL_OR_SKEW` |
| 6 | `gdn.qkvz_conv_ba` | **0.050** | 0.914 | 0.864 | **5.5%** | 154 | `BARRIER_FIXED_TAX` |
| 7 | `gdn.hc_ffn_norm` | **0.046** | 0.199 | 0.154 | **22.9%** | 32 | `WAVE_TAIL_OR_SKEW` |
| 8 | `gdn.ssm_out` | **0.041** | 0.354 | 0.312 | **11.6%** | 142 | `BARRIER_FIXED_TAX` |
| 9 | `gdn.hc_attn_down` | **0.030** | 0.288 | 0.258 | **10.3%** | 139 | `BARRIER_FIXED_TAX` |
| 10 | `gdn.hc_attn_up` | **0.030** | 0.371 | 0.341 | **8.1%** | 104 | `BARRIER_FIXED_TAX` |
| 11 | `head.lm_gemv` | **0.028** | 0.158 | 0.130 | **17.5%** | 759 | `BARRIER_FIXED_TAX` |
| 12 | `gdn.hc_ffn_down` | **0.027** | 0.266 | 0.239 | **10.1%** | 150 | `BARRIER_FIXED_TAX` |

## 3. Recursive Bottleneck Findings (20 of 48 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.14 ms`):** All 3 GPUs redundantly compute 304.5 MB (3.21 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.60 ms`):** 1.82 ms vs 0.22 ms roofline (102 GB/s = 12.2% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.7 loads before vmcnt(0) (50 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`1.33 ms`):** Measured 1.33 ms/step (13.0% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.48, GQA=0.11, MoE=0.71, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-04` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.06 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.6 mean (min=8, p95=16, max=16 at L39), multiplying MoE HBM2 traffic by 1.58x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-05` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.96 ms`):** 1.08 ms vs 0.12 ms roofline (93 GB/s = 11.1% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.7 loads before vmcnt(0) (50 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-06` [HIGH] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.76 ms`):** 0.91 ms vs 0.16 ms roofline (146 GB/s = 17.3% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [HIGH] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.70 ms`):** 0.82 ms vs 0.12 ms roofline (120 GB/s = 14.3% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.7 loads before vmcnt(0) (50 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.59 ms`):** Host/serial phase `host.mtp_draft` takes 0.59 ms/step (5.2% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-09` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.59 ms`):** Measured 0.59 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.20 ms total AR+HcPost; remaining 0.61 ms is push+reduce+HcPost). Breakdown: GDN=0.20, GQA=0.08, MoE=0.32 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-10` [CRITICAL] `WG_IMBALANCE_BARRIER` on `moe.p1_rtr_sh` (~`0.56 ms`):** 0.557 ms of 0.820 ms (68.0%) spent spinning in tile_flag_sync; net compute is only 0.262 ms (376 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-11` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24060 / 24576 B L1I (516 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-12` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.50 ms`):** 0.55 ms vs 0.05 ms roofline (72 GB/s = 8.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-13` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.40 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 22 total narrow loads competing in VMEM queue with dwordx4 weight streams.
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
- **`BN-17` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_moe_tp_verify_straight` (~`0.40 ms`):** `vj_vm_moe_tp_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=3867, lds_ops=193, swappc_calls=8.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-18` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_ple_verify_straight` (~`0.40 ms`):** `vj_vm_ple_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=1324, lds_ops=37, swappc_calls=3.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_ple_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-19` [MEDIUM] `AQL_DISPATCH_BUBBLE` on `sys.aql_gaps` (~`0.35 ms`):** Measured 0.35 ms/step across 80 consecutive AQL inter-dispatch gaps (4.36 us/gap).
  - *Where:* `core/vm_engine.cpp:verify_batch(81 AQL dispatches)`
  - *Surgery:* Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).
- **`BN-20` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.33 ms`):** 0.37 ms vs 0.04 ms roofline (95 GB/s = 11.3% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.

## 4. Measured Sub-Phase Table (Top 15 Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 1.82 | 0.22 | **1.60** | 186.3 | 102 | 12.2% | VGPR63, LOW_HBM_EFF |
| 2 | `moe.p4_down` | 1.08 | 0.12 | **0.96** | 100.5 | 93 | 11.1% | VGPR63, LOW_HBM_EFF |
| 3 | `gdn.qkvz_conv_ba` | 0.91 | 0.16 | **0.76** | 133.4 | 146 | 17.3% | VGPR63, LOW_HBM_EFF |
| 4 | `moe.p1_rtr_sh` | 0.82 | 0.12 | **0.70** | 98.6 | 120 | 14.3% | REPLICATED_3X, WG_IMBALANCE(68%_bar), VGPR63, LOW_HBM_EFF |
| 5 | `host.mtp_draft` | 0.59 | 0.00 | **0.59** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 6 | `moe.p5_ar_hcpost` | 0.60 | 0.01 | **0.59** | 5.9 | 10 | 1.2% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 7 | `gdn.delta_gnorm` | 0.55 | 0.05 | **0.50** | 39.3 | 72 | 8.6% | WG_IMBALANCE(41%_bar), VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.42 | 0.01 | **0.42** | 4.4 | 10 | 1.2% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `gqa.flash_gnorm` | 0.35 | 0.00 | **0.35** | 1.3 | 4 | 0.4% | L1I_BOXED(516B), VGPR63 |
| 10 | `sys.aql_gaps` | 0.35 | 0.00 | **0.35** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 11 | `gdn.hc_attn_up` | 0.37 | 0.04 | **0.33** | 35.4 | 95 | 11.3% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 12 | `gdn.hc_ffn_up` | 0.35 | 0.04 | **0.31** | 35.4 | 101 | 12.0% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 13 | `gdn.ssm_out` | 0.35 | 0.05 | **0.30** | 44.2 | 125 | 14.9% | VGPR63, LOW_HBM_EFF |
| 14 | `gqa.qkv` | 0.31 | 0.04 | **0.26** | 35.4 | 116 | 13.7% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 15 | `host.other` | 0.25 | 0.00 | **0.25** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`10.21 ms` (GDN=`3.78`, GQA=`1.75`, MoE=`4.12`, Head=`0.22`, AQL=`0.35`) | bar_wait=`1.33 ms`, pcie_wait=`0.59 ms`
- **GPU 1:** span=`10.20 ms` (GDN=`3.78`, GQA=`1.74`, MoE=`4.14`, Head=`0.21`, AQL=`0.33`) | bar_wait=`1.30 ms`, pcie_wait=`0.42 ms`
- **GPU 2:** span=`10.20 ms` (GDN=`3.80`, GQA=`1.75`, MoE=`4.09`, Head=`0.22`, AQL=`0.33`) | bar_wait=`1.32 ms`, pcie_wait=`0.28 ms`
- `card0`: power=`38.0 W`, TMem=`39.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`41.0 W`, TMem=`40.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`36.0 W`, TMem=`41.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
