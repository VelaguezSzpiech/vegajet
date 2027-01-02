# VegaJet Decode X-Ray v3 Brief (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `157.54 tok/s` (`64` toks in `406.2 ms`, `mean_accept=0.94`, `1.94 tok/step`)
- **Wall Step (`11.74 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`8.24 ms`** (`70.2%`) vs HBM2 Roofline **`1.14 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`1.37 ms`** (`11.6%`) — GDN=0.49, GQA=0.11, MoE=0.77, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.67 ms`** (`5.7%`) — GDN=0.24, GQA=0.06, MoE=0.38
  - GPU AQL Inter-Dispatch Gaps (78 gaps): **`0.27 ms`** (`2.3%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.02 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.17 ms`** (`9.9%`) — MTP=0.59, Emb=0.15, Up=0.14, Dl=0.05, Rb=0.00, Other=0.23
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `959.9 MB/step` → floor `1.14 ms` vs GPU `10.56 ms` = **`90.9 GB/s` (`10.8%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.16 ms`** (`299.4 MB`) | **MoE Unique Experts (40 layers):** mean=`12.7`, min=`8`, p95=`16`, max=`16` (L0)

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
| 1 | `moe.p1_rtr_sh` | **0.444** | 0.839 | 0.395 | **52.9%** | 250 | `WG_IMBALANCE_SEVERE` |
| 2 | `gdn.delta_gnorm` | **0.243** | 0.562 | 0.319 | **43.3%** | 119 | `WG_IMBALANCE_SEVERE` |
| 3 | `moe.p23_topk_gu` | **0.195** | 1.952 | 1.756 | **10.0%** | 107 | `BARRIER_FIXED_TAX` |
| 4 | `moe.p4_down` | **0.065** | 0.941 | 0.877 | **6.9%** | 115 | `BARRIER_FIXED_TAX` |
| 5 | `gdn.hc_attn_norm` | **0.057** | 0.186 | 0.128 | **30.9%** | 37 | `WAVE_TAIL_OR_SKEW` |
| 6 | `gdn.qkvz_conv_ba` | **0.050** | 0.913 | 0.862 | **5.5%** | 150 | `BARRIER_FIXED_TAX` |
| 7 | `gdn.hc_ffn_norm` | **0.039** | 0.202 | 0.163 | **19.3%** | 29 | `WAVE_TAIL_OR_SKEW` |
| 8 | `gdn.ssm_out` | **0.035** | 0.349 | 0.314 | **10.2%** | 136 | `BARRIER_FIXED_TAX` |
| 9 | `gdn.hc_attn_up` | **0.032** | 0.349 | 0.317 | **9.2%** | 108 | `BARRIER_FIXED_TAX` |
| 10 | `gdn.hc_attn_down` | **0.028** | 0.281 | 0.254 | **9.8%** | 137 | `BARRIER_FIXED_TAX` |
| 11 | `head.lm_gemv` | **0.027** | 0.158 | 0.130 | **17.4%** | 760 | `BARRIER_FIXED_TAX` |
| 12 | `gdn.hc_ffn_down` | **0.026** | 0.258 | 0.231 | **10.2%** | 150 | `BARRIER_FIXED_TAX` |

## 3. Recursive Bottleneck Findings (20 of 48 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.10 ms`):** All 3 GPUs redundantly compute 299.4 MB (3.16 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.73 ms`):** 1.95 ms vs 0.22 ms roofline (96 GB/s = 11.4% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`1.37 ms`):** Measured 1.37 ms/step (12.9% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.49, GQA=0.11, MoE=0.77, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-04` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.07 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.7 mean (min=8, p95=16, max=16 at L0), multiplying MoE HBM2 traffic by 1.59x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-05` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.82 ms`):** 0.94 ms vs 0.12 ms roofline (107 GB/s = 12.8% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-06` [HIGH] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.76 ms`):** 0.91 ms vs 0.15 ms roofline (141 GB/s = 16.8% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [HIGH] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.72 ms`):** 0.84 ms vs 0.12 ms roofline (118 GB/s = 14.0% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.67 ms`):** Measured 0.67 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.30 ms total AR+HcPost; remaining 0.64 ms is push+reduce+HcPost). Breakdown: GDN=0.24, GQA=0.06, MoE=0.38 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-09` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.59 ms`):** Host/serial phase `host.mtp_draft` takes 0.59 ms/step (5.0% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-10` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.52 ms`):** 0.56 ms vs 0.04 ms roofline (68 GB/s = 8.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-11` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24060 / 24576 B L1I (516 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-12` [CRITICAL] `WG_IMBALANCE_BARRIER` on `moe.p1_rtr_sh` (~`0.44 ms`):** 0.444 ms of 0.839 ms (52.9%) spent spinning in tile_flag_sync; net compute is only 0.395 ms (250 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-13` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.43 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 23 total narrow loads competing in VMEM queue with dwordx4 weight streams.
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
- **`BN-19` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.31 ms`):** 0.35 ms vs 0.04 ms roofline (98 GB/s = 11.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-20` [HIGH] `HBM2_MLP_STARVED` on `gdn.ssm_out` (~`0.30 ms`):** 0.35 ms vs 0.05 ms roofline (122 GB/s = 14.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.

## 4. Measured Sub-Phase Table (Top 15 Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 1.95 | 0.22 | **1.73** | 187.3 | 96 | 11.4% | VGPR63, LOW_HBM_EFF |
| 2 | `moe.p4_down` | 0.94 | 0.12 | **0.82** | 101.0 | 107 | 12.8% | VGPR63, LOW_HBM_EFF |
| 3 | `gdn.qkvz_conv_ba` | 0.91 | 0.15 | **0.76** | 128.9 | 141 | 16.8% | VGPR63, LOW_HBM_EFF |
| 4 | `moe.p1_rtr_sh` | 0.84 | 0.12 | **0.72** | 98.6 | 118 | 14.0% | REPLICATED_3X, WG_IMBALANCE(53%_bar), VGPR63, LOW_HBM_EFF |
| 5 | `moe.p5_ar_hcpost` | 0.70 | 0.01 | **0.69** | 5.9 | 8 | 1.0% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 6 | `host.mtp_draft` | 0.59 | 0.00 | **0.59** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 7 | `gdn.delta_gnorm` | 0.56 | 0.04 | **0.52** | 38.0 | 68 | 8.0% | WG_IMBALANCE(43%_bar), VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.45 | 0.01 | **0.44** | 4.3 | 10 | 1.1% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `gqa.flash_gnorm` | 0.35 | 0.00 | **0.35** | 1.3 | 4 | 0.4% | L1I_BOXED(516B), VGPR63 |
| 10 | `gdn.hc_attn_up` | 0.35 | 0.04 | **0.31** | 34.2 | 98 | 11.6% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 11 | `gdn.ssm_out` | 0.35 | 0.05 | **0.30** | 42.8 | 122 | 14.6% | VGPR63, LOW_HBM_EFF |
| 12 | `gdn.hc_ffn_up` | 0.32 | 0.04 | **0.28** | 34.2 | 106 | 12.6% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 13 | `gqa.qkv` | 0.31 | 0.04 | **0.27** | 35.4 | 115 | 13.7% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 14 | `sys.aql_gaps` | 0.27 | 0.00 | **0.27** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 15 | `gdn.hc_attn_down` | 0.28 | 0.04 | **0.24** | 34.7 | 123 | 14.7% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`10.54 ms` (GDN=`3.72`, GQA=`1.73`, MoE=`4.25`, Head=`0.22`, AQL=`0.24`) | bar_wait=`1.36 ms`, pcie_wait=`0.67 ms`
- **GPU 1:** span=`10.52 ms` (GDN=`3.74`, GQA=`1.75`, MoE=`4.19`, Head=`0.20`, AQL=`0.26`) | bar_wait=`1.37 ms`, pcie_wait=`0.31 ms`
- **GPU 2:** span=`10.53 ms` (GDN=`3.72`, GQA=`1.73`, MoE=`4.21`, Head=`0.22`, AQL=`0.27`) | bar_wait=`1.35 ms`, pcie_wait=`0.31 ms`
- `card0`: power=`36.0 W`, TMem=`38.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`41.0 W`, TMem=`40.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`36.0 W`, TMem=`39.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
