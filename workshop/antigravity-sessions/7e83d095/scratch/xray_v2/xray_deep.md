# VegaJet Decode X-Ray v2 Deep Recursive Ledger (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `164.64 tok/s` (`64` toks in `388.7 ms`, `mean_accept=0.97`, `1.97 tok/step`)
- **Wall Step (`12.08 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`0.00 ms`** (`0.0%`) vs HBM2 Roofline **`1.14 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`1.45 ms`** (`12.0%`) — GDN=0.54, GQA=0.13, MoE=0.78, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`621136204.38 ms`** (`5141004836.8%`) — GDN=461870508.06, GQA=159265696.17, MoE=0.32
  - GPU AQL Inter-Dispatch Gaps (78 gaps): **`0.26 ms`** (`2.2%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.02 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.17 ms`** (`9.7%`) — MTP=0.59, Emb=0.15, Up=0.14, Dl=0.05, Rb=0.00, Other=0.24
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `958.1 MB/step` → floor `1.14 ms` vs GPU `10.91 ms` = **`87.8 GB/s` (`10.4%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.33 ms`** (`299.4 MB`) | **MoE Unique Experts (40 layers):** mean=`12.62`, min=`8`, p95=`16`, max=`16` (L39)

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

## 3. Recursive Bottleneck Findings (46 of 46 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`621136204.38 ms`):** Measured 621136204.38 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.41 ms total AR+HcPost; remaining 0.00 ms is push+reduce+HcPost). Breakdown: GDN=461870508.06, GQA=159265696.17, MoE=0.32 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-02` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.22 ms`):** All 3 GPUs redundantly compute 299.4 MB (3.33 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-03` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.74 ms`):** 1.96 ms vs 0.22 ms roofline (95 GB/s = 11.3% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-04` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`1.45 ms`):** Measured 1.45 ms/step (13.3% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.54, GQA=0.13, MoE=0.78, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-05` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.07 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.6 mean (min=8, p95=16, max=16 at L39), multiplying MoE HBM2 traffic by 1.58x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-06` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.83 ms`):** 0.95 ms vs 0.12 ms roofline (106 GB/s = 12.6% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [HIGH] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.77 ms`):** 0.92 ms vs 0.15 ms roofline (140 GB/s = 16.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [HIGH] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.73 ms`):** 0.85 ms vs 0.12 ms roofline (116 GB/s = 13.8% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.5 loads before vmcnt(0) (57 stalls), x4_nt=11, x4_cached=9, narrow_loads=23 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-09` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.59 ms`):** Host/serial phase `host.mtp_draft` takes 0.59 ms/step (4.9% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-10` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.52 ms`):** 0.56 ms vs 0.04 ms roofline (68 GB/s = 8.1% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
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
- **`BN-18` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.30 ms`):** 0.35 ms vs 0.04 ms roofline (99 GB/s = 11.8% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-19` [HIGH] `HBM2_MLP_STARVED` on `gdn.ssm_out` (~`0.30 ms`):** 0.35 ms vs 0.05 ms roofline (121 GB/s = 14.3% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-20` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_up` (~`0.28 ms`):** 0.32 ms vs 0.04 ms roofline (108 GB/s = 12.8% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-21` [HIGH] `HBM2_MLP_STARVED` on `gqa.qkv` (~`0.27 ms`):** 0.31 ms vs 0.04 ms roofline (115 GB/s = 13.7% HBM2). ISA (vj_vm_gqa_verify_straight): avg VMEM burst=1.7 loads before vmcnt(0) (53 stalls), x4_nt=6, x4_cached=11, narrow_loads=42 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-22` [MEDIUM] `AQL_DISPATCH_BUBBLE` on `sys.aql_gaps` (~`0.26 ms`):** Measured 0.26 ms/step across 78 consecutive AQL inter-dispatch gaps (3.36 us/gap).
  - *Where:* `core/vm_engine.cpp:verify_batch(81 AQL dispatches)`
  - *Surgery:* Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).
- **`BN-23` [MEDIUM] `HOST_SERIAL_TAX` on `host.other` (~`0.24 ms`):** Host/serial phase `host.other` takes 0.24 ms/step (2.0% of wall step).
  - *Where:* `core/vm_engine.cpp:generate(loop+cascade+detok)`
  - *Surgery:* Audit generate() loop: vector allocations in verify_batch (rows_x/rows_hc/bar_host/all_prows allocated fresh every step!).
- **`BN-24` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_down` (~`0.24 ms`):** 0.28 ms vs 0.04 ms roofline (125 GB/s = 14.9% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-25` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_down` (~`0.22 ms`):** 0.26 ms vs 0.04 ms roofline (135 GB/s = 16.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-26` [HIGH] `NARROW_SCALE_LOADS` on `moe.p4_down` (~`0.21 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 23 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-27` [HIGH] `NARROW_SCALE_LOADS` on `gdn.qkvz_conv_ba` (~`0.19 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-28` [HIGH] `NARROW_SCALE_LOADS` on `moe.p1_rtr_sh` (~`0.18 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 23 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-29` [MEDIUM] `RANK_STRAGGLER_SKEW` on `moe.p5_ar_hcpost` (~`0.18 ms`):** GPU 0 (0.80 ms) lags GPU 2 (0.62 ms) by 0.18 ms on `moe.p5_ar_hcpost` (per-rank ms: [0.8, 0.71, 0.62]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-30` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p23_topk_gu` (~`0.17 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-31` [MEDIUM] `HOST_SERIAL_TAX` on `host.emb_ple` (~`0.15 ms`):** Host/serial phase `host.emb_ple` takes 0.15 ms/step (1.2% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(emb+PLE)`
  - *Surgery:* Keep embedding + PLE rows pinned in GPU VRAM (or prefetch next likely MTP token rows on CPU while GPU runs verify).
- **`BN-32` [MEDIUM] `HOST_SERIAL_TAX` on `host.upload` (~`0.14 ms`):** Host/serial phase `host.upload` takes 0.14 ms/step (1.2% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(H2D upload)`
  - *Surgery:* Coalesce x/hc/pe/ar_host into a single pinned H2D upload (currently 4 separate uploads x 3 ranks = 12 PCIe H2D calls/step).
- **`BN-33` [HIGH] `NARROW_SCALE_LOADS` on `gdn.delta_gnorm` (~`0.13 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-34` [MEDIUM] `RANK_STRAGGLER_SKEW` on `gdn.ar_hcpost` (~`0.13 ms`):** GPU 0 (0.45 ms) lags GPU 2 (0.33 ms) by 0.13 ms on `gdn.ar_hcpost` (per-rank ms: [0.45, 0.38, 0.33]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-35` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p4_down` (~`0.08 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-36` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p5_ar_hcpost` (~`0.08 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-37` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.qkvz_conv_ba` (~`0.08 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-38` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_up` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-39` [HIGH] `NARROW_SCALE_LOADS` on `gdn.ssm_out` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-40` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p1_rtr_sh` (~`0.07 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-41` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_up` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-42` [HIGH] `NARROW_SCALE_LOADS` on `gqa.qkv` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 42 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-43` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_down` (~`0.06 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-44` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_down` (~`0.05 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-45` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.delta_gnorm` (~`0.05 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-46` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.ar_hcpost` (~`0.04 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.

## 4. Measured Sub-Phase Table (All Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 1.96 | 0.22 | **1.74** | 186.2 | 95 | 11.3% | VGPR63, LOW_HBM_EFF |
| 2 | `moe.p4_down` | 0.95 | 0.12 | **0.83** | 100.4 | 106 | 12.6% | VGPR63, LOW_HBM_EFF |
| 3 | `moe.p5_ar_hcpost` | 0.80 | 0.01 | **0.79** | 5.9 | 7 | 0.9% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 4 | `gdn.qkvz_conv_ba` | 0.92 | 0.15 | **0.77** | 128.9 | 140 | 16.6% | VGPR63, LOW_HBM_EFF |
| 5 | `moe.p1_rtr_sh` | 0.85 | 0.12 | **0.73** | 98.6 | 116 | 13.8% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 6 | `host.mtp_draft` | 0.59 | 0.00 | **0.59** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 7 | `gdn.delta_gnorm` | 0.56 | 0.04 | **0.52** | 38.0 | 68 | 8.1% | VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.45 | 0.01 | **0.45** | 4.3 | 9 | 1.1% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `gqa.flash_gnorm` | 0.36 | 0.00 | **0.35** | 1.3 | 4 | 0.4% | L1I_BOXED(516B), VGPR63 |
| 10 | `gdn.hc_ffn_norm` | 0.31 | 0.01 | **0.31** | 4.8 | 15 | 1.8% | REPLICATED_3X, VGPR63 |
| 11 | `gdn.hc_attn_up` | 0.35 | 0.04 | **0.30** | 34.2 | 99 | 11.8% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 12 | `gdn.ssm_out` | 0.35 | 0.05 | **0.30** | 42.8 | 121 | 14.3% | VGPR63, LOW_HBM_EFF |
| 13 | `gdn.hc_ffn_up` | 0.32 | 0.04 | **0.28** | 34.2 | 108 | 12.8% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 14 | `gqa.qkv` | 0.31 | 0.04 | **0.27** | 35.4 | 115 | 13.7% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 15 | `sys.aql_gaps` | 0.26 | 0.00 | **0.26** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 16 | `host.other` | 0.24 | 0.00 | **0.24** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 17 | `gdn.hc_attn_down` | 0.28 | 0.04 | **0.24** | 34.7 | 125 | 14.9% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 18 | `gdn.hc_ffn_down` | 0.26 | 0.04 | **0.22** | 34.7 | 135 | 16.0% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 19 | `gdn.hc_attn_norm` | 0.19 | 0.01 | **0.18** | 4.8 | 25 | 3.0% | REPLICATED_3X, VGPR63 |
| 20 | `gqa.ar_hcpost` | 0.16 | 0.00 | **0.16** | 1.5 | 9 | 1.1% | PCIE_BAR0, RANK2_SKEW, L1I_BOXED(516B), VGPR63 |
| 21 | `gqa.hc_attn_up` | 0.17 | 0.01 | **0.15** | 11.8 | 71 | 8.4% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 22 | `gqa.qknorm_kv` | 0.15 | 0.00 | **0.15** | 0.2 | 2 | 0.2% | L1I_BOXED(516B), VGPR63 |
| 23 | `host.emb_ple` | 0.15 | 0.00 | **0.15** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 24 | `gqa.hc_ffn_up` | 0.15 | 0.01 | **0.14** | 11.8 | 76 | 9.1% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 25 | `host.upload` | 0.14 | 0.00 | **0.14** | 0.0 | 0 | 0.0% | HOST_H2D |
| 26 | `gqa.o_proj` | 0.16 | 0.02 | **0.14** | 14.8 | 94 | 11.2% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 27 | `gqa.hc_ffn_norm` | 0.14 | 0.00 | **0.14** | 1.6 | 12 | 1.4% | REPLICATED_3X, L1I_BOXED(516B), VGPR63 |
| 28 | `gqa.hc_attn_down` | 0.10 | 0.01 | **0.08** | 12.0 | 125 | 14.9% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 29 | `gqa.hc_ffn_down` | 0.09 | 0.01 | **0.08** | 12.0 | 133 | 15.8% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 30 | `gqa.hc_attn_norm` | 0.08 | 0.00 | **0.07** | 1.6 | 21 | 2.5% | REPLICATED_3X, RANK0_SKEW, L1I_BOXED(516B), VGPR63 |
| 31 | `host.download` | 0.05 | 0.00 | **0.05** | 0.0 | 0 | 0.0% | HOST_D2H |
| 32 | `head.lm_gemv` | 0.16 | 0.12 | **0.04** | 99.0 | 624 | 74.2% | VGPR63 |
| 33 | `head.hc_up` | 0.04 | 0.00 | **0.04** | 1.2 | 31 | 3.6% | REPLICATED_3X, VGPR63 |
| 34 | `sys.l0_bytecode` | 0.02 | 0.00 | **0.02** | 0.0 | 0 | 0.0% | BYTECODE_L0 |
| 35 | `head.hc_norm` | 0.01 | 0.00 | **0.01** | 0.2 | 19 | 2.3% | REPLICATED_3X, VGPR63 |
| 36 | `head.hc_down` | 0.01 | 0.00 | **0.01** | 1.2 | 129 | 15.3% | REPLICATED_3X, VGPR63 |
| 37 | `head.argmax` | 0.01 | 0.00 | **0.01** | 0.0 | 1 | 0.1% | VGPR63 |
| 38 | `host.rollback` | 0.00 | 0.00 | **0.00** | 0.0 | 0 | 0.0% | LUMOTREE_ROLLBACK |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`10.89 ms` (GDN=`3.87`, GQA=`1.81`, MoE=`4.40`, Head=`0.22`, AQL=`0.23`) | bar_wait=`1.45 ms`, pcie_wait=`621135975.98 ms`
- **GPU 1:** span=`10.87 ms` (GDN=`3.84`, GQA=`1.81`, MoE=`4.40`, Head=`0.21`, AQL=`0.24`) | bar_wait=`1.44 ms`, pcie_wait=`621136204.38 ms`
- **GPU 2:** span=`10.88 ms` (GDN=`3.85`, GQA=`1.80`, MoE=`4.38`, Head=`0.22`, AQL=`0.26`) | bar_wait=`1.44 ms`, pcie_wait=`621136020.39 ms`
- `card0`: power=`41.0 W`, TMem=`40.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`41.0 W`, TMem=`42.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`37.0 W`, TMem=`42.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`

## 6. Per-Layer MoE Unique Experts `U` (Layers 0..39)
`L0:14.4, L1:12.8, L2:13.0, L3:12.1, L4:12.8, L5:12.7, L6:11.8, L7:11.9, L8:12.5, L9:13.3, L10:12.6, L11:12.5, L12:13.4, L13:13.5, L14:13.1, L15:12.3, L16:12.5, L17:12.7, L18:13.4, L19:10.8, L20:11.5, L21:12.0, L22:12.6, L23:12.5, L24:11.5, L25:11.7, L26:13.1, L27:11.5, L28:11.9, L29:11.8, L30:12, L31:12.3, L32:12.8, L33:13.4, L34:13.2, L35:13.4, L36:13.2, L37:12.4, L38:13.3, L39:14.5`
