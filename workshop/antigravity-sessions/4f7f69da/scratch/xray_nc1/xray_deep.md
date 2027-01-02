# VegaJet Decode X-Ray v3 Deep Recursive Ledger (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `162.81 tok/s` (`64` toks in `393.1 ms`, `mean_accept=0.88`, `1.88 tok/step`)
- **Wall Step (`11.48 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`7.79 ms`** (`67.8%`) vs HBM2 Roofline **`1.16 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`1.36 ms`** (`11.9%`) — GDN=0.52, GQA=0.12, MoE=0.69, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.77 ms`** (`6.7%`) — GDN=0.25, GQA=0.08, MoE=0.44
  - GPU AQL Inter-Dispatch Gaps (80 gaps): **`0.37 ms`** (`3.2%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.02 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.16 ms`** (`10.1%`) — MTP=0.58, Emb=0.15, Up=0.14, Dl=0.05, Rb=0.00, Other=0.24
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `971.3 MB/step` → floor `1.16 ms` vs GPU `10.32 ms` = **`94.2 GB/s` (`11.2%` HBM2 efficiency)**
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
| `vj_vm_moe_tp_verify_straight` | 20652 (3924) | 4097 | 15 | 9 | 26 (12) | 59 | **1.8** (max 8) | 56 | 64 | 3 | 2 |
| `vj_vm_ple_verify_straight` | 6684 (17892) | 1324 | 2 | 2 | 21 (2) | 16 | **1.8** (max 4) | 16 | 19 | 0 | 2 |

## 2A. Inner-Loop `gfx906` ISA Forensics (Why Active Compute Only Hits 10% HBM2)
| Kernel | Loop PC | Kind | Insts | x4 NT/C | Narrow (u16) | vmcnt(0) | x4/wait (MLP) | Dot4/8 | QtrALU | Diagnosis |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2600..0x27c8` | `LDS_STAGE` | 92 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 7 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2600..0x281c` | `LDS_STAGE` | 109 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 7 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2604..0x2718` | `LDS_STAGE` | 56 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x26c4..0x2708` | `MEM_COPY_OR_NORM` | 14 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x277c..0x27bc` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x27d4..0x2818` | `MEM_COPY_OR_NORM` | 14 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x28c0..0x29d8` | `MEM_COPY_OR_NORM` | 55 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x28c0..0x2abc` | `MEM_COPY_OR_NORM` | 98 | 0/0 | 3 (0) | 2 | **0.0** | 0/0 | 3 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x28c4..0x29cc` | `MEM_COPY_OR_NORM` | 51 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2964..0x29c4` | `MEM_COPY_OR_NORM` | 18 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2a20..0x2ab8` | `MEM_COPY_OR_NORM` | 28 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2cec..0x2e30` | `SPIN_WAIT` | 72 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2cec..0x2e54` | `SPIN_WAIT` | 80 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2d88..0x2e18` | `SPIN_WAIT` | 32 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2f28..0x304c` | `LDS_STAGE` | 60 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2f28..0x306c` | `LDS_STAGE` | 67 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x2f28..0x311c` | `LDS_STAGE` | 103 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 4 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3018..0x3048` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x30e0..0x3118` | `MEM_COPY_OR_NORM` | 13 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x31d0..0x334c` | `MEM_COPY_OR_NORM` | 79 | 0/0 | 4 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x31d0..0x3370` | `MEM_COPY_OR_NORM` | 86 | 0/0 | 4 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x32d0..0x3378` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3300..0x3340` | `MEM_COPY_OR_NORM` | 14 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3478..0x3518` | `MEM_COPY_OR_NORM` | 33 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x35ec..0x364c` | `MEM_COPY_OR_NORM` | 20 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x38a8..0x39b8` | `SPIN_WAIT` | 63 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x390c..0x39a0` | `MEM_COPY_OR_NORM` | 34 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x390c..0x39ac` | `SPIN_WAIT` | 37 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3920..0x3974` | `MEM_COPY_OR_NORM` | 20 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3a6c..0x3b58` | `MEM_COPY_OR_NORM` | 50 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3a70..0x3bb4` | `MEM_COPY_OR_NORM` | 70 | 0/1 | 1 (0) | 2 | **0.5** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3b18..0x3b9c` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x3e08..0x3e8c` | `MEM_COPY_OR_NORM` | 28 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x40bc..0x40f0` | `MEM_COPY_OR_NORM` | 13 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:ar_tile_hcpost_ss_verify_m` | `0x40bc..0x411c` | `SPIN_WAIT` | 22 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:hc_post` | `0x42f0..0x4590` | `FMA_STREAM_OR_GDN` | 131 | 0/0 | 3 (0) | 4 | **0.0** | 0/0 | 6 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(6/iter), BARRIER_IN_LOOP(2) |
| `helper:hc_post` | `0x42f0..0x45c8` | `FMA_STREAM_OR_GDN` | 142 | 0/0 | 3 (0) | 4 | **0.0** | 0/0 | 6 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(6/iter), BARRIER_IN_LOOP(2) |
| `helper:hc_post` | `0x4364..0x43c4` | `MEM_COPY_OR_NORM` | 20 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:hc_post` | `0x46e4..0x47cc` | `MEM_COPY_OR_NORM` | 47 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 7 | OK |
| `helper:hc_post` | `0x46e4..0x4918` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 3 (0) | 2 | **0.0** | 0/0 | 10 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(10/iter) |
| `helper:hc_post` | `0x47e0..0x4840` | `MEM_COPY_OR_NORM` | 20 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:perm_sum_lds_w4` | `0x2038..0x2150` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `helper:tile_flag_sync` | `0x2204..0x2238` | `MEM_COPY_OR_NORM` | 13 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:tile_flag_sync` | `0x2204..0x2264` | `SPIN_WAIT` | 22 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xdc94..0xdd80` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xdc94..0xde98` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xdcd4..0xdd00` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xde6c..0xe094` | `FMA_STREAM_OR_GDN` | 108 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xde6c..0xe0a8` | `FMA_STREAM_OR_GDN` | 111 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xe1d8..0xe490` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0xe1d8..0xe4c8` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0xe298..0xe4d4` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gdn_verify_straight` | `0xe750..0xeb00` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xe750..0xeb14` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xe814..0xea80` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0xe814..0xea94` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0xeb04..0xedb0` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xebb0..0xec98` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xec84..0xed38` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xec84..0xed64` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xec88..0xed74` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xed9c..0xeeb8` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xed9c..0xeee8` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf09c..0xf388` | `FMA_STREAM_OR_GDN` | 146 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xf09c..0xf3c0` | `FMA_STREAM_OR_GDN` | 159 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xf174..0xf318` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xf174..0xf32c` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xf3b4..0xf828` | `WEIGHT_STREAM_DOT4` | 217 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf4a8..0xf654` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xf640..0xf77c` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf640..0xf7a8` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf644..0xf7b8` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf81c..0xf884` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xf824..0xf8dc` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xfb34..0xfc34` | `FMA_STREAM_OR_GDN` | 52 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfb34..0xfc60` | `FMA_STREAM_OR_GDN` | 63 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfb34..0xfc6c` | `FMA_STREAM_OR_GDN` | 66 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfcc0..0xfe3c` | `FMA_STREAM_OR_GDN` | 85 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfcc0..0xfe5c` | `FMA_STREAM_OR_GDN` | 93 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfcc0..0xfe88` | `FMA_STREAM_OR_GDN` | 103 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x10174..0x10350` | `FMA_STREAM_OR_GDN` | 92 | 0/1 | 1 (0) | 4 | **0.2** | 0/0 | 1 | LOW_MLP(x4/wait=0.2), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x106fc..0x10828` | `LDS_STAGE` | 61 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x106fc..0x1083c` | `LDS_STAGE` | 66 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10714..0x1082c` | `LDS_STAGE` | 58 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10714..0x10840` | `LDS_STAGE` | 63 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x1141c..0x11598` | `MEM_COPY_OR_NORM` | 78 | 0/1 | 1 (0) | 6 | **0.2** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x1141c..0x115d8` | `MEM_COPY_OR_NORM` | 94 | 0/1 | 1 (0) | 6 | **0.2** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11488..0x114c0` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11508..0x11540` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x115c8..0x11a00` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x11680..0x1182c` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11818..0x11954` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x11818..0x11980` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x1181c..0x11990` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x119f4..0x11a5c` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x119fc..0x11ab4` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x12090..0x1217c` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x12090..0x12294` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x120d0..0x120fc` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x12268..0x12498` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x12268..0x124ac` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x125dc..0x12894` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x125dc..0x128cc` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x1269c..0x128d8` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gdn_verify_straight` | `0x12b54..0x12f04` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x12b54..0x12f18` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x12c18..0x12e84` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0x12c18..0x12e98` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0x12f08..0x131b4` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0x12fb4..0x1309c` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x13088..0x1313c` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x13088..0x13168` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x1308c..0x13178` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x131a0..0x132bc` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x131a0..0x132ec` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x135a8..0x13694` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x135a8..0x137ac` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x135e8..0x13614` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x13780..0x139b0` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x13780..0x139c4` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x13af4..0x13dac` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x13af4..0x13de4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x13bb4..0x13df0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gqa_verify_straight` | `0x1406c..0x1441c` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x1406c..0x14430` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x14130..0x1439c` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x14130..0x143b0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x14420..0x146cc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x144cc..0x145b4` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x145a0..0x14654` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x145a0..0x14680` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x145a4..0x14690` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x146b8..0x147d4` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x146b8..0x14804` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x149b8..0x14ca4` | `FMA_STREAM_OR_GDN` | 146 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x149b8..0x14cd4` | `FMA_STREAM_OR_GDN` | 158 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x14a90..0x14c34` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x14a90..0x14c48` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x14de0..0x14f8c` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x14f78..0x150b4` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14f78..0x150e0` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14f7c..0x150f0` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x15154..0x151bc` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x1515c..0x15214` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x154dc..0x158d8` | `FMA_STREAM_OR_GDN` | 193 | 0/0 | 4 (0) | 6 | **0.0** | 0/0 | 8 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(4/iter), QTR_ALU(8/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x15678..0x156b0` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15870..0x158bc` | `MEM_COPY_OR_NORM` | 15 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x158fc..0x15944` | `MEM_COPY_OR_NORM` | 16 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15aec..0x15ba8` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15aec..0x15bd4` | `MEM_COPY_OR_NORM` | 46 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15ce0..0x15d1c` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15f6c..0x161b8` | `MEM_COPY_OR_NORM` | 131 | 0/0 | 5 (0) | 6 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x1656c..0x166fc` | `LDS_STAGE` | 75 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x1656c..0x1672c` | `LDS_STAGE` | 84 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x16794..0x169a4` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x16794..0x169d8` | `FMA_STREAM_OR_GDN` | 115 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x16ff4..0x17184` | `LDS_STAGE` | 75 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x16ff4..0x171b4` | `LDS_STAGE` | 84 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x172f8..0x17468` | `MEM_COPY_OR_NORM` | 75 | 0/1 | 1 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x172f8..0x174a8` | `MEM_COPY_OR_NORM` | 91 | 0/1 | 1 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17360..0x17398` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x173dc..0x17414` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17498..0x178d0` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x17550..0x176fc` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x176e8..0x17824` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x176e8..0x17850` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x176ec..0x17860` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x178c4..0x1792c` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x178cc..0x17984` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17e90..0x17f7c` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17e90..0x18094` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x17ed0..0x17efc` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x18068..0x18298` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x18068..0x182ac` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x183e4..0x1869c` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x183e4..0x186d4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x184a4..0x186e0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gqa_verify_straight` | `0x1895c..0x18d0c` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x1895c..0x18d20` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x18a20..0x18c8c` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x18a20..0x18ca0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x18d10..0x18fbc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x18dbc..0x18ea4` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x18e90..0x18f44` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x18e90..0x18f70` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x18e94..0x18f80` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x18fa8..0x190c4` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x18fa8..0x190f4` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xa3a8..0xa494` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xa3a8..0xa5ac` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xa3e8..0xa414` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xa580..0xa7b0` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_head_verify_straight` | `0xa580..0xa7c4` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_head_verify_straight` | `0xa8f4..0xabac` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_head_verify_straight` | `0xa8f4..0xabe4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_head_verify_straight` | `0xa9b4..0xabf0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_head_verify_straight` | `0xaea4..0xb23c` | `FMA_STREAM_OR_GDN` | 175 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(1) |
| `vj_vm_head_verify_straight` | `0xaf60..0xb1cc` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_head_verify_straight` | `0xaf60..0xb1e0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_head_verify_straight` | `0xb340..0xb768` | `WEIGHT_STREAM_DOT4` | 217 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xb340..0xb770` | `WEIGHT_STREAM_DOT4` | 219 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xb374..0xb620` | `WEIGHT_STREAM_DOT4` | 138 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb420..0xb508` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xb4f4..0xb5a8` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb4f4..0xb5d4` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb4f8..0xb5e4` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb608..0xb740` | `FMA_STREAM_OR_GDN` | 63 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xb608..0xb758` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xb9fc..0xba3c` | `MEM_COPY_OR_NORM` | 12 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xba70..0xbab0` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbba4..0xbe30` | `WEIGHT_STREAM_DOT4` | 119 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbba4..0xbe3c` | `WEIGHT_STREAM_DOT4` | 122 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbbb8..0xbdf0` | `WEIGHT_STREAM_DOT4` | 102 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbbbc..0xbdd0` | `WEIGHT_STREAM_DOT4` | 95 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbbd0..0xbdb4` | `WEIGHT_STREAM_DOT4` | 84 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbc20..0xbd5c` | `WEIGHT_STREAM_DOT4` | 49 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc098..0xc17c` | `MEM_COPY_OR_NORM` | 51 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc098..0xc188` | `MEM_COPY_OR_NORM` | 54 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc09c..0xc144` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc0b0..0xc138` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc0b4..0xc120` | `MEM_COPY_OR_NORM` | 24 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc0c8..0xc100` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcc18..0xcca8` | `MEM_COPY_OR_NORM` | 29 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 3 | OK |
| `vj_vm_head_verify_straight` | `0xccd4..0xcd64` | `MEM_COPY_OR_NORM` | 28 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_head_verify_straight` | `0xce2c..0xd0b4` | `WEIGHT_STREAM_DOT4` | 131 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xcea8..0xcf94` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcf80..0xd034` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xcf80..0xd060` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xcf84..0xd070` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xd084..0xd244` | `LDS_STAGE` | 102 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd094..0xd24c` | `LDS_STAGE` | 100 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd094..0xd280` | `LDS_STAGE` | 112 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd09c..0xd154` | `LDS_STAGE` | 40 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd09c..0xd188` | `LDS_STAGE` | 52 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd0a8..0xd134` | `LDS_STAGE` | 29 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd48c..0xd508` | `MEM_COPY_OR_NORM` | 26 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd48c..0xd518` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd7dc..0xd8bc` | `LDS_STAGE` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd7e8..0xd8d8` | `LDS_STAGE` | 53 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd7fc..0xd8dc` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x4cc0..0x4e64` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x4cc0..0x4e78` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x4f50..0x50ec` | `MEM_COPY_OR_NORM` | 74 | 2/0 | 2 (2) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x50d4..0x51e0` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x50d4..0x522c` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x50dc..0x5248` | `WEIGHT_STREAM_DOT4` | 73 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x526c..0x546c` | `LDS_STAGE` | 97 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x526c..0x54f8` | `LDS_STAGE` | 122 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x55e0..0x586c` | `LDS_STAGE` | 134 | 1/1 | 0 (0) | 2 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x55e0..0x5918` | `FMA_STREAM_OR_GDN` | 164 | 1/1 | 0 (0) | 2 | **1.0** | 0/0 | 2 | LOW_MLP(x4/wait=1.0), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_moe_tp_verify_straight` | `0x5640..0x5688` | `MEM_COPY_OR_NORM` | 16 | 1/0 | 0 (0) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5678..0x56d0` | `MEM_COPY_OR_NORM` | 22 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5678..0x56fc` | `MEM_COPY_OR_NORM` | 33 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x567c..0x570c` | `MEM_COPY_OR_NORM` | 36 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5b04..0x5bcc` | `MEM_COPY_OR_NORM` | 39 | 1/0 | 0 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5b04..0x5c7c` | `FMA_STREAM_OR_GDN` | 81 | 1/2 | 0 (0) | 4 | **0.8** | 0/0 | 0 | LOW_MLP(x4/wait=0.8) |
| `vj_vm_moe_tp_verify_straight` | `0x5bbc..0x5c30` | `FMA_STREAM_OR_GDN` | 28 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5bbc..0x5c5c` | `FMA_STREAM_OR_GDN` | 39 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5bd0..0x5c78` | `FMA_STREAM_OR_GDN` | 41 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5cc8..0x5d14` | `MEM_COPY_OR_NORM` | 16 | 1/0 | 0 (0) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5cc8..0x5da8` | `MEM_COPY_OR_NORM` | 52 | 1/1 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d04..0x5d5c` | `MEM_COPY_OR_NORM` | 22 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d04..0x5d88` | `MEM_COPY_OR_NORM` | 33 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d18..0x5da4` | `MEM_COPY_OR_NORM` | 35 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a80..0x6b70` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a80..0x6b7c` | `LDS_STAGE` | 53 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a88..0x6b44` | `LDS_STAGE` | 41 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6aa4..0x6bc4` | `LDS_STAGE` | 57 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6dbc..0x701c` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(4/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x6dbc..0x7074` | `FMA_STREAM_OR_GDN` | 131 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(4/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x71bc..0x73c4` | `FMA_STREAM_OR_GDN` | 94 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x71bc..0x73e4` | `FMA_STREAM_OR_GDN` | 101 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x787c..0x799c` | `MEM_COPY_OR_NORM` | 62 | 4/0 | 4 (4) | 3 | **1.3** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x787c..0x7c5c` | `WEIGHT_STREAM_DOT8` | 202 | 4/2 | 6 (4) | 9 | **0.7** | 0/16 | 0 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(4/iter), NARROW_LOADS(6/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x798c..0x7bec` | `WEIGHT_STREAM_DOT8` | 117 | 0/2 | 2 (0) | 6 | **0.3** | 0/16 | 0 | LOW_MLP(x4/wait=0.3), NARROW_LOADS(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x79a0..0x7c58` | `WEIGHT_STREAM_DOT8` | 139 | 0/2 | 2 (0) | 6 | **0.3** | 0/16 | 0 | LOW_MLP(x4/wait=0.3), NARROW_LOADS(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7c74..0x7d5c` | `LDS_STAGE` | 45 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x7c74..0x7dd8` | `LDS_STAGE` | 67 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x7e80..0x80cc` | `WEIGHT_STREAM_DOT8` | 108 | 4/0 | 4 (4) | 1 | **4.0** | 0/16 | 0 | USHORT_SCALES(4/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7e80..0x8144` | `WEIGHT_STREAM_DOT8` | 129 | 4/0 | 4 (4) | 1 | **4.0** | 0/16 | 2 | USHORT_SCALES(4/iter), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8598..0x8808` | `LDS_STAGE` | 115 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8d10..0x8fc4` | `LDS_STAGE` | 135 | 0/2 | 3 (0) | 4 | **0.5** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8d10..0x905c` | `LDS_STAGE` | 167 | 0/2 | 3 (0) | 5 | **0.4** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8d88..0x8dec` | `MEM_COPY_OR_NORM` | 17 | 0/1 | 1 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8e44..0x8e7c` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8ebc..0x8ef4` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x91cc..0x9248` | `MEM_COPY_OR_NORM` | 28 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x922c..0x9420` | `WEIGHT_STREAM_DOT8` | 107 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x922c..0x9430` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x94cc..0x9524` | `MEM_COPY_OR_NORM` | 19 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x94cc..0x9690` | `WEIGHT_STREAM_DOT4` | 89 | 1/0 | 1 (1) | 1 | **1.0** | 4/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9518..0x9648` | `WEIGHT_STREAM_DOT4` | 56 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9518..0x9674` | `WEIGHT_STREAM_DOT4` | 67 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9528..0x968c` | `WEIGHT_STREAM_DOT4` | 69 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9564..0x95f8` | `WEIGHT_STREAM_DOT4` | 23 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x96f8..0x97a8` | `LDS_STAGE` | 39 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x970c..0x97ec` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x19240..0x1945c` | `FMA_STREAM_OR_GDN` | 103 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19240..0x194ac` | `FMA_STREAM_OR_GDN` | 117 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19618..0x1989c` | `WEIGHT_STREAM_DOT4` | 136 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19678..0x196e4` | `MEM_COPY_OR_NORM` | 23 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 1 | OK |
| `vj_vm_ple_verify_straight` | `0x19678..0x19868` | `WEIGHT_STREAM_DOT4` | 100 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x196d8..0x19820` | `WEIGHT_STREAM_DOT4` | 63 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x196d8..0x1984c` | `WEIGHT_STREAM_DOT4` | 74 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x196e8..0x19864` | `WEIGHT_STREAM_DOT4` | 76 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19708..0x197bc` | `WEIGHT_STREAM_DOT4` | 28 | 0/1 | 0 (0) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0) |
| `vj_vm_ple_verify_straight` | `0x19a30..0x19cb0` | `WEIGHT_STREAM_DOT4` | 135 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19a90..0x19b00` | `MEM_COPY_OR_NORM` | 24 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 1 | OK |
| `vj_vm_ple_verify_straight` | `0x19a90..0x19c7c` | `WEIGHT_STREAM_DOT4` | 99 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19af4..0x19c34` | `WEIGHT_STREAM_DOT4` | 61 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19af4..0x19c60` | `WEIGHT_STREAM_DOT4` | 72 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19b04..0x19c78` | `WEIGHT_STREAM_DOT4` | 74 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19b20..0x19bd4` | `WEIGHT_STREAM_DOT4` | 28 | 0/1 | 0 (0) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0) |
| `vj_vm_ple_verify_straight` | `0x19fbc..0x1a060` | `MEM_COPY_OR_NORM` | 33 | 0/0 | 4 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a43c..0x1a498` | `MEM_COPY_OR_NORM` | 17 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a5b4..0x1a634` | `MEM_COPY_OR_NORM` | 27 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a814..0x1aab4` | `FMA_STREAM_OR_GDN` | 144 | 0/0 | 8 (0) | 5 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(8/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1a814..0x1aae0` | `FMA_STREAM_OR_GDN` | 155 | 0/0 | 8 (0) | 5 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(8/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1a814..0x1ab14` | `FMA_STREAM_OR_GDN` | 166 | 0/0 | 9 (0) | 6 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(9/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1a950..0x1a990` | `MEM_COPY_OR_NORM` | 15 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a9b8..0x1a9f0` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1aae4..0x1ab10` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |

## 2B. Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (Every `tile_flag_sync`)
| # | Barrier After Phase | Barrier Wait ms | Phase Total ms | Net Compute ms | Imbalance % | Net GB/s | Diagnosis |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p1_rtr_sh` | **0.534** | 0.814 | 0.280 | **65.6%** | 352 | `WG_IMBALANCE_SEVERE` |
| 2 | `gdn.delta_gnorm` | **0.262** | 0.594 | 0.332 | **44.2%** | 119 | `WG_IMBALANCE_SEVERE` |
| 3 | `moe.p23_topk_gu` | **0.122** | 2.020 | 1.898 | **6.0%** | 98 | `BARRIER_FIXED_TAX` |
| 4 | `moe.p4_down` | **0.067** | 0.790 | 0.723 | **8.4%** | 139 | `BARRIER_FIXED_TAX` |
| 5 | `gdn.hc_attn_norm` | **0.066** | 0.203 | 0.137 | **32.6%** | 36 | `WAVE_TAIL_OR_SKEW` |
| 6 | `gdn.qkvz_conv_ba` | **0.056** | 0.924 | 0.868 | **6.0%** | 154 | `BARRIER_FIXED_TAX` |
| 7 | `gdn.hc_ffn_norm` | **0.041** | 0.211 | 0.170 | **19.4%** | 29 | `WAVE_TAIL_OR_SKEW` |
| 8 | `gdn.ssm_out` | **0.040** | 0.357 | 0.317 | **11.1%** | 140 | `BARRIER_FIXED_TAX` |
| 9 | `gdn.hc_attn_down` | **0.028** | 0.304 | 0.276 | **9.2%** | 130 | `BARRIER_FIXED_TAX` |
| 10 | `gdn.hc_attn_up` | **0.028** | 0.379 | 0.351 | **7.5%** | 101 | `BARRIER_FIXED_TAX` |
| 11 | `gdn.hc_ffn_down` | **0.027** | 0.265 | 0.238 | **10.2%** | 151 | `BARRIER_FIXED_TAX` |
| 12 | `head.lm_gemv` | **0.027** | 0.159 | 0.131 | **17.3%** | 754 | `BARRIER_FIXED_TAX` |
| 13 | `gqa.qknorm_kv` | **0.022** | 0.156 | 0.134 | **14.2%** | 2 | `BARRIER_FIXED_TAX` |
| 14 | `gqa.qkv` | **0.020** | 0.292 | 0.272 | **6.9%** | 130 | `BARRIER_FIXED_TAX` |
| 15 | `gqa.hc_attn_norm` | **0.013** | 0.086 | 0.072 | **15.5%** | 23 | `BARRIER_FIXED_TAX` |
| 16 | `gqa.hc_ffn_norm` | **0.013** | 0.091 | 0.078 | **14.7%** | 21 | `BARRIER_FIXED_TAX` |
| 17 | `gqa.o_proj` | **0.012** | 0.149 | 0.137 | **7.9%** | 108 | `BARRIER_FIXED_TAX` |
| 18 | `gqa.hc_attn_down` | **0.009** | 0.095 | 0.086 | **9.6%** | 139 | `BARRIER_FIXED_TAX` |
| 19 | `gqa.hc_attn_up` | **0.009** | 0.158 | 0.149 | **5.7%** | 79 | `BARRIER_FIXED_TAX` |
| 20 | `gqa.hc_ffn_down` | **0.009** | 0.089 | 0.080 | **10.2%** | 149 | `BARRIER_FIXED_TAX` |
| 21 | `gqa.flash_gnorm` | **0.007** | 0.350 | 0.344 | **1.9%** | 4 | `BARRIER_FIXED_TAX` |
| 22 | `head.hc_up` | **0.006** | 0.038 | 0.032 | **16.8%** | 37 | `BARRIER_FIXED_TAX` |
| 23 | `head.hc_norm` | **0.001** | 0.008 | 0.006 | **16.7%** | 25 | `BARRIER_FIXED_TAX` |
| 24 | `head.hc_down` | **0.001** | 0.009 | 0.008 | **10.8%** | 144 | `BARRIER_FIXED_TAX` |

## 3. Recursive Bottleneck Findings (49 of 49 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.16 ms`):** All 3 GPUs redundantly compute 304.5 MB (3.24 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.80 ms`):** 2.02 ms vs 0.22 ms roofline (92 GB/s = 11.0% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (59 stalls), x4_nt=15, x4_cached=9, narrow_loads=26 (ushort=12).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`1.36 ms`):** Measured 1.36 ms/step (13.2% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.52, GQA=0.12, MoE=0.69, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-04` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.03 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.7 mean (min=8, p95=16, max=16 at L0), multiplying MoE HBM2 traffic by 1.58x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-05` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.77 ms`):** Measured 0.77 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.39 ms total AR+HcPost; remaining 0.62 ms is push+reduce+HcPost). Breakdown: GDN=0.25, GQA=0.08, MoE=0.44 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-06` [HIGH] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.77 ms`):** 0.92 ms vs 0.16 ms roofline (144 GB/s = 17.2% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [HIGH] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.70 ms`):** 0.81 ms vs 0.12 ms roofline (121 GB/s = 14.4% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (59 stalls), x4_nt=15, x4_cached=9, narrow_loads=26 (ushort=12).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [HIGH] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.67 ms`):** 0.79 ms vs 0.12 ms roofline (127 GB/s = 15.1% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (59 stalls), x4_nt=15, x4_cached=9, narrow_loads=26 (ushort=12).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-09` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.58 ms`):** Host/serial phase `host.mtp_draft` takes 0.58 ms/step (5.0% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-10` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.55 ms`):** 0.59 ms vs 0.05 ms roofline (66 GB/s = 7.9% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-11` [CRITICAL] `WG_IMBALANCE_BARRIER` on `moe.p1_rtr_sh` (~`0.53 ms`):** 0.534 ms of 0.814 ms (65.6%) spent spinning in tile_flag_sync; net compute is only 0.280 ms (352 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-12` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24060 / 24576 B L1I (516 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-13` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.45 ms`):** ISA has 12 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 26 total narrow loads competing in VMEM queue with dwordx4 weight streams.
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
- **`BN-17` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_moe_tp_verify_straight` (~`0.40 ms`):** `vj_vm_moe_tp_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4097, lds_ops=217, swappc_calls=8.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-18` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_ple_verify_straight` (~`0.40 ms`):** `vj_vm_ple_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=1324, lds_ops=37, swappc_calls=3.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_ple_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-19` [MEDIUM] `AQL_DISPATCH_BUBBLE` on `sys.aql_gaps` (~`0.37 ms`):** Measured 0.37 ms/step across 80 consecutive AQL inter-dispatch gaps (4.65 us/gap).
  - *Where:* `core/vm_engine.cpp:verify_batch(81 AQL dispatches)`
  - *Surgery:* Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).
- **`BN-20` [HIGH] `TILE_ATOMIC_FENCE` on `moe.p23_topk_gu` (~`0.36 ms`):** vj_vm_moe_tp_verify_straight emits 3 global_atomic ops and 2 L1D flushes; split_k>1 round-trips intermediate FP32 activations through d->efq + __threadfence() + atomic_add on every tile.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 3 split_k)`
  - *Surgery:* Fuse Gate+Up -> SiLU -> Sub4 inside a single WG per 32-row block (split_k=1) or split Phase 3 into its own <=48 VGPR kernel with 1-row/wave.
- **`BN-21` [MEDIUM] `RANK_STRAGGLER_SKEW` on `moe.p5_ar_hcpost` (~`0.34 ms`):** GPU 0 (0.77 ms) lags GPU 2 (0.43 ms) by 0.35 ms on `moe.p5_ar_hcpost` (per-rank ms: [0.77, 0.66, 0.43]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-22` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.34 ms`):** 0.38 ms vs 0.04 ms roofline (93 GB/s = 11.1% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-23` [HIGH] `HBM2_MLP_STARVED` on `gdn.ssm_out` (~`0.30 ms`):** 0.36 ms vs 0.05 ms roofline (124 GB/s = 14.7% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-24` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_up` (~`0.29 ms`):** 0.34 ms vs 0.04 ms roofline (106 GB/s = 12.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-25` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_down` (~`0.26 ms`):** 0.30 ms vs 0.04 ms roofline (118 GB/s = 14.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-26` [CRITICAL] `WG_IMBALANCE_BARRIER` on `gdn.delta_gnorm` (~`0.26 ms`):** 0.262 ms of 0.594 ms (44.2%) spent spinning in tile_flag_sync; net compute is only 0.332 ms (119 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-27` [HIGH] `HBM2_MLP_STARVED` on `gqa.qkv` (~`0.25 ms`):** 0.29 ms vs 0.04 ms roofline (121 GB/s = 14.4% HBM2). ISA (vj_vm_gqa_verify_straight): avg VMEM burst=1.7 loads before vmcnt(0) (53 stalls), x4_nt=6, x4_cached=11, narrow_loads=42 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-28` [MEDIUM] `HOST_SERIAL_TAX` on `host.other` (~`0.24 ms`):** Host/serial phase `host.other` takes 0.24 ms/step (2.1% of wall step).
  - *Where:* `core/vm_engine.cpp:generate(loop+cascade+detok)`
  - *Surgery:* Audit generate() loop: vector allocations in verify_batch (rows_x/rows_hc/bar_host/all_prows allocated fresh every step!).
- **`BN-29` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_down` (~`0.22 ms`):** 0.27 ms vs 0.04 ms roofline (136 GB/s = 16.1% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-30` [HIGH] `NARROW_SCALE_LOADS` on `gdn.qkvz_conv_ba` (~`0.19 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-31` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p23_topk_gu` (~`0.18 ms`):** ISA contains 64 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-32` [HIGH] `NARROW_SCALE_LOADS` on `moe.p1_rtr_sh` (~`0.17 ms`):** ISA has 12 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 26 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-33` [HIGH] `NARROW_SCALE_LOADS` on `moe.p4_down` (~`0.17 ms`):** ISA has 12 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 26 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-34` [MEDIUM] `HOST_SERIAL_TAX` on `host.emb_ple` (~`0.15 ms`):** Host/serial phase `host.emb_ple` takes 0.15 ms/step (1.3% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(emb+PLE)`
  - *Surgery:* Keep embedding + PLE rows pinned in GPU VRAM (or prefetch next likely MTP token rows on CPU while GPU runs verify).
- **`BN-35` [MEDIUM] `RANK_STRAGGLER_SKEW` on `moe.p23_topk_gu` (~`0.15 ms`):** GPU 2 (2.02 ms) lags GPU 0 (1.87 ms) by 0.15 ms on `moe.p23_topk_gu` (per-rank ms: [1.87, 1.92, 2.02]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-36` [MEDIUM] `HOST_SERIAL_TAX` on `host.upload` (~`0.14 ms`):** Host/serial phase `host.upload` takes 0.14 ms/step (1.2% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(H2D upload)`
  - *Surgery:* Coalesce x/hc/pe/ar_host into a single pinned H2D upload (currently 4 separate uploads x 3 ranks = 12 PCIe H2D calls/step).
- **`BN-37` [HIGH] `NARROW_SCALE_LOADS` on `gdn.delta_gnorm` (~`0.14 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-38` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_up` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-39` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.qkvz_conv_ba` (~`0.08 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-40` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p5_ar_hcpost` (~`0.08 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-41` [HIGH] `NARROW_SCALE_LOADS` on `gdn.ssm_out` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-42` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_up` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-43` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p1_rtr_sh` (~`0.07 ms`):** ISA contains 64 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-44` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p4_down` (~`0.07 ms`):** ISA contains 64 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-45` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_down` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-46` [HIGH] `NARROW_SCALE_LOADS` on `gqa.qkv` (~`0.06 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 42 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-47` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_down` (~`0.06 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-48` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.delta_gnorm` (~`0.06 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-49` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.ar_hcpost` (~`0.05 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.

## 4. Measured Sub-Phase Table (All Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 2.02 | 0.22 | **1.80** | 186.6 | 92 | 11.0% | VGPR63, LOW_HBM_EFF |
| 2 | `gdn.qkvz_conv_ba` | 0.92 | 0.16 | **0.77** | 133.4 | 144 | 17.2% | VGPR63, LOW_HBM_EFF |
| 3 | `moe.p5_ar_hcpost` | 0.77 | 0.01 | **0.76** | 5.9 | 8 | 0.9% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 4 | `moe.p1_rtr_sh` | 0.81 | 0.12 | **0.70** | 98.6 | 121 | 14.4% | REPLICATED_3X, WG_IMBALANCE(66%_bar), VGPR63, LOW_HBM_EFF |
| 5 | `moe.p4_down` | 0.79 | 0.12 | **0.67** | 100.6 | 127 | 15.1% | VGPR63, LOW_HBM_EFF |
| 6 | `host.mtp_draft` | 0.58 | 0.00 | **0.58** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 7 | `gdn.delta_gnorm` | 0.59 | 0.05 | **0.55** | 39.3 | 66 | 7.9% | WG_IMBALANCE(44%_bar), VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.47 | 0.01 | **0.46** | 4.4 | 10 | 1.1% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `sys.aql_gaps` | 0.37 | 0.00 | **0.37** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 10 | `gqa.flash_gnorm` | 0.35 | 0.00 | **0.35** | 1.3 | 4 | 0.4% | L1I_BOXED(516B), VGPR63 |
| 11 | `gdn.hc_attn_up` | 0.38 | 0.04 | **0.34** | 35.4 | 93 | 11.1% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 12 | `gdn.ssm_out` | 0.36 | 0.05 | **0.30** | 44.2 | 124 | 14.7% | VGPR63, LOW_HBM_EFF |
| 13 | `gdn.hc_ffn_up` | 0.34 | 0.04 | **0.29** | 35.4 | 106 | 12.6% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 14 | `gdn.hc_attn_down` | 0.30 | 0.04 | **0.26** | 35.9 | 118 | 14.0% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 15 | `gqa.qkv` | 0.29 | 0.04 | **0.25** | 35.4 | 121 | 14.4% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 16 | `host.other` | 0.24 | 0.00 | **0.24** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 17 | `gdn.hc_ffn_down` | 0.27 | 0.04 | **0.22** | 35.9 | 136 | 16.1% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 18 | `gdn.hc_ffn_norm` | 0.21 | 0.01 | **0.20** | 4.9 | 23 | 2.8% | REPLICATED_3X, RANK2_SKEW, VGPR63 |
| 19 | `gdn.hc_attn_norm` | 0.20 | 0.01 | **0.20** | 4.9 | 24 | 2.9% | REPLICATED_3X, VGPR63 |
| 20 | `gqa.qknorm_kv` | 0.16 | 0.00 | **0.16** | 0.2 | 2 | 0.2% | L1I_BOXED(516B), VGPR63 |
| 21 | `gqa.ar_hcpost` | 0.15 | 0.00 | **0.15** | 1.5 | 10 | 1.1% | PCIE_BAR0, RANK2_SKEW, L1I_BOXED(516B), VGPR63 |
| 22 | `host.emb_ple` | 0.15 | 0.00 | **0.15** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 23 | `gqa.hc_attn_up` | 0.16 | 0.01 | **0.14** | 11.8 | 75 | 8.9% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 24 | `gqa.hc_ffn_up` | 0.15 | 0.01 | **0.14** | 11.8 | 77 | 9.1% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 25 | `host.upload` | 0.14 | 0.00 | **0.14** | 0.0 | 0 | 0.0% | HOST_H2D |
| 26 | `gqa.o_proj` | 0.15 | 0.02 | **0.13** | 14.8 | 99 | 11.8% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 27 | `gqa.hc_ffn_norm` | 0.09 | 0.00 | **0.09** | 1.6 | 18 | 2.1% | REPLICATED_3X, L1I_BOXED(516B), VGPR63 |
| 28 | `gqa.hc_attn_norm` | 0.09 | 0.00 | **0.08** | 1.6 | 19 | 2.3% | REPLICATED_3X, RANK1_SKEW, L1I_BOXED(516B), VGPR63 |
| 29 | `gqa.hc_attn_down` | 0.10 | 0.01 | **0.08** | 12.0 | 126 | 15.0% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 30 | `gqa.hc_ffn_down` | 0.09 | 0.01 | **0.07** | 12.0 | 134 | 15.9% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 31 | `host.download` | 0.05 | 0.00 | **0.05** | 0.0 | 0 | 0.0% | HOST_D2H |
| 32 | `head.lm_gemv` | 0.16 | 0.12 | **0.04** | 99.0 | 624 | 74.2% | VGPR63 |
| 33 | `head.hc_up` | 0.04 | 0.00 | **0.04** | 1.2 | 31 | 3.7% | REPLICATED_3X, VGPR63 |
| 34 | `sys.l0_bytecode` | 0.02 | 0.00 | **0.02** | 0.0 | 0 | 0.0% | BYTECODE_L0 |
| 35 | `head.hc_norm` | 0.01 | 0.00 | **0.01** | 0.2 | 21 | 2.5% | REPLICATED_3X, VGPR63 |
| 36 | `head.hc_down` | 0.01 | 0.00 | **0.01** | 1.2 | 129 | 15.3% | REPLICATED_3X, VGPR63 |
| 37 | `head.argmax` | 0.01 | 0.00 | **0.01** | 0.0 | 1 | 0.1% | VGPR63 |
| 38 | `host.rollback` | 0.00 | 0.00 | **0.00** | 0.0 | 0 | 0.0% | LUMOTREE_ROLLBACK |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`10.30 ms` (GDN=`3.86`, GQA=`1.71`, MoE=`4.15`, Head=`0.22`, AQL=`0.35`) | bar_wait=`1.33 ms`, pcie_wait=`0.77 ms`
- **GPU 1:** span=`10.27 ms` (GDN=`3.85`, GQA=`1.72`, MoE=`4.12`, Head=`0.21`, AQL=`0.34`) | bar_wait=`1.32 ms`, pcie_wait=`0.48 ms`
- **GPU 2:** span=`10.28 ms` (GDN=`3.90`, GQA=`1.72`, MoE=`4.04`, Head=`0.22`, AQL=`0.37`) | bar_wait=`1.36 ms`, pcie_wait=`0.28 ms`
- `card0`: power=`41.0 W`, TMem=`41.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`41.0 W`, TMem=`42.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`37.0 W`, TMem=`43.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`

## 6. Per-Layer MoE Unique Experts `U` (Layers 0..39)
`L0:14.7, L1:12.6, L2:13.2, L3:12.2, L4:12.8, L5:12.8, L6:11.6, L7:11.9, L8:12.7, L9:13.3, L10:12.7, L11:12.8, L12:13.3, L13:13.3, L14:13.4, L15:12.2, L16:12.6, L17:12.8, L18:13.5, L19:10.7, L20:11.6, L21:12.0, L22:12.8, L23:12.6, L24:11.6, L25:12.1, L26:13.2, L27:11.7, L28:11.9, L29:11.8, L30:11.9, L31:12.4, L32:12.5, L33:13.2, L34:13, L35:13.3, L36:13.4, L37:12.3, L38:13.2, L39:14.2`
