# VegaJet Decode X-Ray v3 Deep Recursive Ledger (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `169.30 tok/s` (`64` toks in `378.0 ms`, `mean_accept=0.94`, `1.94 tok/step`)
- **Wall Step (`11.30 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`8.23 ms`** (`72.8%`) vs HBM2 Roofline **`1.16 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`0.87 ms`** (`7.7%`) — GDN=0.50, GQA=0.11, MoE=0.24, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.65 ms`** (`5.8%`) — GDN=0.20, GQA=0.08, MoE=0.38
  - GPU AQL Inter-Dispatch Gaps (80 gaps): **`0.31 ms`** (`2.7%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.02 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.22 ms`** (`10.8%`) — MTP=0.59, Emb=0.16, Up=0.15, Dl=0.06, Rb=0.00, Other=0.26
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `972.8 MB/step` → floor `1.16 ms` vs GPU `10.08 ms` = **`96.5 GB/s` (`11.5%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.17 ms`** (`304.5 MB`) | **MoE Unique Experts (40 layers):** mean=`12.72`, min=`8`, p95=`16`, max=`16` (L0)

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
| `vj_vm_moe_tp_verify_straight` | 21428 (3148) | 4291 | 13 | 9 | 24 (10) | 56 | **1.6** (max 7) | 48 | 69 | 2 | 1 |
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
| `vj_vm_gdn_verify_straight` | `0xdf94..0xe080` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xdf94..0xe198` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xdfd4..0xe000` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xe16c..0xe394` | `FMA_STREAM_OR_GDN` | 108 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xe16c..0xe3a8` | `FMA_STREAM_OR_GDN` | 111 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xe4d8..0xe790` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0xe4d8..0xe7c8` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0xe598..0xe7d4` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gdn_verify_straight` | `0xea50..0xee00` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xea50..0xee14` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xeb14..0xed80` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0xeb14..0xed94` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0xee04..0xf0b0` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xeeb0..0xef98` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xef84..0xf038` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xef84..0xf064` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xef88..0xf074` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf09c..0xf1b8` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf09c..0xf1e8` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf39c..0xf688` | `FMA_STREAM_OR_GDN` | 146 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xf39c..0xf6c0` | `FMA_STREAM_OR_GDN` | 159 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xf474..0xf618` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xf474..0xf62c` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xf7a8..0xf97c` | `MEM_COPY_OR_NORM` | 85 | 2/0 | 2 (2) | 2 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xf968..0xfaa4` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf968..0xfad0` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf96c..0xfae0` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xfb44..0xfbac` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xfb4c..0xfc04` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xfe5c..0xff5c` | `FMA_STREAM_OR_GDN` | 52 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfe5c..0xff88` | `FMA_STREAM_OR_GDN` | 63 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfe5c..0xff94` | `FMA_STREAM_OR_GDN` | 66 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xffe8..0x10164` | `FMA_STREAM_OR_GDN` | 85 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xffe8..0x10184` | `FMA_STREAM_OR_GDN` | 93 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xffe8..0x101b0` | `FMA_STREAM_OR_GDN` | 103 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x1049c..0x10678` | `FMA_STREAM_OR_GDN` | 92 | 0/1 | 1 (0) | 4 | **0.2** | 0/0 | 1 | LOW_MLP(x4/wait=0.2), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x10a24..0x10b50` | `LDS_STAGE` | 61 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10a24..0x10b64` | `LDS_STAGE` | 66 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10a3c..0x10b54` | `LDS_STAGE` | 58 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10a3c..0x10b68` | `LDS_STAGE` | 63 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11744..0x118c0` | `MEM_COPY_OR_NORM` | 78 | 0/1 | 1 (0) | 6 | **0.2** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11744..0x11900` | `MEM_COPY_OR_NORM` | 94 | 0/1 | 1 (0) | 6 | **0.2** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x117b0..0x117e8` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11830..0x11868` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x118f0..0x11d50` | `WEIGHT_STREAM_DOT4` | 212 | 2/0 | 2 (2) | 2 | **1.0** | 16/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x119a8..0x11b7c` | `MEM_COPY_OR_NORM` | 85 | 2/0 | 2 (2) | 2 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11b68..0x11ca4` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x11b68..0x11cd0` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x11b6c..0x11ce0` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x11d44..0x11dac` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11d4c..0x11e04` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x123e0..0x124cc` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x123e0..0x125e4` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x12420..0x1244c` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x125b8..0x127e8` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x125b8..0x127fc` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x1292c..0x12be4` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x1292c..0x12c1c` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x129ec..0x12c28` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gdn_verify_straight` | `0x12ea4..0x13254` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x12ea4..0x13268` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x12f68..0x131d4` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0x12f68..0x131e8` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0x13258..0x13504` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0x13304..0x133ec` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x133d8..0x1348c` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x133d8..0x134b8` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x133dc..0x134c8` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x134f0..0x1360c` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x134f0..0x1363c` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x139a8..0x13a94` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x139a8..0x13bac` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x139e8..0x13a14` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x13b80..0x13db0` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x13b80..0x13dc4` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x13ef4..0x141ac` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x13ef4..0x141e4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x13fb4..0x141f0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gqa_verify_straight` | `0x1446c..0x1481c` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x1446c..0x14830` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x14530..0x1479c` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x14530..0x147b0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x14820..0x14acc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x148cc..0x149b4` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x149a0..0x14a54` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x149a0..0x14a80` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x149a4..0x14a90` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14ab8..0x14bd4` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x14ab8..0x14c04` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x14db8..0x150a4` | `FMA_STREAM_OR_GDN` | 146 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x14db8..0x150d4` | `FMA_STREAM_OR_GDN` | 158 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x14e90..0x15034` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x14e90..0x15048` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x151e0..0x153b4` | `MEM_COPY_OR_NORM` | 85 | 2/0 | 2 (2) | 2 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x153a0..0x154dc` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x153a0..0x15508` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x153a4..0x15518` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x1557c..0x155e4` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15584..0x1563c` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15904..0x15d00` | `FMA_STREAM_OR_GDN` | 193 | 0/0 | 4 (0) | 6 | **0.0** | 0/0 | 8 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(4/iter), QTR_ALU(8/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x15aa0..0x15ad8` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15c98..0x15ce4` | `MEM_COPY_OR_NORM` | 15 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15d24..0x15d6c` | `MEM_COPY_OR_NORM` | 16 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15f14..0x15fd0` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15f14..0x15ffc` | `MEM_COPY_OR_NORM` | 46 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x16108..0x16144` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x16394..0x165e0` | `MEM_COPY_OR_NORM` | 131 | 0/0 | 5 (0) | 6 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x16994..0x16b24` | `LDS_STAGE` | 75 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x16994..0x16b54` | `LDS_STAGE` | 84 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x16bbc..0x16dcc` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x16bbc..0x16e00` | `FMA_STREAM_OR_GDN` | 115 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x1741c..0x175ac` | `LDS_STAGE` | 75 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x1741c..0x175dc` | `LDS_STAGE` | 84 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x17720..0x17890` | `MEM_COPY_OR_NORM` | 75 | 0/1 | 1 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17720..0x178d0` | `MEM_COPY_OR_NORM` | 91 | 0/1 | 1 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17788..0x177c0` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17804..0x1783c` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x178c0..0x17d20` | `WEIGHT_STREAM_DOT4` | 212 | 2/0 | 2 (2) | 2 | **1.0** | 16/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x17978..0x17b4c` | `MEM_COPY_OR_NORM` | 85 | 2/0 | 2 (2) | 2 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17b38..0x17c74` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x17b38..0x17ca0` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x17b3c..0x17cb0` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x17d14..0x17d7c` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17d1c..0x17dd4` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x182e0..0x183cc` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x182e0..0x184e4` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x18320..0x1834c` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x184b8..0x186e8` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x184b8..0x186fc` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x18834..0x18aec` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x18834..0x18b24` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x188f4..0x18b30` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gqa_verify_straight` | `0x18dac..0x1915c` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x18dac..0x19170` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x18e70..0x190dc` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x18e70..0x190f0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x19160..0x1940c` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x1920c..0x192f4` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x192e0..0x19394` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x192e0..0x193c0` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x192e4..0x193d0` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x193f8..0x19514` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x193f8..0x19544` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xa6a8..0xa794` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xa6a8..0xa8ac` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xa6e8..0xa714` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xa880..0xaab0` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_head_verify_straight` | `0xa880..0xaac4` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_head_verify_straight` | `0xabf4..0xaeac` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_head_verify_straight` | `0xabf4..0xaee4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_head_verify_straight` | `0xacb4..0xaef0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_head_verify_straight` | `0xb1a4..0xb53c` | `FMA_STREAM_OR_GDN` | 175 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(1) |
| `vj_vm_head_verify_straight` | `0xb260..0xb4cc` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_head_verify_straight` | `0xb260..0xb4e0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_head_verify_straight` | `0xb640..0xba68` | `WEIGHT_STREAM_DOT4` | 217 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xb640..0xba70` | `WEIGHT_STREAM_DOT4` | 219 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xb674..0xb920` | `WEIGHT_STREAM_DOT4` | 138 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb720..0xb808` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xb7f4..0xb8a8` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb7f4..0xb8d4` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb7f8..0xb8e4` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb908..0xba40` | `FMA_STREAM_OR_GDN` | 63 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xb908..0xba58` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xbcfc..0xbd3c` | `MEM_COPY_OR_NORM` | 12 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbd70..0xbdb0` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbea4..0xc130` | `WEIGHT_STREAM_DOT4` | 119 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbea4..0xc13c` | `WEIGHT_STREAM_DOT4` | 122 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbeb8..0xc0f0` | `WEIGHT_STREAM_DOT4` | 102 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbebc..0xc0d0` | `WEIGHT_STREAM_DOT4` | 95 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbed0..0xc0b4` | `WEIGHT_STREAM_DOT4` | 84 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbf20..0xc05c` | `WEIGHT_STREAM_DOT4` | 49 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc398..0xc47c` | `MEM_COPY_OR_NORM` | 51 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc398..0xc488` | `MEM_COPY_OR_NORM` | 54 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc39c..0xc444` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc3b0..0xc438` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc3b4..0xc420` | `MEM_COPY_OR_NORM` | 24 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc3c8..0xc400` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcf18..0xcfa8` | `MEM_COPY_OR_NORM` | 29 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 3 | OK |
| `vj_vm_head_verify_straight` | `0xcfd4..0xd064` | `MEM_COPY_OR_NORM` | 28 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_head_verify_straight` | `0xd12c..0xd3b4` | `WEIGHT_STREAM_DOT4` | 131 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xd1a8..0xd294` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd280..0xd334` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xd280..0xd360` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xd284..0xd370` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xd384..0xd544` | `LDS_STAGE` | 102 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd394..0xd54c` | `LDS_STAGE` | 100 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd394..0xd580` | `LDS_STAGE` | 112 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd39c..0xd454` | `LDS_STAGE` | 40 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd39c..0xd488` | `LDS_STAGE` | 52 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd3a8..0xd434` | `LDS_STAGE` | 29 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd78c..0xd808` | `MEM_COPY_OR_NORM` | 26 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd78c..0xd818` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xdadc..0xdbbc` | `LDS_STAGE` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xdae8..0xdbd8` | `LDS_STAGE` | 53 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xdafc..0xdbdc` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x4d0c..0x4eb0` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x4d0c..0x4ec4` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x4f9c..0x5138` | `MEM_COPY_OR_NORM` | 74 | 2/0 | 2 (2) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5120..0x522c` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5120..0x5278` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5128..0x5294` | `WEIGHT_STREAM_DOT4` | 73 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x52b8..0x54b8` | `LDS_STAGE` | 97 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x52b8..0x5544` | `LDS_STAGE` | 122 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5620..0x58ac` | `LDS_STAGE` | 134 | 1/1 | 0 (0) | 2 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5620..0x5958` | `FMA_STREAM_OR_GDN` | 164 | 1/1 | 0 (0) | 2 | **1.0** | 0/0 | 2 | LOW_MLP(x4/wait=1.0), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_moe_tp_verify_straight` | `0x5680..0x56c8` | `MEM_COPY_OR_NORM` | 16 | 1/0 | 0 (0) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x56b8..0x5710` | `MEM_COPY_OR_NORM` | 22 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x56b8..0x573c` | `MEM_COPY_OR_NORM` | 33 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x56bc..0x574c` | `MEM_COPY_OR_NORM` | 36 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5b48..0x5c10` | `MEM_COPY_OR_NORM` | 39 | 1/0 | 0 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5b48..0x5cc0` | `FMA_STREAM_OR_GDN` | 81 | 1/2 | 0 (0) | 4 | **0.8** | 0/0 | 0 | LOW_MLP(x4/wait=0.8) |
| `vj_vm_moe_tp_verify_straight` | `0x5c00..0x5c74` | `FMA_STREAM_OR_GDN` | 28 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5c00..0x5ca0` | `FMA_STREAM_OR_GDN` | 39 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5c14..0x5cbc` | `FMA_STREAM_OR_GDN` | 41 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d0c..0x5d58` | `MEM_COPY_OR_NORM` | 16 | 1/0 | 0 (0) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d0c..0x5dec` | `MEM_COPY_OR_NORM` | 52 | 1/1 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d48..0x5da0` | `MEM_COPY_OR_NORM` | 22 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d48..0x5dcc` | `MEM_COPY_OR_NORM` | 33 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d5c..0x5de8` | `MEM_COPY_OR_NORM` | 35 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a30..0x6b20` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a30..0x6b2c` | `LDS_STAGE` | 53 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a38..0x6af4` | `LDS_STAGE` | 41 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a54..0x6b74` | `LDS_STAGE` | 57 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6d5c..0x6fbc` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(4/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x6d5c..0x7014` | `FMA_STREAM_OR_GDN` | 131 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(4/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x715c..0x7364` | `FMA_STREAM_OR_GDN` | 94 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x715c..0x7384` | `FMA_STREAM_OR_GDN` | 101 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7798..0x78b8` | `MEM_COPY_OR_NORM` | 62 | 4/0 | 4 (4) | 3 | **1.3** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x7798..0x7b78` | `WEIGHT_STREAM_DOT8` | 202 | 4/2 | 6 (4) | 9 | **0.7** | 0/16 | 0 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(4/iter), NARROW_LOADS(6/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x78a8..0x7b08` | `WEIGHT_STREAM_DOT8` | 117 | 0/2 | 2 (0) | 6 | **0.3** | 0/16 | 0 | LOW_MLP(x4/wait=0.3), NARROW_LOADS(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x78bc..0x7b74` | `WEIGHT_STREAM_DOT8` | 139 | 0/2 | 2 (0) | 6 | **0.3** | 0/16 | 0 | LOW_MLP(x4/wait=0.3), NARROW_LOADS(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7b98..0x7c8c` | `LDS_STAGE` | 47 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x7b98..0x7d18` | `LDS_STAGE` | 73 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x7b98..0x7d6c` | `LDS_STAGE` | 88 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 3 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x88c4..0x8b78` | `LDS_STAGE` | 135 | 0/2 | 3 (0) | 4 | **0.5** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x88c4..0x8c10` | `LDS_STAGE` | 167 | 0/2 | 3 (0) | 5 | **0.4** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x893c..0x89a0` | `MEM_COPY_OR_NORM` | 17 | 0/1 | 1 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x89f8..0x8a30` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8a70..0x8aa8` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8d8c..0x8e08` | `MEM_COPY_OR_NORM` | 28 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8dec..0x8fe0` | `WEIGHT_STREAM_DOT8` | 107 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8dec..0x8ff0` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x92d4..0x94d8` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x92d4..0x94e8` | `WEIGHT_STREAM_DOT8` | 115 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x951c..0x9720` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 0 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x951c..0x9730` | `WEIGHT_STREAM_DOT8` | 115 | 0/0 | 0 (0) | 0 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x97cc..0x9824` | `MEM_COPY_OR_NORM` | 19 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x97cc..0x9990` | `WEIGHT_STREAM_DOT4` | 89 | 1/0 | 1 (1) | 1 | **1.0** | 4/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9818..0x9948` | `WEIGHT_STREAM_DOT4` | 56 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9818..0x9974` | `WEIGHT_STREAM_DOT4` | 67 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9828..0x998c` | `WEIGHT_STREAM_DOT4` | 69 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9864..0x98f8` | `WEIGHT_STREAM_DOT4` | 23 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x99f4..0x9aa4` | `LDS_STAGE` | 39 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x9a08..0x9ae8` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x19740..0x1995c` | `FMA_STREAM_OR_GDN` | 103 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19740..0x199ac` | `FMA_STREAM_OR_GDN` | 117 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19b18..0x19d9c` | `WEIGHT_STREAM_DOT4` | 136 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19b78..0x19be4` | `MEM_COPY_OR_NORM` | 23 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 1 | OK |
| `vj_vm_ple_verify_straight` | `0x19b78..0x19d68` | `WEIGHT_STREAM_DOT4` | 100 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19bd8..0x19d20` | `WEIGHT_STREAM_DOT4` | 63 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19bd8..0x19d4c` | `WEIGHT_STREAM_DOT4` | 74 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19be8..0x19d64` | `WEIGHT_STREAM_DOT4` | 76 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19c08..0x19cbc` | `WEIGHT_STREAM_DOT4` | 28 | 0/1 | 0 (0) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0) |
| `vj_vm_ple_verify_straight` | `0x19f30..0x1a1b0` | `WEIGHT_STREAM_DOT4` | 135 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19f90..0x1a000` | `MEM_COPY_OR_NORM` | 24 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 1 | OK |
| `vj_vm_ple_verify_straight` | `0x19f90..0x1a17c` | `WEIGHT_STREAM_DOT4` | 99 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19ff4..0x1a134` | `WEIGHT_STREAM_DOT4` | 61 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19ff4..0x1a160` | `WEIGHT_STREAM_DOT4` | 72 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x1a004..0x1a178` | `WEIGHT_STREAM_DOT4` | 74 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x1a020..0x1a0d4` | `WEIGHT_STREAM_DOT4` | 28 | 0/1 | 0 (0) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0) |
| `vj_vm_ple_verify_straight` | `0x1a4bc..0x1a560` | `MEM_COPY_OR_NORM` | 33 | 0/0 | 4 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a93c..0x1a998` | `MEM_COPY_OR_NORM` | 17 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1aab4..0x1ab34` | `MEM_COPY_OR_NORM` | 27 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1ad14..0x1afb4` | `FMA_STREAM_OR_GDN` | 144 | 0/0 | 8 (0) | 5 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(8/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1ad14..0x1afe0` | `FMA_STREAM_OR_GDN` | 155 | 0/0 | 8 (0) | 5 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(8/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1ad14..0x1b014` | `FMA_STREAM_OR_GDN` | 166 | 0/0 | 9 (0) | 6 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(9/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1ae50..0x1ae90` | `MEM_COPY_OR_NORM` | 15 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1aeb8..0x1aef0` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1afe4..0x1b010` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |

## 2B. Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (Every `tile_flag_sync`)
| # | Barrier After Phase | Barrier Wait ms | Phase Total ms | Net Compute ms | Imbalance % | Net GB/s | Diagnosis |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 1 | `gdn.delta_gnorm` | **0.232** | 0.564 | 0.333 | **41.1%** | 118 | `WG_IMBALANCE_SEVERE` |
| 2 | `moe.p23_topk_gu` | **0.109** | 1.854 | 1.745 | **5.9%** | 108 | `BARRIER_FIXED_TAX` |
| 3 | `gdn.qkvz_conv_ba` | **0.076** | 0.901 | 0.824 | **8.5%** | 162 | `BARRIER_FIXED_TAX` |
| 4 | `moe.p1_rtr_sh` | **0.062** | 0.788 | 0.727 | **7.8%** | 136 | `BARRIER_FIXED_TAX` |
| 5 | `moe.p4_down` | **0.048** | 0.951 | 0.903 | **5.0%** | 112 | `BARRIER_FIXED_TAX` |
| 6 | `gdn.hc_attn_norm` | **0.047** | 0.212 | 0.165 | **22.0%** | 30 | `WAVE_TAIL_OR_SKEW` |
| 7 | `gdn.hc_ffn_norm` | **0.040** | 0.203 | 0.163 | **19.7%** | 30 | `WAVE_TAIL_OR_SKEW` |
| 8 | `gdn.hc_attn_up` | **0.037** | 0.327 | 0.290 | **11.3%** | 122 | `BARRIER_FIXED_TAX` |
| 9 | `gdn.hc_attn_down` | **0.029** | 0.293 | 0.264 | **10.1%** | 136 | `BARRIER_FIXED_TAX` |
| 10 | `gdn.hc_ffn_down` | **0.028** | 0.267 | 0.239 | **10.6%** | 150 | `BARRIER_FIXED_TAX` |
| 11 | `head.lm_gemv` | **0.028** | 0.159 | 0.132 | **17.3%** | 751 | `BARRIER_FIXED_TAX` |
| 12 | `gqa.qkv` | **0.025** | 0.290 | 0.265 | **8.6%** | 133 | `BARRIER_FIXED_TAX` |
| 13 | `gdn.ssm_out` | **0.024** | 0.329 | 0.304 | **7.4%** | 145 | `BARRIER_FIXED_TAX` |
| 14 | `gqa.hc_attn_norm` | **0.013** | 0.085 | 0.072 | **15.3%** | 23 | `BARRIER_FIXED_TAX` |
| 15 | `gqa.qknorm_kv` | **0.013** | 0.151 | 0.137 | **8.8%** | 2 | `BARRIER_FIXED_TAX` |
| 16 | `gqa.hc_ffn_norm` | **0.013** | 0.084 | 0.071 | **14.9%** | 23 | `BARRIER_FIXED_TAX` |
| 17 | `gqa.hc_attn_down` | **0.010** | 0.097 | 0.087 | **10.1%** | 138 | `BARRIER_FIXED_TAX` |
| 18 | `gqa.hc_attn_up` | **0.009** | 0.157 | 0.148 | **5.7%** | 80 | `BARRIER_FIXED_TAX` |
| 19 | `gqa.hc_ffn_down` | **0.009** | 0.090 | 0.081 | **10.1%** | 148 | `BARRIER_FIXED_TAX` |
| 20 | `gqa.flash_gnorm` | **0.007** | 0.362 | 0.355 | **1.9%** | 4 | `BARRIER_FIXED_TAX` |
| 21 | `gqa.o_proj` | **0.007** | 0.143 | 0.136 | **5.0%** | 108 | `BARRIER_FIXED_TAX` |
| 22 | `head.hc_up` | **0.006** | 0.038 | 0.032 | **16.4%** | 37 | `BARRIER_FIXED_TAX` |
| 23 | `head.hc_norm` | **0.001** | 0.009 | 0.008 | **14.3%** | 21 | `BARRIER_FIXED_TAX` |
| 24 | `head.hc_down` | **0.001** | 0.009 | 0.009 | **8.6%** | 141 | `BARRIER_FIXED_TAX` |

## 3. Recursive Bottleneck Findings (47 of 47 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.11 ms`):** All 3 GPUs redundantly compute 304.5 MB (3.17 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.63 ms`):** 1.85 ms vs 0.22 ms roofline (101 GB/s = 12.0% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (56 stalls), x4_nt=13, x4_cached=9, narrow_loads=24 (ushort=10).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.04 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.7 mean (min=8, p95=16, max=16 at L0), multiplying MoE HBM2 traffic by 1.59x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-04` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`0.87 ms`):** Measured 0.87 ms/step (8.6% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.50, GQA=0.11, MoE=0.24, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-05` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.83 ms`):** 0.95 ms vs 0.12 ms roofline (106 GB/s = 12.6% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (56 stalls), x4_nt=13, x4_cached=9, narrow_loads=24 (ushort=10).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-06` [HIGH] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.74 ms`):** 0.90 ms vs 0.16 ms roofline (148 GB/s = 17.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.9 loads before vmcnt(0) (55 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [HIGH] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.67 ms`):** 0.79 ms vs 0.12 ms roofline (125 GB/s = 14.9% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (56 stalls), x4_nt=13, x4_cached=9, narrow_loads=24 (ushort=10).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.65 ms`):** Measured 0.65 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.29 ms total AR+HcPost; remaining 0.64 ms is push+reduce+HcPost). Breakdown: GDN=0.20, GQA=0.08, MoE=0.38 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-09` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.59 ms`):** Host/serial phase `host.mtp_draft` takes 0.59 ms/step (5.2% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-10` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.52 ms`):** 0.56 ms vs 0.05 ms roofline (70 GB/s = 8.3% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.9 loads before vmcnt(0) (55 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-11` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24140 / 24576 B L1I (436 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-12` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.41 ms`):** ISA has 10 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 24 total narrow loads competing in VMEM queue with dwordx4 weight streams.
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
- **`BN-16` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_moe_tp_verify_straight` (~`0.40 ms`):** `vj_vm_moe_tp_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4291, lds_ops=216, swappc_calls=9.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-17` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_ple_verify_straight` (~`0.40 ms`):** `vj_vm_ple_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=1324, lds_ops=37, swappc_calls=3.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_ple_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-18` [HIGH] `TILE_ATOMIC_FENCE` on `moe.p23_topk_gu` (~`0.33 ms`):** vj_vm_moe_tp_verify_straight emits 2 global_atomic ops and 1 L1D flushes; split_k>1 round-trips intermediate FP32 activations through d->efq + __threadfence() + atomic_add on every tile.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 3 split_k)`
  - *Surgery:* Fuse Gate+Up -> SiLU -> Sub4 inside a single WG per 32-row block (split_k=1) or split Phase 3 into its own <=48 VGPR kernel with 1-row/wave.
- **`BN-19` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_up` (~`0.32 ms`):** 0.36 ms vs 0.04 ms roofline (99 GB/s = 11.7% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.9 loads before vmcnt(0) (55 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-20` [MEDIUM] `AQL_DISPATCH_BUBBLE` on `sys.aql_gaps` (~`0.31 ms`):** Measured 0.31 ms/step across 80 consecutive AQL inter-dispatch gaps (3.88 us/gap).
  - *Where:* `core/vm_engine.cpp:verify_batch(81 AQL dispatches)`
  - *Surgery:* Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).
- **`BN-21` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.28 ms`):** 0.33 ms vs 0.04 ms roofline (108 GB/s = 12.9% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.9 loads before vmcnt(0) (55 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-22` [MEDIUM] `RANK_STRAGGLER_SKEW` on `moe.p5_ar_hcpost` (~`0.28 ms`):** GPU 0 (0.69 ms) lags GPU 2 (0.41 ms) by 0.28 ms on `moe.p5_ar_hcpost` (per-rank ms: [0.69, 0.58, 0.41]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-23` [HIGH] `HBM2_MLP_STARVED` on `gdn.ssm_out` (~`0.28 ms`):** 0.33 ms vs 0.05 ms roofline (135 GB/s = 16.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.9 loads before vmcnt(0) (55 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-24` [MEDIUM] `HOST_SERIAL_TAX` on `host.other` (~`0.26 ms`):** Host/serial phase `host.other` takes 0.26 ms/step (2.3% of wall step).
  - *Where:* `core/vm_engine.cpp:generate(loop+cascade+detok)`
  - *Surgery:* Audit generate() loop: vector allocations in verify_batch (rows_x/rows_hc/bar_host/all_prows allocated fresh every step!).
- **`BN-25` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_down` (~`0.25 ms`):** 0.29 ms vs 0.04 ms roofline (122 GB/s = 14.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.9 loads before vmcnt(0) (55 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-26` [HIGH] `HBM2_MLP_STARVED` on `gqa.qkv` (~`0.25 ms`):** 0.29 ms vs 0.04 ms roofline (122 GB/s = 14.5% HBM2). ISA (vj_vm_gqa_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (51 stalls), x4_nt=6, x4_cached=11, narrow_loads=42 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-27` [CRITICAL] `WG_IMBALANCE_BARRIER` on `gdn.delta_gnorm` (~`0.23 ms`):** 0.232 ms of 0.564 ms (41.1%) spent spinning in tile_flag_sync; net compute is only 0.333 ms (118 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-28` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_down` (~`0.22 ms`):** 0.27 ms vs 0.04 ms roofline (134 GB/s = 16.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.9 loads before vmcnt(0) (55 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-29` [HIGH] `NARROW_SCALE_LOADS` on `moe.p4_down` (~`0.21 ms`):** ISA has 10 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 24 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-30` [HIGH] `NARROW_SCALE_LOADS` on `gdn.qkvz_conv_ba` (~`0.18 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-31` [HIGH] `NARROW_SCALE_LOADS` on `moe.p1_rtr_sh` (~`0.17 ms`):** ISA has 10 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 24 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-32` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p23_topk_gu` (~`0.16 ms`):** ISA contains 69 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-33` [MEDIUM] `HOST_SERIAL_TAX` on `host.emb_ple` (~`0.16 ms`):** Host/serial phase `host.emb_ple` takes 0.16 ms/step (1.4% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(emb+PLE)`
  - *Surgery:* Keep embedding + PLE rows pinned in GPU VRAM (or prefetch next likely MTP token rows on CPU while GPU runs verify).
- **`BN-34` [MEDIUM] `HOST_SERIAL_TAX` on `host.upload` (~`0.15 ms`):** Host/serial phase `host.upload` takes 0.15 ms/step (1.3% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(H2D upload)`
  - *Surgery:* Coalesce x/hc/pe/ar_host into a single pinned H2D upload (currently 4 separate uploads x 3 ranks = 12 PCIe H2D calls/step).
- **`BN-35` [HIGH] `NARROW_SCALE_LOADS` on `gdn.delta_gnorm` (~`0.13 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-36` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p4_down` (~`0.08 ms`):** ISA contains 69 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-37` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_up` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-38` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.qkvz_conv_ba` (~`0.07 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-39` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_up` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-40` [HIGH] `NARROW_SCALE_LOADS` on `gdn.ssm_out` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-41` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p5_ar_hcpost` (~`0.07 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-42` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p1_rtr_sh` (~`0.07 ms`):** ISA contains 69 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-43` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_down` (~`0.06 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-44` [HIGH] `NARROW_SCALE_LOADS` on `gqa.qkv` (~`0.06 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 42 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-45` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_down` (~`0.06 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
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
| 1 | `moe.p23_topk_gu` | 1.85 | 0.22 | **1.63** | 187.7 | 101 | 12.0% | VGPR63, LOW_HBM_EFF |
| 2 | `moe.p4_down` | 0.95 | 0.12 | **0.83** | 101.2 | 106 | 12.6% | VGPR63, LOW_HBM_EFF |
| 3 | `gdn.qkvz_conv_ba` | 0.90 | 0.16 | **0.74** | 133.4 | 148 | 17.6% | VGPR63, LOW_HBM_EFF |
| 4 | `moe.p5_ar_hcpost` | 0.69 | 0.01 | **0.68** | 5.9 | 9 | 1.0% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 5 | `moe.p1_rtr_sh` | 0.79 | 0.12 | **0.67** | 98.6 | 125 | 14.9% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 6 | `host.mtp_draft` | 0.59 | 0.00 | **0.59** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 7 | `gdn.delta_gnorm` | 0.56 | 0.05 | **0.52** | 39.3 | 70 | 8.3% | WG_IMBALANCE(41%_bar), VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.44 | 0.01 | **0.43** | 4.4 | 10 | 1.2% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `gqa.flash_gnorm` | 0.36 | 0.00 | **0.36** | 1.3 | 4 | 0.4% | L1I_BOXED(436B), VGPR63 |
| 10 | `gdn.hc_ffn_up` | 0.36 | 0.04 | **0.32** | 35.4 | 99 | 11.7% | REPLICATED_3X, RANK2_SKEW, VGPR63, LOW_HBM_EFF |
| 11 | `sys.aql_gaps` | 0.31 | 0.00 | **0.31** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 12 | `gdn.hc_attn_up` | 0.33 | 0.04 | **0.28** | 35.4 | 108 | 12.9% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 13 | `gdn.ssm_out` | 0.33 | 0.05 | **0.28** | 44.2 | 135 | 16.0% | VGPR63, LOW_HBM_EFF |
| 14 | `host.other` | 0.26 | 0.00 | **0.26** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 15 | `gdn.hc_attn_down` | 0.29 | 0.04 | **0.25** | 35.9 | 122 | 14.6% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 16 | `gqa.qkv` | 0.29 | 0.04 | **0.25** | 35.4 | 122 | 14.5% | L1I_BOXED(436B), VGPR63, LOW_HBM_EFF |
| 17 | `gdn.hc_ffn_down` | 0.27 | 0.04 | **0.22** | 35.9 | 134 | 16.0% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 18 | `gdn.hc_attn_norm` | 0.21 | 0.01 | **0.21** | 4.9 | 23 | 2.8% | REPLICATED_3X, VGPR63 |
| 19 | `gdn.hc_ffn_norm` | 0.20 | 0.01 | **0.20** | 4.9 | 24 | 2.9% | REPLICATED_3X, RANK2_SKEW, VGPR63 |
| 20 | `gqa.ar_hcpost` | 0.17 | 0.00 | **0.16** | 1.5 | 9 | 1.1% | PCIE_BAR0, RANK2_SKEW, L1I_BOXED(436B), VGPR63 |
| 21 | `host.emb_ple` | 0.16 | 0.00 | **0.16** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 22 | `gqa.qknorm_kv` | 0.15 | 0.00 | **0.15** | 0.2 | 2 | 0.2% | RANK0_SKEW, L1I_BOXED(436B), VGPR63 |
| 23 | `host.upload` | 0.15 | 0.00 | **0.15** | 0.0 | 0 | 0.0% | HOST_H2D |
| 24 | `gqa.hc_attn_up` | 0.16 | 0.01 | **0.14** | 11.8 | 75 | 8.9% | REPLICATED_3X, L1I_BOXED(436B), VGPR63, LOW_HBM_EFF |
| 25 | `gqa.hc_ffn_up` | 0.15 | 0.01 | **0.14** | 11.8 | 78 | 9.3% | REPLICATED_3X, L1I_BOXED(436B), VGPR63, LOW_HBM_EFF |
| 26 | `gqa.o_proj` | 0.14 | 0.02 | **0.13** | 14.8 | 103 | 12.2% | L1I_BOXED(436B), VGPR63, LOW_HBM_EFF |
| 27 | `gqa.hc_attn_norm` | 0.09 | 0.00 | **0.08** | 1.6 | 19 | 2.3% | REPLICATED_3X, L1I_BOXED(436B), VGPR63 |
| 28 | `gqa.hc_attn_down` | 0.10 | 0.01 | **0.08** | 12.0 | 124 | 14.7% | REPLICATED_3X, L1I_BOXED(436B), VGPR63, LOW_HBM_EFF |
| 29 | `gqa.hc_ffn_norm` | 0.08 | 0.00 | **0.08** | 1.6 | 20 | 2.3% | REPLICATED_3X, L1I_BOXED(436B), VGPR63 |
| 30 | `gqa.hc_ffn_down` | 0.09 | 0.01 | **0.08** | 12.0 | 133 | 15.8% | REPLICATED_3X, L1I_BOXED(436B), VGPR63, LOW_HBM_EFF |
| 31 | `host.download` | 0.06 | 0.00 | **0.06** | 0.0 | 0 | 0.0% | HOST_D2H |
| 32 | `head.lm_gemv` | 0.16 | 0.12 | **0.04** | 99.0 | 621 | 73.9% | VGPR63 |
| 33 | `head.hc_up` | 0.04 | 0.00 | **0.04** | 1.2 | 31 | 3.7% | REPLICATED_3X, VGPR63 |
| 34 | `sys.l0_bytecode` | 0.02 | 0.00 | **0.02** | 0.0 | 0 | 0.0% | BYTECODE_L0 |
| 35 | `head.hc_norm` | 0.01 | 0.00 | **0.01** | 0.2 | 18 | 2.1% | REPLICATED_3X, VGPR63 |
| 36 | `head.hc_down` | 0.01 | 0.00 | **0.01** | 1.2 | 129 | 15.3% | REPLICATED_3X, VGPR63 |
| 37 | `head.argmax` | 0.01 | 0.00 | **0.01** | 0.0 | 1 | 0.1% | VGPR63 |
| 38 | `host.rollback` | 0.00 | 0.00 | **0.00** | 0.0 | 0 | 0.0% | LUMOTREE_ROLLBACK |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`10.06 ms` (GDN=`3.72`, GQA=`1.72`, MoE=`4.09`, Head=`0.22`, AQL=`0.30`) | bar_wait=`0.87 ms`, pcie_wait=`0.65 ms`
- **GPU 1:** span=`10.04 ms` (GDN=`3.76`, GQA=`1.71`, MoE=`4.04`, Head=`0.21`, AQL=`0.31`) | bar_wait=`0.84 ms`, pcie_wait=`0.42 ms`
- **GPU 2:** span=`10.04 ms` (GDN=`3.78`, GQA=`1.73`, MoE=`4.00`, Head=`0.22`, AQL=`0.30`) | bar_wait=`0.84 ms`, pcie_wait=`0.26 ms`
- `card0`: power=`39.0 W`, TMem=`39.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`42.0 W`, TMem=`40.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`35.0 W`, TMem=`42.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`

## 6. Per-Layer MoE Unique Experts `U` (Layers 0..39)
`L0:14.7, L1:12.7, L2:13.2, L3:12.2, L4:12.9, L5:12.8, L6:11.7, L7:12, L8:12.5, L9:13.2, L10:12.6, L11:12.9, L12:13.2, L13:13.4, L14:13.3, L15:12.4, L16:12.7, L17:12.7, L18:13.5, L19:10.8, L20:11.6, L21:12.2, L22:13.2, L23:12.7, L24:11.6, L25:12.1, L26:13.1, L27:11.5, L28:12.1, L29:11.9, L30:12.2, L31:12.7, L32:12.6, L33:13.5, L34:13, L35:13.5, L36:13.6, L37:12.5, L38:13.5, L39:14.4`
