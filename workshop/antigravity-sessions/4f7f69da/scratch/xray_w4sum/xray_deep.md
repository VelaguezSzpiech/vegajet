# VegaJet Decode X-Ray v3 Deep Recursive Ledger (TP=3, M=2, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `160.88 tok/s` (`64` toks in `397.8 ms`, `mean_accept=0.88`, `1.88 tok/step`)
- **Wall Step (`11.61 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`7.98 ms`** (`68.7%`) vs HBM2 Roofline **`1.16 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`1.48 ms`** (`12.7%`) — GDN=0.49, GQA=0.10, MoE=0.85, Head=0.04
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.63 ms`** (`5.4%`) — GDN=0.22, GQA=0.08, MoE=0.33
  - GPU AQL Inter-Dispatch Gaps (80 gaps): **`0.34 ms`** (`2.9%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.02 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`1.16 ms`** (`10.0%`) — MTP=0.58, Emb=0.15, Up=0.14, Dl=0.05, Rb=0.00, Other=0.24
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `971.3 MB/step` → floor `1.16 ms` vs GPU `10.44 ms` = **`93.0 GB/s` (`11.1%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.36 ms`** (`304.5 MB`) | **MoE Unique Experts (40 layers):** mean=`12.65`, min=`8`, p95=`16`, max=`16` (L0)

## 2. gfx906 ISA Microarchitecture Audit (Production `.hsaco`)
- Gate: `hsaco gate PASS: /srv/dev-bulk/vj-universal/gpu-gate/hsaco/vj_vm_verify_straight_w4.hsaco | 5 kernels, 0 waived, max vgpr_count=63, max sgpr_spills=0, max code=24180 B, 0 B spill`
| Kernel / Helper | `.text` B (L1I left) | Insts | x4 NT | x4 Cached | Narrow (u16) | vmcnt(0) | Avg Burst (MLP) | Dot4/8 | QtrALU | Atomics | L1D Flush |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `helper:ar_tile_hcpost_ss_verify_m` | helper | 1642 | 0 | 5 | 22 (0) | 41 | **1.2** (max 3) | 0 | 26 | 4 | 8 |
| `helper:hc_post` | helper | 435 | 0 | 0 | 6 (0) | 8 | **1.5** (max 2) | 0 | 27 | 0 | 0 |
| `helper:perm_sum_lds_w4` | helper | 60 | 0 | 0 | 0 (0) | 1 | **0.0** (max 0) | 8 | 0 | 0 | 0 |
| `helper:tile_flag_sync` | helper | 68 | 0 | 0 | 1 (0) | 5 | **1.0** (max 1) | 0 | 0 | 1 | 0 |
| `vj_vm_gdn_verify_straight` | 22892 (1684) | 4557 | 8 | 8 | 40 (6) | 57 | **1.8** (max 6) | 48 | 67 | 2 | 2 |
| `vj_vm_gqa_verify_straight` | 24180 (396) | 4773 | 6 | 11 | 42 (6) | 53 | **1.7** (max 8) | 48 | 96 | 0 | 1 |
| `vj_vm_head_verify_straight` | 14420 (10156) | 2958 | 3 | 4 | 16 (3) | 23 | **1.5** (max 4) | 24 | 33 | 0 | 1 |
| `vj_vm_moe_tp_verify_straight` | 19476 (5100) | 3872 | 11 | 9 | 22 (8) | 54 | **1.6** (max 7) | 40 | 65 | 2 | 1 |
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
| `helper:perm_sum_lds_w4` | `0x217c..0x2294` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `helper:tile_flag_sync` | `0x20a0..0x20d4` | `MEM_COPY_OR_NORM` | 13 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `helper:tile_flag_sync` | `0x20a0..0x2100` | `SPIN_WAIT` | 22 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xd794..0xd880` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xd794..0xd998` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xd7d4..0xd800` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xd96c..0xdb94` | `FMA_STREAM_OR_GDN` | 108 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xd96c..0xdba8` | `FMA_STREAM_OR_GDN` | 111 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xdcd8..0xdf90` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0xdcd8..0xdfc8` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0xdd98..0xdfd4` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gdn_verify_straight` | `0xe25c..0xe624` | `FMA_STREAM_OR_GDN` | 185 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xe25c..0xe638` | `FMA_STREAM_OR_GDN` | 190 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xe328..0xe5e0` | `FMA_STREAM_OR_GDN` | 127 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0xe328..0xe604` | `FMA_STREAM_OR_GDN` | 134 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0xe628..0xe8d4` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xe6d4..0xe7bc` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xe7a8..0xe85c` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xe7a8..0xe888` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xe7ac..0xe898` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xe8c0..0xe9dc` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xe8c0..0xea0c` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xebcc..0xeed4` | `FMA_STREAM_OR_GDN` | 150 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xebcc..0xef14` | `FMA_STREAM_OR_GDN` | 165 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xecac..0xeea0` | `FMA_STREAM_OR_GDN` | 93 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xecac..0xeec4` | `FMA_STREAM_OR_GDN` | 100 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xef08..0xf37c` | `WEIGHT_STREAM_DOT4` | 217 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xeffc..0xf1a8` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xf194..0xf2d0` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf194..0xf2fc` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf198..0xf30c` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf370..0xf3d8` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xf378..0xf430` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xf688..0xf788` | `FMA_STREAM_OR_GDN` | 52 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf688..0xf7b4` | `FMA_STREAM_OR_GDN` | 63 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf688..0xf7c0` | `FMA_STREAM_OR_GDN` | 66 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf814..0xf990` | `FMA_STREAM_OR_GDN` | 85 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf814..0xf9b0` | `FMA_STREAM_OR_GDN` | 93 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf814..0xf9dc` | `FMA_STREAM_OR_GDN` | 103 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfcc8..0xfea4` | `FMA_STREAM_OR_GDN` | 92 | 0/1 | 1 (0) | 4 | **0.2** | 0/0 | 1 | LOW_MLP(x4/wait=0.2), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x10250..0x1037c` | `LDS_STAGE` | 61 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10250..0x10390` | `LDS_STAGE` | 66 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10268..0x10380` | `LDS_STAGE` | 58 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10268..0x10394` | `LDS_STAGE` | 63 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10f70..0x110ec` | `MEM_COPY_OR_NORM` | 78 | 0/1 | 1 (0) | 6 | **0.2** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10f70..0x1112c` | `MEM_COPY_OR_NORM` | 94 | 0/1 | 1 (0) | 6 | **0.2** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10fdc..0x11014` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x1105c..0x11094` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x1111c..0x11554` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x111d4..0x11380` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x1136c..0x114a8` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x1136c..0x114d4` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x11370..0x114e4` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x11548..0x115b0` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11550..0x11608` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11be4..0x11cd0` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11be4..0x11de8` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x11c24..0x11c50` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11dbc..0x11fec` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x11dbc..0x12000` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x12130..0x123e8` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x12130..0x12420` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x121f0..0x1242c` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gdn_verify_straight` | `0x126b4..0x12a7c` | `FMA_STREAM_OR_GDN` | 185 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x126b4..0x12a90` | `FMA_STREAM_OR_GDN` | 190 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x12780..0x12a38` | `FMA_STREAM_OR_GDN` | 127 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0x12780..0x12a5c` | `FMA_STREAM_OR_GDN` | 134 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0x12a80..0x12d2c` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0x12b2c..0x12c14` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x12c00..0x12cb4` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x12c00..0x12ce0` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x12c04..0x12cf0` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x12d18..0x12e34` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x12d18..0x12e64` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x131a8..0x13294` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x131a8..0x133ac` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x131e8..0x13214` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x13380..0x135b0` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x13380..0x135c4` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x136f4..0x139ac` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x136f4..0x139e4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x137b4..0x139f0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gqa_verify_straight` | `0x13c78..0x14040` | `FMA_STREAM_OR_GDN` | 185 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x13c78..0x14054` | `FMA_STREAM_OR_GDN` | 190 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x13d44..0x13ffc` | `FMA_STREAM_OR_GDN` | 127 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x13d44..0x14020` | `FMA_STREAM_OR_GDN` | 134 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x14044..0x142f0` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x140f0..0x141d8` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x141c4..0x14278` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x141c4..0x142a4` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x141c8..0x142b4` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x142dc..0x143f8` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x142dc..0x14428` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x145e8..0x148f0` | `FMA_STREAM_OR_GDN` | 150 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x145e8..0x14928` | `FMA_STREAM_OR_GDN` | 164 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x146c8..0x148bc` | `FMA_STREAM_OR_GDN` | 93 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x146c8..0x148e0` | `FMA_STREAM_OR_GDN` | 100 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x14a34..0x14be0` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x14bcc..0x14d08` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14bcc..0x14d34` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14bd0..0x14d44` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14da8..0x14e10` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x14db0..0x14e68` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15130..0x1552c` | `FMA_STREAM_OR_GDN` | 193 | 0/0 | 4 (0) | 6 | **0.0** | 0/0 | 8 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(4/iter), QTR_ALU(8/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x152cc..0x15304` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x154c4..0x15510` | `MEM_COPY_OR_NORM` | 15 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15550..0x15598` | `MEM_COPY_OR_NORM` | 16 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15740..0x157fc` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15740..0x15828` | `MEM_COPY_OR_NORM` | 46 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15934..0x15970` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15bc0..0x15e0c` | `MEM_COPY_OR_NORM` | 131 | 0/0 | 5 (0) | 6 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x161c0..0x16350` | `LDS_STAGE` | 75 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x161c0..0x16380` | `LDS_STAGE` | 84 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x163e8..0x165f8` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x163e8..0x1662c` | `FMA_STREAM_OR_GDN` | 115 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x16c48..0x16dd8` | `LDS_STAGE` | 75 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x16c48..0x16e08` | `LDS_STAGE` | 84 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x16f4c..0x170bc` | `MEM_COPY_OR_NORM` | 75 | 0/1 | 1 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x16f4c..0x170fc` | `MEM_COPY_OR_NORM` | 91 | 0/1 | 1 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x16fb4..0x16fec` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17030..0x17068` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x170ec..0x17524` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x171a4..0x17350` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x1733c..0x17478` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x1733c..0x174a4` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x17340..0x174b4` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x17518..0x17580` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17520..0x175d8` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17ae4..0x17bd0` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17ae4..0x17ce8` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x17b24..0x17b50` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17cbc..0x17eec` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x17cbc..0x17f00` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x18038..0x182f0` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x18038..0x18328` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x180f8..0x18334` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gqa_verify_straight` | `0x185bc..0x18984` | `FMA_STREAM_OR_GDN` | 185 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x185bc..0x18998` | `FMA_STREAM_OR_GDN` | 190 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x18688..0x18940` | `FMA_STREAM_OR_GDN` | 127 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x18688..0x18964` | `FMA_STREAM_OR_GDN` | 134 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x18988..0x18c34` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x18a34..0x18b1c` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x18b08..0x18bbc` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x18b08..0x18be8` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x18b0c..0x18bf8` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x18c20..0x18d3c` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x18c20..0x18d6c` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0x9eb0..0x9f9c` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0x9eb0..0xa0b4` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0x9ef0..0x9f1c` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xa088..0xa2b0` | `FMA_STREAM_OR_GDN` | 108 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_head_verify_straight` | `0xa088..0xa2c4` | `FMA_STREAM_OR_GDN` | 111 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_head_verify_straight` | `0xa3f4..0xa6ac` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_head_verify_straight` | `0xa3f4..0xa6e4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_head_verify_straight` | `0xa4b4..0xa6f0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_head_verify_straight` | `0xa9bc..0xad6c` | `FMA_STREAM_OR_GDN` | 178 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(1) |
| `vj_vm_head_verify_straight` | `0xaa80..0xad38` | `FMA_STREAM_OR_GDN` | 127 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_head_verify_straight` | `0xaa80..0xad5c` | `FMA_STREAM_OR_GDN` | 134 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_head_verify_straight` | `0xae78..0xb2a0` | `WEIGHT_STREAM_DOT4` | 217 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xae78..0xb2a8` | `WEIGHT_STREAM_DOT4` | 219 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xaea8..0xb158` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xaf58..0xb040` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xb02c..0xb0e0` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb02c..0xb10c` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb030..0xb11c` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb140..0xb278` | `FMA_STREAM_OR_GDN` | 63 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xb140..0xb290` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xb534..0xb574` | `MEM_COPY_OR_NORM` | 12 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xb5a8..0xb5e8` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xb6dc..0xb968` | `WEIGHT_STREAM_DOT4` | 119 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb6dc..0xb974` | `WEIGHT_STREAM_DOT4` | 122 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb6f0..0xb928` | `WEIGHT_STREAM_DOT4` | 102 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb6f4..0xb908` | `WEIGHT_STREAM_DOT4` | 95 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb708..0xb8ec` | `WEIGHT_STREAM_DOT4` | 84 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb758..0xb894` | `WEIGHT_STREAM_DOT4` | 49 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbbd0..0xbcb4` | `MEM_COPY_OR_NORM` | 51 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbbd0..0xbcc0` | `MEM_COPY_OR_NORM` | 54 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbbd4..0xbc7c` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbbe8..0xbc70` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbbec..0xbc58` | `MEM_COPY_OR_NORM` | 24 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbc00..0xbc38` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc750..0xc7e0` | `MEM_COPY_OR_NORM` | 29 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 3 | OK |
| `vj_vm_head_verify_straight` | `0xc80c..0xc89c` | `MEM_COPY_OR_NORM` | 28 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_head_verify_straight` | `0xc964..0xcbec` | `WEIGHT_STREAM_DOT4` | 131 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xc9e0..0xcacc` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcab8..0xcb6c` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xcab8..0xcb98` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xcabc..0xcba8` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xcbbc..0xcd7c` | `LDS_STAGE` | 102 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcbcc..0xcd84` | `LDS_STAGE` | 100 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcbcc..0xcdb8` | `LDS_STAGE` | 112 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcbd4..0xcc8c` | `LDS_STAGE` | 40 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcbd4..0xccc0` | `LDS_STAGE` | 52 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcbe0..0xcc6c` | `LDS_STAGE` | 29 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcfc4..0xd040` | `MEM_COPY_OR_NORM` | 26 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcfc4..0xd050` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd314..0xd3f4` | `LDS_STAGE` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd320..0xd410` | `LDS_STAGE` | 53 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd334..0xd414` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x4ce4..0x4ed8` | `FMA_STREAM_OR_GDN` | 93 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x4ce4..0x4efc` | `FMA_STREAM_OR_GDN` | 100 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x4f8c..0x5128` | `MEM_COPY_OR_NORM` | 74 | 2/0 | 2 (2) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5110..0x521c` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5110..0x5268` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x5118..0x5284` | `WEIGHT_STREAM_DOT4` | 73 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x52a0..0x54a0` | `LDS_STAGE` | 97 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x52a0..0x552c` | `LDS_STAGE` | 122 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5608..0x5894` | `LDS_STAGE` | 134 | 1/1 | 0 (0) | 2 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5608..0x5940` | `FMA_STREAM_OR_GDN` | 164 | 1/1 | 0 (0) | 2 | **1.0** | 0/0 | 2 | LOW_MLP(x4/wait=1.0), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_moe_tp_verify_straight` | `0x5668..0x56b0` | `MEM_COPY_OR_NORM` | 16 | 1/0 | 0 (0) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x56a0..0x56f8` | `MEM_COPY_OR_NORM` | 22 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x56a0..0x5724` | `MEM_COPY_OR_NORM` | 33 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x56a4..0x5734` | `MEM_COPY_OR_NORM` | 36 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5b2c..0x5bf4` | `MEM_COPY_OR_NORM` | 39 | 1/0 | 0 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5b2c..0x5ca4` | `FMA_STREAM_OR_GDN` | 81 | 1/2 | 0 (0) | 4 | **0.8** | 0/0 | 0 | LOW_MLP(x4/wait=0.8) |
| `vj_vm_moe_tp_verify_straight` | `0x5be4..0x5c58` | `FMA_STREAM_OR_GDN` | 28 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5be4..0x5c84` | `FMA_STREAM_OR_GDN` | 39 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5bf8..0x5ca0` | `FMA_STREAM_OR_GDN` | 41 | 0/2 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5cf0..0x5d3c` | `MEM_COPY_OR_NORM` | 16 | 1/0 | 0 (0) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5cf0..0x5dd0` | `MEM_COPY_OR_NORM` | 52 | 1/1 | 0 (0) | 1 | **2.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d2c..0x5d84` | `MEM_COPY_OR_NORM` | 22 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d2c..0x5db0` | `MEM_COPY_OR_NORM` | 33 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x5d40..0x5dcc` | `MEM_COPY_OR_NORM` | 35 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a14..0x6b04` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a14..0x6b10` | `LDS_STAGE` | 53 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a1c..0x6ad8` | `LDS_STAGE` | 41 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6a38..0x6b58` | `LDS_STAGE` | 57 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x6d38..0x6fa0` | `FMA_STREAM_OR_GDN` | 114 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(4/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x6d38..0x6ff8` | `FMA_STREAM_OR_GDN` | 132 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 4 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(4/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7140..0x7348` | `FMA_STREAM_OR_GDN` | 94 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7140..0x7368` | `FMA_STREAM_OR_GDN` | 101 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x777c..0x789c` | `MEM_COPY_OR_NORM` | 62 | 4/0 | 4 (4) | 3 | **1.3** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x777c..0x7b5c` | `WEIGHT_STREAM_DOT8` | 202 | 4/2 | 6 (4) | 9 | **0.7** | 0/16 | 0 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(4/iter), NARROW_LOADS(6/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x788c..0x7aec` | `WEIGHT_STREAM_DOT8` | 117 | 0/2 | 2 (0) | 6 | **0.3** | 0/16 | 0 | LOW_MLP(x4/wait=0.3), NARROW_LOADS(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x78a0..0x7b58` | `WEIGHT_STREAM_DOT8` | 139 | 0/2 | 2 (0) | 6 | **0.3** | 0/16 | 0 | LOW_MLP(x4/wait=0.3), NARROW_LOADS(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7b7c..0x7c70` | `LDS_STAGE` | 47 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x7b7c..0x7cfc` | `LDS_STAGE` | 73 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x7b7c..0x7d50` | `LDS_STAGE` | 88 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 3 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x886c..0x8b20` | `LDS_STAGE` | 135 | 0/2 | 3 (0) | 4 | **0.5** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x886c..0x8bb8` | `LDS_STAGE` | 167 | 0/2 | 3 (0) | 5 | **0.4** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x88e4..0x8948` | `MEM_COPY_OR_NORM` | 17 | 0/1 | 1 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x89a0..0x89d8` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8a18..0x8a50` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8d28..0x8da4` | `MEM_COPY_OR_NORM` | 28 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8d88..0x8f7c` | `WEIGHT_STREAM_DOT8` | 107 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8d88..0x8f8c` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9028..0x9080` | `MEM_COPY_OR_NORM` | 19 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x9028..0x91ec` | `WEIGHT_STREAM_DOT4` | 89 | 1/0 | 1 (1) | 1 | **1.0** | 4/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9074..0x91a4` | `WEIGHT_STREAM_DOT4` | 56 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9074..0x91d0` | `WEIGHT_STREAM_DOT4` | 67 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9084..0x91e8` | `WEIGHT_STREAM_DOT4` | 69 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x90c0..0x9154` | `WEIGHT_STREAM_DOT4` | 23 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x9254..0x9304` | `LDS_STAGE` | 39 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x9268..0x9348` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x18f40..0x1915c` | `FMA_STREAM_OR_GDN` | 103 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x18f40..0x191ac` | `FMA_STREAM_OR_GDN` | 117 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19318..0x1959c` | `WEIGHT_STREAM_DOT4` | 136 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19378..0x193e4` | `MEM_COPY_OR_NORM` | 23 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 1 | OK |
| `vj_vm_ple_verify_straight` | `0x19378..0x19568` | `WEIGHT_STREAM_DOT4` | 100 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x193d8..0x19520` | `WEIGHT_STREAM_DOT4` | 63 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x193d8..0x1954c` | `WEIGHT_STREAM_DOT4` | 74 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x193e8..0x19564` | `WEIGHT_STREAM_DOT4` | 76 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19408..0x194bc` | `WEIGHT_STREAM_DOT4` | 28 | 0/1 | 0 (0) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0) |
| `vj_vm_ple_verify_straight` | `0x19730..0x199b0` | `WEIGHT_STREAM_DOT4` | 135 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19790..0x19800` | `MEM_COPY_OR_NORM` | 24 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 1 | OK |
| `vj_vm_ple_verify_straight` | `0x19790..0x1997c` | `WEIGHT_STREAM_DOT4` | 99 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x197f4..0x19934` | `WEIGHT_STREAM_DOT4` | 61 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x197f4..0x19960` | `WEIGHT_STREAM_DOT4` | 72 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19804..0x19978` | `WEIGHT_STREAM_DOT4` | 74 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19820..0x198d4` | `WEIGHT_STREAM_DOT4` | 28 | 0/1 | 0 (0) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0) |
| `vj_vm_ple_verify_straight` | `0x19cbc..0x19d60` | `MEM_COPY_OR_NORM` | 33 | 0/0 | 4 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a13c..0x1a198` | `MEM_COPY_OR_NORM` | 17 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a2b4..0x1a334` | `MEM_COPY_OR_NORM` | 27 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a514..0x1a7b4` | `FMA_STREAM_OR_GDN` | 144 | 0/0 | 8 (0) | 5 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(8/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1a514..0x1a7e0` | `FMA_STREAM_OR_GDN` | 155 | 0/0 | 8 (0) | 5 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(8/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1a514..0x1a814` | `FMA_STREAM_OR_GDN` | 166 | 0/0 | 9 (0) | 6 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(9/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1a650..0x1a690` | `MEM_COPY_OR_NORM` | 15 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a6b8..0x1a6f0` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a7e4..0x1a810` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |

## 2B. Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (Every `tile_flag_sync`)
| # | Barrier After Phase | Barrier Wait ms | Phase Total ms | Net Compute ms | Imbalance % | Net GB/s | Diagnosis |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p1_rtr_sh` | **0.666** | 0.931 | 0.265 | **71.5%** | 372 | `WG_IMBALANCE_SEVERE` |
| 2 | `gdn.delta_gnorm` | **0.222** | 0.538 | 0.317 | **41.2%** | 124 | `WG_IMBALANCE_SEVERE` |
| 3 | `moe.p23_topk_gu` | **0.137** | 1.881 | 1.744 | **7.3%** | 107 | `BARRIER_FIXED_TAX` |
| 4 | `moe.p4_down` | **0.098** | 0.932 | 0.834 | **10.5%** | 121 | `BARRIER_FIXED_TAX` |
| 5 | `gdn.hc_attn_norm` | **0.067** | 0.208 | 0.141 | **32.1%** | 35 | `WAVE_TAIL_OR_SKEW` |
| 6 | `gdn.qkvz_conv_ba` | **0.050** | 1.005 | 0.955 | **5.0%** | 140 | `BARRIER_FIXED_TAX` |
| 7 | `gdn.hc_ffn_norm` | **0.042** | 0.214 | 0.173 | **19.5%** | 28 | `WAVE_TAIL_OR_SKEW` |
| 8 | `gdn.ssm_out` | **0.037** | 0.368 | 0.330 | **10.2%** | 134 | `BARRIER_FIXED_TAX` |
| 9 | `gdn.hc_attn_down` | **0.029** | 0.294 | 0.265 | **10.0%** | 136 | `BARRIER_FIXED_TAX` |
| 10 | `gdn.hc_attn_up` | **0.028** | 0.381 | 0.353 | **7.3%** | 100 | `BARRIER_FIXED_TAX` |
| 11 | `head.lm_gemv` | **0.028** | 0.159 | 0.131 | **17.4%** | 755 | `BARRIER_FIXED_TAX` |
| 12 | `gdn.hc_ffn_down` | **0.027** | 0.268 | 0.242 | **10.0%** | 149 | `BARRIER_FIXED_TAX` |
| 13 | `gqa.qkv` | **0.018** | 0.329 | 0.311 | **5.4%** | 114 | `BARRIER_FIXED_TAX` |
| 14 | `gqa.qknorm_kv` | **0.016** | 0.153 | 0.137 | **10.3%** | 2 | `BARRIER_FIXED_TAX` |
| 15 | `gqa.hc_attn_norm` | **0.013** | 0.082 | 0.069 | **15.9%** | 24 | `BARRIER_FIXED_TAX` |
| 16 | `gqa.hc_ffn_norm` | **0.013** | 0.084 | 0.071 | **15.6%** | 23 | `BARRIER_FIXED_TAX` |
| 17 | `gqa.hc_attn_down` | **0.010** | 0.094 | 0.084 | **10.8%** | 143 | `BARRIER_FIXED_TAX` |
| 18 | `gqa.hc_ffn_down` | **0.009** | 0.089 | 0.080 | **9.9%** | 149 | `BARRIER_FIXED_TAX` |
| 19 | `gqa.hc_attn_up` | **0.008** | 0.161 | 0.153 | **5.0%** | 77 | `BARRIER_FIXED_TAX` |
| 20 | `gqa.o_proj` | **0.007** | 0.133 | 0.126 | **5.0%** | 117 | `BARRIER_FIXED_TAX` |
| 21 | `head.hc_up` | **0.007** | 0.041 | 0.034 | **16.9%** | 35 | `BARRIER_FIXED_TAX` |
| 22 | `gqa.flash_gnorm` | **0.006** | 0.368 | 0.362 | **1.7%** | 4 | `BARRIER_FIXED_TAX` |
| 23 | `head.hc_norm` | **0.001** | 0.009 | 0.007 | **15.3%** | 23 | `BARRIER_FIXED_TAX` |
| 24 | `head.hc_down` | **0.001** | 0.009 | 0.009 | **8.6%** | 141 | `BARRIER_FIXED_TAX` |

## 3. Recursive Bottleneck Findings (49 of 49 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.24 ms`):** All 3 GPUs redundantly compute 304.5 MB (3.36 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`1.66 ms`):** 1.88 ms vs 0.22 ms roofline (99 GB/s = 11.8% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (54 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`1.48 ms`):** Measured 1.48 ms/step (14.1% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.49, GQA=0.10, MoE=0.85, Head=0.04 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-04` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.03 ms`):** Across 40 MoE layers at M=2, unique active experts U=12.7 mean (min=8, p95=16, max=16 at L0), multiplying MoE HBM2 traffic by 1.58x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-05` [CRITICAL] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`0.85 ms`):** 1.00 ms vs 0.16 ms roofline (133 GB/s = 15.8% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-06` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.81 ms`):** 0.93 ms vs 0.12 ms roofline (106 GB/s = 12.6% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (54 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.81 ms`):** 0.93 ms vs 0.12 ms roofline (108 GB/s = 12.8% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (54 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [CRITICAL] `WG_IMBALANCE_BARRIER` on `moe.p1_rtr_sh` (~`0.67 ms`):** 0.666 ms of 0.931 ms (71.5%) spent spinning in tile_flag_sync; net compute is only 0.265 ms (372 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-09` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.63 ms`):** Measured 0.63 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.27 ms total AR+HcPost; remaining 0.64 ms is push+reduce+HcPost). Breakdown: GDN=0.22, GQA=0.08, MoE=0.33 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-10` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`0.58 ms`):** Host/serial phase `host.mtp_draft` takes 0.58 ms/step (5.0% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-11` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24180 / 24576 B L1I (396 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-12` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.49 ms`):** 0.54 ms vs 0.05 ms roofline (73 GB/s = 8.7% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-13` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.41 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 22 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-14` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gdn_verify_straight` (~`0.40 ms`):** `vj_vm_gdn_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4557, lds_ops=199, swappc_calls=19.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-15` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gqa_verify_straight` (~`0.40 ms`):** `vj_vm_gqa_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4773, lds_ops=203, swappc_calls=18.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-16` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_head_verify_straight` (~`0.40 ms`):** `vj_vm_head_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=2958, lds_ops=131, swappc_calls=9.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-17` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_moe_tp_verify_straight` (~`0.40 ms`):** `vj_vm_moe_tp_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=3872, lds_ops=201, swappc_calls=8.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-18` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_ple_verify_straight` (~`0.40 ms`):** `vj_vm_ple_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=1324, lds_ops=37, swappc_calls=3.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_ple_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-19` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.34 ms`):** 0.38 ms vs 0.04 ms roofline (93 GB/s = 11.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-20` [MEDIUM] `AQL_DISPATCH_BUBBLE` on `sys.aql_gaps` (~`0.34 ms`):** Measured 0.34 ms/step across 80 consecutive AQL inter-dispatch gaps (4.20 us/gap).
  - *Where:* `core/vm_engine.cpp:verify_batch(81 AQL dispatches)`
  - *Surgery:* Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).
- **`BN-21` [HIGH] `TILE_ATOMIC_FENCE` on `moe.p23_topk_gu` (~`0.33 ms`):** vj_vm_moe_tp_verify_straight emits 2 global_atomic ops and 1 L1D flushes; split_k>1 round-trips intermediate FP32 activations through d->efq + __threadfence() + atomic_add on every tile.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 3 split_k)`
  - *Surgery:* Fuse Gate+Up -> SiLU -> Sub4 inside a single WG per 32-row block (split_k=1) or split Phase 3 into its own <=48 VGPR kernel with 1-row/wave.
- **`BN-22` [HIGH] `HBM2_MLP_STARVED` on `gdn.ssm_out` (~`0.32 ms`):** 0.37 ms vs 0.05 ms roofline (120 GB/s = 14.3% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-23` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_up` (~`0.30 ms`):** 0.35 ms vs 0.04 ms roofline (102 GB/s = 12.1% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-24` [HIGH] `HBM2_MLP_STARVED` on `gqa.qkv` (~`0.29 ms`):** 0.33 ms vs 0.04 ms roofline (108 GB/s = 12.8% HBM2). ISA (vj_vm_gqa_verify_straight): avg VMEM burst=1.7 loads before vmcnt(0) (53 stalls), x4_nt=6, x4_cached=11, narrow_loads=42 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-25` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_down` (~`0.25 ms`):** 0.29 ms vs 0.04 ms roofline (122 GB/s = 14.5% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-26` [MEDIUM] `HOST_SERIAL_TAX` on `host.other` (~`0.24 ms`):** Host/serial phase `host.other` takes 0.24 ms/step (2.1% of wall step).
  - *Where:* `core/vm_engine.cpp:generate(loop+cascade+detok)`
  - *Surgery:* Audit generate() loop: vector allocations in verify_batch (rows_x/rows_hc/bar_host/all_prows allocated fresh every step!).
- **`BN-27` [MEDIUM] `RANK_STRAGGLER_SKEW` on `moe.p5_ar_hcpost` (~`0.24 ms`):** GPU 0 (0.65 ms) lags GPU 2 (0.41 ms) by 0.24 ms on `moe.p5_ar_hcpost` (per-rank ms: [0.65, 0.6, 0.41]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-28` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_down` (~`0.23 ms`):** 0.27 ms vs 0.04 ms roofline (134 GB/s = 15.9% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-29` [CRITICAL] `WG_IMBALANCE_BARRIER` on `gdn.delta_gnorm` (~`0.22 ms`):** 0.222 ms of 0.538 ms (41.2%) spent spinning in tile_flag_sync; net compute is only 0.317 ms (124 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-30` [HIGH] `NARROW_SCALE_LOADS` on `gdn.qkvz_conv_ba` (~`0.21 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-31` [HIGH] `NARROW_SCALE_LOADS` on `moe.p1_rtr_sh` (~`0.20 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 22 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-32` [HIGH] `NARROW_SCALE_LOADS` on `moe.p4_down` (~`0.20 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 22 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-33` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p23_topk_gu` (~`0.17 ms`):** ISA contains 65 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-34` [MEDIUM] `HOST_SERIAL_TAX` on `host.emb_ple` (~`0.15 ms`):** Host/serial phase `host.emb_ple` takes 0.15 ms/step (1.3% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(emb+PLE)`
  - *Surgery:* Keep embedding + PLE rows pinned in GPU VRAM (or prefetch next likely MTP token rows on CPU while GPU runs verify).
- **`BN-35` [MEDIUM] `HOST_SERIAL_TAX` on `host.upload` (~`0.14 ms`):** Host/serial phase `host.upload` takes 0.14 ms/step (1.2% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(H2D upload)`
  - *Surgery:* Coalesce x/hc/pe/ar_host into a single pinned H2D upload (currently 4 separate uploads x 3 ranks = 12 PCIe H2D calls/step).
- **`BN-36` [MEDIUM] `RANK_STRAGGLER_SKEW` on `gdn.ar_hcpost` (~`0.12 ms`):** GPU 0 (0.44 ms) lags GPU 2 (0.32 ms) by 0.13 ms on `gdn.ar_hcpost` (per-rank ms: [0.44, 0.38, 0.32]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-37` [HIGH] `NARROW_SCALE_LOADS` on `gdn.delta_gnorm` (~`0.12 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-38` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.qkvz_conv_ba` (~`0.09 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-39` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_up` (~`0.09 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-40` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p1_rtr_sh` (~`0.08 ms`):** ISA contains 65 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-41` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p4_down` (~`0.08 ms`):** ISA contains 65 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-42` [HIGH] `NARROW_SCALE_LOADS` on `gdn.ssm_out` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-43` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_up` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-44` [HIGH] `NARROW_SCALE_LOADS` on `gqa.qkv` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 42 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-45` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p5_ar_hcpost` (~`0.06 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-46` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_down` (~`0.06 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-47` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_down` (~`0.06 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-48` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.delta_gnorm` (~`0.05 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-49` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.ar_hcpost` (~`0.04 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.

## 4. Measured Sub-Phase Table (All Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 1.88 | 0.22 | **1.66** | 186.6 | 99 | 11.8% | VGPR63, LOW_HBM_EFF |
| 2 | `gdn.qkvz_conv_ba` | 1.00 | 0.16 | **0.85** | 133.4 | 133 | 15.8% | VGPR63, LOW_HBM_EFF |
| 3 | `moe.p1_rtr_sh` | 0.93 | 0.12 | **0.81** | 98.6 | 106 | 12.6% | REPLICATED_3X, WG_IMBALANCE(72%_bar), VGPR63, LOW_HBM_EFF |
| 4 | `moe.p4_down` | 0.93 | 0.12 | **0.81** | 100.6 | 108 | 12.8% | VGPR63, LOW_HBM_EFF |
| 5 | `moe.p5_ar_hcpost` | 0.65 | 0.01 | **0.64** | 5.9 | 9 | 1.1% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 6 | `host.mtp_draft` | 0.58 | 0.00 | **0.58** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 7 | `gdn.delta_gnorm` | 0.54 | 0.05 | **0.49** | 39.3 | 73 | 8.7% | WG_IMBALANCE(41%_bar), VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.44 | 0.01 | **0.44** | 4.4 | 10 | 1.2% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `gqa.flash_gnorm` | 0.37 | 0.00 | **0.37** | 1.3 | 4 | 0.4% | L1I_BOXED(396B), VGPR63 |
| 10 | `gdn.hc_attn_up` | 0.38 | 0.04 | **0.34** | 35.4 | 93 | 11.0% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 11 | `sys.aql_gaps` | 0.34 | 0.00 | **0.34** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 12 | `gdn.ssm_out` | 0.37 | 0.05 | **0.32** | 44.2 | 120 | 14.3% | RANK2_SKEW, VGPR63, LOW_HBM_EFF |
| 13 | `gdn.hc_ffn_up` | 0.35 | 0.04 | **0.30** | 35.4 | 102 | 12.1% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 14 | `gqa.qkv` | 0.33 | 0.04 | **0.29** | 35.4 | 108 | 12.8% | L1I_BOXED(396B), VGPR63, LOW_HBM_EFF |
| 15 | `gdn.hc_attn_down` | 0.29 | 0.04 | **0.25** | 35.9 | 122 | 14.5% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 16 | `host.other` | 0.24 | 0.00 | **0.24** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 17 | `gdn.hc_ffn_down` | 0.27 | 0.04 | **0.23** | 35.9 | 134 | 15.9% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 18 | `gdn.hc_ffn_norm` | 0.21 | 0.01 | **0.21** | 4.9 | 23 | 2.7% | REPLICATED_3X, RANK2_SKEW, VGPR63 |
| 19 | `gdn.hc_attn_norm` | 0.21 | 0.01 | **0.20** | 4.9 | 24 | 2.8% | REPLICATED_3X, VGPR63 |
| 20 | `gqa.ar_hcpost` | 0.18 | 0.00 | **0.18** | 1.5 | 8 | 1.0% | PCIE_BAR0, RANK0_SKEW, L1I_BOXED(396B), VGPR63 |
| 21 | `gqa.qknorm_kv` | 0.15 | 0.00 | **0.15** | 0.2 | 2 | 0.2% | L1I_BOXED(396B), VGPR63 |
| 22 | `gqa.hc_attn_up` | 0.16 | 0.01 | **0.15** | 11.8 | 73 | 8.7% | REPLICATED_3X, L1I_BOXED(396B), VGPR63, LOW_HBM_EFF |
| 23 | `host.emb_ple` | 0.15 | 0.00 | **0.15** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 24 | `host.upload` | 0.14 | 0.00 | **0.14** | 0.0 | 0 | 0.0% | HOST_H2D |
| 25 | `gqa.hc_ffn_up` | 0.15 | 0.01 | **0.14** | 11.8 | 78 | 9.2% | REPLICATED_3X, L1I_BOXED(396B), VGPR63, LOW_HBM_EFF |
| 26 | `gqa.o_proj` | 0.13 | 0.02 | **0.12** | 14.8 | 111 | 13.2% | L1I_BOXED(396B), VGPR63, LOW_HBM_EFF |
| 27 | `gqa.hc_ffn_norm` | 0.08 | 0.00 | **0.08** | 1.6 | 20 | 2.3% | REPLICATED_3X, L1I_BOXED(396B), VGPR63 |
| 28 | `gqa.hc_attn_norm` | 0.08 | 0.00 | **0.08** | 1.6 | 20 | 2.4% | REPLICATED_3X, L1I_BOXED(396B), VGPR63 |
| 29 | `gqa.hc_attn_down` | 0.09 | 0.01 | **0.08** | 12.0 | 128 | 15.2% | REPLICATED_3X, L1I_BOXED(396B), VGPR63, LOW_HBM_EFF |
| 30 | `gqa.hc_ffn_down` | 0.09 | 0.01 | **0.07** | 12.0 | 135 | 16.0% | REPLICATED_3X, L1I_BOXED(396B), VGPR63, LOW_HBM_EFF |
| 31 | `host.download` | 0.05 | 0.00 | **0.05** | 0.0 | 0 | 0.0% | HOST_D2H |
| 32 | `head.lm_gemv` | 0.16 | 0.12 | **0.04** | 99.0 | 623 | 74.1% | RANK2_SKEW, VGPR63 |
| 33 | `head.hc_up` | 0.04 | 0.00 | **0.04** | 1.2 | 29 | 3.4% | REPLICATED_3X, VGPR63 |
| 34 | `sys.l0_bytecode` | 0.02 | 0.00 | **0.02** | 0.0 | 0 | 0.0% | BYTECODE_L0 |
| 35 | `head.hc_norm` | 0.01 | 0.00 | **0.01** | 0.2 | 19 | 2.3% | REPLICATED_3X, VGPR63 |
| 36 | `head.hc_down` | 0.01 | 0.00 | **0.01** | 1.2 | 129 | 15.3% | REPLICATED_3X, VGPR63 |
| 37 | `head.argmax` | 0.01 | 0.00 | **0.01** | 0.0 | 1 | 0.1% | VGPR63 |
| 38 | `host.rollback` | 0.00 | 0.00 | **0.00** | 0.0 | 0 | 0.0% | LUMOTREE_ROLLBACK |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`10.42 ms` (GDN=`3.88`, GQA=`1.77`, MoE=`4.20`, Head=`0.22`, AQL=`0.34`) | bar_wait=`1.48 ms`, pcie_wait=`0.63 ms`
- **GPU 1:** span=`10.41 ms` (GDN=`3.89`, GQA=`1.77`, MoE=`4.22`, Head=`0.21`, AQL=`0.32`) | bar_wait=`1.45 ms`, pcie_wait=`0.39 ms`
- **GPU 2:** span=`10.41 ms` (GDN=`3.92`, GQA=`1.78`, MoE=`4.14`, Head=`0.22`, AQL=`0.34`) | bar_wait=`1.44 ms`, pcie_wait=`0.26 ms`
- `card0`: power=`38.0 W`, TMem=`38.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`41.0 W`, TMem=`39.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`34.0 W`, TMem=`40.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`

## 6. Per-Layer MoE Unique Experts `U` (Layers 0..39)
`L0:14.7, L1:12.6, L2:13.2, L3:12.2, L4:12.8, L5:12.8, L6:11.6, L7:11.9, L8:12.7, L9:13.3, L10:12.7, L11:12.8, L12:13.3, L13:13.3, L14:13.4, L15:12.2, L16:12.6, L17:12.8, L18:13.5, L19:10.7, L20:11.6, L21:12.0, L22:12.8, L23:12.6, L24:11.6, L25:12.1, L26:13.2, L27:11.7, L28:11.9, L29:11.8, L30:11.9, L31:12.4, L32:12.5, L33:13.2, L34:13, L35:13.3, L36:13.4, L37:12.3, L38:13.2, L39:14.2`
