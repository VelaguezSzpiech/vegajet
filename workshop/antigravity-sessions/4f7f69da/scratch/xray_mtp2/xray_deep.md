# VegaJet Decode X-Ray v3 Deep Recursive Ledger (TP=3, M=3, DenseW4=True)

## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)
- **Throughput:** `151.57 tok/s` (`64` toks in `422.2 ms`, `mean_accept=1.26`, `2.26 tok/step`)
- **Wall Step (`14.78 ms`) Decomposition:**
  - GPU Active Compute+HBM (excl. waits): **`9.71 ms`** (`65.7%`) vs HBM2 Roofline **`1.28 ms`**
  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`1.64 ms`** (`11.1%`) — GDN=0.53, GQA=0.12, MoE=0.93, Head=0.05
  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`0.75 ms`** (`5.1%`) — GDN=0.26, GQA=0.08, MoE=0.42
  - GPU AQL Inter-Dispatch Gaps (80 gaps): **`0.42 ms`** (`2.8%`)
  - Layer 0 Bytecode (`PLE+GDN` fallback): **`0.03 ms`** (`0.2%`)
  - Host + MTP + H2D/D2H + Rollback: **`2.25 ms`** (`15.2%`) — MTP=1.07, Emb=0.25, Up=0.32, Dl=0.05, Rb=0.31, Other=0.24
- **HBM2 Roofline (Bottleneck Rank 0, `841 GB/s`):** `1075.1 MB/step` → floor `1.28 ms` vs GPU `12.55 ms` = **`85.7 GB/s` (`10.2%` HBM2 efficiency)**
- **Replicated 3× Compute:** **`3.93 ms`** (`309.8 MB`) | **MoE Unique Experts (40 layers):** mean=`16.8`, min=`9`, p95=`21`, max=`24` (L39)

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
| `vj_vm_gdn_verify_straight` | `0xd894..0xd980` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xd894..0xda98` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xd8d4..0xd900` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xda6c..0xdc94` | `FMA_STREAM_OR_GDN` | 108 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xda6c..0xdca8` | `FMA_STREAM_OR_GDN` | 111 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xddd8..0xe090` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0xddd8..0xe0c8` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0xde98..0xe0d4` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gdn_verify_straight` | `0xe350..0xe700` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xe350..0xe714` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xe414..0xe680` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0xe414..0xe694` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0xe704..0xe9b0` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xe7b0..0xe898` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xe884..0xe938` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xe884..0xe964` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xe888..0xe974` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xe99c..0xeab8` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xe99c..0xeae8` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xec9c..0xef88` | `FMA_STREAM_OR_GDN` | 146 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xec9c..0xefc0` | `FMA_STREAM_OR_GDN` | 159 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0xed74..0xef18` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xed74..0xef2c` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gdn_verify_straight` | `0xefb4..0xf428` | `WEIGHT_STREAM_DOT4` | 217 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf0a8..0xf254` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xf240..0xf37c` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf240..0xf3a8` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf244..0xf3b8` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0xf41c..0xf484` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xf424..0xf4dc` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0xf734..0xf834` | `FMA_STREAM_OR_GDN` | 52 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf734..0xf860` | `FMA_STREAM_OR_GDN` | 63 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf734..0xf86c` | `FMA_STREAM_OR_GDN` | 66 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf8c0..0xfa3c` | `FMA_STREAM_OR_GDN` | 85 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf8c0..0xfa5c` | `FMA_STREAM_OR_GDN` | 93 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xf8c0..0xfa88` | `FMA_STREAM_OR_GDN` | 103 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0xfd74..0xff50` | `FMA_STREAM_OR_GDN` | 92 | 0/1 | 1 (0) | 4 | **0.2** | 0/0 | 1 | LOW_MLP(x4/wait=0.2), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x102fc..0x10428` | `LDS_STAGE` | 61 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x102fc..0x1043c` | `LDS_STAGE` | 66 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10314..0x1042c` | `LDS_STAGE` | 58 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x10314..0x10440` | `LDS_STAGE` | 63 | 0/0 | 0 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x1101c..0x11198` | `MEM_COPY_OR_NORM` | 78 | 0/1 | 1 (0) | 6 | **0.2** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x1101c..0x111d8` | `MEM_COPY_OR_NORM` | 94 | 0/1 | 1 (0) | 6 | **0.2** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11088..0x110c0` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11108..0x11140` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x111c8..0x11600` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x11280..0x1142c` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11418..0x11554` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x11418..0x11580` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x1141c..0x11590` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x115f4..0x1165c` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x115fc..0x116b4` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11c90..0x11d7c` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11c90..0x11e94` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x11cd0..0x11cfc` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x11e68..0x12098` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x11e68..0x120ac` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x121dc..0x12494` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x121dc..0x124cc` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gdn_verify_straight` | `0x1229c..0x124d8` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gdn_verify_straight` | `0x12754..0x12b04` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x12754..0x12b18` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gdn_verify_straight` | `0x12818..0x12a84` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0x12818..0x12a98` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gdn_verify_straight` | `0x12b08..0x12db4` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gdn_verify_straight` | `0x12bb4..0x12c9c` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gdn_verify_straight` | `0x12c88..0x12d3c` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x12c88..0x12d68` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x12c8c..0x12d78` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gdn_verify_straight` | `0x12da0..0x12ebc` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gdn_verify_straight` | `0x12da0..0x12eec` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x131a8..0x13294` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x131a8..0x133ac` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x131e8..0x13214` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x13380..0x135b0` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x13380..0x135c4` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x136f4..0x139ac` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x136f4..0x139e4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x137b4..0x139f0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gqa_verify_straight` | `0x13c6c..0x1401c` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x13c6c..0x14030` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x13d30..0x13f9c` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x13d30..0x13fb0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x14020..0x142cc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x140cc..0x141b4` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x141a0..0x14254` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x141a0..0x14280` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x141a4..0x14290` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x142b8..0x143d4` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x142b8..0x14404` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x145b8..0x148a4` | `FMA_STREAM_OR_GDN` | 146 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x145b8..0x148d4` | `FMA_STREAM_OR_GDN` | 158 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x14690..0x14834` | `FMA_STREAM_OR_GDN` | 78 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x14690..0x14848` | `FMA_STREAM_OR_GDN` | 81 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x149e0..0x14b8c` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x14b78..0x14cb4` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14b78..0x14ce0` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14b7c..0x14cf0` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x14d54..0x14dbc` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x14d5c..0x14e14` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x150dc..0x154d8` | `FMA_STREAM_OR_GDN` | 193 | 0/0 | 4 (0) | 6 | **0.0** | 0/0 | 8 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(4/iter), QTR_ALU(8/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x15278..0x152b0` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15470..0x154bc` | `MEM_COPY_OR_NORM` | 15 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x154fc..0x15544` | `MEM_COPY_OR_NORM` | 16 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x156ec..0x157a8` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x156ec..0x157d4` | `MEM_COPY_OR_NORM` | 46 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x158e0..0x1591c` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x15b6c..0x15db8` | `MEM_COPY_OR_NORM` | 131 | 0/0 | 5 (0) | 6 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x1616c..0x162fc` | `LDS_STAGE` | 75 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x1616c..0x1632c` | `LDS_STAGE` | 84 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x16394..0x165a4` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x16394..0x165d8` | `FMA_STREAM_OR_GDN` | 115 | 0/0 | 3 (0) | 3 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(3/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x16bf4..0x16d84` | `LDS_STAGE` | 75 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x16bf4..0x16db4` | `LDS_STAGE` | 84 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 1 | OK |
| `vj_vm_gqa_verify_straight` | `0x16ef8..0x17068` | `MEM_COPY_OR_NORM` | 75 | 0/1 | 1 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x16ef8..0x170a8` | `MEM_COPY_OR_NORM` | 91 | 0/1 | 1 (0) | 3 | **0.3** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x16f60..0x16f98` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x16fdc..0x17014` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17098..0x174d0` | `WEIGHT_STREAM_DOT4` | 202 | 2/0 | 2 (2) | 3 | **0.7** | 16/0 | 1 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x17150..0x172fc` | `MEM_COPY_OR_NORM` | 75 | 2/0 | 2 (2) | 3 | **0.7** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x172e8..0x17424` | `WEIGHT_STREAM_DOT4` | 57 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x172e8..0x17450` | `WEIGHT_STREAM_DOT4` | 68 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x172ec..0x17460` | `WEIGHT_STREAM_DOT4` | 71 | 0/0 | 0 (0) | 0 | **0.0** | 16/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x174c4..0x1752c` | `LDS_STAGE` | 22 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x174cc..0x17584` | `LDS_STAGE` | 37 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17a90..0x17b7c` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17a90..0x17c94` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x17ad0..0x17afc` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x17c68..0x17e98` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x17c68..0x17eac` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x17fe4..0x1829c` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x17fe4..0x182d4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_gqa_verify_straight` | `0x180a4..0x182e0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_gqa_verify_straight` | `0x1855c..0x1890c` | `FMA_STREAM_OR_GDN` | 182 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x1855c..0x18920` | `FMA_STREAM_OR_GDN` | 187 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_gqa_verify_straight` | `0x18620..0x1888c` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x18620..0x188a0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_gqa_verify_straight` | `0x18910..0x18bbc` | `WEIGHT_STREAM_DOT4` | 139 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_gqa_verify_straight` | `0x189bc..0x18aa4` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_gqa_verify_straight` | `0x18a90..0x18b44` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x18a90..0x18b70` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x18a94..0x18b80` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_gqa_verify_straight` | `0x18ba8..0x18cc4` | `FMA_STREAM_OR_GDN` | 58 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_gqa_verify_straight` | `0x18ba8..0x18cf4` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0x9fa8..0xa094` | `LDS_STAGE` | 50 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0x9fa8..0xa1ac` | `FMA_STREAM_OR_GDN` | 106 | 0/0 | 1 (0) | 2 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0x9fe8..0xa014` | `MEM_COPY_OR_NORM` | 9 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xa180..0xa3b0` | `FMA_STREAM_OR_GDN` | 109 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_head_verify_straight` | `0xa180..0xa3c4` | `FMA_STREAM_OR_GDN` | 112 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 1 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(2/iter) |
| `vj_vm_head_verify_straight` | `0xa4f4..0xa7ac` | `FMA_STREAM_OR_GDN` | 134 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_head_verify_straight` | `0xa4f4..0xa7e4` | `FMA_STREAM_OR_GDN` | 145 | 0/2 | 2 (0) | 3 | **0.7** | 0/0 | 4 | LOW_MLP(x4/wait=0.7), NARROW_LOADS(2/iter), QTR_ALU(4/iter) |
| `vj_vm_head_verify_straight` | `0xa5b4..0xa7f0` | `LDS_STAGE` | 110 | 0/0 | 0 (0) | 3 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_head_verify_straight` | `0xaaa4..0xae3c` | `FMA_STREAM_OR_GDN` | 175 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(1) |
| `vj_vm_head_verify_straight` | `0xab60..0xadcc` | `FMA_STREAM_OR_GDN` | 113 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_head_verify_straight` | `0xab60..0xade0` | `FMA_STREAM_OR_GDN` | 116 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 3 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(3/iter) |
| `vj_vm_head_verify_straight` | `0xaf40..0xb368` | `WEIGHT_STREAM_DOT4` | 217 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xaf40..0xb370` | `WEIGHT_STREAM_DOT4` | 219 | 1/0 | 2 (1) | 3 | **0.3** | 8/0 | 3 | LOW_MLP(x4/wait=0.3), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter), QTR_ALU(3/iter), BARRIER_IN_LOOP(2) |
| `vj_vm_head_verify_straight` | `0xaf74..0xb220` | `WEIGHT_STREAM_DOT4` | 138 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb020..0xb108` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xb0f4..0xb1a8` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb0f4..0xb1d4` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb0f8..0xb1e4` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xb208..0xb340` | `FMA_STREAM_OR_GDN` | 63 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xb208..0xb358` | `FMA_STREAM_OR_GDN` | 68 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_head_verify_straight` | `0xb5fc..0xb63c` | `MEM_COPY_OR_NORM` | 12 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xb670..0xb6b0` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xb7a4..0xba30` | `WEIGHT_STREAM_DOT4` | 119 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb7a4..0xba3c` | `WEIGHT_STREAM_DOT4` | 122 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb7b8..0xb9f0` | `WEIGHT_STREAM_DOT4` | 102 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb7bc..0xb9d0` | `WEIGHT_STREAM_DOT4` | 95 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb7d0..0xb9b4` | `WEIGHT_STREAM_DOT4` | 84 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xb820..0xb95c` | `WEIGHT_STREAM_DOT4` | 49 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xbc98..0xbd7c` | `MEM_COPY_OR_NORM` | 51 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbc98..0xbd88` | `MEM_COPY_OR_NORM` | 54 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbc9c..0xbd44` | `MEM_COPY_OR_NORM` | 38 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbcb0..0xbd38` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbcb4..0xbd20` | `MEM_COPY_OR_NORM` | 24 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xbcc8..0xbd00` | `MEM_COPY_OR_NORM` | 12 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xc818..0xc8a8` | `MEM_COPY_OR_NORM` | 29 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 3 | OK |
| `vj_vm_head_verify_straight` | `0xc8d4..0xc964` | `MEM_COPY_OR_NORM` | 28 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_head_verify_straight` | `0xca2c..0xccb4` | `WEIGHT_STREAM_DOT4` | 131 | 1/0 | 1 (1) | 1 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_head_verify_straight` | `0xcaa8..0xcb94` | `MEM_COPY_OR_NORM` | 42 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcb80..0xcc34` | `WEIGHT_STREAM_DOT4` | 35 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xcb80..0xcc60` | `WEIGHT_STREAM_DOT4` | 46 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xcb84..0xcc70` | `WEIGHT_STREAM_DOT4` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 8/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_head_verify_straight` | `0xcc84..0xce44` | `LDS_STAGE` | 102 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcc94..0xce4c` | `LDS_STAGE` | 100 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcc94..0xce80` | `LDS_STAGE` | 112 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcc9c..0xcd54` | `LDS_STAGE` | 40 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcc9c..0xcd88` | `LDS_STAGE` | 52 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xcca8..0xcd34` | `LDS_STAGE` | 29 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd08c..0xd108` | `MEM_COPY_OR_NORM` | 26 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd08c..0xd118` | `MEM_COPY_OR_NORM` | 30 | 0/0 | 2 (0) | 2 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd3dc..0xd4bc` | `LDS_STAGE` | 49 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd3e8..0xd4d8` | `LDS_STAGE` | 53 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_head_verify_straight` | `0xd3fc..0xd4dc` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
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
| `vj_vm_moe_tp_verify_straight` | `0x7834..0x7954` | `MEM_COPY_OR_NORM` | 62 | 4/0 | 4 (4) | 3 | **1.3** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x7834..0x7c14` | `WEIGHT_STREAM_DOT8` | 202 | 4/2 | 6 (4) | 9 | **0.7** | 0/16 | 0 | LOW_MLP(x4/wait=0.7), USHORT_SCALES(4/iter), NARROW_LOADS(6/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7944..0x7ba4` | `WEIGHT_STREAM_DOT8` | 117 | 0/2 | 2 (0) | 6 | **0.3** | 0/16 | 0 | LOW_MLP(x4/wait=0.3), NARROW_LOADS(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7958..0x7c10` | `WEIGHT_STREAM_DOT8` | 139 | 0/2 | 2 (0) | 6 | **0.3** | 0/16 | 0 | LOW_MLP(x4/wait=0.3), NARROW_LOADS(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x7c2c..0x7d14` | `LDS_STAGE` | 45 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x7c2c..0x7d90` | `LDS_STAGE` | 67 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8234..0x84b0` | `LDS_STAGE` | 117 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x89b8..0x8c6c` | `LDS_STAGE` | 135 | 0/2 | 3 (0) | 4 | **0.5** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x89b8..0x8d04` | `LDS_STAGE` | 167 | 0/2 | 3 (0) | 5 | **0.4** | 0/0 | 2 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8a30..0x8a94` | `MEM_COPY_OR_NORM` | 17 | 0/1 | 1 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8aec..0x8b24` | `MEM_COPY_OR_NORM` | 10 | 0/1 | 0 (0) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8b64..0x8b9c` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8e74..0x8ef0` | `MEM_COPY_OR_NORM` | 28 | 1/0 | 1 (1) | 1 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x8ed4..0x90c8` | `WEIGHT_STREAM_DOT8` | 107 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x8ed4..0x90d8` | `WEIGHT_STREAM_DOT8` | 111 | 0/0 | 0 (0) | 1 | **0.0** | 0/4 | 2 | LOW_MLP(x4/wait=0.0), QTR_ALU(2/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x9174..0x91cc` | `MEM_COPY_OR_NORM` | 19 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x9174..0x9338` | `WEIGHT_STREAM_DOT4` | 89 | 1/0 | 1 (1) | 1 | **1.0** | 4/0 | 0 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter) |
| `vj_vm_moe_tp_verify_straight` | `0x91c0..0x92f0` | `WEIGHT_STREAM_DOT4` | 56 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x91c0..0x931c` | `WEIGHT_STREAM_DOT4` | 67 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x91d0..0x9334` | `WEIGHT_STREAM_DOT4` | 69 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x920c..0x92a0` | `WEIGHT_STREAM_DOT4` | 23 | 0/0 | 0 (0) | 1 | **0.0** | 4/0 | 0 | LOW_MLP(x4/wait=0.0) |
| `vj_vm_moe_tp_verify_straight` | `0x93a0..0x9450` | `LDS_STAGE` | 39 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_moe_tp_verify_straight` | `0x93b4..0x9494` | `LDS_STAGE` | 51 | 0/0 | 0 (0) | 0 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x18e40..0x1905c` | `FMA_STREAM_OR_GDN` | 103 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x18e40..0x190ac` | `FMA_STREAM_OR_GDN` | 117 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(1/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19218..0x1949c` | `WEIGHT_STREAM_DOT4` | 136 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19278..0x192e4` | `MEM_COPY_OR_NORM` | 23 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 1 | OK |
| `vj_vm_ple_verify_straight` | `0x19278..0x19468` | `WEIGHT_STREAM_DOT4` | 100 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x192d8..0x19420` | `WEIGHT_STREAM_DOT4` | 63 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x192d8..0x1944c` | `WEIGHT_STREAM_DOT4` | 74 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x192e8..0x19464` | `WEIGHT_STREAM_DOT4` | 76 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19308..0x193bc` | `WEIGHT_STREAM_DOT4` | 28 | 0/1 | 0 (0) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0) |
| `vj_vm_ple_verify_straight` | `0x19630..0x198b0` | `WEIGHT_STREAM_DOT4` | 135 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x19690..0x19700` | `MEM_COPY_OR_NORM` | 24 | 1/0 | 1 (1) | 0 | **1.0** | 0/0 | 1 | OK |
| `vj_vm_ple_verify_straight` | `0x19690..0x1987c` | `WEIGHT_STREAM_DOT4` | 99 | 1/1 | 2 (1) | 2 | **1.0** | 8/0 | 1 | LOW_MLP(x4/wait=1.0), USHORT_SCALES(1/iter), NARROW_LOADS(2/iter) |
| `vj_vm_ple_verify_straight` | `0x196f4..0x19834` | `WEIGHT_STREAM_DOT4` | 61 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x196f4..0x19860` | `WEIGHT_STREAM_DOT4` | 72 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19704..0x19878` | `WEIGHT_STREAM_DOT4` | 74 | 0/1 | 1 (0) | 2 | **0.5** | 8/0 | 0 | LOW_MLP(x4/wait=0.5), NARROW_LOADS(1/iter) |
| `vj_vm_ple_verify_straight` | `0x19720..0x197d4` | `WEIGHT_STREAM_DOT4` | 28 | 0/1 | 0 (0) | 1 | **1.0** | 8/0 | 0 | LOW_MLP(x4/wait=1.0) |
| `vj_vm_ple_verify_straight` | `0x19bbc..0x19c60` | `MEM_COPY_OR_NORM` | 33 | 0/0 | 4 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a03c..0x1a098` | `MEM_COPY_OR_NORM` | 17 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a1b4..0x1a234` | `MEM_COPY_OR_NORM` | 27 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a414..0x1a6b4` | `FMA_STREAM_OR_GDN` | 144 | 0/0 | 8 (0) | 5 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(8/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1a414..0x1a6e0` | `FMA_STREAM_OR_GDN` | 155 | 0/0 | 8 (0) | 5 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(8/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1a414..0x1a714` | `FMA_STREAM_OR_GDN` | 166 | 0/0 | 9 (0) | 6 | **0.0** | 0/0 | 2 | LOW_MLP(x4/wait=0.0), NARROW_LOADS(9/iter), QTR_ALU(2/iter) |
| `vj_vm_ple_verify_straight` | `0x1a550..0x1a590` | `MEM_COPY_OR_NORM` | 15 | 0/0 | 2 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a5b8..0x1a5f0` | `MEM_COPY_OR_NORM` | 11 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |
| `vj_vm_ple_verify_straight` | `0x1a6e4..0x1a710` | `MEM_COPY_OR_NORM` | 10 | 0/0 | 1 (0) | 1 | **0.0** | 0/0 | 0 | OK |

## 2B. Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (Every `tile_flag_sync`)
| # | Barrier After Phase | Barrier Wait ms | Phase Total ms | Net Compute ms | Imbalance % | Net GB/s | Diagnosis |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p1_rtr_sh` | **0.742** | 1.099 | 0.357 | **67.5%** | 276 | `WG_IMBALANCE_SEVERE` |
| 2 | `gdn.delta_gnorm` | **0.263** | 0.650 | 0.387 | **40.5%** | 102 | `WG_IMBALANCE_SEVERE` |
| 3 | `moe.p23_topk_gu` | **0.124** | 2.684 | 2.560 | **4.6%** | 97 | `BARRIER_FIXED_TAX` |
| 4 | `moe.p4_down` | **0.123** | 1.032 | 0.910 | **11.9%** | 144 | `BARRIER_FIXED_TAX` |
| 5 | `gdn.ssm_out` | **0.060** | 0.415 | 0.355 | **14.5%** | 124 | `BARRIER_FIXED_TAX` |
| 6 | `gdn.qkvz_conv_ba` | **0.054** | 1.190 | 1.136 | **4.5%** | 117 | `BARRIER_FIXED_TAX` |
| 7 | `gdn.hc_attn_norm` | **0.046** | 0.208 | 0.163 | **21.9%** | 42 | `WAVE_TAIL_OR_SKEW` |
| 8 | `head.lm_gemv` | **0.040** | 0.202 | 0.162 | **19.6%** | 610 | `WAVE_TAIL_OR_SKEW` |
| 9 | `gdn.hc_ffn_norm` | **0.039** | 0.222 | 0.183 | **17.6%** | 38 | `BARRIER_FIXED_TAX` |
| 10 | `gdn.hc_attn_down` | **0.036** | 0.340 | 0.304 | **10.6%** | 118 | `BARRIER_FIXED_TAX` |
| 11 | `gdn.hc_ffn_down` | **0.033** | 0.326 | 0.293 | **10.1%** | 123 | `BARRIER_FIXED_TAX` |
| 12 | `gqa.qkv` | **0.033** | 0.364 | 0.331 | **9.0%** | 107 | `BARRIER_FIXED_TAX` |
| 13 | `gdn.hc_attn_up` | **0.029** | 0.465 | 0.436 | **6.3%** | 81 | `BARRIER_FIXED_TAX` |
| 14 | `gqa.qknorm_kv` | **0.021** | 0.154 | 0.133 | **13.3%** | 3 | `BARRIER_FIXED_TAX` |
| 15 | `gqa.hc_attn_norm` | **0.012** | 0.078 | 0.066 | **15.1%** | 35 | `BARRIER_FIXED_TAX` |
| 16 | `gqa.hc_ffn_norm` | **0.012** | 0.079 | 0.067 | **15.2%** | 34 | `BARRIER_FIXED_TAX` |
| 17 | `gqa.hc_attn_down` | **0.011** | 0.111 | 0.100 | **10.1%** | 120 | `BARRIER_FIXED_TAX` |
| 18 | `gqa.hc_attn_up` | **0.011** | 0.182 | 0.170 | **6.3%** | 69 | `BARRIER_FIXED_TAX` |
| 19 | `gqa.hc_ffn_down` | **0.011** | 0.108 | 0.096 | **10.6%** | 124 | `BARRIER_FIXED_TAX` |
| 20 | `gqa.o_proj` | **0.009** | 0.167 | 0.158 | **5.2%** | 93 | `BARRIER_FIXED_TAX` |
| 21 | `head.hc_up` | **0.009** | 0.048 | 0.039 | **19.0%** | 30 | `WAVE_TAIL_OR_SKEW` |
| 22 | `gqa.flash_gnorm` | **0.007** | 0.338 | 0.331 | **2.1%** | 6 | `BARRIER_FIXED_TAX` |
| 23 | `head.hc_norm` | **0.001** | 0.008 | 0.007 | **14.3%** | 35 | `BARRIER_FIXED_TAX` |
| 24 | `head.hc_down` | **0.001** | 0.011 | 0.010 | **8.9%** | 118 | `BARRIER_FIXED_TAX` |

## 3. Recursive Bottleneck Findings (54 of 54 Total, Ranked by Recoverable Impact)
- **`BN-01` [CRITICAL] `REPLICATED_3X_COMPUTE` on `sys.replicated_hc_router` (~`2.62 ms`):** All 3 GPUs redundantly compute 309.8 MB (3.93 ms/step) of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)`
  - *Surgery:* Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).
- **`BN-02` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p23_topk_gu` (~`2.39 ms`):** 2.68 ms vs 0.29 ms roofline (92 GB/s = 11.0% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (58 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-03` [HIGH] `EXPERT_UNION_EXPLOSION` on `moe.p23_topk_gu + moe.p4_down` (~`1.95 ms`):** Across 40 MoE layers at M=3, unique active experts U=16.8 mean (min=9, p95=21, max=24 at L39), multiplying MoE HBM2 traffic by 2.10x vs M=1 (top_k=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)`
  - *Surgery:* Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.
- **`BN-04` [CRITICAL] `BARRIER_SPIN_TAX` on `sys.barriers_all_80` (~`1.64 ms`):** Measured 1.64 ms/step (13.0% of GPU verify) spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN=0.53, GQA=0.12, MoE=0.93, Head=0.05 ms).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync`
  - *Surgery:* Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.
- **`BN-05` [HIGH] `HOST_SERIAL_TAX` on `host.mtp_draft` (~`1.07 ms`):** Host/serial phase `host.mtp_draft` takes 1.07 ms/step (7.3% of wall step).
  - *Where:* `core/vm_engine.cpp:mtp_run(blk.40)`
  - *Surgery:* Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.
- **`BN-06` [CRITICAL] `HBM2_MLP_STARVED` on `gdn.qkvz_conv_ba` (~`1.03 ms`):** 1.19 ms vs 0.16 ms roofline (112 GB/s = 13.3% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-07` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p1_rtr_sh` (~`0.98 ms`):** 1.10 ms vs 0.12 ms roofline (90 GB/s = 10.7% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (58 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-08` [CRITICAL] `HBM2_MLP_STARVED` on `moe.p4_down` (~`0.88 ms`):** 1.03 ms vs 0.16 ms roofline (127 GB/s = 15.1% HBM2). ISA (vj_vm_moe_tp_verify_straight): avg VMEM burst=1.6 loads before vmcnt(0) (58 stalls), x4_nt=11, x4_cached=9, narrow_loads=22 (ushort=8).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-09` [CRITICAL] `PCIE_PEER_WAIT` on `sys.pcie_bar0_all_80` (~`0.75 ms`):** Measured 0.75 ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers (out of 1.49 ms total AR+HcPost; remaining 0.73 ms is push+reduce+HcPost). Breakdown: GDN=0.26, GQA=0.08, MoE=0.42 ms.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.
- **`BN-10` [CRITICAL] `WG_IMBALANCE_BARRIER` on `moe.p1_rtr_sh` (~`0.74 ms`):** 0.742 ms of 1.099 ms (67.5%) spent spinning in tile_flag_sync; net compute is only 0.357 ms (276 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-11` [HIGH] `HBM2_MLP_STARVED` on `gdn.delta_gnorm` (~`0.60 ms`):** 0.65 ms vs 0.05 ms roofline (60 GB/s = 7.2% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-12` [HIGH] `NARROW_SCALE_LOADS` on `moe.p23_topk_gu` (~`0.60 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 22 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-13` [HIGH] `L1I_CACHE_BOXED` on `vj_vm_gqa_verify_straight` (~`0.50 ms`):** `vj_vm_gqa_verify_straight` uses 24060 / 24576 B L1I (516 B left); cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.
- **`BN-14` [HIGH] `TILE_ATOMIC_FENCE` on `moe.p23_topk_gu` (~`0.48 ms`):** vj_vm_moe_tp_verify_straight emits 3 global_atomic ops and 2 L1D flushes; split_k>1 round-trips intermediate FP32 activations through d->efq + __threadfence() + atomic_add on every tile.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 3 split_k)`
  - *Surgery:* Fuse Gate+Up -> SiLU -> Sub4 inside a single WG per 32-row block (split_k=1) or split Phase 3 into its own <=48 VGPR kernel with 1-row/wave.
- **`BN-15` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_up` (~`0.43 ms`):** 0.47 ms vs 0.04 ms roofline (75 GB/s = 8.9% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-16` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_up` (~`0.42 ms`):** 0.47 ms vs 0.04 ms roofline (76 GB/s = 9.0% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-17` [MEDIUM] `AQL_DISPATCH_BUBBLE` on `sys.aql_gaps` (~`0.42 ms`):** Measured 0.42 ms/step across 80 consecutive AQL inter-dispatch gaps (5.22 us/gap).
  - *Where:* `core/vm_engine.cpp:verify_batch(81 AQL dispatches)`
  - *Surgery:* Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).
- **`BN-18` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gdn_verify_straight` (~`0.40 ms`):** `vj_vm_gdn_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4505, lds_ops=184, swappc_calls=22.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-19` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_gqa_verify_straight` (~`0.40 ms`):** `vj_vm_gqa_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=4721, lds_ops=188, swappc_calls=21.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-20` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_head_verify_straight` (~`0.40 ms`):** `vj_vm_head_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=2963, lds_ops=126, swappc_calls=10.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-21` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_moe_tp_verify_straight` (~`0.40 ms`):** `vj_vm_moe_tp_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=3936, lds_ops=202, swappc_calls=8.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-22` [HIGH] `OCCUPANCY_VGPR_WALL` on `vj_vm_ple_verify_straight` (~`0.40 ms`):** `vj_vm_ple_verify_straight` runs at 63/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); insts=1324, lds_ops=37, swappc_calls=3.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_ple_verify_straight`
  - *Surgery:* Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.
- **`BN-23` [HIGH] `HBM2_MLP_STARVED` on `gdn.ssm_out` (~`0.36 ms`):** 0.41 ms vs 0.05 ms roofline (106 GB/s = 12.7% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-24` [MEDIUM] `RANK_STRAGGLER_SKEW` on `moe.p5_ar_hcpost` (~`0.34 ms`):** GPU 0 (0.78 ms) lags GPU 2 (0.44 ms) by 0.34 ms on `moe.p5_ar_hcpost` (per-rank ms: [0.78, 0.77, 0.44]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-25` [HIGH] `HBM2_MLP_STARVED` on `gqa.qkv` (~`0.32 ms`):** 0.36 ms vs 0.04 ms roofline (97 GB/s = 11.6% HBM2). ISA (vj_vm_gqa_verify_straight): avg VMEM burst=1.7 loads before vmcnt(0) (53 stalls), x4_nt=6, x4_cached=11, narrow_loads=42 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-26` [HIGH] `HOST_SERIAL_TAX` on `host.upload` (~`0.32 ms`):** Host/serial phase `host.upload` takes 0.32 ms/step (2.2% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(H2D upload)`
  - *Surgery:* Coalesce x/hc/pe/ar_host into a single pinned H2D upload (currently 4 separate uploads x 3 ranks = 12 PCIe H2D calls/step).
- **`BN-27` [HIGH] `HOST_SERIAL_TAX` on `host.rollback` (~`0.31 ms`):** Host/serial phase `host.rollback` takes 0.31 ms/step (2.1% of wall step).
  - *Where:* `core/vm_engine.cpp:restore_recurrent_slot`
  - *Surgery:* Keep GDN snapshot slots lazily indexed instead of copying on mismatch.
- **`BN-28` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_attn_down` (~`0.30 ms`):** 0.34 ms vs 0.04 ms roofline (106 GB/s = 12.6% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-29` [HIGH] `HBM2_MLP_STARVED` on `gdn.hc_ffn_down` (~`0.28 ms`):** 0.33 ms vs 0.04 ms roofline (110 GB/s = 13.1% HBM2). ISA (vj_vm_gdn_verify_straight): avg VMEM burst=1.8 loads before vmcnt(0) (57 stalls), x4_nt=8, x4_cached=8, narrow_loads=40 (ushort=6).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.
- **`BN-30` [CRITICAL] `WG_IMBALANCE_BARRIER` on `gdn.delta_gnorm` (~`0.26 ms`):** 0.263 ms of 0.650 ms (40.5%) spent spinning in tile_flag_sync; net compute is only 0.387 ms (102 GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.
- **`BN-31` [HIGH] `NARROW_SCALE_LOADS` on `gdn.qkvz_conv_ba` (~`0.26 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-32` [MEDIUM] `HOST_SERIAL_TAX` on `host.emb_ple` (~`0.25 ms`):** Host/serial phase `host.emb_ple` takes 0.25 ms/step (1.7% of wall step).
  - *Where:* `core/vm_engine.cpp:verify_batch(emb+PLE)`
  - *Surgery:* Keep embedding + PLE rows pinned in GPU VRAM (or prefetch next likely MTP token rows on CPU while GPU runs verify).
- **`BN-33` [HIGH] `NARROW_SCALE_LOADS` on `moe.p1_rtr_sh` (~`0.24 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 22 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-34` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p23_topk_gu` (~`0.24 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-35` [MEDIUM] `HOST_SERIAL_TAX` on `host.other` (~`0.24 ms`):** Host/serial phase `host.other` takes 0.24 ms/step (1.6% of wall step).
  - *Where:* `core/vm_engine.cpp:generate(loop+cascade+detok)`
  - *Surgery:* Audit generate() loop: vector allocations in verify_batch (rows_x/rows_hc/bar_host/all_prows allocated fresh every step!).
- **`BN-36` [HIGH] `NARROW_SCALE_LOADS` on `moe.p4_down` (~`0.22 ms`):** ISA has 8 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 22 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-37` [MEDIUM] `RANK_STRAGGLER_SKEW` on `gdn.ar_hcpost` (~`0.16 ms`):** GPU 0 (0.51 ms) lags GPU 2 (0.36 ms) by 0.16 ms on `gdn.ar_hcpost` (per-rank ms: [0.51, 0.43, 0.36]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-38` [HIGH] `NARROW_SCALE_LOADS` on `gdn.delta_gnorm` (~`0.15 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-39` [MEDIUM] `RANK_STRAGGLER_SKEW` on `moe.p23_topk_gu` (~`0.14 ms`):** GPU 2 (2.68 ms) lags GPU 0 (2.55 ms) by 0.14 ms on `moe.p23_topk_gu` (per-rank ms: [2.55, 2.58, 2.68]).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)`
  - *Surgery:* Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.
- **`BN-40` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_up` (~`0.11 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-41` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_up` (~`0.11 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-42` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.qkvz_conv_ba` (~`0.10 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-43` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p1_rtr_sh` (~`0.10 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-44` [HIGH] `NARROW_SCALE_LOADS` on `gdn.ssm_out` (~`0.09 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-45` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p4_down` (~`0.09 ms`):** ISA contains 62 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-46` [HIGH] `NARROW_SCALE_LOADS` on `gqa.qkv` (~`0.08 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 42 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-47` [MEDIUM] `QUARTER_RATE_ALU` on `moe.p5_ar_hcpost` (~`0.08 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-48` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_attn_down` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-49` [HIGH] `NARROW_SCALE_LOADS` on `gdn.hc_ffn_down` (~`0.07 ms`):** ISA has 6 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 40 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.
- **`BN-50` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.delta_gnorm` (~`0.06 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-51` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.ar_hcpost` (~`0.05 ms`):** ISA contains 26 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-52` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.hc_ffn_up` (~`0.04 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-53` [MEDIUM] `QUARTER_RATE_ALU` on `gdn.hc_attn_up` (~`0.04 ms`):** ISA contains 67 quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)`
  - *Surgery:* Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.
- **`BN-54` [HIGH] `NARROW_SCALE_LOADS` on `head.lm_gemv` (~`0.02 ms`):** ISA has 3 scalar/narrow 16-bit loads (global/buffer_load_ushort) and 16 total narrow loads competing in VMEM queue with dwordx4 weight streams.
  - *Where:* `ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight(lm_head)`
  - *Surgery:* Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.

## 4. Measured Sub-Phase Table (All Phases Across All 81 Launches)
| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1 | `moe.p23_topk_gu` | 2.68 | 0.29 | **2.39** | 247.8 | 92 | 11.0% | VGPR63, LOW_HBM_EFF |
| 2 | `host.mtp_draft` | 1.07 | 0.00 | **1.07** | 0.0 | 0 | 0.0% | MTP_SERIAL |
| 3 | `gdn.qkvz_conv_ba` | 1.19 | 0.16 | **1.03** | 133.4 | 112 | 13.3% | VGPR63, LOW_HBM_EFF |
| 4 | `moe.p1_rtr_sh` | 1.10 | 0.12 | **0.98** | 98.6 | 90 | 10.7% | REPLICATED_3X, WG_IMBALANCE(68%_bar), VGPR63, LOW_HBM_EFF |
| 5 | `moe.p4_down` | 1.03 | 0.16 | **0.88** | 131.2 | 127 | 15.1% | VGPR63, LOW_HBM_EFF |
| 6 | `moe.p5_ar_hcpost` | 0.78 | 0.01 | **0.77** | 8.8 | 11 | 1.3% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 7 | `gdn.delta_gnorm` | 0.65 | 0.05 | **0.60** | 39.3 | 60 | 7.2% | WG_IMBALANCE(40%_bar), VGPR63, LOW_HBM_EFF |
| 8 | `gdn.ar_hcpost` | 0.51 | 0.01 | **0.51** | 6.6 | 13 | 1.5% | PCIE_BAR0, RANK0_SKEW, VGPR63 |
| 9 | `gdn.hc_ffn_up` | 0.47 | 0.04 | **0.43** | 35.4 | 75 | 8.9% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 10 | `gdn.hc_attn_up` | 0.47 | 0.04 | **0.42** | 35.4 | 76 | 9.0% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 11 | `sys.aql_gaps` | 0.42 | 0.00 | **0.42** | 0.0 | 0 | 0.0% | AQL_BUBBLE |
| 12 | `gdn.ssm_out` | 0.41 | 0.05 | **0.36** | 44.2 | 106 | 12.7% | VGPR63, LOW_HBM_EFF |
| 13 | `gqa.flash_gnorm` | 0.34 | 0.00 | **0.34** | 2.0 | 6 | 0.7% | L1I_BOXED(516B), VGPR63 |
| 14 | `gqa.qkv` | 0.36 | 0.04 | **0.32** | 35.4 | 97 | 11.6% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 15 | `host.upload` | 0.32 | 0.00 | **0.32** | 0.0 | 0 | 0.0% | HOST_H2D |
| 16 | `host.rollback` | 0.31 | 0.00 | **0.31** | 0.0 | 0 | 0.0% | LUMOTREE_ROLLBACK |
| 17 | `gdn.hc_attn_down` | 0.34 | 0.04 | **0.30** | 35.9 | 106 | 12.6% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 18 | `gdn.hc_ffn_down` | 0.33 | 0.04 | **0.28** | 35.9 | 110 | 13.1% | REPLICATED_3X, VGPR63, LOW_HBM_EFF |
| 19 | `host.emb_ple` | 0.25 | 0.00 | **0.25** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 20 | `host.other` | 0.24 | 0.00 | **0.24** | 0.0 | 0 | 0.0% | HOST_OVERHEAD |
| 21 | `gdn.hc_ffn_norm` | 0.22 | 0.01 | **0.21** | 6.9 | 31 | 3.7% | REPLICATED_3X, VGPR63 |
| 22 | `gdn.hc_attn_norm` | 0.21 | 0.01 | **0.20** | 6.9 | 33 | 3.9% | REPLICATED_3X, VGPR63 |
| 23 | `gqa.ar_hcpost` | 0.19 | 0.00 | **0.19** | 2.2 | 12 | 1.4% | PCIE_BAR0, RANK0_SKEW, L1I_BOXED(516B), VGPR63 |
| 24 | `gqa.hc_attn_up` | 0.18 | 0.01 | **0.17** | 11.8 | 65 | 7.7% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 25 | `gqa.hc_ffn_up` | 0.17 | 0.01 | **0.16** | 11.8 | 69 | 8.2% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 26 | `gqa.qknorm_kv` | 0.15 | 0.00 | **0.15** | 0.4 | 2 | 0.3% | L1I_BOXED(516B), VGPR63 |
| 27 | `gqa.o_proj` | 0.17 | 0.02 | **0.15** | 14.8 | 88 | 10.5% | L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 28 | `gqa.hc_attn_down` | 0.11 | 0.01 | **0.10** | 12.0 | 108 | 12.8% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 29 | `gqa.hc_ffn_down` | 0.11 | 0.01 | **0.09** | 12.0 | 111 | 13.2% | REPLICATED_3X, L1I_BOXED(516B), VGPR63, LOW_HBM_EFF |
| 30 | `head.lm_gemv` | 0.20 | 0.12 | **0.08** | 99.0 | 490 | 58.3% | RANK2_SKEW, VGPR63 |
| 31 | `gqa.hc_ffn_norm` | 0.08 | 0.00 | **0.08** | 2.3 | 29 | 3.4% | REPLICATED_3X, L1I_BOXED(516B), VGPR63 |
| 32 | `gqa.hc_attn_norm` | 0.08 | 0.00 | **0.07** | 2.3 | 30 | 3.5% | REPLICATED_3X, RANK1_SKEW, L1I_BOXED(516B), VGPR63 |
| 33 | `host.download` | 0.05 | 0.00 | **0.05** | 0.0 | 0 | 0.0% | HOST_D2H |
| 34 | `head.hc_up` | 0.05 | 0.00 | **0.05** | 1.2 | 25 | 2.9% | REPLICATED_3X, VGPR63 |
| 35 | `sys.l0_bytecode` | 0.03 | 0.00 | **0.03** | 0.0 | 0 | 0.0% | BYTECODE_L0 |
| 36 | `head.hc_down` | 0.01 | 0.00 | **0.01** | 1.2 | 107 | 12.7% | REPLICATED_3X, VGPR63 |
| 37 | `head.hc_norm` | 0.01 | 0.00 | **0.01** | 0.2 | 30 | 3.5% | REPLICATED_3X, RANK1_SKEW, VGPR63 |
| 38 | `head.argmax` | 0.01 | 0.00 | **0.01** | 0.0 | 1 | 0.1% | VGPR63 |

## 5. Per-Rank Totals & Hardware Health
- **GPU 0:** span=`12.52 ms` (GDN=`4.58`, GQA=`1.88`, MoE=`5.37`, Head=`0.27`, AQL=`0.39`) | bar_wait=`1.60 ms`, pcie_wait=`0.75 ms`
- **GPU 1:** span=`12.49 ms` (GDN=`4.58`, GQA=`1.88`, MoE=`5.36`, Head=`0.26`, AQL=`0.38`) | bar_wait=`1.59 ms`, pcie_wait=`0.52 ms`
- **GPU 2:** span=`12.51 ms` (GDN=`4.63`, GQA=`1.89`, MoE=`5.26`, Head=`0.27`, AQL=`0.42`) | bar_wait=`1.64 ms`, pcie_wait=`0.24 ms`
- `card0`: power=`36.0 W`, TMem=`39.0 C`, mclk=`2: 1000Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card1`: power=`41.0 W`, TMem=`40.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`
- `card3`: power=`37.0 W`, TMem=`43.0 C`, mclk=`2: 1140Mhz *`, sclk=`8: 1725Mhz *`, ras=`ue: 0; ce: 0; de: 0`

## 6. Per-Layer MoE Unique Experts `U` (Layers 0..39)
`L0:19.6, L1:16.8, L2:17.6, L3:15.4, L4:16.7, L5:16.6, L6:14.8, L7:15.4, L8:15.8, L9:17.1, L10:15.9, L11:16.5, L12:17.5, L13:18.6, L14:18, L15:15.6, L16:16.8, L17:17.6, L18:18.4, L19:13.9, L20:14.4, L21:16.2, L22:17.6, L23:16.9, L24:15, L25:15.8, L26:18.0, L27:15, L28:16, L29:15.1, L30:16.3, L31:16.4, L32:16.3, L33:18.2, L34:18.1, L35:18.2, L36:18.9, L37:16.7, L38:18.3, L39:19.9`
