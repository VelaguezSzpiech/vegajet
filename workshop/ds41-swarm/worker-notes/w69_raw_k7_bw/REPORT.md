# w69 — raw K7 (`vj_ds41_raw_k7.hsaco`) 6-WG LDS + batched x4 bandwidth optimization

Strictly offline (CPU + compilers + Python only). No `/dev/kfd`, no `gpuq`, no
writes to `/srv/dev-bulk/vj-ds41-swarm/repo`. All outputs are staged here.

## Deliverables

- `vj_ds41_raw_k7.hsaco` — drop-in gfx906 code object (exports exactly
  `vj_ds41_raw_gu`, `vj_ds41_raw_down`, `vj_ds41_raw_down_compute`).
- `vj_ds41_k7_v3.hip`, `vj_ds41_raw_k7.hiph` — modified source files.
- `oracle.cpp` / `oracle` — CPU bit-exact parity oracle (built offline, source
  runs in ~0.3 s).
- `gate.txt`, `audit.txt`, `abi_compare.txt`, `oracle.log` — captured evidence.
- `build.sh` — exact offline compile + unbundle commands.

## 1. LDS shrink: 13,304 B → 10,008 B (6 WGs/CU, +50% occupancy)

The old `DownLds` stored each 32-code block in a 48 B `uint32_t` pack slot
(12 dwords: lo/hi `uint4` + meta `uint2` + 2 unused dwords) and kept
`ed[7][86]` for the whole tile. On gfx906's 64 KB LDS this capped the down
kernels at **4 WGs/CU (16 waves/CU)**.

New compact raw layout (`VJ_RAW_DOWN_COMPACT`, used by both
`vj_ds41_raw_down` and `vj_ds41_raw_down_compute`):

| region | layout | bytes |
|---|---|---:|
| codes | `uint4[2]` per block, 7 slots × 32 max blocks (32 B/block) | 7,168 |
| meta | `uint2` per block (`float scale`, `int32 sum`) | 1,792 |
| ed | `float ed[7][32]` WG-local rows | 896 |
| misc | ids/weights/post/comb/abort_flag (+16 B align) | 132 |
| **total** | `.group_segment_fixed_size` = **10,000 B** (down: 10,008 B) | **≤ 10,880 B** |

Why `ed[7][32]` is exact: in the raw path each tile is split across 3 WGs
(`blockIdx.x % 3`), and each WG owns exactly 2 stripes = 32 rows (the 60th
tile has `valid=46` rows; WG2 has no units). `ed` is indexed by
`row_pair(stripe - first_stripe, lane)` instead of the tile-absolute row, and
the combine reads `rl = 2*tid`. The codegen reproduces the same values and
the oracle verifies full coverage over all 60 tiles / 86 and 46 valid rows /
7 slots: every row is written and combined exactly once with `row_rel < 32`.

Result: `6 × 10,008 = 60,048 B < 65,536 B`, so **6 WGs/CU (24 waves/CU)** fit,
the +50% occupancy target. `__launch_bounds__(512, 6)` is unchanged.

## 2. x4 batching / waits / dual-issue scheduling

- **GU (`vj_ds41_raw_gu`)**:
  - `stage_gu` now issues its 3 coalesced `buffer_load_dwordx4` activation
    chunks (tid, tid+512, tid+1024<1280) before one dependency barrier instead
    of one wait per loop iteration.  The oracle verifies all 8 chunks of every
    32-float block stay inside one phase and one 8-lane `ds_swizzle` group.
  - `burst<W4,32>` is unrolled into two straight-line 2-block groups
    (`lane`, `lane+32`, then `lane+64`, `lane+96`) plus the final
    (`lane+128`) pair, removing the loop/tail branches.  Each hot group keeps
    **4 × `buffer_load_dwordx4` + 4 scale loads** before its single wait.
- **DOWN (`vj_ds41_raw_down` / `_compute`)**:
  - New `pair24` fast path for the DS41 24-block geometry: each row issues
    **3 × `buffer_load_dwordx4` + 3 scale loads** in one dependency group,
    consumes blocks in the original `b = lane, +8, +16` FMA order, and the two
    rows are unrolled with a compiler barrier between them.
  - Generic fallback for other even `nblk` (2..32) is a single loop body that
    issues up to 3 × `buffer_load_dwordx4` plus scales per wait.
  - `coff24<W4>` uses a shift for W4 and `v_mul_u32_u24(12,b)` for Q3;
    `offset24(row, pitch)` uses `v_mul_u32_u24` for `row*pitch`.  There are
    **0 `v_mul_lo_u32`** in all three kernels.
  - Staging loads all metadata/ids/post/comb and activation codes before one
    dependency barrier (6 guarded `ld_b128` code vectors per thread); the
    prologue costs a single `vmcnt(0)`.
  - The rare inactive/out-of-range slot abort status store is deferred via a
    one-word LDS flag and written right after the existing compute barrier
    (`status_abort`, no extra wait; wrappers still end in
    `bar0::drain_own_stores()`), avoiding an extra `vmcnt(0)` while keeping
    the same value (`2u`) and drain semantics.

## 3. Before / after strict-gate + ISA audit metrics

Baseline = `/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco/vj_ds41_raw_k7.hsaco`
(40 VGPR / 0 spills / 0 FLAT / 0 MUL32 in audit).  Candidate = this
directory's `vj_ds41_raw_k7.hsaco`.  Both measured with the repo strict gate
and `--audit`.

| kernel | VGPR | LDS B | .text B | X4 | vmcnt(0) | x4/wait | MUL32 | spills | hazards |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vj_ds41_raw_gu` baseline | 40 | 7,808 | 5,844 | 15 | 7 | 2.14 | 0 | 0 | 0 |
| `vj_ds41_raw_gu` **candidate** | **38** | 7,808 | 8,492 | **23** | 8 | **2.88 PASS** | 0 | 0 | 0 |
| `vj_ds41_raw_down` baseline | 37 | 13,304 | 7,028 | 26 | 28 | 0.93 | 0 | 0 | 0 |
| `vj_ds41_raw_down` **candidate** | **40** | **10,008** | 10,672 | **24** | 22 | **1.09** | 0 | 0 | 0 |
| `vj_ds41_raw_down_compute` baseline | 38 | 13,296 | 3,464 | 22 | 12 | 1.83 | 0 | 0 | 0 |
| `vj_ds41_raw_down_compute` **candidate** | **40** | **10,000** | 8,404 | **24** | 8 | **3.00 PASS** | 0 | 0 | 0 |

Hard gates:
- `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I repo
  -DVJ_DS41_K7_V2_BUILD=1 -DVJ_DS41_RAW_K7=1` + `clang-offload-bundler
  --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906`: PASS.
- `vj_strict_gate.py --max-vgpr 40 --gate-bin-dir repo/build-gpu`: **PASS**
  (also PASS with `--abi-header repo/ops/kernels/vj_ds41_k7_v3.hpp --src`).
- 0 spills, 0 FLAT, 0 MUL32, 0 BFE64, 0 load-use/barrier/terminal hazards
  (`DRAIN OK HAZ 0`).  All three kernels are `<= 40 VGPR` and `.text <=
  10,672 B` (below the 16 KB L1I guideline and the 24,576 B gate ceiling).
- Export set and kernarg ABI identical to baseline:
  `vj_ds41_raw_gu` 112 B, `vj_ds41_raw_down` 256 B,
  `vj_ds41_raw_down_compute` 256 B (`abi_compare.txt`).

Note on `vj_ds41_raw_down`'s static x4/wait flag: the full down entry includes
the BAR0 direct-push/publish/drain epilogue (~14 `vmcnt(0)` waits from the
shared `vj_bar0_direct_push.hiph` protocol, counted statically across all
branches).  Its compute portion is identical to the compute-only kernel
(3.00 x4/wait); the epilogue-inclusive ratio improved 0.93 → 1.09 and is the
remaining static-audit flag, not a missing batching change.

## 4. CPU bit-exact parity oracle

`oracle.cpp` includes the repo's host/device shared K7 codec
(`ops/kernels/vj_ds41_k7_moe.hip`) and compares two independent schedule
models **by raw bit pattern (memcmp), zero tolerance**:

- GU: `stage_gu` baseline per-block quant vs 3-phase coalesced loads (routed &
  shared), full per-lane block accumulation (`lane,+32,+64,+96,+128`),
  XOR-butterfly lane-0 reduction, SwiGLU, and Q8 output write order.
- DOWN: baseline sequential per-lane accumulation with original 48 B pack and
  tile-absolute `ed` indexing vs optimized compact LDS codes/meta + `ed[7][32]`
  remap, `pair24` fast path and generic 3-block fallback, using the optimized
  code/meta offset formulas.
- Block visitation lists and code/meta offsets are checked for all even
  `nblk = 2..32`; `ed` remap coverage is checked for all 60 tiles / 86 & 46
  valid rows / 7 slots.
- Codec bit-parallel Q3/Q4 int32 dots are checked against elementwise scalar
  decode over 20,000 random blocks.

Captured result (`oracle.log`):

```
Kernarg sizes 112/256 OK; compact LDS model = 10000 B ... <=10880 B
Down block visitation order + code/meta offsets: exact for all even nblk 2..32
ed remap coverage: all 60 tiles (valid 86/46), 7 slots, every row written and combined exactly once, row_rel<32
GU stage_gu phase batching: routed/shared pack Q8 bytes/scales/sums bit-exact (160 blocks)
GU dot parity: 344064 lane accumulators + 5376 row reductions/SwiGLU + Q8 output bit-exact
Codec dot parity: Q3/Q4 bit-parallel int32 dots match elementwise decode (20000 random blocks)
DOWN production (5120x768, 7 slots): 35840 ed values + 5120 combine7 rows bit-exact (pair24 fast path + compact LDS)
DOWN generic fallback inter=64 (nblk=2): 448 ed values + 64 combine7 rows bit-exact
DOWN generic fallback inter=320 (nblk=10): 448 ed values + 64 combine7 rows bit-exact
DOWN generic fallback inter=1024 (nblk=32): 448 ed values + 64 combine7 rows bit-exact
ORACLE PASS: all optimized schedules and compact-LDS accesses are bit-exact vs baseline math
```

Scope note: CPU replay proves the algorithm/schedule/LDS-remap equivalence and
bitwise zero ULP diff against the baseline math; it is not a GPU end-to-end
timing or generated-token measurement.  No GPU was touched (offline task).
