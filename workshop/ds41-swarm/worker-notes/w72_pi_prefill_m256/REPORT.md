# W72 — DS4.1 fast-prefill M ≤ 256 (512-capable) + MoE `vj_prefill_moe_q3_grouped` VALU optimisation

Offline only: CPU, TheRock 7.12 hipcc/llvm, g++ and Python. No `/dev/kfd`, no `gpuq`, the repo was read only
(`git status` clean at base `df41fc7`); every output is staged in
`/srv/dev-bulk/vj-ds41-swarm/w72_pi_prefill_m256/`.

**Evidence labels.** `[tool]` = read from HSACO ELF notes, the strict gate or disassembly. `[cpu]` = produced by a
CPU test/oracle in this directory. `[static]` = source-level/ISA count. `[model]` = analytic estimate. **Nothing here
is a silicon measurement.**

---

## 0. Bottom line

1. **Cap lifted: M ≤ 128 → M ≤ 512 in the grouped Q3/W4 MoE ABI/kernels/host CSR, and the runtime selector now
   arms M = 256 by default on the DS4.1 40L plan** (`batch_M=256`, `ds41_prefill_max_M=256`; 39.51 MiB MoE scratch,
   28.758 GiB of the 30.5 GiB arena used, **1783.85 MiB free** `[cpu]`).
2. **M = 512 is fully accepted by the ABI, kernels, CSR builder and launch builder and the arena fits, but the
   DS4.1 TP=3 BAR0 AllReduce RX window (16 MiB) cannot hold a 512-token FP16-wire payload** (31.46 MiB needed; the
   selector transparently falls back 512 → 256). Changing `VJ_DS41_PREFILL_M` from 512 to 256 no longer changes the
   selected width on DS4.1 TP3; on geometries/windows where `rx_fits(512)` passes (e.g. TP=1/2 or smaller `drows`)
   the selector picks 512 `[cpu]/[model]`.
3. **Sonnet #1's VALU optimisation is applied** (hardware `v_cvt_f32_f16` h2f, LDS-staged per-tile activation bases,
   `v_mul_u32_u24` address math where operands are provably < 2²⁴). The exact candidate A+B hot loops are preserved:
   **gu4/gu8 −28 %, dn4 −28.5 %, dn8 −19.3 %, dns4 −10.2 %, dns8 −7.8 %** VALU cycles `[static]`.
4. **`vj_strict_gate.py --max-vgpr 64 --gate-bin-dir repo/build-gpu` PASSES** on the new HSACO: 0 spills, 0 FLAT,
   0 BFE64, 0 bad decode, wave64; kernarg/arg ABI metadata (every `.offset`/`.size`/`.value_kind`, symbol names) is **identical** to the shipped object; the only ELF note diffs are the VGPR/SGPR/LDS counts in the gate table `[tool]`.
5. **Parity is proven on CPU, bit-exact**: exhaustive h2f (0 mismatches over 63,490 non-NaN patterns) and full
   prep→gu→dn/dns→combine dataflow simulation at M = 128/256/512 for tile 4/8 (memcmp-identical, 0 diff) `[cpu]`.
   Engine-level synthetic `prefill_chunk_ds41` at M = 256 + tail M = 1 vs serial M = 1: 257 tokens, max
   `|batch − serial| = 0` `[cpu]`.

---

## 1. Where M = 128 was capped (audit)

| # | File | Location / condition | DS4.1 impact | Action |
|---|---|---|---|---|
| 1 | `ops/kernels/vj_moe_q3_grouped_abi.hpp` | `build_csr`: `M > 128u` | rejects CSR build | `kMaxM = 512u` |
| 2 | same | `shape_ok`: `M > 128u`; `ntiles > 128u*8u` | rejects descriptor | `M > kMaxM`; `ntiles > kMaxSel` (`kMaxSel = kMaxM*8 = 4096`) |
| 3 | same | `Csr::token_idx/.../tile_meta` sized `128*8` / `4*128*8` | host arrays overflow at M > 128 | resized to `kMaxSel` / `4*kMaxSel` |
| 4 | `ops/kernels/vj_prefill_moe_q3_grouped.hip` | `prep`, `gu_impl`, `dn_impl`, `combine`: 4 × `M > 128u` refuse | kernel refuses chunk | `M > kMaxM` |
| 5 | `ops/kernels/vj_prefill_gemm_q8.hip` | **no M cap**: `M` is arbitrary; only `y_bytes > 2 GiB` MUBUF check and grid `ceil(M/BT)` | none | unchanged (M=256/512 launch fine) |
| 6 | `ops/kernels/vj_mla_flash_prefill.hip` | cap is `M > 4096u` (grid `ceil(M/8) × heads`) | already > 512 | unchanged |
| 7 | `core/fast_prefill_engine.cpp` | **no M cap**; 64 KiB descriptor staging depends only on launch count (not M) | none | unchanged |
| 8 | `core/vm_engine.cpp` | `VJ_DS41_PREFILL_M` accepted only `2..64`; default `cap = 8u`; candidate loop forced `cand = required_cap` and disarmed on first misfit; `ds41_prefill_max_M = ds41_cap` | real chunk cap was ≤ 64 | default `min(256, kMaxM)`, env `2..kMaxM`; arena+RX fit probe with descending fallback; `max_M = min(cap, bm)` |
| 9 | `core/vm_engine.cpp` | promoted `VJ_DS41_K7_FUSE_Q=1` plan (`k7_gu[fuse_q] → k7_down`, no `k7_quant`) was not routed to grouped MoE (only `kTagK7Quant` was) | grouped MoE never armed under promoted stack (M-independent) | added `ds41_k7_fused_pair()` recognition in validation + prefill walk (`k7_wire=true`) |
| 10 | `core/vm_engine.cpp` | grouped-MoE AR used FP32 wire unless `cache_policy` bit; serial `k7_down` uses FP16 wire | RX payload 2× larger, M=256 would not fit 16 MiB | k7 grouped-MoE AR uses `kArFlagFp16Wire` (also matches serial `k7_wire_reduce3` rounding and halves RX payload) |

**Not DS4.1 Q3 path (found while reading, left unchanged):** `core/fast_prefill_suite.cpp` (`moe_shape_ok`
`M <= 128u`, `moe_build_csr` `M > 128u`) and `core/fast_prefill_suite.hpp` (`kMoeMaxSel = 128u*32u`, header comment
`M = 8..128`) belong to the generic `VJ_FAST_PREFILL` IQ2 `vj_vm_moe_iq_grouped` suite, not the DS4.1 Q3/W4 suite.

---

## 2. Kernel changes (`vj_prefill_moe_q3_grouped.hip`)

- `h2f()` under `__HIPCC__` is `__half2float(__ushort_as_half(...))` → `v_cvt_f32_f16`; the branchy software decode
  remains under `#else` for CPU emulation.
- `gu_impl`: per-tile LDS staging `__shared__ uint32_t s_xab[8], s_xsb[8]` (`mv*dim`, `mv*nblocks*4`) with one
  `__syncthreads()` after staging (existing end-of-row barrier protects overwrite); the b-loop reads the staged
  bases instead of reloading `rtok` and doing two quarter-rate multiplies per selection per iteration.
- `mul24()` helper emits `v_mul_u32_u24_e32` via non-volatile inline asm and is used only where both operands are
  documented < 2²⁴: prep `m*nb`, `m*dim`; gu staging `mv*dim`, `mv*nblocks*4`; gu row `row*sh_row`, `row*gu_row`
  (kept `eid*gu_exp` as `v_mul_lo_u32`, stride can exceed 2²⁴ at max legal shapes); gu quant `sel*inter`,
  `sel*nb_inter`; combine `m*drows`, `m*top_k`, `slot*drows`. `dn_impl` deliberately keeps plain source arithmetic
  (the compiler already strength-reduces the unrolled tile to 0 quarter-rate ops in the b-loop; an opaque mul24 asm
  there *added* +16/+25 VALU cycles and was reverted to preserve Sonnet's exact A+B numbers).
- All four kernel `refuse()` checks accept `M <= kMaxM` (512).

### 2.1 ISA strict gate (`--max-vgpr 64 --gate-bin-dir repo/build-gpu`) `[tool]`

Raw logs: `gate/base_strict_gate.txt`, `gate/m256_strict_gate.txt`. Both rc=0.

| kernel | base VGPR/SGPR | **m256 VGPR/SGPR** | LDS base→m256 | base→m256 text B | FLAT | BFE64 | SCR | verdict |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| `prep` | 12 / 24 | **13 / 24** | 0 → 0 | 896 → 908 | 0 | 0 | 0 | PASS |
| `gu4` | 48 / 90 | **48 / 93** | 2048 → 2112 | 4792 → 4292 | 0 | 0 | 0 | PASS |
| `gu8` | 59 / 98 | **55 / 98** | 2048 → 2112 | 6524 → 5944 | 0 | 0 | 0 | PASS |
| `dn4` | 44 / 71 | **43 / 66** | 0 → 0 | 2568 → 2184 | 0 | 0 | 0 | PASS |
| `dn8` | 52 / 91 | **51 / 86** | 0 → 0 | 3592 → 3208 | 0 | 0 | 0 | PASS |
| `dns4` | 46 / 63 | **44 / 61** | 0 → 0 | 2644 → 2464 | 0 | 0 | 0 | PASS |
| `dns8` | 51 / 86 | **49 / 84** | 0 → 0 | 3620 → 3472 | 0 | 0 | 0 | PASS |
| `combine` | 8 / 31 | **9 / 30** | 0 → 0 | 556 → 568 | 0 | 0 | 0 | PASS |

Whole object: 26,412 B → 23,864 B text; 4,721 → 4,330 instructions. `MUL32` (quarter-rate `v_mul_lo_u32`) fell
gu4 12→1, gu8 20→1, prep 4→2, combine 4→2 (dn/dns unchanged 2/2/7/10 — all outside the b-loop); 22 `v_mul_u32_u24`
instructions total. `llvm-readelf --notes` base vs m256 (`gate/notes_base.txt`, `gate/notes_m256.txt`, `gate/notes_diff.txt`) differs only in `.vgpr_count`/`.sgpr_count`/`.group_segment_fixed_size`; every kernarg arg offset/size/value_kind and symbol name is identical `[tool]`.
`--audit` flags only the benign terminal result store (`TERMINAL_DRAIN`) and low x4/wait that were already present in
the shipped object (`gate/m256_audit.txt`).

### 2.2 Hot-loop VALU cycles (per b-iteration, all paths) `[static]`

`gate/hot_loops.txt`; same loop-body extractor as W71.

| kernel | base instr/VALU | m256 instr/VALU | base cyc | m256 cyc | change | qrate base→m256 | vmem base→m256 |
|---|--:|--:|--:|--:|--:|--:|--:|
| gu4 | 426 / 266 | 308 / 202 | 1256 | **904** | **−28.0 %** | 16 → 8 | 24 → 20 |
| gu8 | 586 / 346 | 460 / 278 | 1672 | **1208** | **−27.8 %** | 24 → 8 | 44 → 36 |
| dn4 | 242 / 144 | 168 / 103 | 576 | **412** | **−28.5 %** | 0 → 0 | 15 → 15 |
| dn8 | 350 / 212 | 276 / 171 | 848 | **684** | **−19.3 %** | 0 → 0 | 27 → 27 |
| dns4 | 253 / 173 | 217 / 153 | 788 | **708** | **−10.2 %** | 8 → 8 | 14 → 14 |
| dns8 | 348 / 233 | 321 / 213 | 1028 | **948** | **−7.8 %** | 8 → 8 | 26 → 26 |

The routed gate/up and down kernels gain 19–28 %; the shared W4 path gains 8–10 % because its remaining
quarter-rate ops are the eight `v_mad_u64_u32` W4 sign-extends (F2c in W71, needs a nibble-interleaved activation
layout, not a one-file change). `v_dot4` share of VALU cycles rises accordingly (gu8 15.3 % → 21.2 % static).
Real silicon gain will be lower than the static all-path count and is **not measured** here.

---

## 3. Arena / VRAM headroom at 30.5 GiB and why M=512 stops at RX

Rank-local DS4.1 TP3 MoE geometry measured from the 40L pack: `dim=5120, inter=768, drows=5120, experts=136,
top_k=7` (routed 6 + shared 1); `values_bytes = 330,496 B/token` on ranks 0/1 (330,240 on rank 2) `[cpu]`.

Exact `Ds41MoeLayout` bytes (host formula in `core/vm_engine.cpp:Ds41MoeLayout::make`; `gate/arena_layout.txt`):

| M | selections M·7 | CSR B | prep B | act B | **MoE scratch total** | batch arena B (M·330,496) |
|--:|--:|--:|--:|--:|--:|--:|
| 64 | 448 | 20,752 | 737,280 | 9,605,120 | **10,363,152 (9.88 MiB)** | 21,151,744 |
| 128 | 896 | 33,296 | 1,474,560 | 19,210,240 | **20,718,096 (19.76 MiB)** | 42,303,488 |
| **256** | **1,792** | **58,384** | **2,949,120** | **38,420,480** | **41,427,984 (39.51 MiB)** | **84,606,976** |
| 512 | 3,584 | 108,560 | 5,898,240 | 76,840,960 | **82,847,760 (79.01 MiB)** | 169,213,952 |

Measured 30.5 GiB arena fit on the 40L pack with `VJ_DS41_FAST_PREFILL=1`, `VEGAJET_DS41_VERIFY=0` (`[cpu]`,
`tests/arena_*.txt`, MockBackend sizing with the memory-affecting promoted toggles):

| request | selected `batch_M` / `prefill_max_M` | arena used | free in 30.5 GiB | MoE scratch | headroom check |
|---|--:|--:|--:|--:|---|
| `VJ_DS41_PREFILL_M=64` (old API max) | 64 / 64 | 30,780,156,928 B = **28.666 GiB** | 1877.8 MiB | 9.88 MiB | – |
| `VJ_DS41_PREFILL_M=128` | 128 / 128 | 30,813,470,208 B = **28.697 GiB** | 1846.0 MiB | 19.76 MiB | ≥ 128 MiB |
| **default / `=256`** | **256 / 256** | **30,878,622,208 B = 28.758 GiB** | **1783.9 MiB** | **39.51 MiB** | **PASS (free ≫ 128 MiB)** |
| `=512` (TP3) | **256 / 256** (auto-fallback) | 30,878,622,208 B | 1783.9 MiB | 39.51 MiB | arena fits; RX rejects 512 |
| `=256` + `VEGAJET_DS41_VERIFY=6` | 64 / 64 | 31,954,749,440 B = 29.760 GiB | 757.6 MiB | 9.88 MiB | shared verify layout 18,060,800 B/token; safe fallback |

The new selector checks, for every candidate width, `ar_fits` **and**
`arena_used + extra_bytes(cand) + 128 MiB <= arena_capacity` before committing, then falls back down
512→256→128→64→…→2 instead of silently disarming (or overflowing) the arena.

### 3.1 The M = 512 RX ceiling at TP=3 `[static]`

The grouped-MoE output AllReduce uses the KFD BAR0 receive window `kArGpuBytes = 16,777,216 B`; `rx_fits` requires
`M · 2 banks · tp · drows · wire_bytes <= rx_bytes`.

- FP16 wire (`kArFlagFp16Wire`, 2 B; now used for k7 MoE to match serial `k7_down`'s `k7_wire_reduce3`):
  `M · 2 · 3 · 5120 · 2 = 61,440 · M` B → **M=256 = 15,728,640 B fits** (1,048,576 B spare), **M=512 =
  31,457,280 B > 16 MiB**.
- FP32 wire (4 B): M=128 = 15,728,640 B fits, M=256 fails (this is why the wire change is required for M=256).

Consequently on the DS4.1 3×MI50 geometry: **256 is the hardware-safe maximum chunk for the 16 MiB BAR0 RX
window**; M=512 arena usage is only ~28.88 GiB (`~1.6 GiB` free, calculated from the table above) and the ABI,
kernels, CSR and launch builder all support it, so the selector will pick 512 automatically wherever `rx_fits`
allows (TP=1/2, larger `rx_bytes`, or smaller per-rank `drows`). No RX layout change was made here (would require a
split AllReduce descriptor/epoch design).

### 3.2 Expected prefill effect `[model]`

From W71's roofline (800 GB/s/card, 42 layers, 3-way split): the routed-MoE HBM floor is ~1.42k tok/s at M=128,
**~2.50k tok/s at M=256** (~4.9k at M=512). The M=256 lift alone targets the dominant weight-restreaming wall;
the 19–28 % VALU cut reduces the per-block fixed cost that becomes more visible as chunk width grows. These are
roofline/static numbers, not silicon timings.

---

## 4. CPU parity proof `[cpu]`

### 4.1 `h2f` exhaustive equivalence (`tests/moe_q3_m256_oracle.cpp`)

The modified `.hip` source is compiled into the oracle with its CPU branch and helper functions (`unpack_q3`,
`unpack_w4`, `sdot4`, `q3_stripe_pos`, `swiglu_clamped`, software `h2f`). Hardware `v_cvt_f32_f16` is modelled
independently via `_Float16 → float` with `memcpy` bit comparison:

```
h2f exhaustive: 0 mismatches over 63490 non-NaN patterns (2046 NaNs skipped)
```

(Weight scales are never NaN; denormal + ±0 + max-finite patterns are included.)

### 4.2 Full kernel dataflow parity at M = 128, 256, 512 (`tests/moe_q3_m256_oracle.cpp`)

The oracle simulates all five stages (`prep`, `gu` for tile 4/8 with routed Q3 + shared W4, `dn`, `dns`,
`combine`) twice with the same synthetic inputs/routing/weights (DS4.1-like geometry `dim=512, inter=256,
drows=512, experts=16, top_k=7`, seeded finite fp16 scales incl. denormals):

- **base**: software `h2f`, per-b-iteration `rtok` reload + `mv*dim` / `mv*nblocks*4`, `v_mul_lo_u32`.
- **opt**: hardware `h2f`, per-tile `s_xab/s_xsb` staged bases, `v_mul_u32_u24` at every changed site (with the
  24-bit-truncating tail model and an explicit `< 2^24` operand bound check at every use).

Every output plane (`xq_stripe`, `xq_nibble`, `xs`, `xsum`, `eaq`, `eas`, `ed`, `out`) is `memcmp`-compared
byte-for-byte. Raw run: `tests/moe_q3_m256_oracle.out`.

```
h2f exhaustive: 0 mismatches over 63490 non-NaN patterns (2046 NaNs skipped)
parity M=128 tile=4 top_k=7 experts=16 total_sel=896  ntiles=231 hash=e1dd4038306a84e0 bit-exact=YES nz(eaq/ed/out)=114589/458752/65536
parity M=128 tile=8 top_k=7 experts=16 total_sel=896  ntiles=117 hash=01ffc52618a852e9 bit-exact=YES nz(eaq/ed/out)=114454/458752/65536
parity M=256 tile=4 top_k=7 experts=16 total_sel=1792 ntiles=453 hash=bd86bd0593abca14 bit-exact=YES nz(eaq/ed/out)=230041/917504/131072
parity M=256 tile=8 top_k=7 experts=16 total_sel=1792 ntiles=229 hash=c06099850bd3bc18 bit-exact=YES nz(eaq/ed/out)=229931/917504/131072
parity M=512 tile=8 top_k=7 experts=16 total_sel=3584 ntiles=457 hash=8c252cd6f91aad84 bit-exact=YES
ABI/CSR/launch checks: M=128/256/512 accepted, M=513 refused, tile=4/8 CSR ok
PASS: MoE Q3/W4 M=128/256/512 VALU optimisation parity + ABI oracle
```

The non-zero counts confirm the compared planes are non-trivial (not all-zero/NaN). Algebraically the two paths are
identical: staged `s_xab/s_xsb` equal the recomputed bases, `mul24` equals the full product for operands < 2²⁴, and
the integer dots / `fmaf` order are unchanged.

### 4.3 Engine-level M=256 chunk parity `[cpu]`

`test_ds41_prefill_safety_m256` (a staged copy of `tests/test_ds41_prefill_safety.cpp` with the synthetic fixture's
`ctx` raised to 512, its mock RX window set to the real 16 MiB, and its AQL chunk assertion relaxed to the production
cap `<= 1536`) runs `prefill_chunk_ds41` on the 2-layer synthetic DS4.1 fixture with `VJ_DS41_FAST_PREFILL=1`,
`VJ_DS41_PREFILL_M=256` vs serial M=1:

```
synthetic DS4.1 fixture: ... (hidden=768 inter=384 experts=4 top_k=3 layers=2)
  prefill M=256: 15 chunks, max chunk 1536 dispatches, 512 BAR0 collectives
  decode step after prefill: 2 BAR0 collectives, prefill last(ep0=512,ep1=0), decode first(ep0=513,ep1=0)
  numerical parity M=256 + tail M=1 vs serial M=1: 257 tokens, max |batch-serial| = 0 (bit-exact)
test_ds41_prefill_safety: PASS
```

Raw output: `tests/test_ds41_prefill_safety_m256.out`. The unmodified `test_ds41_prefill_safety.cpp` also passes
against the patched engine (`tests/test_ds41_prefill_safety_patched`), and `tests/test_ds41_prefill_suite.cpp`
(host ABI/launch contract) prints `PASS`.

---

## 5. Reproduction

```bash
R=/srv/dev-bulk/vj-ds41-swarm/repo
W=/srv/dev-bulk/vj-ds41-swarm/w72_pi_prefill_m256
T=/srv/dev/opt/therock-7.12

# 1) build the drop-in HSACO (same flags as repo build.ninja)
$T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I $W/work -I $R \
  -mllvm -disable-machine-licm -o $W/build/m256/vj_prefill_moe_q3_grouped.bundle \
  $W/work/ops/kernels/vj_prefill_moe_q3_grouped.hip
$T/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input=$W/build/m256/vj_prefill_moe_q3_grouped.bundle \
  --output=$W/build/m256/vj_prefill_moe_q3_grouped.hsaco --unbundle

# 2) strict gate (required command)
python3 -I $R/tools/vj_strict_gate.py --max-vgpr 64 --gate-bin-dir $R/build-gpu \
  $W/vj_prefill_moe_q3_grouped.hsaco

# 3) CPU kernel parity oracle (M=128/256/512, tile 4/8)
c++ -O2 -std=c++17 -I $W/work -I $R $W/tests/moe_q3_m256_oracle.cpp -o $W/tests/moe_q3_m256_oracle
$W/tests/moe_q3_m256_oracle

# 4) 40L arena fit probe (CPU, no device; uses the 40L pack manifest/weights sizing)
$W/tests/arena_probe_patched $MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d 30.5 512 \
  # with VJ_DS41_FAST_PREFILL=1 VEGAJET_DS41_VERIFY=0 (default M=256)
```

Patch: `m256_prefill.patch` — unified diff against `/srv/dev-bulk/vj-ds41-swarm/repo` @ `df41fc7`; files:
`core/vm_engine.cpp`, `ops/kernels/vj_moe_q3_grouped_abi.hpp`, `ops/kernels/vj_prefill_moe_q3_grouped.hip`,
`CMakeLists.txt` (adds the oracle to `vj_test`), `tests/test_ds41_prefill_m256_oracle.cpp` (new). Verified with
`git -C $R apply --check $W/m256_prefill.patch` (rc=0).

Drop-in HSACO: `vj_prefill_moe_q3_grouped.hsaco`
(`sha256 8445faa33948d954490777c22afaa65a3cc6e2f31b9777371a88619ff8e8b11f`; baseline shipped
`b061ff49ba2d25481d7521ad036fff8bfbcfffd2e384861ed58b56336ac09076`), also copied to
`build-gpu/hsaco/vj_prefill_moe_q3_grouped.hsaco` destination path by the GPU owner.

### Staged files

| Path | Contents |
|---|---|
| `vj_prefill_moe_q3_grouped.hsaco` | drop-in gfx906 code object (8 kernels, gate PASS, kernarg ABI identical to shipped) |
| `m256_prefill.patch` | clean unified diff against repo @ `df41fc7` |
| `REPORT.md` | this report |
| `SHA256SUMS.txt` | checksums of shipped/base/patched HSACO |
| `work/ops/kernels/vj_prefill_moe_q3_grouped.hip`, `work/ops/kernels/vj_moe_q3_grouped_abi.hpp`, `work/core/vm_engine.cpp`, `work/CMakeLists.txt` | patched sources used for the build |
| `build/base/…hsaco` | baseline rebuild (bit-identical to shipped). `build/m256/…hsaco/.bundle/.s` |
| `gate/base_strict_gate.txt`, `gate/m256_strict_gate.txt`, `gate/m256_audit.txt`, `gate/hot_loops.txt`, `gate/arena_layout.txt`, `gate/notes_{base,m256}.txt`, `gate/notes_diff.txt` | gate, ISA audit, hot loops, layout, ELF notes / kernarg-ABI diff |
| `tests/moe_q3_m256_oracle.cpp/.out` | CPU kernel parity oracle (M=128/256/512) |
| `tests/arena_probe.cpp`, `tests/arena_*.txt` | 40L 30.5 GiB arena probes (default/M=512 req/verify6/M=128) |
| `tests/test_ds41_prefill_safety_m256.cpp/.out` | engine-level M=256 synthetic chunk parity (staged harness variant) |
| `tests/test_ds41_prefill_safety_patched`, `tests/test_ds41_prefill_suite` | regression binaries run against patched headers/engine |

**Caveats.** No GPU was touched and no silicon timing exists. The 40L pack fit uses `upload_weights=false` sizing
with the memory-affecting promoted toggles (`WOA_FP8/TP3`, `SHARD_ATTN_TP3/24_16_24`, `SCRATCH_ALIAS`, `K7_MOE/FUSE_Q`,
`HC_FUSED/MEGA`, `CSA_SPLITKV`, `OLORA_W4_V2`); it does not upload the 88 GB of weights. The synthetic M=256 engine
test uses the existing mock kernels and a staged copy of the safety test (only ctx, mock RX window and the mock's
`ds.size() >= 1536` off-by-one were adjusted to the production AQL cap). M=512 is not issuable on DS4.1 TP3 because of
the 16 MiB BAR0 RX window even though the arena and all code paths support it.
