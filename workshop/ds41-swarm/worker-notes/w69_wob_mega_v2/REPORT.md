# w69 WO-B mega — offline gfx906 candidate

`vj_ds41_raw_wob_mega.hsaco` is a drop-in replacement for the repo WO-B fused
boundary kernel. It keeps the original symbol, 40×512 launch, 368-byte explicit
kernarg (hidden block at offset 368; ELF total 624), and the BAR0 publication /
wait protocol.

Only two translation units changed:
- `vj_ds41_hc_boundary_fused.hip` (phase-1 H tail / predicate folding / RMS sumsq)
- `vj_ds41_raw_mega_recv.hip` (`normalize4` load scheduling)

`vj_ds41_raw_wob_mega.hip`, `vj_ds41_raw_wob_bar0.hip` and
`vj_ds41_raw_wob_pair.hiph` are byte-identical to the reviewed baseline.

No GPU was touched (offline worker): compilation, strict ISA gate, disassembly
and CPU parity only. This report makes no on-silicon timing claim.

## Before / after static ISA audit

Both sides are the same strict gate (`vj_strict_gate.py --max-vgpr 40`) /
`fast_compile_gate.py` audit; baseline is the reviewed repo source built with
the same command sequence.

| metric | baseline | candidate | delta |
|---|---:|---:|---:|
| VGPR | 40 | 40 | 0 |
| SGPR | 48 | 48 | 0 |
| LDS bytes | 8,440 | 10,488 | +2,048 (`s_h` wave-1 H tile) |
| scratch bytes | 0 | 0 | 0 |
| .text bytes | 15,576 | 15,176 | −400 |
| instructions | 3,052 | 2,968 | −84 |
| VMEM load instrs | 105 | 87 | −18 |
| dwordx4 loads (`vmem_x4`) | 26 | 30 | +4 |
| `s_waitcnt vmcnt(0)` instrs | 60 | 58 | −2 |
| static x4 / vmcnt(0) | 0.433 | 0.517 | **+19.4 %** |
| load-use hazards | 0 | 0 | 0 |
| terminal / barrier hazards | 0 / 0 | 0 / 0 | 0 |
| `v_mul_lo_u32` (MUL32) | 0 | 0 | 0 |
| `s_bfe_i64` | 0 | 0 | 0 |
| flat ops | 0 | 0 | 0 |

LDS stays well inside the 6-wave occupancy budget (10,488 B/block; 64 KiB/CU
allows 6 blocks, VGPR 40 is the limiter). The audit's `low_x4_per_wait` flag is
advisory; the ratio improved from 0.433 to 0.517.

## What changed, and why (all arithmetic order/operands preserved)

### 1. BAR0 poll overlap: wave-1 LDS staging while wave-0 leader waits
`vj_ds41_hc_boundary_fused.hip`, SOL+MEGA+V3 path. `leader_wait<true>` runs in
tid 0 (wave 0), while waves 1..7 previously just sat at the following barrier.
Wave 1 (`tid 64..127`) now simultaneously:
- stages `ar_comb[16]` (16 lanes), `ar_post[4]` (4 lanes) and one 128-bit
  `pre_in[4]` load into one lane, into `s_comb` / `s_post` / `s_pre` (these
  shared words are only written later by phase 2a, after the grid barrier, so
  reuse is lifetime-safe);
- stages this WG's own `[r0, r0+tile_rows)` four H-stream tile (4 × 8-byte
  vector loads per lane, 4 loads issued together) into `s_h[4*kTileRows]`.

This removes from the post-poll critical tail:
- the 20 serialized cached scalar `comb/post` loads and their `vmcnt(4..0)`
  waits (compiler now reads comb/post as `ds_read_b128` from LDS);
- the tail `pre_in` dwordx4 load;
- the four H dwordx2 loads (H is read from LDS after the flag barrier).

The H read is safe before peer flags because this WG is the sole owner of its
column tile in phase 1; other WGs only write disjoint tiles and phase 2a starts
after the grid barrier. The index map and bitwise staged values are tested.

### 2. Folded redundant argument predicate (`VJ_SOL_MEGA`)
`wrong_shape` already enforces `a.dim == 5120`, `a.tile_rows == kTileRows`,
`a.iters == 20`, `a.nranks == 3`, grid/block geometry and
`a.flags == kHcBoundaryOutF32`. Therefore the duplicate `dim/tile_rows/tiles/
nranks/iters/grid/flags/ybf16/Q8` terms in `bad` are logically implied and were
removed under the MEGA+SOL guard. `old_bad == new_bad` was checked for 200,000
randomized argument sets, structured zero/one sweeps and all flag/y edge cases.

### 3. Constant full-tile geometry for SOL non-T59
For `dim=5120`, `kTileRows ∈ {128, 80}` divides 5120, so every `wg < tiles`
owns exactly `tile_rows` (no partial tail tile). `rows` is now the compile-time
`tile_rows` behind a `static_assert`; T59 keeps the original partial-tile path.
This removes the runtime bound loop / duplicated loop tail.

### 4. Single `hc_v2` path (MEGA+V3)
Baseline's aligned `U2` path and scalar-pair fallback both compiled to the same
`global_load_dwordx2` / `global_store_dwordx2` sequence (verified in
`baseline.s` around the hc_post tile loop), so the runtime `hc_v2` branch is
folded to the aligned vector form here. V3's four stores are emitted once after
the four `k` computations instead of branching inside each unrolled `k`.

### 5. Branchless `wire_h2f`
NaN payload preservation is now a select (`(bits & 0x7fff) > 0x7c00 ? nan_bits
: __half2float(h)`) rather than a divergent branch/exec-mask sequence. Tested
bit-for-bit against the old formula for all 65,536 half bit patterns.

### 6. Phase-2b RMS sum-of-squares: five-stripe unroll
`dim=5120` with 256 logical threads gives exactly five 128-bit stripes.
The candidate issues all five `ld_f4` loads, clusters them, then applies the
original `p = 0..4` `fmaf` chain per component. This turns the old 5-iteration
loop (one x4 per `vmcnt(0)` wait) into five x4 loads covered by one wait,
contributing the +4 static dwordx4 count.

### 7. Router `normalize4`: staged + gamma loads in flight together
Device `normalize4` now computes the gamma load address as
`gamma ? gamma : (uint64_t)staged`, issues the gamma 128-bit load right after
the staged 128-bit load (for `gamma == 0` the harmless substitute address is
read and the value is discarded), then performs the unchanged `(v * inv)` and
optional `* gamma` chain. Router `route272` accumulation order and partials
tree are unchanged.

### 8. wo_b pair loop (`vj_ds41_raw_wob_pair.hiph`)
Unchanged. The baseline pair body is already 8 dwordx4 + 8 ushort loads with
zero spills at the 40-VGPR ceiling. Multiple candidate restructures (two-batch
pipeline, nested `lane+96<nb` branches, LDS double buffering) were compiled and
measured during this task; every one either exceeded 40 VGPR (scratch 8–92 B /
1–28 VGPR spills) or increased static waits, so the loop was left exact and all
safe wins were taken in the HC/RMS/router code above.

## Hard gates (all PASS)

Build (literal `-I repo`-only command; `src_tree/ops/kernels` is a symlink farm to
`repo/ops/kernels` with the two modified files overlaid so local quoted includes
resolve the candidate TUs):

```sh
/srv/dev/opt/therock-7.12/bin/hipcc --genco --offload-arch=gfx906 -O3 \
  -fuse-cuid=none -I /srv/dev-bulk/vj-ds41-swarm/repo \
  -o /tmp/w69.bundle src_tree/ops/kernels/vj_ds41_raw_wob_mega.hip
/srv/dev/opt/therock-7.12/lib/llvm/bin/clang-offload-bundler --type=o \
  --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --unbundle \
  --inputs=/tmp/w69.bundle --outputs=vj_ds41_raw_wob_mega.hsaco
```

`build.sh` runs exactly this sequence, regenerates `candidate.s`, and runs:

```sh
python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 \
  --gate-bin-dir /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu \
  --kernarg-map abi.map vj_ds41_raw_wob_mega.hsaco
```

Result (`gate_final.txt`):

```
vj_ds41_raw_wob_mega.hsaco: OK kernels=1 instructions=2976 text=15176 B lds_dword=0
kernel                                       VGPR SGPR    LDS  SCR   TEXT FLAT MUL32 BFE64  STATUS
vj_ds41_raw_wob_mega                           40   48  10488    0  15176    0     0     0  PASS(<=40 6-wave)
```

`vj_hsaco_gate` manifest check passed; ELF/host kernarg ABI map remains
`vj_ds41_raw_wob_mega=368`. Candidate SHA-256:
`72a9e2b02a199d2cbab3249e77314fa923ea697caa3ddbdaeb10f4716c281b9e`
(`rebuild` reproduces the same hash).

## CPU parity test (`oracle.cpp`)

Built and run offline with `-ffp-contract=off` at both `-O2` and `-O0`:

```sh
g++ -std=c++20 -O2 -ffp-contract=off -I. -I../repo -I../repo/ops/kernels \
  -I../repo/include oracle.cpp -o oracle && ./oracle
```

Output (identical at -O0):

```
PASS 2048/3072/4096; one-bit wire corruption detected
PASS 3072/2048/3072; one-bit wire corruption detected
w69: wire_h2f(65536) + bad predicate + normalize4 + 5-stripe sumsq + hc staging exact
```

Coverage:
- Baseline w67 replay: full TP3 WO-B projection (`tile_lane_pair` vs serial
  `tile_lane` lane bits, exact `hc_dot_tree` reduction, FP16 wire packing,
  epochs 2/3 banks, widths 2048/3072/4096 and 3072/2048/3072), HC AllReduce +
  hc_post + Sinkhorn/RMS/Q8 + router logits/Top6 exact bits, abort/timeout and
  wrap-safe epoch predicates, plus a deliberate one-bit wire corruption
  negative control in the last peer/tile/vector.
- `wire_h2f` old-vs-new bit equality for all 65,536 half inputs, with the
  explicit NaN-payload formula confirmed for NaN inputs.
- `bad` predicate old-vs-new equivalence across 200k randomized cases, 64-bit
  zero/one flips per operand, all output flag combinations, and structured
  zero-field sweeps.
- `normalize4` old-vs-new bit equality over special float patterns (±0,
  subnormal, max finite, ±Inf, qNaN/sNaN) × inverse scales × `gamma = 0/1` and
  200k random bit patterns.
- 5-stripe sumsq old loop vs unrolled batch bit equality on 64 random vectors
  (including special bit patterns) for all 256 logical threads.
- HC phase-1 staging: prefetch index map, exact bit copies of H/comb/post/pre
  for both `tile_rows=128` and `80`, baseline-vs-staged H/collapse output bit
  equality over every tile and pair, and a negative control flipping a staged
  coefficient bit.
- `bash tools/privacy_audit.sh` in the repo: `PRIVACY AUDIT: PASS` (rc 0).
