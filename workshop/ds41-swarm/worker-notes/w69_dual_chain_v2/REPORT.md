# w69_dual_chain_v2 — gfx906 fused dual+chain kernel optimization (offline)

Deliverable: `vj_ds41_sol_dual_chain.hsaco` (exports `vj_ds41_sol_dual_chain`).
Source staged from `/srv/dev-bulk/vj-ds41-swarm/repo/ops/kernels/vj_ds41_sol_dual_chain.hip`
(which includes `vj_ds41_sol_dual.hip` and `vj_ds41_sol_chain.hip`). No GPU/KFD/gpuq access was used.

## Result vs baseline

| Metric | Baseline (`repo/build-gpu/hsaco/vj_ds41_sol_dual_chain.hsaco`) | Candidate |
|---|---:|---:|
| VGPR | 40 | **40** |
| SGPR | 94 | 98 |
| LDS (B) | 7,448 | **6,648** |
| Scratch / spills (B) | 0 / 0 | **0 / 0** |
| `.text` section (B) | 18,612 | **15,748** |
| `.text` exported symbol (B) | 18,612 | **14,724** + 868 B local sincos helper + 156 B align |
| MUL32 (`v_mul_lo_u32`) | 4 | **0** |
| FLAT / BFE64 | 0 / 0 | **0 / 0** |
| Audit hazards | 0 | **0** |
| Audit x4/wait (strict `--audit`) | 1.35 (66 X4 / 49 waits) | **1.37** (67 X4 / 49 waits) |
| Audit instructions | 3,436 | **2,797** |

`.text` section is **15,748 B <= 15,800 B** and fits inside the 16 KB gfx906 L1I.
The only new symbol is a `LOCAL` out-of-line sincos helper (868 B); there is still exactly one
exported `GLOBAL FUNC` (`vj_ds41_sol_dual_chain`) and only one AMDHSA kernel metadata entry.
`vj_isa_scan` reports 2 ELF function bodies (the local helper), while `vj_hsaco_gate` reports 1 kernel.

## Changes

1. **Fast 0-LDS `w67_sol_chain_bw` inner loop in the fused kernel** (`vj_ds41_sol_chain.hip`)
   - Deleted the old `#ifdef VJ_SOL_DUAL_CHAIN` slow `sol_chain_quad` branch and the shared
     `__shared__ uint4 q[40]` / `float s[40]` staging + barrier in `sol_chain_tile`.
   - Fused tiles now call the existing aligned fast template
     `sol_chain_quad<true>(w, ws, x, xs, g0, hw, t & 31, dot)`: cached activation loads,
     `v_lshl_add_u32` / shifts for `160*g`, four x4 weight rows per stripe, identical dot/FMA order.
   - LDS falls 7,448 -> 6,648 B (-800 B); `sol_chain_tile` no longer uses an LDS staging barrier.
   - Standalone (non-fused) `vj_ds41_sol_chain` path keeps its original `q_wgs == 360/384` branches.

2. **All four MUL32 eliminated**
   - `sol_dual_lane_fast` (`vj_ds41_sol_dual.hip`): `row * 160` now uses one full-rate
     `v_mul_u32_u24` on the dual-chain device path (row < 8192, 160 < 2^24), killing the three
     `v_mul_lo_u32` quarter-rate multiplies. CPU/standalone paths retain `row * 160u`.
   - `sol_chain_quad` (`vj_ds41_sol_chain.hip`): uses `v_lshl_add_u32 %0,%1,2,%1` + shifts for
     `5*g`/`160*g`, removing the old quad's fourth `v_mul_lo_u32`.
   - Result: 0 `v_mul_lo_u32`; one `v_mul_u32_u24`.

3. **L1I fit: one shared sincos body + non-unrolled e4m3 ring-store loop** (`vj_ds41_rope_ring_device.hpp`)
   - Under `VJ_SOL_DUAL_CHAIN`, `vj_csa::sol_dual_chain_sincos(float)` is a single `__noinline__`
     device helper wrapping the unchanged `sincosf_local`. All three fused divergent trig paths
     (`attn_chain_side_pair` loop, ring-wave1 lane sincos, `sol_chain_rotate_pair`) call it instead
     of emitting four inlined OCML sincos copies (~2.4 KB).
   - Under `VJ_SOL_DUAL_CHAIN`, `rope_ring_store` keeps one e4m3 encode body via `#pragma nounroll`
     and a j=0..3 register select (same order/arithmetic), saving another ~1,024 B of main text.
     The standalone branches are untouched.
   - Main symbol shrinks 18,612 -> 14,724 B; including the 868 B local helper and alignment the whole
     `.text` section is 15,748 B.

4. **24/16/24 sharding support (a.rows == 12288 / 8192)**
   - Kernel tile geometry: fused `sol_chain_tile` receives `g0 = (ticket - side) * 16` and covers
     16 half-waves x 4 rows = 64 rows/tile, so `a.rows=12288` is 192 tiles and `a.rows=8192` is
     128 tiles; all `rows/4` groups are covered exactly once (`test_241624.py`).
   - Host admission in `core/vm_engine.cpp` (`RawSlice::fuse_dual_chain`) changed:
     - `a.rows <= 360 * 32` -> `a.rows <= 384 * 32` (accepts 24-head ranks 12288, still accepts 8192).
     - side-tile count now subtracts the actual `q_wgs` (384 for >11520 rows, else 360):
       `const unsigned side = (next.grid_x / 256u - q_wgs) / 2u;`
     Patch: `core_vm_engine_24_16_24.patch`; full modified copy: `stage/core/vm_engine.cpp`.
   - Rank 0/2 (24 heads, 12288 rows) and Rank 1 (16 heads, 8192 rows) both pass admission and tile
     coverage; the side-tile capacity check holds for every `rope_wgs` 1..64.

## Hard gates (fresh output)

Compile (hard-gate flags, staged source mirror):

```
/srv/dev/opt/therock-7.12/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none \
  -I /srv/dev-bulk/vj-ds41-swarm/repo \
  -o vj_ds41_sol_dual_chain.bundle stage/ops/kernels/vj_ds41_sol_dual_chain.hip
/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler --type=o \
  --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input=vj_ds41_sol_dual_chain.bundle --output=vj_ds41_sol_dual_chain.hsaco --unbundle
```

Strict gate (PASS, exit 0):

```
python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 \
  --gate-bin-dir /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu vj_ds41_sol_dual_chain.hsaco
vj_ds41_sol_dual_chain.hsaco: OK kernels=2 instructions=2954 text=15748 B lds_dword=0
vj_ds41_sol_dual_chain  40  98  6648  0  14724  0  0  0  PASS(<=40 6-wave)
```

Audit (0 hazards, 0 MUL32, terminal drain OK):

```
python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 --audit \
  vj_ds41_sol_dual_chain.hsaco
vj_ds41_sol_dual_chain  INS=2797 VLD=103 X4=67 VMWAIT=49 x4/wait=1.37 LDmin=3 LDavg=15.4 \
  MUL32=0 DRAIN=OK HAZ=0  FLAG(low_x4_per_wait=1.37)
```

ABI (`python3 verify_abi.py <baseline> vj_ds41_sol_dual_chain.hsaco`):

```
PASS ABI: single GLOBAL FUNC vj_ds41_sol_dual_chain; by-value 160+256 B (hidden at 416); \
kernarg segment 672 B; args/hidden offsets identical
```

Source scan (`--src` on modified kernel headers) also exits 0 with no banned inline asm.
Repository privacy audit: `bash tools/privacy_audit.sh` -> `PRIVACY AUDIT: PASS` (exit 0).
Repo working tree left clean (`git status --short` empty).

## Parity proof (CPU replay, bit-exact)

`bash test.sh` extracts the baseline repo functions and candidate functions, compiles
`oracle.cpp` with repository CPU emulation (`g++ -O2 -ffp-contract=off -std=c++20`), and runs all
checks plus `test_241624.py`:

```
source assertions OK
PASS host admission fixed for 24/16/24 ranks: rows [12288, 8192, 12288]
PASS fused kernel coverage rank=0 heads=24 rows=12288 projection_tiles=192
PASS fused kernel coverage rank=1 heads=16 rows=8192 projection_tiles=128
PASS fused kernel coverage rank=2 heads=24 rows=12288 projection_tiles=192
PASS v_mul_u32_u24 row*160 exact for dual rows 0..1279
PASS chain fused 24/16/24 layout heads=16 rows=8192 tiles=128 groups=2048
PASS chain fused 24/16/24 layout heads=22 rows=11264 tiles=176 groups=2816
PASS chain fused 24/16/24 layout heads=24 rows=12288 tiles=192 groups=3072
PASS chain 360-WG nonaligned path heads=16 rows=8192 groups=2048
PASS rotate_pair sincos-helper parity cases=2000
PASS rope_ring_store one-body loop parity (iterations=64)
PASS dual_lane W4A8 parity rows=1280 lanes=32 (v_mul_u32_u24 base exact)
PASS all bit-exact replays, one-bit corruptions detected=1324526
```

Coverage of the proof:
- Every 4-row group/lane output of the new 0-LDS fused `sol_chain_quad<true>` matches the baseline
  old `sol_chain_quad` bit-for-bit for 16/22/24-head layouts (and the 360-WG `<false>` path).
- Rotated epilogue outputs via the shared sincos helper match baseline for 2,000 random/edge cases.
- `rope_ring_store` j=0..3 rotating loop produces byte-identical 528 B ring rows including scale byte.
- `sol_dual_lane_fast` W4A8 lane dots match baseline for all 1,280 rows x 32 lanes; the
  `v_mul_u32_u24 row*160` base arithmetic is exact for every dual row.
- Source assertions verify the slower old LDS-staged quad is gone from the fused path and that
  standalone paths/helper math are preserved.
- Deliberate one-bit corruption negative control is detected (1,324,526 flips).

No GPU/silicon execution was performed (offline only); device token parity and live 40-layer timing
remain for the coordinator.

## Files

- `vj_ds41_sol_dual_chain.hsaco` — drop-in ready object.
- `vj_ds41_sol_chain.hip`, `vj_ds41_sol_dual.hip`, `vj_ds41_rope_ring_device.hpp` — modified kernel sources.
- `vj_ds41_sol_dual_chain.hip` — unchanged entry source (included for completeness).
- `core_vm_engine_24_16_24.patch`, `stage/core/vm_engine.cpp` — 24/16/24 host admission fix.
- `oracle.cpp`, `test.sh`, `test_241624.py`, `verify_abi.py`, `build.sh` — offline verification/build scripts.
- `SHA256SUMS` — hashes (sha256, bytes, file).
