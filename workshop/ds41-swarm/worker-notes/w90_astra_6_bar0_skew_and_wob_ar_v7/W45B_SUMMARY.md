# W45B — Offline clean-slate verify CSA M-token shared KV and 60-CU AR/Post V4

This worker ran under the strict offline contract: **zero GPU access**, no `gpuq`, no `/dev/kfd`, no
`rocprof`, and no live benchmark/profiler execution. The Card-0 cold-L2 microbenchmark and all `.hsaco`
objects were built in `build_w45b` with `MAKEFLAGS=-j2`, but no GPU timings were collected here. The
measurements below are static ISA/occupancy/audit facts and CPU replay results only.

## 1. `VJ_DS41_VERIFY_AR_V4=1` — clean-slate 60-WG AR/Post

New object `vj_ds41_verify_ar_post_m_v4.hsaco` (`ops/kernels/vj_ds41_verify_ar_post_v4.hip`),
symbol `vj_ds41_verify_ar_post_m_v4`, selected by `VJ_DS41_VERIFY_AR_V4=1` (highest AR/Post precedence,
default OFF). Host dispatch/loading and the HC mix/collapse verdict checks were extended with
`VerifyAr::V4` and `kMixArV4`; V4 requires 16-byte aligned `partial`/`hc`/`out`/`rx` operands.

- **Exactly 60 workgroups** (one per MI50 CU): 40 tiles of 88 columns (22 U4 quads) + 20 tiles of
  80 columns (20 U4 quads) = 5120 columns. 256 threads per WG (launch bounds 8), `desc.tile_rows =
  ceil(M*D/60)` keeps `ar_tiles(desc) == 60` for every `M=2..6`.
- **U4 / 16-byte coalesced vector memory across all M tokens**: partial uses `U4` loads, HC old rows
  use `F4` (`global_load_dwordx4`) and HC/output writes use `F4` (`global_store_dwordx4`). The old HC
  vectors are streamed one HC stream at a time inside each output `k` with a compiler barrier so the
  live set stays at one `F4 q` plus one `F4 out`; this removed the earlier 28 B private scratch spill.
- **BAR0 protocol preserved**: shared `ArTileDesc` + `push_pair_3` / `publish_and_wait<true,false>`
  use `glc slc` flag loads/stores, leader `s_waitcnt vmcnt(0)` + `__threadfence_system()`
  (`buffer_wbinvl1_vol`). Built-object disassembly contains 18 `global_store_dword ... glc slc`,
  7 `global_load_dword ... glc slc`, and 4 `buffer_wbinvl1_vol` instructions (addresses include
  `0x1880`..`0x1964` stores, `0x1B7C`/`0x1BE4` polls, `0x199C`/`0x25AC`/`0x2EA8`/`0x2EC4`
  invalidates).
- **FP16-wire / HC math** preserves the baseline per-column order, including `post_update` FMA chain and
  the `write_out` separate multiply/add expression; CPU replay is byte-exact vs the scalar reference for
  `M=2..6` (`write_out=0`) and `M=4,6` (`write_out=1`) over three odd/even epochs.

Strict gate (fresh, `build_w45b/hsaco`):

```text
kernel                         VGPR SGPR  LDS SCR TEXT  FLAT MUL32 BFE64 STATUS
vj_ds41_verify_ar_post_m_v4      31   64  136   0 6352     0     8     0 PASS(<=40 6-wave)
```

`python3 tools/vj_strict_gate.py --max-vgpr 32 --max-lds 256 --no-atomics --audit ...` exits 0:
0 spills, 0 flat ops, 0 `s_bfe_i64`, 136 B LDS, 6352 B text, 1288 instructions, `lds_dword=0`,
terminal drain OK, 0 hazards. Audit diagnostic flags only `low_x4_per_wait=0.19` (the HC stream
reload loop is intentionally replayed per output stream to keep VGPR at 31 / zero spill).

## 2. `VJ_DS41_VERIFY_CSA_M_SHARED=1` — clean-slate M-token shared-KV CSA

New objects `vj_ds41_verify_csa_mshared_m4.hsaco` / `..._m6.hsaco`
(`ops/kernels/vj_ds41_verify_csa_mshared.hip`, shared helpers in
`ops/kernels/vj_ds41_verify_csa_mshared.hpp`, ABI `CsaMSharedMArgs` in
`ops/kernels/vj_ds41_verify_attn_abi.hpp`). Selected by `VJ_DS41_VERIFY_CSA_M_SHARED=1` (default OFF);
the flag implies batch attention and loads/binds the M4/M6 objects plus the long-ring undo symbol, while
leaving unset/long behavior unchanged. For `pos0+M <= 512`, `ds41_verify_attn_pair()` emits **one** launch
(`grid_z=1`, `M` in the ABI) instead of Split-KV partial + reduce.

Design (zero cross-WG spin-waits, no atomics, no workspace traffic):

- **One 512-thread workgroup per local head** (8 wave64s). All M queries live in LDS
  (`M*512*4` bytes: 8 KiB / 12 KiB) and each lane owns one dimension, so accumulators are only
  `M` scalar registers/lane; this yields 35 VGPR for M4 and 31 VGPR for M6.
- **Physical KV row streamed/decoded once per head**: window union positions
  `max(0,pos0-127) .. pos0+M-1` are resolved with the exact `undo[owner]`/`win[slot]` overwrite
  rule and causal mask `k <= pos0+m`; compressed rows are processed once over the union of selected
  indices using an LDS multiplicity table (`uint8 counts[M][512]`, clamped at 255) so duplicate/invalid
  selection entries remain semantically correct without expanding the union.
- **Batched 2-row decode/update**: two physical rows are decoded per thread into registers, dot partials
  are reduced per wave64 with DPP XOR16/8/4/2/1 then combined over the 8 waves in fixed tree order;
  one thread per token updates online-softmax state/params, then all lanes update all M token
  accumulators. Only 2 barriers per 2 rows; no cross-WG communication.
- **Output**: bf16 round, pair exchange via `__shfl_xor(...,1,64)`, inverse RoPE on the tail pairs,
  assembled packed BF16 pairs, and the same short/long foreign-head clearing rules as baseline.

Strict gate / audit (fresh, `build_w45b/hsaco`):

```text
kernel                          VGPR SGPR    LDS SCR  TEXT FLAT MUL32 BFE64 STATUS
vj_ds41_verify_csa_mshared_m4     35   92  10612   0 14132    0     2     0 PASS(<=40 6-wave)
vj_ds41_verify_csa_mshared_m6     31   92  15912   0 18812    0     2     0 PASS(<=40 6-wave)
```

Both pass `--max-vgpr 40` with `--max-lds 12288` (M4) / `16099` (M6): 0 spills, 0 flat ops,
0 `s_bfe_i64`, 0 LDS-direct dword loads, terminal drain OK, 0 hazards, audit PASS; text stays
below the 24,576 B code-object cap.

### CPU parity note (explicit)

`tests/test_ds41_verify_csa_ar_sol_cpu.cpp` mirrors the M-shared kernel's exact 512-lane / 8-wave
reduction, multiplicity union, undo/window mapping and grouped online-softmax update. Against the real
Split-KV CPU reference it is **byte-exact on equal-row integer fixtures** for `M=4,6`, `ctx=130,512`
(including a sharded `heads=4, local_heads=2` case) and matches random-row Split-KV within a handful of
BF16 words (`max|d| <= 4.88e-4`, 0-4 words of 3072-6144). This is expected: the new single online-softmax
stream uses a different reduction order than Split-KV's 16 sub-streams, so random inputs can differ by at
most 1 BF16 rounding step; the integer/equal-row fixture removes that floating-point ordering difference
and is the parity fixture used by the Card-0 microbench before timing.

## 3. Card-0 cold-L2 microbench

New `tools/vj_bench_verify_csa_and_ar.cpp` (`vj_bench_verify_csa_and_ar <hsaco-directory>`, built in
`build_w45b`, not run here):

- Rotates `kRot=32` non-aliasing image slots per case (>8 MiB working set) with a 2000 ms total
  event-measured budget over 16 arms (~125 ms/arm).
- **AR**: compares `vj_ds41_verify_ar_post_m` (40 WG) vs `vj_ds41_verify_ar_post_m_v4` (60 WG)
  for `M=4,6` and `write_out=0,1`, refusing to time unless `hc`+`out` are byte-exact and `status==0`.
  The loopback flag pool is the full per-peer image: 3 × `kPeerFlagU32Stride` u32 = 12288 B
  (covers all 60 tile lines × 16 u32 = 11520 B across all 3 peer slots); `peer_flag[r]` and
  `flag` are laid out so card-0's `me=0` publish satisfies all three `leader_wait` slots.
- **CSA**: compares Split-KV partial+reduce vs single-launch M4/M6 shared kernel for `M=4,6`,
  `ctx=130,512`, with byte-exact output/status check before timing. The parity fixture uses
  identical 0/1-encoded window/compressed rows per slot (E4M3 `0x38`/scale 127; E2M1 `2`/scale
  `0x38`) with `sink=-200`, making the weighted integer counts identical in both arithmetic orders.

## Verification run log

- Built in `build_w45b` with `MAKEFLAGS=-j2` (`/srv/dev-bulk/vj-swarm-v6/bin/hipcc`,
  `/srv/dev/opt/therock-7.12` tools); `build_w45b` added to the worktree git exclude.
- `build_w45b/test_ds41_verify_csa_ar_sol_cpu`: PASS (AR V4 bit-exact replay + CSA integer bit-exact
  vs Split-KV + random close + host gating default-off/priority/object selection).
- Existing focused regressions rebuilt and run: `test_ds41_verify_ar_post_split` PASS,
  `test_ds41_verify_batch_attn` PASS, `test_vm_ds41_dispatch` PASS,
  `test_ds41_csa_dispatch` PASS.
- Rebuilt changed HC mix/collapse/combined objects with the `kMixArV4` checks; all pass their normal
  gates and size/register limits.
- `tools/privacy_audit.sh`: `PRIVACY AUDIT: PASS`.
- Strict gate rerun after final edits: AR V4 31V/136LDS/6352B, CSA M4 35V/10612LDS/14132B,
  CSA M6 31V/15912LDS/18812B, all 0 spill, 0 flat, 0 `s_bfe_i64`.
