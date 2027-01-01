# W81 Pi: verify `ar_post_v5` / `combine_v5` / dense `w4a8` crush (gfx906, offline)

**Strictly offline.** CPU, compilers and Python only. No `/dev/kfd`, no `gpuq`, and no file in
`/srv/dev-bulk/vj-ds41-swarm/repo` was modified. All outputs are staged in
`/srv/dev-bulk/vj-ds41-swarm/w81_pi_verify_ar_and_w4a8_crush/`.

**None of the "after" ms/µs figures below is measured.** The live inputs are the supplied task-1800
VERIFY_MRI numbers (M=6, 3× MI50, 715 GB/s HBM2); every projected figure is a static/latency model
anchored to those numbers and must be confirmed on GPU. What *is* measured is the exact before/after
ELF metadata and disassembly, the strict gate, and bit-exact CPU parity.

## 0. Deliverables

| path | contents |
|---|---|
| `hsaco/vj_ds41_verify_ar_post_v5.hsaco` | updated `vj_ds41_verify_ar_post_v5` (1 kernel) |
| `hsaco/vj_ds41_verify_compact.hsaco` | updated `vj_ds41_verify_combine_v5` + unchanged `vj_ds41_verify_main_tap` |
| `hsaco/vj_ds41_verify_dense_v5.hsaco` | updated W4A8 path (`vj_verify_dense_v5_m4_w4a8` / `m6_w4a8`); W4A4/Q8/quant unchanged |
| `hsaco/SHA256SUMS` | 3-column manifest: `<sha256> <bytes> <basename>` |
| `verify_ar_and_w4a8_crush.patch` | `git apply --check` clean against the repo working tree |
| `REPORT.md` | this report |
| `stage/`, `tests/`, `tmp/`, `logs/`, `baseline/` | staged sources, four modified source files, patched-overlay copies, reproduction logs, untouched baseline objects built from the same tree |

No launch geometry, grid, `wg_x`, stride, symbol name or kernarg ABI changed. The three objects are
drop-in replacements for the live objects.

```
159de97b5b1d384db77050a51ca1408b49aa56196fe3920aa86dfe95b75c55d0 9000 vj_ds41_verify_ar_post_v5.hsaco
f1838744b6dac12e0aa9f60245bd1b65a9ea50bc03170f682a8a1a4da14a2e14 9368 vj_ds41_verify_compact.hsaco
0fa380c80f58a2d2d1f6641b2299d6f394208f03f26987ce1fc574546feec37f 32696 vj_ds41_verify_dense_v5.hsaco
```

The patch touches exactly four files:

* `ops/kernels/vj_ds41_verify_ar_post_v5.hip`
* `ops/kernels/vj_ds41_verify_ar_post_v5.hpp`
* `ops/kernels/vj_ds41_verify_dense_v5.hip`
* `tests/test_ds41_verify_dense_v6_cpu.cpp` (strengthens the v5-vs-v6 oracle: the new W4A8 kernel
  accepts any 8-block-aligned K, so K=2560 and K=3840 shapes now run both kernels instead of
  skipping v5; all cases stay bit-exact).

## 1. Live target and result summary

Live task-1800 rank-0 stamped deltas (M=6):

| kernel | calls | live ms | live µs/call | after VGPR / LDS / spills | staged µs/call (model) | staged ms (model) | Δ ms (model) |
|---|---:|---:|---:|---|---:|---:|---:|
| `vj_verify_dense_v5_m6_w4a8` | 41 | 1.645 | 40.1 | **40 / 12,096 B / 0** | 12–16 | 0.50–0.66 | **−0.99 to −1.15** |
| `vj_ds41_verify_ar_post_v5` | 40 | 2.156 | 53.9 | **39 / 1,932 B / 0** | 42–48 | 1.68–1.92 | **−0.24 to −0.48** |
| `vj_ds41_verify_combine_v5` | 40 | 1.193 | 29.8 | **40 / 968 B / 0** | 22–26 | 0.88–1.04 | **−0.15 to −0.31** |
| **total** | | **4.994** | | | | **3.06–3.62** | **−1.38 to −1.94** |

The dense W4A8 rewrite is the deterministic part of the win (it removes the barrier-induced weight
pipeline drains, adds one-block-ahead weight prefetch and halves the integer-dot dependency chain);
the two AR objects remove the serial 3-peer flag publish/poll and the post-flag store wait, drop the
LDS descriptor from the sync path, and specialize the MoE Mega math out of the HC post loop.
`ar_post_v5`'s live 53.9 µs is partly cross-rank wait (W77 §6 measured the same 52.9–53.4 µs and
attributed the gap to peer skew + preceding-kernel launch serialization); the kernel-side changes
below shorten the sync path that every rank pays on the critical path, but they cannot remove the
skew itself. If `ar_post_v5` is dominated by that skew the realized saving will sit at the low end of
the range, while dense W4A8 should still deliver ~−1.0 ms.

## 2. Exact offline ISA / occupancy / gate (before → after)

Baseline objects were rebuilt from the supplied working tree with the exact manifest commands and
byte-match `repo/build-gpu/hsaco/*.hsaco` (`sha256sum` in `logs/`). Final objects were rebuilt from a
private overlay to which `verify_ar_and_w4a8_crush.patch` was applied; the rebuilt objects are
byte-identical to `hsaco/`.

| object / kernel | VGPR | SGPR | LDS B | scratch B | .text B | static insns | FLAT | MUL32 | spills | strict gate |
|---|---|---|---|---|---|---|---|---|---|
| `ar_post_v5` (before) | 39 | 48 | 1,096 | 0 | 3,656 | 720 | 0 | 2 | 0/0 | PASS |
| **`ar_post_v5` (after)** | **39** | **35** | **1,932** | **0** | **5,160** | 999 | **0** | 4 | **0/0** | **PASS (<=40, 6-wave)** |
| `combine_v5` (before) | 37 | 48 | 1,096 | 0 | 2,780 | 585 | 0 | 1 | 0/0 | PASS |
| **`combine_v5` (after)** | **40** | **32** | **968** | **0** | **2,584** | 582 | **0** | 2 | **0/0** | **PASS (<=40, 6-wave)** |
| `main_tap` (before = after) | 14 | 20 | 0 | 0 | 328 | 67 | 0 | 0 | 0/0 | PASS |
| `dense_v5_m6_w4a8` (before) | 38 | 48 | 6,912 | 0 | 3,412 | 627 | 0 | 3 | 0/0 | PASS |
| **`dense_v5_m6_w4a8` (after)** | **40** | 47 | **12,096** | **0** | **4,000** | 726 | **0** | 5 | **0/0** | **PASS (<=40, 6-wave)** |
| `dense_v5_m4_w4a8` (before) | 35 | 44 | 4,608 | 0 | 2,668 | 494 | 0 | 3 | 0/0 | PASS |
| **`dense_v5_m4_w4a8` (after)** | **38** | 47 | **8,064** | **0** | **3,244** | 593 | **0** | 5 | **0/0** | **PASS (<=40, 6-wave)** |
| `dense_v5_m4_w4a4/q8`, `m6_w4a4/q8`, `quant` | unchanged | | | | | | | | 0/0 | PASS |

Module `.text` totals: AR 3,656 → 5,160 B (two inlined `Moe` specializations in the one kernel);
compact 3,144 → 3,144 B (combine 2,780 → 2,584 + main_tap 328); dense 15,952 → 16,976 B (all seven
entries, still far inside the 32 KiB SQC L1I window and every entry < 24,576 B).

Strict-gate invocations (exact repo CMake options, `logs/gate.log`):

```
ar_post_v5 : --max-vgpr 40 --max-lds 12288 --no-atomics --abi-header vj_ds41_verify_ar_post_split.hpp   -> PASS
compact    : --max-vgpr 40 --max-lds 12288 --no-atomics --kernarg-map vj_ds41_verify_compact.kernargs   -> PASS
dense_v5   : --max-vgpr 40 --max-lds 12288 --kernarg-map vj_ds41_verify_sol_v2.abi                      -> PASS
manifest   : vj_hsaco_gate (repo manifest, rebuilt against current hsaco_gates.txt)                     -> PASS x3
```

`--audit` (advisory, `logs/audit.log`): AR and combine are `DRAIN OK, HAZ 0` (no terminal-drain or
barrier-drain findings). Dense reports `DRAIN OK, HAZ 0` with the expected advisory
`low_x4_per_wait` (the rolling prefetch deliberately issues one block per lane per loop iteration;
the 16 B load is the weight-burst granularity, `x4` counts vector loads not bytes).
`vj_verify_main_tap`'s pre-existing `terminal_drain=1` is unchanged from baseline.

## 3. `vj_verify_dense_v5_m6_w4a8` — 40.1 µs/call, 3.3× above the HBM2 roof

### Diagnosis (before)

* `Stage<6,kW4A8>` held a 32-block (1024-column) slice in two banks; K=5120 had **5 slices** behind
  **9 dynamic `s_barrier`** sites (`if (base)` + staging barrier per slice). On gfx906 LLVM puts
  `s_waitcnt vmcnt(0) lgkmcnt(0)` in front of every barrier, so every slice boundary drained the
  weight pipeline to zero.
* `product` fetched **two** 16 B weight blocks plus their 2 B scales, called `weight_ready` (forcing
  both loads to complete), then consumed 96 `v_dot4` with **no weight loads in flight**. Time was
  serialized as `load latency -> 96 dots -> load latency -> ...` for 10 groups/lane.
* The 6 token chains were serialized by `sched_barrier` after each token, and each token's 8
  `v_dot4` form one dependent 8-deep integer chain (`v_dot4 ... v27` reusing one accumulator).
* Grid 76 WGs × 192 threads = 3 waves/WG = 228 waves for the live 1280+512-row dual call against
  240 SIMD slots: **~0.95 waves/SIMD**, so latency hiding must come from ILP inside the wave, not
  from additional resident waves.

### After

* **56-block slice** (`6 tokens × 56 × (16 B + 16 B + 4 B) = 12,096 B` LDS, under the 12,288 B
  manifest limit). K=5120 becomes 3 slices (`56 + 56 + 48`, counts divisible by the 8-lane span) and
  **5 dynamic barriers** instead of 9; K=6144 (Engram call) becomes 4 slices / 7 barriers instead
  of 6 / 11.
* **Rolling one-block weight prefetch.** `W4A8Block {uint4 lo; uint32_t scale;}` is loaded with the
  same `buffer_load_dwordx4` + `buffer_load_ushort` (`glc slc`) as before. Block 0 of each slice is
  issued after the stage stores but **before** the post-stage barrier, so the barrier's `vmcnt(0)`
  retires it together with the activation loads and consume starts with block 0 ready. Inside the
  slice loop, each iteration issues block `j+1` before consuming block `j`; the `s_waitcnt vmcnt(0)`
  at the top of the next iteration is for a load issued one full block body (~6 token consumes)
  earlier, so HBM latency overlaps the dot body instead of sitting between bursts.
* **Two exact int32 dot chains per token.** The 8 `v_dot4` are split into two independent 4-deep
  chains (`even.{x,y,z,w}` and `odd.{x,y,z,w}`) and summed as `d0 + d1` before `float(d)`. Integer
  addition is associative and the maximum magnitude is `32 × 8 × 127 = 32,512`, so this is
  bit-identical to the sequential order (the CPU tests compare with `memcmp`).
* **Staging loop unrolled to two blocks/thread:** both blocks' cached activation loads are issued
  before any LDS store, overlapping their L2 latency. The kernel now accepts any K block count
  aligned to 8 (the host still only promotes `cols % 1024 == 0` shapes).
* Per-token `sched_barrier` was kept in the final `consume_a8`: it is what pins the kernel at
  **40 VGPR with 0 spills** with 1-token-at-a-time LDS reads; the 2-token / paired variants compiled
  to 44–46 VGPR (a hard fail at the <= 40 gate) and a depth-2 ring variant needed +5 VGPR. The
  rolling weight prefetch plus 2-chain dots retain the memory and integer-dot ILP inside the 40-VGPR
  budget.
* Exact arithmetic/order preserved: per-lane blocks are still `lane, lane+8, lane+16, ...` in
  ascending order across the whole K; `fmaf(float(d), f16(weight_scale) * act_scale, acc)` order is
  unchanged; the epilogue still uses the same `0x101F` swizzle + DPP XOR2/XOR1 reduction tree and
  lane-0 store. `vjdensev3::replay` and the v6 oracle both match bit-for-bit for M=2..6, single and
  dual A/B, K=5120/2560/3840/4096/2048 (see §5).

Note: the build emits a benign `-Wpass-failed` "failed to meet occupancy target ... final occupancy
is 4" note for `m6_w4a8`. It comes from the larger 12,096 B LDS slice (5 WGs/CU LDS ceiling) versus
the `__launch_bounds__(192, 6)` hint; the ELF has `vgpr_count=40`, 0 scratch and passes the strict
gate. For the live 76-WG dual call (1.27 WGs/CU) and the 356-WG Engram call the realized residency
is unaffected for the main shape, and the second wave of the Engram call is ~56 small WGs.

**Projection:** 40.1 µs/call is 3.3× the 12.1 µs/call HBM2 floor for the live 354 MB / 41-call
traffic. The new critical path is dominated by the 20 per-lane block fetches (each 18 B, issued one
block ahead; 228 waves × 64 lanes × 18 B ≈ 262 KB in flight, matching Little's law for ~0.4 µs
HBM2 latency at 715 GB/s) and 960 `v_dot4` (two 4-deep chains); the static model puts the per-wave
compute at ~7–9 µs plus ~1 µs staging/barriers, so the kernel should land at 12–16 µs/call
(0.50–0.66 ms for the 41 calls, **−0.99 to −1.15 ms**).

## 4. `vj_ds41_verify_ar_post_v5` and `vj_ds41_verify_combine_v5`

Both symbols are compiled from `vj_ds41_verify_ar_post_v5.hip` (`combine_v5` is the same source
compiled into `vj_ds41_verify_compact.hip` with `VJ_VERIFY_COMBINE_V5`, which selects
`push<true>`'s 7-plane combine). 40 tiles × 256 threads; each tile pushes its 128-column FP16 slice
to 3 peers (16 B/lane `global_store_dwordx4 glc slc`, 16 lanes covering one contiguous 256 B row
chunk), then publishes/polls per-tile flags and runs the reduce + 4-plane HC post update.

### What was tightened

1. **Parallel 3-peer publish and poll (lanes 0..2 of wave 0).** The old leader was a single thread
   doing three sequential `global_store_dword` flag stores (with a loop that re-read the LDS
   descriptor on every iteration) and then three sequential source-slot poll loops, each with its
   own load, `s_waitcnt vmcnt(0) lgkmcnt(0)`, `s_memrealtime`, timeout compare and sleep. The new
   `v5_publish_wait` resolves the three peers with a 3-lane ternary, issues **one**
   `global_store_dword ... glc slc` for the three peer flag slots and polls all three sources with
   **one** `global_load_dword ... glc slc` per round. A `__ballot(...) & 0x7 == 0x7` test (LLVM
   folds it to `vcc_lo & 7` for the three active lanes) exits the loop only when all three source
   flags satisfy the wrap-safe `(int32_t)(flag - epoch) >= 0` comparison. After the last peer flag
   arrives, detection costs one local UC load+wait instead of up to three sequential ones.
2. **No LDS descriptor on the critical path.** The `ArTileDesc` shared copy and its per-iteration
   `ds_read`/`s_waitcnt lgkmcnt` were removed; `peer_flag[tid]`, `flag`, `me`, `epoch`, `status`
   come straight from the kernarg constant fields. LDS drops 1,096 → 968 B for `combine_v5`
   (`ar_post_v5` is 1,932 B because both `write_out` specializations are inlined into that kernel
   and LLVM allocates each one's shared `mix`/`s_ok`; each path itself is 964 B).
3. **Removed the post-flag store `s_waitcnt vmcnt(0)` that the old `leader_publish` executed right
   after the three remote UC flag stores.** The poll loop observes the source flags itself and a
   single explicit `s_waitcnt vmcnt(0)` is now placed after the poll / acquire fence, just before
   the final workgroup barrier (also drains any remaining flag store on failure paths). This removes
   a full wait on the remote flag-store issue before polling can begin.
4. **Hoisted flag address / source index / epoch resolution before the release wait/fence**, so after
   `s_waitcnt vmcnt(0); buffer_wbinvl1_vol` the `global_store_dword` issues immediately (the kernarg
   load of `peer_flag[tid]` is issued before the fence instead of after it).
5. **Poll loop slimmed:** `s_memrealtime` timeout and the sticky-abort status load are checked only
   every 64 polls (same 2.0 s `kTimeoutTicks`, same sticky-abort status word bit 1), and the loop
   body has no LDS reads and no per-iteration `s_memrealtime`. The loop is break-free with a uniform
   ballot exit, lowering SGPRs 48 → 35 (`ar_post_v5`) / 48 → 32 (`combine_v5`).
6. **Moe specialization of the post-AR path.** `reduce_t<Moe>`, `update_t<Moe>`,
   `consume_t<Moe>`, `finish_t<Moe>` are selected by the uniform `write_out` at the kernel entry
   (and `combine_v5` is compile-time `Moe=true`). The baseline `update()` evaluated *both*
   `post_update` (Mega) and `post_update_moe` (MoE) for every scalar and selected with `v_cndmask`
   (visible in the baseline ISA: `v_mul` + `v_fma` + 2×`v_fmac` + `v_cndmask` per element per HC
   plane). Each specialization now emits only its own 5-FMA chain; `reduce_t<false>` keeps the
   exact `0.f + a` Mega canonicalization and the NaN-preserving slow path, `reduce_t<true>` keeps the
   MoE `(a + b) + c` order. Bit-exactness is covered by the 308-replay V5 CPU test (both `moe`
   values, both `hc` values, epochs 0/1/2/3, abort and timeout flags, both RX banks) and the
   compact wire test.
7. **Register-pressure fix for the 7-plane combine push:** the left-to-right FP32 plane adds stay
   in order, but the two 7-plane chains are separated by a `sched_barrier` (and the first chain has
   a mid-point barrier) so the combine never exceeds 40 VGPR and keeps **0 spills**; the wire `elem`
   index is no longer spilled to scratch (baseline combine was 37 VGPR; the new one is 40 VGPR,
   0 scratch).

### Coherence audit (all required fences retained)

The generated instructions of the final `combine_v5` (same structure in `ar_post_v5`) are:

| step | final instruction(s) | note |
|---|---|---|
| payload push to peer WC BAR0 | `global_store_dwordx4 v.., v.., off glc slc` (e.g. `0x20b4/0x20c8/0x20dc`) | 16 B per lane, coalesced, unchanged |
| all waves drain own stores | `s_waitcnt vmcnt(0)` + `s_waitcnt lgkmcnt(0)` (`0x21bc/0x21c0`), compiler `s_waitcnt vmcnt(0) lgkmcnt(0)` (`0x21c8`) | R1 |
| workgroup barrier | `s_barrier` (`0x21cc`) | R1 |
| leader release | `s_waitcnt vmcnt(0)` (`0x2224`) then `buffer_wbinvl1_vol` (`0x222c`) | R1 release fence retained |
| flag push to peer UC BAR0 | `global_store_dword v[1:2], v3, off glc slc` (`0x2254`), 3 active lanes = 3 source slots | epoch value; no trailing wait (moved below) |
| poll own UC flag buffer | `global_load_dword v6, v[1:2], off glc slc` (`0x22cc`) with wrap-safe `v_subrev_u32` + `v_cmp_lt_i32 vcc, -1, flag-epoch` and `vcc_lo & 7 == 7` | R2; 3 lanes in one load |
| acquire invalidate | `buffer_wbinvl1_vol` (`0x23b8`) on lane 0, after the uniform ballot loop exits, before the barrier | R3 |
| final drain + barrier | `s_waitcnt vmcnt(0)` then `s_barrier` (`0x23cc`) | |
| read peer WC payload | `global_load_dwordx2 v.., v.., off glc slc` (`0x2530…`) in `finish_t` | after barrier |

No `flat_*`, no atomics, no `s_bfe_i64`, Wave64 metadata, 0 B private segment and 0 spills are
confirmed by `vj_strict_gate.py` and `vj_hsaco_gate`. Epoch bank selection (`epoch & 1`), flag
slots (`me*4096 + (tile & 63)*64`), wrap-safe comparisons, 2.0 s timeout, sticky-abort status bit 1
and `finish`'s `failed[tile]` verdict write are unchanged.

### Projection

The kernel's own HBM/ALU work is small (W77 §6 measured the push as already fully coalesced and
attributed most of the 53 µs to PCIe payload, peer skew and launch serialization). The source-level
savings above target what is left in the kernel: serial flag round-trips, the post-flag store wait,
per-iteration descriptor/memrealtime work, and the doubled HC-update arithmetic. Modeling those as
~5–10 µs per `ar_post_v5` call and ~5–8 µs per `combine_v5` call gives the ranges in §1. The real
A/B must confirm; if peer skew dominates a given rank's measurement, expect the dense W4A8 win to
carry the step reduction.

## 5. Verification, reproduction, logs

All commands are offline and operate only inside this staging directory (plus read-only includes
from the repo and `build-gpu` libraries for the CPU tests). Logs: `logs/gate.log`,
`logs/audit.log`, `logs/cpu.log`, `logs/patch_check.log`, `logs/isa_before_after.tsv`.

* **Baseline reproduction:** `baseline/*.hsaco` built with the repo manifest flags
  (`-fuse-cuid=none`, `hipcc --genco --offload-arch=gfx906 -O3`, plus
  `-mllvm -disable-machine-licm` for dense_v5) are byte-identical to
  `repo/build-gpu/hsaco/vj_ds41_verify_{ar_post_v5,compact,dense_v5}.hsaco`.
* **Patched-overlay reproduction:** `tmp/ov` holds the four repo files with the patch applied
  (`patch -p1`); rebuilding all three objects there via `build_ov.sh` produces objects **byte-identical**
  to `hsaco/`. `git -C repo apply --check verify_ar_and_w4a8_crush.patch` passes.
* **CPU parity (all PASS, `logs/cpu.log`):**
  * `tests/test_ds41_verify_sol_v2_cpu.cpp` — M=2..6 dense/dual exact (`memcmp`), compact down,
    HC/RMS/Q8 and negative controls; validates the new 56-block W4A8 stage/product on CPU.
  * `tests/test_ds41_verify_dense_v6_cpu.cpp` (patched oracle) — all W4A8/W4A4 shapes including
    K=2560/3840 now run v5 vs v6 vs replay: `BITEXACT`, 0 mismatching floats, sentinels ok,
    negative controls detected.
  * `tests/test_ds41_verify_ar_v5_cpu.cpp` — 308 scalar/vector AR replays, both RX banks,
    abort/timeout, epochs, negative controls.
  * `tests/test_ds41_verify_compact_cpu.cpp` — V5 combine wire parity across all three FP16
    mailboxes (including inactive bank), corruption control, compact seed guards.
  * `tests/test_ds41_verify_macro_fuse_cpu.cpp` — M=2..12 macro replay exact.
* **What the CPU tests do not cover:** the AR kernels' device-only `v5_publish_wait` publish/poll
  control flow cannot run on host memory; it is covered here by the ISA audit in §4 against the
  R1/R2/R3 rules, the symbolic gate (atomics/flat/spills) and the preserved descriptor-free flag
  slot/epoch arithmetic. A GPU parity run (identical token stream) is still required before trusting
  the AR objects in production.
* **How to validate on GPU:** drop the three objects into the active `hsaco_dir` (or rebuild via
  `cmake --build build-gpu --target hsaco_vj_ds41_verify_ar_post_v5 hsaco_vj_ds41_verify_compact
  hsaco_vj_ds41_verify_dense_v5` after applying the patch) and run the 40L M=6 VERIFY_MRI. Expect
  identical accepted tokens (all three kernels are bit-exact) and measure per-kernel µs; if
  `ar_post_v5` does not move, check the rank-skew share before reverting, and separately A/B the
  AR pair vs dense W4A8.
