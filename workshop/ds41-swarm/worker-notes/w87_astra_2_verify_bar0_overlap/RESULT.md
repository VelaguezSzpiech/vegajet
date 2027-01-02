# w87_astra_2 — verify BAR0 AllReduce: fuse `wo_b` into the AR push (Option A, `AR_V6`)

Base: live repo `57fc767` (`golden-ds41-handoff`), untouched (patch verified with `apply --check` only).
Work: offline, CPU + TheRock 7.12 hipcc only. No `/dev/kfd`, no `gpuq`.

## 1. Diagnosis: the AR wall is mostly arrival skew, not BAR0 bandwidth

| kernel (40x / step) | M=4 | M=6 |
|---|---|---|
| `ar_post_v5_opt` | 2.189 ms (54.7 µs/call) | 2.699 ms (67.5 µs/call) |
| `combine_v5_opt` (same 16×uint4 BAR0 push + publish/acquire + finish) | 0.773 ms (19.3 µs/call) | 0.914 ms (22.9 µs/call) |

- **Same protocol, same payload class, 2.8–3× different wall.** `combine_v5` moves the same `[M][D]` FP16 tile image over the same 40-tile COH-WC/UC-flag path as `ar_post_v5`. Payload per destination is 40,960 B at M=4 and 61,440 B at M=6, i.e. ≈1–2 µs at P2P BAR0 rates. So the intrinsic cost of one verify AR is ≈19–23 µs; this includes the dispatch, the SYSTEM release/acquire fences and the finish epilogue.
- **`ar_post` time grows with context position; `combine` does not.** The stamped MRI gives M4 49.0 µs (pos 33) → 54.7 µs (pos 454) and M6 51.7 µs (pos 39) → 67.5 µs (pos 484). The only thing between `wo_b` and `ar_post` whose cost scales with position is attention. Attention is sharded 24/16/24 heads, and rank 1 also sits on PCIe Gen3 x8, so peers arrive at different times. The rank-0 MRI measures rank 0's wait in `v5_publish_wait`, which is the slowest rank's lateness, not BAR0 transfer time.
- **Decomposition (per call):** `ar_post` ≈ 19–23 µs intrinsic (≈ `combine`) + ≈30–45 µs cross-rank attention skew. Across 40 layers that is ≈0.8–0.9 ms intrinsic plus ≈1.2–1.8 ms skew per step. **No kernel body change can remove the skew part.** It needs attention load balance (24/16/24 → equal work per rank) or measurement of the slow rank first.
- **Dispatch floor:** stamped MRI shows ≈5–6 µs per dispatch on this stack (`main_tap` 5.3, `tile_quant` 5.8, `hc_pre` 6.7 µs). The removable part of the intrinsic cost is therefore boundaries, not bytes.
- **Rejected:** prefetching HC/rx before the publish. On gfx9, `vmcnt` counts loads and stores together, so the publisher's `s_waitcnt vmcnt(0)` would also wait for the prefetch. V5 already overlaps the HC loads with the rx wait, so the gain on the critical rank is ≈0.
- **Note:** the `build-gpu` hsaco used for the live MRI (03:22) predates HEAD (12:10). Its `ar_post_v5` .text is 0x1500 vs 0x1428 at HEAD, so the MRI numbers are for a slightly older body.

## 2. Design: Option A — `vj_ds41_verify_wob_ar_v6_m{4,6}`

The new kernel replaces the adjacent pair `[W4A4 wo_b dense_v5] → [ar_post_v5(_opt)]` with one dispatch:

1. **Grid.** 40 WGs × 1024 threads; WG `t` = BAR0 tile `t`. Each WG computes 128 `wo_b` rows with the unchanged `dense_v5` W4A4 math. It uses the same staging and the same row→lane/slice mapping. The octet reduction is the same: swizzle `0x101F`, then DPP `0x4e`, then DPP `0xb1`. A row's value depends only on (row, lane, slice), so it is bit-identical to `dense_v5`.
2. **Tile image.** The leader lanes write the FP32 partial (`y_a`, still produced for the finish/residual path) and an LDS copy `ybuf[M][128]`.
3. **Push.** Lanes `tid < M*16` each pack 8 values to FP16 (`v5::pack`) and store one `uint4` nontemporally to each of the 3 peer rx banks. Each token row is one contiguous 256 B write (16 × uint4), matching `ar_post_v5`'s wire layout exactly.
4. **Publish/acquire/finish.** The unchanged `v5_publish_wait<false>` and `v5::finish_opt_t<false>` from `ar_post_v5.hip` are reused by including it under the new `VJ_AR_V5_BODY_ONLY` switch:
   - `s_barrier`, then only the publishing lane does `s_waitcnt vmcnt(0)`, `__threadfence_system()` and the UC `glc slc` epoch store.
   - Acquire is wrap-safe, `(int32_t)(flag - epoch) >= 0`, with a fail-closed timeout and sticky abort.
   - `buffer_wbinvl1_vol` runs before the COH-WC payload reads.

**Removed per layer:** one dispatch boundary, including one SYSTEM release + SYSTEM acquire AQL fence pair; the partial re-read by `ar_post`; and the serialization between the end of `wo_b` and the start of the push. Each tile now pushes as soon as its 128 rows exist.

**Host (`VJ_DS41_VERIFY_AR_V6=1`, default 0).** `vjwar6::fuse_run` is a peephole over each rank's BatchDispatch run, applied after `vjtf::fuse_run`.
- It copies the AR packet, so every collective/fence/BAR0 field is kept. It sets `kernel=fused`, grid `40*1024` and wg 1024, and writes the kernarg `Args{ sp::ArArgs ar; vjsol::DualArgs d; }` (232 B).
- `ArArgs` stays at offset 0, so the template cache's Bar0 epoch patch at offset 120 (`mirror_epoch`) still lands correctly.
- Patch indices are remapped exactly like `vjtf`. A dense packet that carries a patch is never fused.
- `kDs41Objects` loads the new hsaco, and its symbols are bound, only when the flag is on. With the flag off, the dispatch stream is byte-identical to HEAD.

**The fusion declines** (both packets are left as they were) unless all of the following hold. Callers fall back silently to the two-kernel path.
- M is 2..6, so **M=12 and 7..11 are never touched**.
- W4A4 dense with `flags==0`; no paired/rows_b output.
- `cols % 1024 == 0` and `cols <= kMaxCols`.
- `y_a == ar.partial` with pitch `D*4`.
- 16-B alignment of partial/rx/hc and of all 3 peer rx pointers.
- `!write_out`; grid/wg/kernarg sizes as expected; the dense and AR packets are adjacent and in order.
- The write ranges (hc, y_a, rx) are disjoint from all reads (`disjoint()`).

## 3. Gates (`$W/hsaco/`, TheRock 7.12, gfx906)

Full strict gate: `vj_strict_gate.py --max-vgpr 40 --max-lds 12288 --no-atomics --kernarg-map … --gate-bin-dir build-cpu --src <hip,hpp,ar_post_v5.hip>`, with the manifest check on (manifest regenerated from this tree). Log: `logs/strict_gate_full.log`; the earlier `--skip-manifest` run is in `logs/strict_gate.log`.

| kernel | VGPR | SGPR | LDS | scratch | .text | FLAT | `s_bfe_i64` | atomics | gate |
|---|---|---|---|---|---|---|---|---|---|
| `vj_ds41_verify_wob_ar_v6_m4` | 37 | 51 | 4948 B | 0 | 5108 B | 0 | 0 | 0 | PASS |
| `vj_ds41_verify_wob_ar_v6_m6` | 39 | 46 | 7412 B | 0 | 5524 B | 0 | 0 | 0 | PASS |

- **Strict gate:** rc=0 both without and with `--audit`. `vj_hsaco_gate` (build-cpu manifest) PASS: 2 kernels, max VGPR 39, 0 spills. Total .text in the object is 10,644 B (≤ 16 KB).
- **`--audit`:** INS 972 / 1044, x4/wait 0.53. It raises the advisory `low_x4_per_wait` FLAG, which is also raised on the HEAD baselines `ar_post_v5` (0.46) and `_opt` (0.38). It is not a gate failure.
- **ISA per kernel:**
  - `buffer_wbinvl1_vol` ×2 (acquire side).
  - 2 `glc slc` dword stores: the epoch flag and the sticky abort.
  - 3 nontemporal `global_store_dwordx4` (one per peer).
  - 0 flat, 0 atomics / atomic spin chains, 0 scratch.
  - The publish order is `s_waitcnt vmcnt(0)` → `buffer_wbinvl1_vol` → flag store.
- **Unchanged objects:** the HEAD objects touched only by the include guard rebuild **byte-identical** (`vj_ds41_verify_ar_post_v5`, `vj_ds41_verify_compact`; same sha256 as `base/`). The rebuild of `wob_ar_v6` is deterministic.
- **VGPR tuning that made 40 fit:**
  - `product_full_w4a4`: a full-slice variant of `product` without the loop-carried zero-init burst, hence the `cols%1024` requirement.
  - Volatile `mbcnt` thread id.
  - Row base recomputed per slice with `__umul24`.
  - Without these, M6 needed 42 VGPRs.

`hsaco/SHA256SUMS` (sha256, size, name):
```
3137074259e7c0ffa16eb3b8bb4abd21ceead2b965322e27b25df84a5c57b3ad 15536 vj_ds41_verify_ar_post_v5.hsaco
87baf469326454ec046bfe3bcd4f609afb8306f05e7a7eece3bf3f1122bad17c 13608 vj_ds41_verify_compact.hsaco
19027bd4be921358d6c95f2d8e6e10199e80ecedceb08c635f3ba7b2c658518c 17192 vj_ds41_verify_wob_ar_v6.hsaco
```

## 4. TP=3 CPU parity proof

All CPU-only, built in `$W/build-cpu` (`-DVEGAJET_CPU_ONLY=ON`, `-j2`, `nice -n 15`). Logs are in `logs/`.

**`test_ds41_verify_wob_ar_v6_cpu`** — PASS (`logs/test_wob_ar_v6.log`):
```
AR_V6: 50 TP=3 fused-vs-two-kernel replays (M=2..6, both banks, HC on/off, timeout) bit-exact; dense row map, host fusion pass and declines (incl. M=7/12) passed
```
- **TP=3 replay.** Three ranks, each with its own rx bank. The test runs:
  - the reference path, which writes partial = `y` and then runs `ar_post_v5_opt`'s push;
  - the fused path, which writes `ybuf` + partial stores and then runs `push_rows`.
- **What is compared:**
  - all three rx banks, compared **byte-for-byte**;
  - `finish_opt` run on both paths (the fused one with 1024 tids); HC, partial, failed and status are compared **bit-exact**.
- **Coverage:**
  - M = 2..6 × HC on/off × epochs {1, 2, 0x7fffffff, 0xffffffff}. The epoch set covers the wrap-safe `(int32_t)(flag-epoch) >= 0` acquire.
  - A missing-peer case per M: fail-closed timeout, with an identical sticky status on both paths.
- **Checks:**
  - **Scalar FP16 wire check.**
  - **Negative control:** a flipped bit (`0x0400`) in one peer payload must change the tile-0/task-0 HC, and the unflipped replay must match again.
  - **Dense map:** fused row→(block, lane, slice) equals `dense_v5`'s for cols 2048/3072/4096/8192. The W4A4 octet reduction order is identical, so `wo_b` values are bit-identical.
  - **Host pass:**
    - two layers in one run are fused;
    - metadata is copied and the epoch sits at kernarg+120;
    - patches are remapped;
    - `bar0_batch_preflight` passes;
    - a second pass is idempotent;
    - every decline case leaves the run byte-identical to the input; the cases include M=7 and M=12, a patched dense packet, write_out, W4A8/FuseQ, the alignment/aliasing/disjointness cases, missing peer, and wrong grid/order.

**Engine packet stream — `test_ds41_verify_m12_packets_cpu`** (`logs/m12_packets.log`):
- **Setup.** This is a real TP=3 bring-up of the full 40-layer DS41 plan on the MockBackend. The pack is `w82…/work/meta40`, the full metadata pack. `ds41-twin2` is a 2-layer twin, and `open_and_plan` rejects it for `layers=all` in every mode, including at HEAD (`logs/m12_packets_twin2.log`).
- **What it checks with AR_V6=1, for M=2..6:**
  - exactly 40 fused packets per rank, of the right width symbol and none of the other;
  - 40 fewer `ar_post` and W4A4 `wo_b` dense packets;
  - `total` = baseline − 40;
  - every fused packet has the 40×1024 shape, passes `supported()` and `disjoint()`, and carries the AR packet's epoch / partial / `bar0_va`; epochs are monotonic;
  - M=12 / 7..11 carry no fused symbol, and their packet counts are unchanged.
- **Pre-existing test bug, fixed in `lane.patch`.** At HEAD the test read `VJ_DS41_VERIFY_AR_OPT` *before* `apply_ds41_promoted_defaults()`, which promotes it to 1. So the default (no-env) run expected plain `ar_post_v5` while the engine ran `_opt`, and it failed at the `hist[ar_post_v5]` check. Another lane (`w87_ds_m12_fused`) hit the same failure on an unmodified HEAD. The fix moves the read after the defaults are applied.

All 8 modes pass (rc=0): `--math`, default, `AR_V6=1`, `AR_OPT=0`, `AR_OPT=0 AR_V6=1`, and `AR_V6=1` combined with `MACRO_FUSE` / `LAUNCH_COLLAPSE` / `DENSE_TILE_FUSE`. In the last three, the pass correctly declines because those passes already rewrote the pair.

Rank-0 packet totals (pos=106):

| M | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 605 | 607 | 609 | 611 | 613 | 694 | 696 | 698 | 700 | 702 | 704 |
| `AR_V6=1` | **565** | **567** | **569** | **571** | **573** | 694 | 696 | 698 | 700 | 702 | 704 |

That is −40 dispatches per step at M=2..6 (one per layer), and M=7..12 are untouched.

**Regression (unchanged behaviour)** (`logs/regress.log`), all rc=0:
- `test_ds41_verify_ar_v5_cpu`: "616 scalar/vector AR replays, both RX banks, abort/timeout and negative controls passed".
- `test_ds41_verify_compact_cpu`: "M2..6: V5 + AR_OPT combine wire parity …".
- `test_ds41_verify_collapse_cpu`.
- `test_ds41_verify_ar_post_split`: TP=3 CPU replay, byte-exact.
- `test_ds41_defaults`.

`test_ds41_verify_dense_tile_fuse_cpu.cpp` exists in the tree but has no CMake target at HEAD, so it was not run.


## 5. Predicted savings

Per layer, the fusion removes:
- one dispatch boundary with its SYSTEM release/acquire fence pair: ≈3–6 µs;
- the FP32 partial re-read in `ar_post`: ≈1 µs;
- the serialization of the push tail behind the last `wo_b` WG: ≈1–2 µs.

| | per call | per step (40 layers) |
|---|---|---|
| expected | −5 to −8 µs | **−0.20 to −0.32 ms** |
| upside, if the #33 "overlap law" holds (push overlaps dense tail fully) | −≈15 µs | −≈0.6 ms |

- **Main risk.** The dense phase now runs on 40 WGs × 1024 threads instead of `dense_v5`'s 214 WGs. Raw "wob40" (40-CU `wo_b`) measured 747 GB/s earlier, so the weight stream should stay close to the roofline. Even so, this must be measured on hardware before turning the flag on by default.
- **Not addressed.** The ≈1.2–1.8 ms/step of attention arrival skew (section 1). That is the bigger prize: next step is an all-rank stamped MRI (`ar_post` wait per rank), then rebalance the 24/16/24 attention split or put the long-context attention for rank 1 elsewhere.
- **M=12:** unchanged; the pass declines M>6 and that path's packet stream is byte-identical.

## 6. Integration notes

- Flag: `VJ_DS41_VERIFY_AR_V6=1` (exactly `"1"`; default off). It composes with `VJ_DS41_VERIFY_AR_OPT=1`, in which case it fuses `dense+ar_post_v5_opt`. It declines when tile-fuse / launch-collapse already rewrote the pair.
- New files:
  - `ops/kernels/vj_ds41_verify_wob_ar_v6.{hip,hpp,kernargs}`;
  - `core/ds41_verify_wob_ar_v6.hpp`;
  - `tests/test_ds41_verify_wob_ar_v6_cpu.cpp`.
- Edits:
  - `vm_engine.cpp` (+13 lines: object list, bind, fuse call);
  - `hsaco_manifest.cmake` (register, lane `ds41_step0`);
  - `hsaco_gates.txt` (two `stream` lines);
  - `CMakeLists.txt` (strict gate block + test);
  - `ar_post_v5.hip` (`VJ_AR_V5_BODY_ONLY` guard, no codegen change);
  - `test_ds41_verify_m12_packets_cpu.cpp` (AR_V6 expectations, plus the fix for the pre-existing `ar_opt` read order).
- Hardware A/B to run (needs GPU approval, not done here):
  - `VJ_DS41_VERIFY_AR_V6=0/1` at M=4 and M=6; compare the step wall and the per-layer `wob_ar_v6` vs `dense_v5 + ar_post_v5_opt`;
  - check for 0 timeouts / sticky aborts across long runs (position > 450).
