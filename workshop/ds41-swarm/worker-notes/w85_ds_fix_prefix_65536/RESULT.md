# W85 — Prefix cache restore 67584 B (win L0) 64 KiB truncation fix

## Exact root cause (live failure)

`win L0` is `128 slots * 528 B = 67,584 B = 66 * 1024 B`, i.e. **66 `kStageTileBytes` (1024 B) staging tiles**.
The prefix restore broadcast path is:

`PrefixCache::restore()` → `VmEngine::prefix_cache_io().write` → `KfdBackend::upload_many_same()` →
`StepUploads::upload_all()` → `StepUploads::upload()` → `RankStage::tile()` → `kfd_step_inputs`

`KfdBackend::upload_many_same()` built its temporary staging template with a hard-coded `tiles_hint = 64`:

```cpp
StepUploads up(*this, /*enable=*/true, ranks, 64, 8);
```

so each rank's `RankStage` reserved `tile_cap_ == 64`. For a 67,584 B payload (66 tiles):

1. `upload_all()` saw `fits()` fail (66 > 64), flushed (empty), still failed, and fell back to `per_rank()`.
2. `StepUploads::upload()` checked `fits()` (false), called `flush()` (returns true on an empty batch), and then
   **proceeded to memcpy the payload and call `s.tile(...)` anyway** — `flush()` had no retry/fit check.
3. `RankStage::tile()` pushed tiles 0..63 (bytes `[0, 65536)`), then returned `false` on tile 64 without rolling back.
4. `StepUploads::upload()` **ignored the `tile()` return value**, did `s.used += n`, and returned `true`.
5. `publish()` copied the record list, which only contained the first 64 tiles, to every rank. Bytes
   `[65536, 67584)` were never written, so the new fail-closed restore read-back differed at exactly byte
   `65536` of the `67584 B` range. This is the live smoking gun.

The same defect silently truncated any staged upload larger than the reserved tile list, including the
coalesced compressed-region restore writes (e.g. at depth 3, `ikey2` is `3 * 64 * 512 = 98,304 B`,
`cmp1` is `110,592 B`, `ikey1` is `196,608 B`) and other `upload_many_same` callers; pools are `8,192 B`
(8 tiles) so they were below the cut, which is why the first reported mismatch was `win L0`.

### Message formatting bug

`ranks_hold()` unconditionally formatted the mismatch as `"... differs from rank 0 ..."` even when called by
the restore read-back with `first = 0`, where the reference is the **host write source** (`src`), not rank 0.
That produced the self-referential `"rank 0 ... differs from rank 0"` text.

### Sibling guard bug found in the same audit

When `VJ_PREFIX_CACHE_RANK_CHECK=0` (capture comparison off) and `VJ_PREFIX_CACHE_VERIFY_RESTORE` still on,
`prefix_cache_io()` did `io.ranks = 1` to disable captures. The same `io.ranks` is used by restore read-back
(`first = 0`), so it silently shortened restore verification to rank 0 only, skipping ranks 1..N-1.
Separated into `StateIO::verify_capture` so disabling the capture comparison never shrinks the restore
read-back rank range.

## Fix

- **`core/vm_host_stage.hpp`**
  - `RankStage::tile()` is now atomic: it pre-checks total tile count (`tile_cap_`) and 32-bit source-offset
    range before appending any record. It never leaves a partial/truncated tile list.
  - Added `RankStage::can_stage_upload()` and `RankStage::stage_payload()`: payload copy + tile emission is
    all-or-nothing; a payload that cannot fit the reservation/slice returns false with `used`/tiles unchanged.
- **`core/vm_engine.cpp`**
  - `StepUploads::upload()` chooses direct upload when the payload cannot fit the template's tile reservation,
    checks `stage_payload()` result, and never ignores a tile failure.
  - `StepUploads::upload_all()` checks all active ranks' tile capacities up front, checks `tile()` results, and
    only commits `used += n` after all tile records are appended.
  - `KfdBackend::upload_many_same()` sizes `tiles_hint` from `bytes` (clamped to the 4 MiB staging cap), so a
    67,584 B window/DSpark ring is staged once as 66 tiles and broadcast to all ranks.
  - `prefix_cache_io()` sets `io.verify_capture = rank_check` and keeps `io.ranks = R` for restore read-back.
- **`core/prefix_cache_12g.hpp` / `core/prefix_cache_12g.cpp`**
  - Added `StateIO::verify_capture` (restore read-back always covers all `ranks`).
  - `ranks_hold()` now takes an explicit reference label and capture flag: captures report `"differs from rank 0"`,
    restore read-back reports `"differs from the host image"`; `verify_capture=false` skips only capture checks.
- **`tests/test_prefix_cache_12g.cpp`**
  - Added `test_67584_window_region_staging_and_parity()`: exact `128 * 528 = 67,584 B` win L0 geometry, verifies
    66-tile staging atomicity (64-tile template refuses with no partial tiles; 66-tile template covers byte 65536),
    and runs 3-rank save/restore/read-back parity through the staged broadcast shape. Also injects the old 64 KiB
    truncation and asserts the diagnostic now reports
    `rank 0 region 0 (win L0) differs from the host image at byte 65536 of a 67584 B range at offset 0` (not
    `differs from rank 0`), plus that `verify_capture=false` still catches the restore read-back failure.

## Verification (offline CPU only — no `/dev/kfd`, no `gpuq`, repo untouched)

All edits/builds were done in `/tmp/w85_fix_prefix_build`; the source repo was only read/copied and
`git apply --check` was run against it.

- `test_prefix_cache_12g`: **PASS**
  - `67584 B (>64 KiB) win L0: 66-tile staging atomic + 3-rank save/restore/read-back parity exact`
- `test_caching_trifecta_cpu`: **PASS**
  - `live aba (54 regions, TP=3): A_COLD == A_FULL_HIT ... restored 384 tok in 54 writes`
  - `live aba restart: 6 records reloaded, A/B served from NVMe ... bit-exact`
  - 54-region MTP/DSpark rollback and sharded/lost-upload guard fault checks all pass.
- `python3 tools/certify_mtp_and_caching.py --self-test`: **PASS**
- `test_ds41_verify_zero_host_cpu`: **PASS** (header consumer of `core/vm_host_stage.hpp`)
- `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check .../lane.patch`: **OK**

`lane.patch` contains only:
`core/vm_host_stage.hpp`, `core/vm_engine.cpp`, `core/prefix_cache_12g.hpp`,
`core/prefix_cache_12g.cpp`, `tests/test_prefix_cache_12g.cpp`.
