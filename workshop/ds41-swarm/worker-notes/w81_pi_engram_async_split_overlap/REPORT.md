# W81 — Engram async per-layer split/overlap (task-1800 verify gather killer)

**Scope:** strictly offline CPU-only inspection + build + tests. No `/dev/kfd`, no `gpuq`, and
`/srv/dev-bulk/vj-ds41-swarm/repo` was never modified. All work was staged in a copy under
`w81_pi_engram_async_split_overlap/stage_repo` and exported as a patch.

**Deliverables**
- `engram_async_split_overlap.patch` (`git apply --check` clean against `/srv/dev-bulk/vj-ds41-swarm/repo`)
- `REPORT.md` (this file)

## Live 40L finding addressed

Verify MRI on 3× MI50 showed pure GPU verify at `26.24 ms` (`M=6`) / `22.21 ms` (`M=4`) but wall
`gather_ms=7.12–13.14 ms` and `gpu_wait_ms=26.88 ms` on cold-miss steps. The root cause was the
promoted `VJ_DS41_VERIFY_ONE_SUBMIT=1` default taking an unconditional single-gather route in
`VmEngine::prefill_chunk()`:

```cpp
const bool one_submit = zero_host && ds41_verify_env_on("VJ_DS41_VERIFY_ONE_SUBMIT");
if (!one_submit && ...) en_stage_cuts = verify_engram_cuts(...);
```

Whenever `ONE_SUBMIT=1` (the promoted default), `en_stage_cuts` stayed empty even when
`batch_ready()==false`, so `gather_engram()` waited for **both** Layer 1 (source 0) and Layer 14
(source 1) reads before Layer 0 was submitted. That threw away the whole GPU overlap window:
Layer 14 is not consumed until after Layers 0..13 (~9 ms), and Layer 1 could hide behind Layer 0 +
host verify setup if its own CQEs are awaited independently.

## Changes in `engram_async_split_overlap.patch`

### 1. Per-layer io_uring completion tagging/reaping (`core/vj_engram_t0_prefetch.{hpp,cpp}`)
- SQE `user_data` is now explicitly **layer-tagged**: `(uint64_t(layer_slot) << 32) | win_index`
  instead of a bare window index. Completion accounting (`complete_win`) validates the layer tag
  and decrements only that layer's `pending`/`landed_us`/`failed` counters.
- `reap_posted()` and `layer_complete_now()` both decode the layer tag. Reaping Layer 1's CQEs
  never accounts or waits on Layer 14's CQEs; Layer 14 reads keep running in the kernel while the
  host decodes/uploads Layer 1 and the GPU executes Layers 1..13.
- `await_layer_engram()` now skips `wait_submit_done()` when the awaited layer is already complete
  at submit time (e.g. all-LRU layer mixed with a cold layer), so it cannot block behind another
  layer's submit syscall.
- Added an offline, default-null `T0Config::test_hold_layer_fn/ctx` seam that parks one layer's
  arriving CQEs without advancing its completion count. This is only used by the new CPU test to
  deterministically prove Layer 1's await returns while Layer 14 CQEs are still in flight.

### 2. Smart `ONE_SUBMIT` vs staged overlap (`core/vm_ds41_engram_host.hpp`, `core/vm_engine.cpp`)
- Added `verify_engram_ready_unified(batch_ready, en_hit_unified) = batch_ready && en_hit_unified`.
- `VmEngine::prefill_chunk()` now computes:
  - `en_cuts_ready = verify_engram_ready_unified(batch_ready, !zero_host || en_hit_unified)`;
  - `ONE_SUBMIT` only short-circuits the cut computation when the batch is **ready**
    (`!(one_submit && en_cuts_ready)`).
- Net behavior:
  - **All-hit/ready batch** (`batch_ready()==true`, `EN_HIT_UNIFIED=1`): no cuts, one submission,
    zero extra queue drains (`VJ_DS41_VERIFY_ONE_SUBMIT` fast path preserved).
  - **Cold NTFS/SSD miss** (`batch_ready()==false`): automatically takes the staged cuts even with
    the promoted `VJ_DS41_VERIFY_ONE_SUBMIT=1`. Layer 0 prefix is submitted first, Layer 1 is
    awaited independently (`rows_batch_raw(e=0)` waits only source 0's CQEs) and uploaded at its
    cut, and Layer 14's wait is hidden behind GPU Layers 1..13 (~9 ms).
  - **`VJ_DS41_VERIFY_EN_HIT_UNIFIED=0`**: still forces staged splits (existing A/B and
    `test_ds41_verify_ar_post_split` behavior preserved).

### 3. Early prefetch check (bonus overlap)
Verified that `step_batch()` already calls `ds41_en_->prefetch_batch(ids, M, pos0)` at the top of
the `ds41_batch` block, immediately after the drafted tokens are finalized from the DSpark/verify
path and before `Ds41VerifyMri` setup and `prefill_chunk()` template/schedule preparation. The
second call inside `prefill_chunk()` remains idempotent (`batch_t0 && same M/pos/ids` returns
without draining/re-submitting). No extra host RAM was added; the existing single T0 arena/LRU is
reused.

### 4. Tests added/updated
- **New unit test** `tests/test_ds41_engram_async_split.cpp` (+ CMake target
  `test_ds41_engram_async_split_cpu`) proving:
  - (a) with Layer 14 CQEs parked/in flight, `await_layer_engram(1)` returns immediately,
    `layer_complete_now(1)==true`, `layer_complete_now(14)==false`; after releasing Layer 14 it
    joins immediately and both layers become complete;
  - (b) cold miss (`batch_ready()==false`) yields staged cuts `{12,340}` while all-hit
    (`batch_ready()==true`) stays single-submit, and `EN_HIT_UNIFIED=0` forces staging;
  - (c) both layers' assembled 264-byte rows (256 B payload + 8 B E8M0 scale) are bit-exact against
    the synthetic shard file bytes.
- **Updated** `tests/test_caching_trifecta_cpu.cpp`:
  - checks `verify_engram_ready_unified()` + `verify_engram_cuts()` for all-hit vs cold-miss vs
    forced-split;
  - adds bit-exact raw `rows_batch_raw()` validation for both layers on the all-hit path against
    the file pattern.

## Offline build/test evidence

Build dir: `w81_pi_engram_async_split_overlap/build-cpu` (CPU-only, Release, Ninja; staged source
copy). Commands and results:

```
cmake -S stage_repo -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
cmake --build build-cpu --target test_caching_trifecta_cpu test_ds41_engram_async_split_cpu \
    test_ds41_verify_ar_post_split test_ds41_verify_zero_host_cpu test_kfd_aql_fences \
    test_vj_ds41_engram -j 16
```

- `test_ds41_engram_async_split_cpu`: **PASS**
  - `smart split policy: cold miss -> staged {12,340}; all-hit -> single submission; forced split OK`
  - `engram async split: backend=io_uring(O_DIRECT,READ), layer 1 waited alone while layer 14 stayed in flight; both raw row sets bit-exact`
- `test_caching_trifecta_cpu`: **PASS**
  - `engram hit path: 8 M=1 steps all-LRU (0 submits, 0 windows), step_ready() at submit; verify M=2..6 all-hit batches ready -> single submission, bit-exact raw rows`
  - full suite output: `test_caching_trifecta_cpu: OK (...)`
- `test_ds41_verify_ar_post_split`: **PASS** (default and `--cache`; exit 0)
- `test_ds41_verify_zero_host_cpu`: **PASS** (`test_ds41_verify_zero_host_cpu: OK`)
- `test_kfd_aql_fences`: **PASS** (exit 0)
- `test_vj_ds41_engram`: **PASS** (`host batch M=2..6: ... OK`)

Patch applicability:
```
git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check \
  /srv/dev-bulk/vj-ds41-swarm/w81_pi_engram_async_split_overlap/engram_async_split_overlap.patch
# -> exit 0 (APPLY_CHECK_OK)
```

## Expected live effect
- Cold-miss verify steps no longer block `7–13 ms` before Layer 0. Layer 0 runs while Layer 1's
  CQEs finish; Layer 14 is consumed only after ~9 ms of GPU Layers 1..13, so its reads are already
  reaped when awaited. This targets the requested **~1–2 ms wall gather / −6 to −10 ms/step** gain.
- All-hit steps keep the zero-sync single-submission fast path unchanged.
- Engram row bytes and decode are unchanged (proven bit-exact against shard bytes in both the
  hit and cold per-layer paths).
