# W84 Lane A — Warm Engram `gather_ms` bug + draft-token prefetch

**Deliverables in this dir**
- `lane.patch` — applies cleanly (`git apply --check` and `patch -p1 --dry-run` both OK) to
  `/srv/dev-bulk/vj-ds41-swarm/repo` at the current working-tree state (df41fc7 + dirty tree).
- `hsaco/README.md` — **no new/modified gfx906 .hsaco** (host-only lane; no kernel touched).
- `logs/` — CPU test logs captured from the offline `/tmp/w84_laneA_build` build (NVMe copy).
- `RESULT.md` — this file.

**Flag (new, default OFF):** `VJ_DS41_VERIFY_ENGRAM_WARM=1` (also `VJ_DS41_VERIFY_ENGRAM_PIN_MB`,
default 64, max 1024). With the flag unset every byte of behavior is unchanged (including the
protected raw M=1 path; the new code is additionally hard-gated on `M >= 2`).

**Files touched**
- `core/engram_io.hpp` — flags, `EngramStepMri`, `EngramWarmCounters`, `EngramWarmGather`
  (step-keyed pinned decode cache), `ds41_engram_prefetch_draft()` hook, LRU/pin budget clamp.
- `core/vm_engine.cpp` — ONLY `Ds41VerifyMri` (struct + `[ds41-verify-mri]` print, ~line 145-205)
  and the Engram gather/prefetch/upload region of `prefill_chunk` (~21555-21780, ~24089).
- `core/vm_ds41_engram_host.hpp/.cpp` — **2 additive lines of host API** needed by the cache:
  `EngramHost::plan_ids(...)` (pure-CPU planner accessor, no I/O / no state change) and
  `EngramBatchStats::bytes_read` (cumulative NVMe bytes, wired from existing `T0Stats.bytes_issued`).
  These files are not owned by lanes B-F; nothing existing changed semantics.
- `tests/test_ds41_verify_host_fast.cpp` — new `warm_gather_gate()` (fixture with production
  geometry: 2 layers 1/14, max_ngram 3, 12 heads → 24 cols, head_dim 256, 264 B rows, ~25k rows
  split two-region) + MRI marker checks for the new counters.

---

## 1. Root cause (measured on CPU replay of a warm prompt)

Live `[ds41-verify-mri]` burned `gather_ms = 1.67-8.20 ms/step` (M=5 in a 7.59-7.79 ms band) even
with the 8 GiB Engram row LRU reported at setup. Verdict per the four hypotheses:

| Hyp | Verdict | Evidence |
|---|---|---|
| (a) per-M slow path / sync copy of LRU hits | **CONFIRMED (primary)** | With zero flags `prefill_chunk` only arms the batched `EngramHost` reader when `host_fast || engram_async` (`core/vm_engine.cpp:21653`). Default verify therefore takes the **serial `begin()`/`rows()` fallback on the raw `EngramStreamer`**, which has **no host row LRU at all** and issues blocking O_DIRECT reads per token. The 8 GiB `RowLru` only exists inside the T0 batched path, which was never armed. Test repro of today's route: **0.59-0.73 ms/token, max 3.82-10.36 ms/token, repeat pass still slow** (`logs/test_ds41_verify_host_fast.log`, first `[warm-gather]` line). At M=5 that is 3-7+ ms/step deterministic serialization, exactly the 7.6 ms band. |
| (b) step-variant LRU key | **NOT the cause for identical repeats** | T0 LRU key is `(layer_slot << 32) | real_row`, independent of M/slot/position. On the batched path, identical repeated steps are 100% LRU hits (`lru_hits == unique_rows`, `windows=0`, `submits=0`, `no_io_batches=1`). |
| (c) rejected draft tokens evict/bypass LRU | **Contributing only for cold draft rows** | A rejected draft token plans different n-grams at that position → real LRU miss (read from NVMe); it does not evict warm rows under an 8 GiB budget. The bug was that default verify never used the batched LRU path even when every row was resident. |
| (d) async overlap off by default | **CONFIRMED (contributing)** | The helper-thread non-blocking submit (`T0Config::submit_on_thread`) exists only in the batched T0 path. The default serial path blocks the caller per token. Warm steps now show `engram_path=batch-t0-async`, `engram_async=1`; the pinned hit path is the non-blocking zero-I/O route. |

Secondary CPU cost fixed at the same time: even on the batched LRU path every warm step re-copied
LRU hits → `rows_buf` → `layer_buf`, re-decoded 24x256 fp32 values per (layer, token) into
`r.ds41_row_scratch`, and re-zeroed/allocated per-step scratch. The pinned step cache removes all
of that on a repeated step.

## 2. Fix

1. **Always use the batched single-submission T0 reader (+ host row LRU) for verify M>=2** under
   `VJ_DS41_VERIFY_ENGRAM_WARM=1` (`engram_batch_path`), independent of `HOST_FAST`/`ENGRAM_ASYNC`/
   template-cache flags. Staged per-layer cuts stay off in this mode.
2. **Step-keyed pinned decode cache** (`EngramWarmGather`, 4096-aligned host buffer, default 64 MiB):
   - key = `(M, pos, layers, n_cols, head_dim, row_bytes, planned row ids[layer*M*cols])`.
     The ids are produced by the same `HashPlanner` call `prefetch_batch()` uses (`plan_ids()`),
     so a changed n-gram history at the same position is a miss, never a stale hit.
   - hit: `rows()` returns the same pinned pointer from the first pass; the engine uploads from it
     in place — **0 NVMe reads, 0 row memcpy, 0 allocations** (verified: pointer equality +
     `engram_nvme_reads=0`, `engram_memcpy_bytes=0`, `engram_lru_hits=0`).
   - miss: `rows_batch()` decodes **straight into** the pinned step buffer (one write pass, no
     intermediate copy) and `finish_step()` publishes it (LRU-evicting past the byte budget).
3. **Draft-token prefetch hook** (`EngramWarmGather::prefetch_draft` /
   free `ds41_engram_prefetch_draft(EngramHost*, ids, M, pos, why)`): pinned steps are a no-op
   (no I/O); otherwise arms the one batched submission so it overlaps the DSpark window.
   Idempotent with `prefill_chunk`'s `prefetch_batch()` (it keeps the in-flight batch; test proves
   `batch_stats().steps` increments once). **Wiring for Lane F/integrator (cascade loop region,
   outside Lane A's file scope):** after drafting the verify slot ids and before `prefill_chunk`,
   while DSpark's ~2.7 ms GPU work is in flight, call
   `vegajet::vmengine::ds41_engram_prefetch_draft(ds41_en_.get(), draft_ids, M, pos0, nullptr);`
   (`draft_ids` = the same `toks[]` passed to `prefill_chunk`, `pos0` = verify start position;
   ignore the false return for over-limit M).
4. **8 GiB row-cache cap**: under the warm flag `ds41_verify_engram_lru_bytes()` reserves the pinned
   budget inside the 8 GiB joint cap (default: LRU 8 GiB − 64 MiB + pinned 64 MiB = **8.00 GiB**;
   `VJ_DS41_VERIFY_ENGRAM_LRU_MB` is clamped to 8 GiB). Test asserts `eff_lru + pin_budget <= 8 GiB`.

## 3. `[ds41-verify-mri]` per-step counters (requirement 1)

Appended to the existing MRI line (all old markers kept; `tests/test_ds41_verify_host_fast`
asserts their presence):
`engram_path=<none|serial-sync|batch-streamer-sync|batch-t0-async|pinned-hit> engram_async=<0|1>
engram_lru_hits= engram_lru_misses= engram_nvme_reads= engram_bytes_read=
engram_memcpy_bytes= engram_upload_bytes= engram_pinned_hit= engram_gather_cpu_ms=`
(`engram_route` keeps the pre-existing route string; warm adds `pinned-hit` / `warm-batch-t0`).

## 4. Gate table

Host-only lane: no kernel was created or modified, so VGPR / LDS / `.text` / spills / SYSTEM-fence
/ spin-loop / reuse=1 gates are **N/A** (no `.hsaco` in `hsaco/`, `ops/kernels/hsaco_gates.txt`
and `CMakeLists.txt` untouched — **no lines need applying**).

| Gate | Result | Evidence |
|---|---|---|
| ≤ 40 VGPR / ≤ 12 KB LDS / ≤ 16 KB .text / 0 spills / 0 fences / 0 spin / reuse=1 | N/A — no gfx906 kernel added or changed | `hsaco/README.md` |
| Second pass of identical step sequence: **0 NVMe reads** | **PASS** M=3,4,5,6,12 | `logs/test_ds41_verify_host_fast.log`: pass2 `reads=0 memcpy=0 lru_hits=0` all M; `pinned_hits = steps` |
| Second pass: **0 row memcpy** | **PASS** M=3,4,5,6,12 | pass2 `memcpy=0`; upload source pointer == pass1 pinned pointer |
| Gather CPU time **≤ 0.15 ms** at M=3..6 and M=12 | **PASS** | pass2 max step CPU 0.0015/0.0019/0.0025/0.0028/0.0096 ms (M=3/4/5/6/12); worst per-step wall 0.012 ms incl. clock calls |
| Uploaded bytes **100% byte-identical** | **PASS** | pass1 + pass2 per (layer, token) `memcmp` vs today's serial `begin()/rows()` reference; draft-hook step byte-exact too |
| LRU budget **≤ 8 GiB** | **PASS** | `eff_lru (8 GiB − 64 MiB) + pin (64 MiB) <= 8 GiB` asserted; `pinned_bytes <= pin_budget` asserted |
| No new allocation on the warm hit path | **PASS (by construction)** | hit path: `plan_ids` uses existing `plan_scratch` capacity, hash lookup is `unordered_map::find`, full `memcmp` over entry ids, no vector/string/entry creation; staging `live_` is released |
| 0 atomic-ticket spin loops / no new CMake or gate-manifest edits | **PASS** | host-only; standalone executable, no KFD/GPU access |
| Protected Raw M=1 (383-launch RawReplay) untouched | **PASS** | `logs/test_ds41_raw_sol_v2_cpu.log` (383 launches OK), `logs/test_ds41_raw_fast_replay_cpu.log` (reuse=1, BAR0-only fences OK); new path gated `M>=2` + flag default off |
| Regressions in existing CPU tests | **PASS** | `test_ds41_verify_host_fast` (incl. `ds41_verify_template_replay_test` MRI markers), `test_vj_ds41_engram`, `test_caching_trifecta_cpu`, `test_ds41_verify_host_zero`, `test_ds41_verify_zero_host_cpu`, `test_ds41_engram_async_split_cpu` all rc=0 (`logs/`) |

## 5. CPU test log excerpts (`logs/test_ds41_verify_host_fast.log`)

```
[warm-gather] legacy serial route (today zero-flag default): 64 tokens 37.944 ms total,
              0.5929 ms/token max=3.8240 ms; repeat 8 tokens 3.721 ms (no LRU on the streamer route)
[warm-gather] M= 3 pass1: steps=4 lru_hits=12 misses=564 reads=1079 bytes=2527232 memcpy=589824
              cpu=106.4870 ms | pass2: pinned_hits=4 reads=0 memcpy=0 lru_hits=0
              max_step=0.0015 ms total=0.0733 ms path=pinned-hit async=1
[warm-gather] M= 4 pass1: steps=4 lru_hits=600 misses=168 reads=308 bytes=734720 memcpy=786432
              cpu=2.1537 ms | pass2: pinned_hits=4 reads=0 memcpy=0 lru_hits=0
              max_step=0.0019 ms total=0.0821 ms path=pinned-hit async=1
[warm-gather] M= 5 pass1: steps=4 lru_hits=804 misses=156 reads=310 bytes=717824 memcpy=983040
              cpu=3.9057 ms | pass2: pinned_hits=4 reads=0 memcpy=0 lru_hits=0
              max_step=0.0025 ms total=0.1286 ms path=pinned-hit async=1
[warm-gather] M= 6 pass1: steps=4 lru_hits=996 misses=156 reads=297 bytes=711168 memcpy=1179648
              cpu=2.4221 ms | pass2: pinned_hits=4 reads=0 memcpy=0 lru_hits=0
              max_step=0.0028 ms total=0.1711 ms path=pinned-hit async=1
[warm-gather] M=12 pass1: steps=3 lru_hits=1308 misses=360 reads=579 bytes=1479168 memcpy=1769472
              cpu=5.6370 ms | pass2: pinned_hits=3 reads=0 memcpy=0 lru_hits=0
              max_step=0.0096 ms total=0.3662 ms path=pinned-hit async=1
[warm-gather] draft hook: pinned-skip=1 cold-armed=1 adopt-no-resubmit=1 M=6 bytes-exact
```
(M=3 pass1 `cpu=106 ms` is cold first-touch NVMe on the fresh fixture; pass1 is not gated.
`M=12` pass1 uses 3 steps of 12; all pass2 max steps are ≤ 0.01 ms, gate is 0.15 ms.)

MRI print check (flag off, existing replay):
```
[ds41-verify-mri] pos=138 M=6 ... engram=none gather_ms=0.000000 ...
  engram_path=none engram_async=0 engram_lru_hits=0 engram_lru_misses=0 engram_nvme_reads=0
  engram_bytes_read=0 engram_memcpy_bytes=0 engram_upload_bytes=0 engram_pinned_hit=0
  engram_gather_cpu_ms=0.000000
```

## 6. Dispatch delta and predicted ms

- **GPU dispatch delta: 0.** No launch added, removed, or changed (host-only); verify replay lines
  are unchanged (`M=4 1252`, `M=6 1656` dispatches in the captured log). Raw M=1 383-launch plan
  asserted unchanged by `test_ds41_raw_sol_v2_cpu`.
- **Predicted saving (live, `VJ_DS41_VERIFY_ENGRAM_WARM=1`)**: warm repeated verify steps move
  from serial per-token blocking reads (`gather_ms = 1.67-8.20`, M=5 7.59-7.79) to the pinned
  zero-copy hit: `gather_ms ≈ 0.005-0.02 ms` (test max step 0.0015-0.0096 ms CPU + existing MRI
  timing overhead; upload stays separate in `upload_ms`). **Predicted delta: −1.65 to −8.20
  ms/step across M=3..6 and M=12**, matching the lane's expected −2.2 to −8.2 ms/step; on the
  MTP_FINISH_PLAN §1 cost model this drives the `gather` term of `ver(M)` to ~0.
- Novel/cold draft steps also lose the per-token serialization: one batched T0 submission on the
  helper thread (SQE stream) instead of M blocking `begin()`/`rows()` waits; and with the draft
  prefetch hook wired in the DSpark window the submit is issued before verify starts.
- **Live A/B check (integrator):** warm repeat MRI should show `engram_path=pinned-hit`,
  `engram_async=1`, `engram_pinned_hit=1`, `engram_nvme_reads=0`, `engram_memcpy_bytes=0`,
  `gather_ms <= 0.2`; cold first-pass steps show `engram_path=warm-batch-t0` (or `batch-t0-async`)
  with `engram_lru_hits`/`engram_nvme_reads` accounting. Kill-switch: unset the flag (default).

## 7. Test commands (offline `/tmp/w84_laneA_build`, CPU build only)

```
cmake -S repo -B cmake-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
ninja -C cmake-build test_ds41_verify_host_fast test_vj_ds41_engram test_caching_trifecta_cpu \
      test_ds41_verify_host_zero test_ds41_verify_zero_host_cpu \
      test_ds41_engram_async_split_cpu test_ds41_raw_fast_replay_cpu test_ds41_raw_sol_v2_cpu
```
All targets built and ran rc=0; no `/dev/kfd`, `gpuq`, or edits to the repo were made.
