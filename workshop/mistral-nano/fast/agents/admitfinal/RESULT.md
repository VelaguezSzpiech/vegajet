# Independent Pre-Install Audit (`admitfinal`)

## Scope Reviewed
- `/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/m5n_lane_sched.hpp`
- `/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/m5n_fast_lease.hpp`
- `/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/vj_m5n_engine.cpp`
- `/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/m5n_arena.hpp`
- `/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/m5n_resident.hpp`
- `/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/nano-fast`
- `/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/nano.py`
- `/srv/dev/projects/m5n-fast/tools/m5n/m5n_retained.inc`

(Also inspected `m5n_fast_checkpoint.inc` and `m5n_wide_sched.hpp` in `B/integration/tools/m5n/` and `m5n_pages.hpp`, `m5n_serve.hpp`, `m5n_spec_engine.inc`, `m5n_cache_engine.inc`, `m5n_fast_policy.hpp` in `P/tools/m5n/` to verify call-site invariants.)

## Audit Findings by Requirement

1. **Live Fast-only lease accounting (`m5n_lane_sched.hpp`, `m5n_fast_lease.hpp`, `vj_m5n_engine.cpp`):**
   - `LanePool::fill()` (`m5n_lane_sched.hpp:138-167`) checks `be.live_lease()` (`in && e.lease.end_ms`, `vj_m5n_engine.cpp:4110`) under `#ifdef M5N_FAST_ARENA`. When active, it admits at most one queued request per round, sets `cursor = best; break;`, and immediately executes that lane's first `prefill_slice()` in the same round.
   - Only the admitted lane updates `e.lease.usage.at(lane)` (`vj_m5n_engine.cpp:4170`); waiting requests in `reqs` beyond `queued` acquire no reservation. On refusal (`first == -2`), `LanePool::fill()` resets `l = Lane{}` and continues scanning so an already-prompting lane still receives its slice, while `Backend::prefill()` clears `e.lease.usage.at(lane) = {}` (`vj_m5n_engine.cpp:4166`).
   - During decode and on completion (`eos` or `left(l) <= 0`), `LanePool::finish()` calls `be.progress(l.r.lane, l.r.eos ? 0 : std::max(0, left(l)))` (`m5n_lane_sched.hpp:84-85`, `vj_m5n_engine.cpp:4111-4113`), updating `lease.usage[lane]` to `{0, left}` and clearing it to `{0, 0}` on finish.
   - `FastLease::estimate()` (`m5n_fast_lease.hpp:40-52`) validates bounds (`lane < 4`, `cached <= prompt`, `output > 0`, `prompt + output <= 1048576`), serializes unread prompt tokens across `usage`, takes the max output length, and includes the 15000 ms drain allowance against `end_ms - stamp`.

2. **Shorter fork protecting double-width idle resident where space permits (`m5n_arena.hpp`, `vj_m5n_engine.cpp`, `m5n_retained.inc`):**
   - `Backend::affinity()` (`vj_m5n_engine.cpp:4095-4104`) passes `e.affinity(lane, reqs[i].ids)` through `vm::arena::affinity(score, lane, count, e.resident[lane^1].tokens.size())` (`m5n_arena.hpp:18-20`).
   - When `slot ^ 1` holds an idle resident checkpoint whose footprint overlaps `[base(slot), base(slot) + count)` (e.g. a 1047552-token double-width resident in slot 0 checked against a 250K fork on slot 1), `arena::affinity()` returns `0`, whereas an independent pair (`{2, 3}`) returns `score + 1` (`>= (1ull << 62) + 1` when idle/empty, or `>= (1ull << 63) + 1` on a prefix hit), preserving the double-width idle resident whenever another slot pair can serve the request.

3. **No running chat overwritten (`m5n_arena.hpp`, `m5n_lane_sched.hpp`, `vj_m5n_engine.cpp`, `nano.py`):**
   - `LanePool::fill()` only considers lanes where `!at[i].busy && !at[i].prompting`, and filters candidates with `arena::available(at, reqs, i, queued)` (`m5n_arena.hpp:21-30`), which checks both `fits(slot, length(index))` and `!overlaps(slot, length(index), j, length(at[j].req))` against every `busy` or `prompting` lane `j`.
   - `Backend::prefill()` (`vj_m5n_engine.cpp:4135, 4148-4157`) re-checks `vm::arena::fits(lane, count)` and only clears idle `resident[lane^1]` metadata if `overlaps(lane, count, lane^1, neighbour.size())` holds (`count = e.cached` when `first == -2`).
   - `nano.py` `fast_admit()` (`nano.py:97-107`) mirrors the slot-count and half-arena occupancy limits (`FAST_LIMITS` and `sum(1 + (n > 524288) for n in positions) <= 4`) and cleans up `self.active` on error, refusal, write failure, or EOF.

4. **Short lease refusal before spill (`vj_m5n_engine.cpp`, `m5n_resident.hpp`, `m5n_retained.inc`):**
   - Before calling `exchange_resting(ids)` (`vj_m5n_engine.cpp:3766-3789`), when `offset && request_output && lease.end_ms` and a zero-cache estimate fails, `Engine::prefill()` computes an upper bound `possible` across `snapshot.root`, `session_disk.cached_rows(ids)` (`m5n_resident.hpp:185-191`), `common`, non-approximate `resident[j]`, and `resting`, then checks `lease.estimate(lane, uint32_t(ids.size()), possible, request_output, vm::FastLease::now())`.
   - Impossible requests return `-2` before `exchange_resting(ids)`, preventing `resting` eviction, host capture, and `session_disk.spill()`. If `possible` suffices initially but actual restore yields fewer cached rows, the post-restore `lease.estimate(..., cached, ...)` (`vj_m5n_engine.cpp:3792-3798`) still refuses with `-2` before prefilling any token.

5. **Preload `1047552->249984` (`nano-fast`, `vj_m5n_engine.cpp`, `m5n_fast_checkpoint.inc`):**
   - `nano-fast` (`nano-fast:14-19, 39-41`) validates `--preload {8192|249984|1047552}` and sets `M5N_FAST_FIXTURE` and `M5N_FAST_STOP=$3`, along with `NANO_LEASE_END_MS`, `M5N_SESSION_DIR`, `M5N_STACKED=1`, and `M5N_FAST_READ=1`.
   - `vj_m5n_engine.cpp:4765-4773` calls `e.fixture(root, target, create, visit)` (`m5n_fast_checkpoint.inc:53-91`) and captures `e.snapshot.root = e.capture(e.resident[0])` at `end == 249984` when `!create && target > 249984`.
   - Subsequent 1047552+ continuations hit `resident[0]` on lane 0, while shorter forks (>249984 and <=524288) route to lanes 2/3, restore the 249984-row exact ancestor from `snapshot.root`, and leave lane 0's 1047552-token preload intact.

## Verification Executed (CPU / Offline, Staged Includes First)
All C++ builds ran via `bash "$B/verified-build"` (`PROTECTED.sha256` 1737/1737 verified on every build) with `-I"$B/integration" -I"$B/integration/tools/m5n"` ahead of `-I"$P" -I"$P/tools/m5n"`:

- **Staged engine compilation (Q8 and Turbo):**
  - `admitfinal-engine-q8` (`vj_m5n_engine.cpp` with `-DM5N_FAST_ARENA -DM5N_PACKED -DM5N_LONG_SWARM -DM5N_TEN -DM5N_WIDE30 -DM5N_RADIX -DM5N_LOAD_SSE2 -DM5N_WAVE_SPLIT -DM5N_FUSED_ROWS -DM5N_STACKED_SELECT -DM5N_PACKED_SCORE -DM5N_SCORE_COARSE=2 -DM5N_SCORE_FINE=1 -DM5N_FULL_CHUNK -mssse3`): `rc=0`.
  - `admitfinal-engine-turbo` (same flags plus `-DM5N_INT8_ROWS`): `rc=0`.
- **Existing staged & project CPU tests:**
  - `B/integration/tests/test_m5n_fast_lease.cpp` (`-DM5N_FAST_ARENA`): `rc=0`, passed (`PASS FIFO lease accounting...`, `PASS 250K fork preserves 1M preload`, `PASS cold, hot, deadline, concurrent backlog, invalid leases`). Log: [existing_tests.log](file:///srv/dev-bulk/builds/m5n/fast/agents/admitfinal/existing_tests.log). *(Note: `test_m5n_fast_lease.cpp` without `-DM5N_FAST_ARENA` fails to compile due to `using vegajet::m5n::FastLease;` inside `#ifdef M5N_FAST_ARENA` in the test file itself; `test_m5n_interleave.cpp` requires `-I"$P/tools/m5n"` for `m5n_wide_sched.hpp`'s relative `#include "m5n_fast_policy.hpp"`.)*
  - `B/integration/tests/test_m5n_fast_checkpoint.cpp`: `rc=0`, passed (`PASS CPU segmented KV and whole recurrent and draft state...`).
  - `P/tests/test_m5n_arena.cpp`: `rc=0`, passed (`PASS arena 2x1M, 4x512K...`).
  - `B/integration/tests/test_m5n_nano.py`: passed (`nano: PASS`, `exact pipe prefix: PASS`, `four-chat admission and model discovery: PASS`, `invalid assistant history rejected: PASS`, simultaneous 2x1M / 4x262144 / retry / EOF cleanup PASS).
  - `P/tests/test_m5n_interleave.cpp`, `P/tests/test_m5n_session_disk.cpp`, `P/tests/test_m5n_wide_sched.cpp`: all `rc=0` and passed ([p_tests.log](file:///srv/dev-bulk/builds/m5n/fast/agents/admitfinal/p_tests.log)).
  - `P/tests/test_m5n_retained.cpp`: `rc=0`, passed with generated 65536-entry `tmp/freq64.ids` ([audit_tests.log](file:///srv/dev-bulk/builds/m5n/fast/agents/admitfinal/audit_tests.log)).
- **New targeted CPU audit harness:**
  - [test_admitfinal_cpu.cpp](file:///srv/dev-bulk/builds/m5n/fast/agents/admitfinal/test_admitfinal_cpu.cpp) (`admitfinal-cpu`, `rc=0`): exercises `LanePool` + `FastLease` + `arena` + `m5n_retained.inc` + `SessionDisk` + `m5n_fast_checkpoint.inc` together on CPU:
    - Serialized FIFO first slice with wrapped cursor, admission-only demand accounting, refusal clearing `lease.usage` and continuing to prompting lane without blocking, and `progress()` clearing `lease.usage` on completion.
    - Double-width active chat protection (`no running chat overwritten`).
    - Pre-restore lease refusal before `exchange_resting` / `SessionDisk::spill` (with `SessionDisk` open and enabled, zero disk spills, idle resident untouched).
    - Full `1047552->249984` fixture preload, shorter 250K fork routed to lane 2 restoring 249984 from `snapshot.root` while preserving lane 0's 1047552 preload, and subsequent 1047584 continuation hitting lane 0 with 1047552 cached.
  - Syntax checks: `bash -n "$B/integration/tools/m5n/nano-fast"` and `python3 -B -m py_compile "$B/integration/tools/m5n/nano.py"` exited 0.
  - Full log: [audit_tests.log](file:///srv/dev-bulk/builds/m5n/fast/agents/admitfinal/audit_tests.log).

Zero P0 or P1 defects found.

VERDICT: PASS
