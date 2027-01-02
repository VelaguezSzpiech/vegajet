# Wave 3 Pre-Install Safety Audit (`fast` / `fast-turbo` Lease, Intake, Arena & Preload)

**Scope:** Wave 3 staged files under `B/integration/tools/m5n/` (`vj_m5n_engine.cpp`, `m5n_fast_lease.hpp`, `m5n_fast_checkpoint.inc`, `m5n_lane_sched.hpp`, `m5n_wide_sched.hpp`, `nano.py`, `nano-fast`) and unstaged includes under `P/tools/m5n/` (`m5n_arena.hpp`, `m5n_retained.inc`, `m5n_resident.hpp`, `m5n_pages.hpp`, `m5n_fast_policy.hpp`, `m5n_fast_planner.inc`, `m5n_fast_burst.inc`, `m5n_serve.hpp`). Strictly offline CPU audit (`VJ_ALLOW_GPU=0`); no prior reviews read.

---

## Prioritized Findings

### P0: None
No P0 issues found in admission limits (`1x1M`, `2x1M`, `4x250K`, `3x512K`, `4x512K` refusal), active-user non-shrinking/non-eviction invariants (`nano.py:89-99`, `m5n_arena.hpp:16-24`), wide-verify/suffix boundaries at 1M (`m5n_wide_sched.hpp`, `m5n_fast_policy.hpp:44`, `m5n_suffix.hpp:20-27`), or `fast` / `fast-turbo` CLI/ABI wiring (`nano-fast:7-47`, `nano.py:102-109, 482-484`).

---

### P1-1: Unstarted prompting lanes and queued requests are omitted from `FastLease` queue accounting
- **Locations:**
  - `B/integration/tools/m5n/m5n_lane_sched.hpp:113-159` (`LanePool::fill`)
  - `B/integration/tools/m5n/vj_m5n_engine.cpp:3735-3742` (`Engine::prefill`), `4024` (`Backend::more`), `4050-4106` (`Backend::prefill_slice` / `Backend::prefill`)
  - `B/integration/tools/m5n/m5n_fast_lease.hpp:34-52` (`FastLease::usage`, `FastLease::estimate`)
- **Issue:**
  `Backend::more()` (`vj_m5n_engine.cpp:4024`) drains arriving requests into `reqs`, and `LanePool::fill()` (`m5n_lane_sched.hpp:113-137`) assigns all eligible arrivals to `at[0..3]` with `l.prompting = true` and `l.pos = 0`. However, `if (sliced)` (`m5n_lane_sched.hpp:141-159`) runs `be.prefill_slice()` on **at most one** prompting lane per decode round (`break;` at line 158), and `e.lease.usage[lane]` is only populated at `vj_m5n_engine.cpp:4105` **after** that lane completes its first slice.
  Consequently, when lane `i` executes slice 0 and calls `lease.estimate()` (`vj_m5n_engine.cpp:3736`), every other already-assigned `prompting` lane `j != i` with `pos == 0` — as well as any request waiting behind `queued` in `reqs[queued..]` — has `lease.usage[j] == {0, 0}`.
- **Concrete Reproduction (`REPRO1` in `audit_verify.log`):**
  With `left_ms = 800000` (800 s remaining on lease) and 4 concurrent `250K` requests (`4x250K`, `max_new = 4096`; total required `(4*250000)/720 + 4096/60 + 15 = 1473 s > 800 s`):
  - Round 1 (lane 0): `lease.usage[1..3]` are `{0, 0}`; `estimate.total_ms = 430490 <= 800000` -> **admitted** and begins reading.
  - Round 2 (lane 1): `lease.usage[2..3]` are `{0, 0}`; `estimate.total_ms = 777667 <= 800000` -> **admitted** and begins reading.
  - Rounds 3–4 (lanes 2–3): refused (`1124845 > 800000`, `1124756 > 800000`) only after lanes 0–1 already started prefilling and held slots for prior rounds without accounting for queued demand.
  - In addition, if a later request sits in `reqs[queued..]` (e.g. blocked behind `2x1M` or >4 requests on raw `--serve`), `FastLease` has no queue slot for it at all.
- **Minimal Fix:**
  Account for all unstarted `at[j].prompting` (`pos == 0`) lanes (and any queued `reqs[queued..]`) during `FastLease::estimate()` / admission in FIFO order: either seed `lease.usage[best]` when `LanePool::fill()` assigns a lane (e.g., via a `be.reserve_lease(best, req_idx)` hook using `ids.size()` minus known resident/snapshot match, or running slice-0 lease admission immediately upon `LanePool::fill()` assignment before committing any prefill slice), and include remaining `reqs[queued..]` demand when `reqs` holds queued entries.

---

### P1-2: `--preload 1047552` + shorter-ancestor (`249984`) re-fork selects lane 1 and wipes the 1M preload on lane 0
- **Locations:**
  - `B/integration/tools/m5n/nano-fast:12-18, 36-40` (`--preload 1047552` -> `M5N_FAST_STOP=1047552`)
  - `B/integration/tools/m5n/vj_m5n_engine.cpp:4700-4710` (`e.fixture` + `e.snapshot.root` at `249984`), `4084-4092` (`overlaps` clearing `resident[lane^1]`)
  - `B/integration/tools/m5n/m5n_fast_checkpoint.inc:53-91` (`fixture()` populates `resident[0]` with `1047552` tokens)
  - `P/tools/m5n/m5n_retained.inc:99-108` (`Engine::affinity`)
  - `B/integration/tools/m5n/m5n_lane_sched.hpp:113-130` (`LanePool::fill` strict `hit > score` tie-break)
- **Issue:**
  After `nano-fast --preload 1047552`, `e.fixture()` restores `1,047,552` tokens into lane 0 (`resident[0].tokens.size() == 1047552`, spanning physical slots `0` and `1` = rows `0..1,047,551`) and saves the `249,984`-token shorter ancestor in `e.snapshot.root`, while lanes `1..3` are empty.
  When a shorter-ancestor re-fork arrives (`249,984 < ids.size() <= 524,288`, diverging at `249,984`):
  1. `resident[0].match(ids)` (`m5n_resident.hpp:26-29`) returns `0` because `ids.size() <= 1,047,552`.
  2. `Engine::affinity()` (`m5n_retained.inc:99-108`) returns `1ull << 61` for lane 0 and `1ull << 62` for all three empty lanes `1, 2, 3`, ignoring that lane `1` (`lane^1 == 0`) overlaps `resident[0]` (`1,047,552 > 524,288`).
  3. `LanePool::fill()` (`m5n_lane_sched.hpp:126`) picks the first max-score lane: **`best = 1` (lane 1)**.
  4. `Backend::prefill()` (`vj_m5n_engine.cpp:4084-4092`) detects `arena::overlaps(1, count, 0, 1047552)` and calls `resident[0].tokens.clear()`, **destroying the `1,047,552`-token preload without parking it to `resting` or `session_disk`**, even though lanes `2` and `3` (`1,048,576..2,097,151`) were completely idle.
  5. Subsequent `1M` requests matching `1,047,552` fall back to `snapshot.root` (`249,984`) and must cold-read `797,568+` tokens (~18.5 min at `720 tok/s`), triggering `FastLease` refusal within a 30-min `gpuq` lease.
- **Concrete Reproduction (`REPRO2` in `audit_verify.log`):**
  With `resident[0]` holding `1,047,552` tokens and `snapshot.root` holding `249,984` tokens, a `250,050`-token request (`max_new = 100`) sharing the `249,984`-token ancestor gets assigned `chosen_lane=1`, triggers `wiped_lane0=1` (`arena::overlaps(1, 250150, 0, 1047552) == true`), clears `resident[0]`, and drops subsequent `1M` match from `1,047,552` to `249,984` (`797,568` preloaded tokens lost).
- **Minimal Fix:**
  In `Engine::affinity(uint32_t l, const std::vector<int>& ids)` (`m5n_retained.inc:99-108`), when `M5N_FAST_ARENA` is enabled and `resident[l]` does not match `ids`, penalize odd lanes `(l & 1)` whose idle neighbour `resident[l ^ 1].tokens.size() > vm::arena::stride` (e.g., return `< (1ull << 62)` or `(1ull << 61)`), so completely non-overlapping empty lanes (`2`, `3`) are selected before evicting a long resident checkpoint on `0` (or `2` -> `3`). Additionally, park `resident[lane ^ 1]` via `capture` before clearing when `overlaps` fires on an unanchored/unspilled preload.

---

### P2-1: `exchange_resting()` evicts resident/resting state and restores `2.8 GiB` before `FastLease` refusal
- **Locations:** `B/integration/tools/m5n/vj_m5n_engine.cpp:3731-3742` (`Engine::prefill`)
- **Issue:**
  On slice 0, `exchange_resting(ids)` (`line 3732`) runs **before** `lease.estimate(...)` (`lines 3735-3741`). If a request is refused by the lease (`!estimate.fits()` -> `return -2`), `exchange_resting(ids)` has already popped/pushed `resting`, spawned an async `session_disk.spill` + multi-GB GPU-to-host copy of the evicted lane state, and restored up to `249,984` rows (`~2.8 GiB`) from `snapshot.root` / `resting` / `session_disk` into the lane's GPU KV cache.
- **Minimal Fix:**
  Perform a non-mutating upper-bound/read-only prefix-match lookup to evaluate `lease.estimate()` before mutating `resting`, `resident[lane]`, and GPU memory when the request will be refused (`!estimate.fits()`).

---

## Scenario Matrix Checked (CPU & Code Inspection)

| Check | Result | Notes / Evidence |
|---|---|---|
| Both profiles (`fast`, `fast-turbo`) | Checked | `nano.py:102-109`, `nano-fast:7-11`; `fastlease-q8` & `fastlease-turbo` compiled cleanly |
| `1x1M`, `2x1M`, `4x250K`, `3x512K` | Checked | `fast_admit` + `arena::available` + `run_lanes_wide` (`max_k=7`, `1,048,576` cap) pass |
| `4x512K` refusal & no-shrink/evict | Checked | 4th `512K` request rejected (`FAST_LIMITS["4"]=262144`, HTTP 400); active 3 chats untouched |
| Overlapping requests & lease accounting | **P1-1** | `REPRO1`: unstarted `at[j].prompting` (`pos=0`) and `reqs[queued..]` omitted from `FastLease::estimate()` |
| Resident growth | Checked | `reqs[i].ids` freed on finish/refusal (`vj_m5n_engine.cpp:4102, 4240`); `resting` bounded to 2 + `session_ram_room` when `session_disk` enabled |
| Refusals (`FastLease` / `fast_admit`) | **P2-1** | `nano.py` pops `active`/`wait` cleanly; `vj_m5n_engine.cpp:3732` mutates `resident`/`resting` before `-2` |
| `--preload 1047552` & shorter-ancestor re-fork | **P1-2** | `REPRO2`: shorter-ancestor re-fork picks lane 1 over lanes 2/3 and clears `resident[0]` (`1,047,552` -> `249,984`) |

---

## Files & Verification

- **Deliverable:** `/srv/dev-bulk/builds/m5n/fast/agents/fastlease/RESULT.md`
- **Verification log (outside `tmp/`):** `/srv/dev-bulk/builds/m5n/fast/agents/fastlease/audit_verify.log`
- **Temporary test sources (under `tmp/`):**
  - `/srv/dev-bulk/builds/m5n/fast/agents/fastlease/tmp/test_fastlease.cpp`
  - `/srv/dev-bulk/builds/m5n/fast/agents/fastlease/tmp/test_nano_fast.py`
- **Commands executed (all via `bash "$B/verified-build"`, `PROTECTED.sha256` `1737/1737` verified):**
  1. `fastlease-q8` (`clang++ -std=c++20 -DM5N_LONG_SWARM -DM5N_TEN -DM5N_WIDE30 -DM5N_PACKED -DM5N_FAST_ARENA`) -> `rc=0`, `PASS check_arena_configs`, `PASS check_wide_sched_1m_and_4lanes`, `REPRO1`, `REPRO2`.
  2. `fastlease-turbo` (same + `-DM5N_FUSED_ROWS -DM5N_INT8_ROWS`) -> `rc=0`, `PASS check_arena_configs`, `PASS check_wide_sched_1m_and_4lanes`, `REPRO1`, `REPRO2`.
  3. `fastlease-py` (`python3 -B test_nano_fast.py`) -> `rc=0`, `PASS test_profiles`, `PASS test_admission_and_no_shrink_evict`, `PASS test_nano_fast_script`.

VERDICT: FAIL
