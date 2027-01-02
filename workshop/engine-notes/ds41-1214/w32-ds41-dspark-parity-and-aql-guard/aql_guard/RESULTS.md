# 2,048-packet AQL ring safety guard — VegaJet KFD runtime

Deliverable for Ledger D2 (2026-12-14). CPU-only work: no GPU was executed, `/dev/kfd` was never opened, no
amdgpu/rocm tool was run. The read-only w24 tree was copied into this directory before anything was touched.

| item | value |
|---|---|
| work dir | `/srv/dev-bulk/builds/vj-ds41-1214/w32-ds41-dspark-parity-and-aql-guard/aql_guard/` |
| source tree (read-only, copied) | `/srv/dev-bulk/builds/vj-ds41-1214/w24-wire-ds41-gpu-ops/src` |
| patch | `kfd_aql_ring_guard.patch` — 259 lines, 4 files, **+208 / −0** (nothing removed, nothing reformatted) |
| unit test | `test_aql_ring_guard.cpp` — 56,062 checks, **0 failures**, exit 0 |
| captured output | `TESTOUTPUT.txt` (verbatim stdout + compile/apply/compile-check transcript) |

## 1. What the guard does

`Device::enqueue_kernel()` writes packet `idx` into `slot = idx % q.ring_packets` and advances
`q.next_write_idx` immediately (pristine `core/kfd_runtime.cpp:2540-2541`), publishing nothing until
`submit_batch()` / `ring_doorbell()` reaches `aql_publish_packets()`. A chunk that stages more than
`ring_packets` packets before any publish therefore rewrites a slot whose previous occupant the command
processor has never seen: the ring wraps silently, the CP dispatches a truncated batch, and the PC freezes
(D2: HY4 M=64 emitted 3,300 packets, 2,624 of them MoeIq; M=6 also froze the PC).

`AqlRingGuard` (`core/kfd_aql_ring_guard.h`, new, dependency-free C++17: `<cstdint>` only, no KFD, no torch,
no I/O, no allocation) counts the packets a queue has staged since its last publish and refuses to let the
producer pass `capacity - reserve` = **2048 − 64 = 1984**. With defaults it returns `Allow` until the window
holds 1984 packets; the next packet gets `FlushAndWait` (default mode) or `Reject` (error mode).

Compile-time invariant (`static_assert` in the header, on the defaults, and re-checked for runtime capacities
by `AqlRingGuard::valid()`): `capacity >= 512`, `reserve >= 32`, `reserve <= capacity / 4`,
`(capacity - reserve) % 8 == 0`.

Runtime policy, `VJ_AQL_RING_GUARD`, parsed once (a function-local `static`):

| value | behaviour |
|---|---|
| unset / `flush` (default) | publish the staged packets, wait for the CP to fetch them, continue |
| `error` | refuse the packet, `enqueue_kernel()` returns `false`, the ring is not touched |
| `off` | A/B only: the guard is still consulted so `trips` counts how often the bound was crossed, but its decision is ignored — the old wrap behaviour; nothing else can overflow the ring |

`VJ_AQL_RING_GUARD_VERBOSE=1` adds a line on every guard-triggered flush
(`... ring drained to %llu, window restarts empty`).

Diagnostic, printed unconditionally whenever the guard fires (FlushAndWait or Reject):

```
[vegajet::kfd] AQL RING GUARD: gpu=%zu pending=%u limit=%u capacity=%u reserve=%u remaining=%d action=%s forced_flushes=%llu
```

## 2. Where it hooks (line numbers are from the ORIGINAL pristine files)

| original site | change |
|---|---|
| `core/kfd_device.hpp:21-22` (include block) | `#include "core/kfd_aql_ring_guard.h"` |
| `core/kfd_device.hpp:276-277` (`kernarg_fence_end`, `forced_flushes`) | new member `AqlRingGuard ring_guard;` in `KfdAqlQueue` (one per queue) |
| `core/kfd_runtime.cpp:410-430` (`aql_wait_space`, closing brace at 430) | new helpers inserted after it: `aql_ring_guard_mode()`, `aql_ring_guard_verbose()`, `aql_ring_guard_report()`, `aql_guard_flush_and_drain()` |
| `core/kfd_runtime.cpp:1330` (`q.ring_packets = 2048u;`, inside `prepare_aql_queue`) | `q.ring_guard.retune(q.ring_packets);` — the bound follows the real ring size |
| `core/kfd_runtime.cpp:2537-2540` (`if (!aql_wait_space(q, 2u, ...))`, then `idx = q.next_write_idx++`) | guard consult + flush-and-drain loop **inserted before** `idx`/`slot` are computed; the `aql_wait_space(2u)` call is untouched and still runs after it |
| `core/kfd_aql.hpp:58-60` (tail of `aql_publish_packets`) | `q.ring_guard.reset_on_publish();` after the `write_ptr`/`doorbell` stores — a publish drains everything staged, so the window restarts empty |

The reset lives in `aql_publish_packets()` rather than in `kfd_runtime.cpp` because *every* publish path goes
through it (`submit_batch`, `ring_doorbell`, `aql_wait_space`'s ring-full publish, and `vm_aql.hpp`'s
`aql_submit_token`), so one line covers them all. That is why the patch touches four files instead of one.

Nothing was deleted or weakened. `aql_wait_space(q, 2u, 5 s)` at enqueue and `aql_wait_space(q, 1u, 5 s)` at
`submit_batch` are intact: the new guard is an *additional* bound on one un-flushed submission, not a
replacement for the existing bound against `read_ptr`.

## 3. The two invariants

1. **Window bound.** `pending <= limit == capacity - reserve == 1984` at all times, i.e. one un-flushed window
   can never hold more than 1984 packets — 64 slots short of the ring, so a forced flush always has room.
2. **No un-published slot reuse.** Because a window is bounded by `capacity - reserve < capacity`, the two
   indices that share a slot (`idx` and `idx - capacity`) can never sit in the same un-flushed window: the
   earlier one was published (and the window drained) before the later one is written. The unit test counts
   every slot rewrite and asserts that the previous occupant was already published —
   `reuse_unpublished == 0` in every guarded case, measured across up to 3,905 legitimate slot reuses.

## 4. Measured breakpoints (mode=`flush`, ring 2048/64, limit 1984)

From `TESTOUTPUT.txt` §2–§3, all captured from the compiled binary:

| chunk | packets | trips | forced flushes | window left | slot reuse before publish |
|---|---|---|---|---|---|
| M=1 | 357 | 0 | 0 | 357 | 0 |
| M=3 | 1,071 | 0 | 0 | 1,071 | 0 |
| M=6 | 2,142 | 1 (at pending 1984) | 1 | 158 | 94, all after publish |
| M=64 (D2) | 3,300 | 1 (at pending 1984) | 1 | 1,316 | 1,252, all after publish |
| — | 3,968 | 1 | 1 | 1,984 | 1,920 |
| — | 3,969 | 2 | 2 | 1 | 1,921 |
| — | 5,953 | 3 | 3 | 1 | 3,905 |
| boundary | exactly 2,048 | 1 (at 1984) | 1 | 64 | 0 |
| boundary | exactly 1,985 | 1 (at 1984) | 1 | 1 | 0 |
| boundary | exactly 1,984 | 0 | 0 | 1,984 | 0 |
| error mode | 2,142 | 1 | 0 | accepted 1,984, packet 1,985 refused, `next_write_idx` stays 1,984 | 0 |
| off mode | 2,142 | 158 (ignored) | 0 | — | **94 packets overwrote unfetched slots** (the D2 wrap) |
| 1024-packet ring | 1,200 | 1 (at 960) | 1 | 240 | 176, all after publish |

**Correction to the brief:** the task expected M=64 (3,300 packets) to "trip twice (or more)". With
`limit = 1984` it trips **exactly once** — one forced flush covers 1,984 packets, and 3,300 leaves only 1,316
for the second window. A second trip needs more than `2 × 1984 = 3,968` packets in a single chunk; the test
therefore asserts the measured value (1) for 3,300 and adds 3,968 / 3,969 / 5,953 cases to demonstrate
repeated tripping. Likewise the ledger's "M=6 emits ~2,142 (>2,048)" now trips at 1,984, 64 packets earlier
than the ring.

## 5. What already existed (no false novelty claims)

There is **no pre-existing per-window hard bound and nothing named "ring guard"** — `grep -rni
"ring_guard\|ring guard\|RING_GUARD"` over the pristine tree matches only an unrelated
`vm_lower_ds41.hpp:115 guards_config` field. But several pieces of partial protection already exist and the
patch builds on them rather than replacing them:

1. **`aql_wait_space()`** (`kfd_runtime.cpp:410`, declared `kfd_device.hpp:335-340`, called with `keep_free=2`
   at enqueue and `keep_free=1` at `submit_batch`). Pre-existing soft backpressure: bounds
   `(next_write_idx - read_ptr)` under `ring_packets - keep_free`, publishes the staged packets when the ring
   is under pressure, counts them in `KfdAqlQueue::forced_flushes` (also pre-existing, and the patch reuses
   that counter), and gives up after 5 s. Its limitation is structural: it can only free room *by publishing*,
   so it cannot bound a single un-flushed submission, and it measures against a `read_ptr` that cannot advance
   for packets that were never published or that depend on later packets of the same chunk.
2. **`q.kernarg_slot >= 2048u` refusal** (`kfd_runtime.cpp:2481`) with the diagnostic
   `rank %zu exhausted %u kernarg slots`. A pre-existing hard refusal at the ring size — but it counts kernarg
   ring slots, fires on the 2,049th dispatch (i.e. *after* the AQL ring has already wrapped at packet 2,048),
   and neither flushes nor waits.
3. **`aql_submit_token()`** (`core/vm_aql.hpp:85`) already refuses a whole token that does not fit
   (`"ring has no room for the whole token"`). Pre-existing reject-style prior art, but only on the VM enqueue
   path — not on `Device::enqueue_kernel` — and with no flush-and-wait mode.
4. **Caller-side chunking**: `models/ornith/ornith_gpu.cpp:6256-6257` feeds KV catch-up in ≤64-token batches
   (16 dispatches/token ⇒ 1,024 ≪ 2,048) and `:4297` retires peer work "before long row loops can fill the
   2048-slot kernarg ring". Mitigation by convention, not enforcement.
5. **Pre-existing tests**: `tests/test_aql_ring_deadlock.cpp` (mock CP that consumes only published packets;
   exercises `aql_wait_space`'s ring-full publish) and `tests/vj107_aql_soak.cpp:37` (2,047 dispatches /
   2,048-packet edge). Both still compile cleanly against the patched tree.
6. `kfd_runtime.cpp:1381` pre-initialises every ring header to `kPacketTypeInvalid` and `kfd_aql.hpp:13`
   publishes the header last — ordering hygiene, not a bound.

New in this patch: the guard object and header, the per-window bound, the flush-and-drain wait, the
`VJ_AQL_RING_GUARD` / `VJ_AQL_RING_GUARD_VERBOSE` variables, the `AQL RING GUARD:` diagnostic format, and the
`ring_guard` member.

## 6. How to apply

```sh
# from a copy of the w24 src root (the tree the patch was generated against)
cd /path/to/copy-of/w24-wire-ds41-gpu-ops/src
patch -p1 --dry-run < /srv/dev-bulk/builds/vj-ds41-1214/w32-ds41-dspark-parity-and-aql-guard/aql_guard/kfd_aql_ring_guard.patch
patch -p1          < /srv/dev-bulk/builds/vj-ds41-1214/w32-ds41-dspark-parity-and-aql-guard/aql_guard/kfd_aql_ring_guard.patch
```

Build and run the unit test (works on any machine with g++ ≥ 8, no device, no ROCm):

```sh
AQL=/srv/dev-bulk/builds/vj-ds41-1214/w32-ds41-dspark-parity-and-aql-guard/aql_guard
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -I <patched src root> "$AQL/test_aql_ring_guard.cpp" -o /tmp/test_aql_ring_guard
/tmp/test_aql_ring_guard          # 56,062 checks, 0 failures
```

## 7. Verification actually performed (nothing here is claimed without having run it)

* `patch -p1 --dry-run` against a fresh copy of the pristine w24 src: **clean, exit 0** (4 files). Then applied
  for real to two separate fresh copies; both results are byte-identical to each other and to the hand-edited
  tree (`diff -r`, no differences).
* `g++ -std=c++17 -O2 -c -Wall -Wextra -Wpedantic -I. core/kfd_runtime.cpp` **with** the GPU branch compiled
  (no `VEGAJET_CPU_ONLY`): exit 0, **zero warnings**, 339,856-byte object. The same with
  `-DVEGAJET_CPU_ONLY=1`: exit 0, zero warnings, 93,136-byte object. So the patched runtime really compiles —
  it was not merely eyeballed. It links against nothing but libstdc++ at this stage; the tree's own
  `libvegajet_core` link was not attempted here beyond §8.
* 13 translation units that include `kfd_device.hpp` / `kfd_aql.hpp` (`kfd_runtime.cpp`, `kfd_capi.cpp`,
  `host_preflight.cpp`, `test_kfd_device_header.cpp`, `test_kfd_queue_startup.cpp`, `test_kfd_vj107.cpp`,
  `test_vj400_upload_sdma.cpp`, `vj107_aql_soak.cpp`, `test_kfd_capi_mock.cpp`, `vj_cwsr_probe.cpp`,
  `test_gpu_select.cpp`, `test_aql_ring_deadlock.cpp`, `test_vm_aql.cpp`): `-fsyntax-only -Wall -Wextra`
  results are **identical pristine vs patched** (all OK with `-I. -Iinclude`), so the added member broke no
  consumer of `KfdAqlQueue`.
* Unit test compiled and run on this machine; stdout captured verbatim in `TESTOUTPUT.txt`, exit status 0.
* **Full CPU-only CMake build of the patched tree** (`-DVEGAJET_CPU_ONLY=ON -G Ninja`, Release): configure and
  `ninja test_aql_ring_deadlock test_vm_aql test_kfd_queue_startup` both exit 0 (178 targets;
  `vegajet_core/kfd_runtime.cpp` compiles clean inside the real target too — the only warnings in the whole
  build are two pre-existing ones in `model_desc_from_source.cpp` and `vm_lower_ds41.cpp`, untouched by this
  patch). The repository's own ring tests then pass on the patched build:
  `test_aql_ring_deadlock: PASS` (950 packets on an 8-slot ring, 50 explicit doorbells + 156 ring-full
  publishes, order exact), `test_vm_aql: all checks passed`, `test_kfd_queue_startup: PASS`. Transcript in
  `TESTOUTPUT.txt` §6, including the same two tests rebuilt from the **pristine** tree for an A/B comparison.
  These binaries are CPU mock-ring tests; `test_kfd_queue_startup` is linked with `-Wl,--wrap=open`, whose
  wrapper aborts if the test ever reaches `/dev/kfd`. The mock test's "ring-full publishes" counter is
  _timing-dependent_ (a racing mock CP thread: 151–161 per run on the pristine build, 151–170 on the patched
  one), so this A/B proves "no regression, still PASS" and measures no difference — it is not a performance
  comparison.

## 8. Compromises and open points (blunt)

1. **M=64 trips once, not twice** — arithmetic, explained in §4; the test asserts measured behaviour and adds
   the cases that do trip 2–3 times.
2. **The forced flush waits for a full drain** (`read_ptr` reaches `next_write_idx`, i.e. the ring is empty)
   rather than just "enough room for the next window". Strictly safer and simpler to reason about; the cost is
   one stall of at most one window per trip. On TP>1 a full drain can consume up to the 5 s bound if the CP
   lags that long, in which case `enqueue_kernel()` returns `false` (fail fast, no freeze) instead of
   proceeding. A partial wait (`rptr >= next - (capacity - reserve)`) would be cheaper; it was not implemented
   because it makes the reserve/limit relation load-bearing in a second place.
3. **The guard sits after the kernarg write** (`kfd_runtime.cpp:2487-2536`), i.e. after the kernarg slot was
   allocated and filled. A `Reject`, or a drain timeout, therefore wastes one of the 2,048 kernarg slots (and
   its bytes) for the refused packet. Moving the guard above line 2487 would avoid that but reorders more code;
   the pre-existing `aql_wait_space` failure at line 2538 already leaves the same debris, so the behaviour is
   consistent with what is there.
4. **`submit_batch()` writes its `BarrierAnd` packet without consulting the guard** (it is not a dispatch and
   the guard bounds dispatches). Worst case 1,984 + 1 packets per window, still under 2,048.
5. **The new header is `kfd_aql_ring_guard.h`**, as requested — every other `core/` header is `.hpp`
   (`kfd_swap_guard.hpp` is the sibling). Renaming is a two-line change if the convention matters more than
   the brief's literal filename.
6. **`VJ_AQL_RING_GUARD_VERBOSE` extra lines fire on guard-triggered flushes**, not on every ordinary
   `submit_batch` publish: printing from inside `aql_publish_packets()` would need the env accessor in the
   header, which the "dependency-free, no I/O" requirement rules out.
7. **`off` mode keeps consulting the guard** (so `trips` reports how often the bound was crossed — 158 for the
   M=6 chunk) but ignores the decision: `pending` saturates at 1,984 and the ring wraps exactly as before.
   It exists only to reproduce the old behaviour for A/B.
8. **Error mode turns a freeze into a failed dispatch, not into a working run.** `enqueue_kernel()` returns
   `false` at packet 1,985 with a diagnostic; there is no automatic chunk splitting above it, and a caller that
   ignores the return value still loses the dispatch. Chunking the caller (as `ornith_gpu.cpp` does) remains
   the real fix; error mode is for catching the situation deterministically instead of freezing the PC.
9. **No device was touched**, so the guard's runtime effect on a real CP — including whether the full-drain wait
   interacts badly with a specific kernel graph — is **unmeasured**. Everything above is host-side logic plus
   compile checks; the first GPU run is still owed (and, per the ledger's rule, must go through the rig queue).
10. **The four new `kfd_runtime.cpp` helpers are compiled but never executed here**: they live in the
    `!VEGAJET_CPU_ONLY` branch and only run on a real queue. What the unit test exercises is the *same logic*
    through `AqlRingGuard` (which is the whole decision), not those functions. `aql_guard_flush_and_drain()`
    in particular has only been compiled, never run — its bounded spin is modelled in the test as an
    instantaneous drain. Treat it as reviewed-by-compile, not tested.
11. The CPU-only CMake build is in `work/build-cpu/` (the timeboxed, optional item). It completed, and its
    results are in §7; nothing beyond it is claimed.

## 9. Files in this directory

```
kfd_aql_ring_guard.patch    the deliverable patch (259 lines, -p1, a/src/core/... b/src/core/...)
test_aql_ring_guard.cpp     standalone g++ -std=c++17 unit test (includes the new header, no GPU)
TESTOUTPUT.txt              captured compile command, verbatim test stdout, apply + compile transcripts
RESULTS.md                  this file
work/                       scratch: src-pristine (unmodified copy of w24 src), src-applied / src-verify /
                            src-verify2 (three patched copies), new/ (the header before it was patched in),
                            build/ (unit-test binary + cmake log), build-cpu/ and build-cpu-pristine/ (the
                            CPU-only CMake build trees used for the A/B in §7)
```

Nothing was written outside this directory: the w24 tree still diffs identical to `work/src-pristine`
(checked with `diff -r` after all work), and the temporary compile artifacts under `/tmp` were removed.
No `/dev/kfd`, no amdgpu tool, no `gpuq`, no `rocm-smi`, no GPU kernel was ever run — compile, unit test and
mock-ring tests only.
