# W43B — Local VRAM AQL ring, NC kernargs, and placement benchmark

Offline-only work: no GPU, KFD device node, rocprof, or live bench was touched. No throughput or silicon parity claim is made here; the coordinator qualifies the opt-in modes on the rig.

## 1. `VJ_VRAM_AQL_RING=1` (default off)

`core/kfd_runtime.cpp` now supports putting the 2,048 x 64 B AQL packet ring in CPU-visible local VRAM:

- `alloc_vram_aql_ring()` allocates `VRAM | WRITABLE | EXECUTABLE | NO_SUBSTITUTE | PUBLIC | COHERENT` (gfx906 `MTYPE_UC`), maps the large-BAR host view, and registers it with the GPU.
- `prepare_aql_queue()` parses `VJ_VRAM_AQL_RING` (`1|on|vram|uc`, default `0`, unknown values warn and keep GTT). It requires the HDP MMIO remap flush page; if the page is unavailable, or the KFD allocation/mmapping/mapping-to-GPU for the ring BO fails, it logs a clear fallback line and allocates the ordinary GTT ring instead. The shared HDP page is reused by `VJ_VRAM_KERNARG` and released when neither VRAM mode survived.
- `KfdAqlQueue` gained `ring_vram`, `ring_dirty`, `ring_probe`, and `ring_flushes` counters alongside the existing kernarg state.
- In VRAM-ring mode every dispatch and completion-barrier header is parked (`deferred_hdr`) and the old header is first invalidated before packet payload writes (`AMDA` invalidate-header-before-payload order).
- `aql_release_deferred()` in `core/kfd_aql.hpp` orders publication by medium:
  - GTT ring: flush dirty VRAM kernargs first, then publish parked headers into coherent GTT memory.
  - VRAM ring: write parked headers into the WC ring first, then run one `sfence` + HDP flush + UC read-back probe over the ring and kernargs, and only then let `aql_publish_packets()` write `write_ptr` and the doorbell.
- `submit_group()` now lets `aql_publish_packets()` perform the single release/flush path for all queue modes.

## 2. `VJ_VRAM_KERNARG=2` (`nc`) coherence audit and hardening

- The completion packet built by `prepare_batch()` / prebaked replay is already `BARRIER_AND` with SYSTEM acquire and SYSTEM release. Under AQL fence semantics that is the token-end system-scope acquire boundary.
- Hardening added: whenever `q.kernarg_vram == 2` (MTYPE_NC, L2-cacheable), packet 0 of every publish window is forced to `ACQUIRE=SYSTEM`:
  - `enqueue_kernel()` uses `aql_effective_acquire(acquire, first_in_window, q.kernarg_vram)`.
  - `prebaked_dispatch_headers()` accepts `force_packet0_system`, passed by `submit_prebaked_impl()` per chunk, so both the token prebaked path and strict-verify prebaked path upgrade only packet 0.
  - `aql_submit_token()` already emits SYSTEM acquire on packet 0 in both header paths.
- Net effect: patched NC kernarg lines have two system-scope acquire boundaries before the next token reads them (the previous token's `BARRIER_AND` and the next window's packet 0). Offline source/tests prove the packet headers; actual gfx906 CP L2 invalidation remains to be qualified live with `vj_bench_vram_aql_ring` and the existing parity runs.

## 3. `vj_bench_vram_aql_ring` (card-0 diagnostic)

`tools/vj_bench_vram_aql_ring.cpp` (built as `vj_bench_vram_aql_ring`) runs five placements in fresh child processes, each with a fresh KFD runtime:

1. GTT ring + GTT kernargs
2. GTT ring + UC VRAM kernargs (`VJ_VRAM_KERNARG=1`)
3. GTT ring + NC VRAM kernargs (`VJ_VRAM_KERNARG=2`)
4. VRAM AQL ring + UC VRAM kernargs (`VJ_VRAM_AQL_RING=1`, `VJ_VRAM_KERNARG=1`)
5. VRAM AQL ring + NC VRAM kernargs (`VJ_VRAM_AQL_RING=1`, `VJ_VRAM_KERNARG=2`)

Each child loads `vj_kfd_base.hsaco` and the real DS4.1 `vj_ds41_router_gemv.hsaco` (`vj_ds41_router_logits`) and runs 100 changing-argument steps x 2 dispatches = 200 real DS4.1 dispatches per placement. Every step rotates the input buffer, output slot, and status pointer in the kernarg slot and waits for the token-end barrier before the next step, so stale L2 kernarg lines or a partially flushed VRAM ring cause a byte mismatch. The tool asserts:

- finite outputs and zero kernel status on every placement;
- reference arm outputs change between steps and repeat byte-identically every 4 steps (proves the changing arguments take effect);
- every other placement matches the GTT reference byte-for-byte on all 100 steps.

Usage: `vj_bench_vram_aql_ring [HSACO_DIR]` under the rig queue; CPU-only builds print SKIP (77).

## 4. CPU unit tests

`tests/test_kfd_vram_aql_ring_cpu.cpp` (`test_kfd_vram_aql_ring_cpu`) links the real KFD runtime with mocked KFD syscalls and wrapped `ioctl`/`mmap`/`open`/`close` (no device access). Checks:

- fallback to GTT when KFD rejects the VRAM ring BO, including clear stderr log and HDP page cleanup;
- fallback to GTT when the HDP MMIO remap page is unavailable, plus `VJ_VRAM_KERNARG_FLUSH=readback` preservation of NC VRAM kernargs;
- VRAM ring/kernarg allocation flag sets and shared HDP page lifetime;
- deferred header ordering (headers stay `INVALID` until publish), HDP register write/read-back, dirty-flag clearing and flush counters;
- a guarded-probe trap proving at the read-back moment that headers are already published and HDP has been written, while `write_ptr`/doorbell are still untouched;
- packet-0 `ACQUIRE=SYSTEM` enforcement under `VJ_VRAM_KERNARG=2` for both the per-packet enqueue path and the prebaked replay path, including the next publish window.

## 5. Build and verification evidence (offline, CPU release)

Built with `cmake --preset cpu-release` and `cmake --build build/cpu-release -j2`:

- `vegajet`, `vj_bench_vram_aql_ring`, and `test_kfd_vram_aql_ring_cpu` build cleanly; CPU-only `vj_bench_vram_aql_ring` returns SKIP as expected.
- Passed: `test_kfd_vram_aql_ring_cpu`, `test_kfd_queue_startup`, `test_kfd_aql_fences`, `test_kfd_buffer_ownership`, `test_aql_ring_deadlock`, `test_vm_aql`, `test_ds41_aql_fences`, `test_preflight_guards`, `test_kfd_device_header`.
- Full CPU CTest: 497/506 passed, 16 skipped by absent model/fixture environment. The 9 failing tests are pre-existing unrelated suites (blueprint directory env, CLI reference drift, DS41 prefill parity, dense/universal interpreter fixtures, bailin MoE lowering, HY4 offline refs, universal E2E budget/fixture refs, VM layer opcode audit, HSACO manifest lane count); none touch the KFD runtime changes. `tools/privacy_audit.sh` was run as the repository hygiene gate.

## 6. Coordinator qualification notes

- Run under the rig queue with `VJ_VRAM_AQL_RING=1` only after baseline/v1/kernarg A/B, first on one card with `vj_bench_vram_aql_ring`, then Raw M=1, M=6 verify, and DSpark parity.
- Watch stderr for `VJ_VRAM_AQL_RING=1: ... GTT AQL ring kept` (fallback) versus the `AQL packet ring in CPU-visible VRAM ... COHERENT/MTYPE_UC, flush=sfence+HDP+readback` line.
- `VJ_VRAM_KERNARG=2` remains experimental until live byte-exact parity across changing-argument tokens qualifies the NC L2 path; if it fails, `=1` UC remains the safe local-VRAM kernarg mode.
