# TECH_PHASE_D — Phase D deep technical plan

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.

**Scope:** VJ-400 (552B-class capacity mode), VJ-401 (RoCEv2 transport), VJ-402 (disaggregated
prefill/decode + radix prefix cache), VJ-403 (`libvegajet-kfd` + `sdk-v1` freeze), VJ-404 (v1.0-rc
gate), plus the procedural items VJ-102 (hygiene sweep), VJ-103 and VJ-104 (owner steps).

**Reading order:** §0 code inventory → §1 contracts → the task you own → §10 order/tests → §11 risks.
Every task section has the same shape: *current state in code* → *target design* → *files and
interfaces* → *PR-sized steps* → *CPU tests* → *rig tests* → *iteration loop* → *risks and
fallbacks* → *sources*.

**Rules that bind this plan:** `AGENTS.md` gates (0 B private segment, 129/129 parity, ≤1 % perf
regression, 0 UE/0 DE, privacy audit 0, format/lint clean). Never open `/dev/kfd` outside
`tools/rig_queue.sh`. Contract edits go in a separate `contract:` PR. No agent tags or pushes.
Default is `-DVEGAJET_CPU_ONLY=ON`; every PR in this plan must build and pass CPU-only first.

---

## 0. What already exists (verified in code, 2026-11-30)

Phase D is not greenfield. Four of the five hardest subsystems already have a CPU-complete core;
what is missing is scale, a second node, and a stable ABI.

| Subsystem | File | What it does today | What Phase D adds |
|---|---|---|---|
| KFD device runtime | `core/kfd_runtime.hpp` (409 L), `core/kfd_runtime.cpp` (1714 L) | `open/init`, `scan_gfx906_topology`, `KfdArena` two-tier bump allocator (512 MiB BO chunks, `Tier::HOT/COLD`), `alloc_vram`, `alloc_userptr_pinned`, `map_to_gpus`, `create_aql_queue`, `enqueue_kernel`/`submit_batch`/`dispatch_sync`, `upload_to_vram`/`download_from_vram` (4 MiB chunks), `load_hsaco*` with private-segment assert, push-only AllReduce over BAR0 P2P or pinned-userptr mailboxes (`AllReduceTransport{None, PeerBarP2P, HostPinnedUserptr}`), `kMaxGpus = 4` | A C ABI, a shared-library boundary, an out-of-process transport, >4 ranks |
| Weight I/O | `core/gguf_reader.cpp` | Header/KV via buffered `pread`; tensor payload via `mmap(PROT_READ)` at `gguf_reader.cpp:339`, `release()` = `MADV_DONTNEED`; model code walks tensors one at a time (`models/ornith/ornith_gpu.cpp:534,618,723`) and copies each through `upload_to_vram` | Streaming, queued, registered-buffer loader with a residency plan |
| Async row I/O | `core/async_table_prefetch.cpp` (raw-syscall io_uring, no liburing) | `IoBackend::submit/reap`, `SyncBackend`, `PreadvBackend`, `IoUringBackend`; `IORING_REGISTER_BUFFERS` at `:275`, `IORING_OP_READV` upgraded to `IORING_OP_READ_FIXED` when the iovec falls inside a registered region at `:404-410`; short-read resubmission, `-EINTR/-EAGAIN` retry, `-EINVAL/-EOPNOTSUPP` fallback to `preadv_full` | Whole-arena registration, multi-GB residency plan, `O_DIRECT` alignment handling for GGUF tensors |
| Expert offload | `core/moe_offload.{hpp,cpp}`, `core/offload/{host,engram,executor,policies}.{hpp,cpp}` | `ExpertTable` (layer×expert blob file), fixed `mlock`ed staging pool, coalesced vectored reads per adjacent-expert run, deterministic hot/cold (`hot_per_layer`, `hot_mask`), `CardWatermark` hysteresis, `plan()/replan()/resize_card()`, `fetch_spec` for HOBBIT, `Engram` (single outstanding batch, fixed 4096-aligned rows, `O_DIRECT` + buffered retry, registered buffers), `TableExecutor`, CPU AVX2 tier | Multi-GB Engram tables, >65535 rows not required but >64 KiB rows are, DDR activation shipping at scale, a plan-driven budget |
| Prefix cache | `core/prefix_cache.hpp` | `RadixCache` over refcounted `BlockPool` blocks: `match()/release()/insert()/evict_blocks()`, node-end snapshots for GDN/SSM recurrent state, LRU eviction of unpinned leaves | Cross-process identity, KV shipping, a node that starts with a prefix it never computed |
| KV paging | `core/paged_kv.hpp` | Host-side block table with hash-chain prefix map (`chain(prev, tokens)`), COW on partial blocks, `KvStats` | Block export/import, remote block ids |
| Batching | `core/cont_batch.hpp`, `core/request_scheduler.hpp`, `core/prefill_sched.hpp` | `ContinuousBatcher` (submit/cancel/step), `sched::RequestScheduler` + `ServeLoop` (chunked prefill interleaved with decode, preemption, `SchedulerConfig{max_slots, step_token_budget, prefill_chunk, prefix_reuse, ...}`), `prefill_sched` macro-batch C2 scheduler with `verify_schedule()` | A decode-only role, a prefill-only role, a handoff protocol |
| Serving | `core/server.cpp` (`/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/health`, `/metrics` at `:489`), `core/metrics.{hpp,cpp}` | Prometheus registry, JSONL request log, prefix-hit and MoE-LRU gauges already plumbed | `cold_fraction`, `ddr_bw`, `kv_ship_bytes`, `stall_us` metrics |
| Build | `CMakeLists.txt` | `vegajet_core` STATIC, `vj_test(name)` → `tests/name.cpp` + ctest, optional `VJ_OFFLOAD_LIBURING`, `find_library(uring)` hook | `vegajet_kfd` SHARED with a version script and an ABI gate |

Two facts from this inventory drive the whole plan:

1. **`kfd_runtime.hpp` is not a device layer today.** It includes `ops/layer_plan.hpp` and
   `ops/op_desc.hpp` and exposes `execute(const ops::OpGraph&)` and
   `execute_plan(const ops::StepPlan&, const OpBinderFn&, ...)`. Extracting it as-is would drag the
   IR into the shared library. VJ-403 therefore starts with a *layering cut*, not with packaging.
2. **`kMaxGpus = 4`** (`core/kfd_runtime.hpp:95`) is the AllReduce mailbox dimension
   (`AllReduceFlags[kMaxGpus][kMaxGpus][64][16]`). An 8-card MI50 node is two PCIe-joined hives, so
   VJ-401 is not only "add RDMA": it is also "make the collective hierarchical and rank-count
   independent".

### 0.1 Capacity arithmetic for VJ-400 (computed, not quoted)

552×10⁹ parameters at 3.25 bpw = **224.25 GB**; over 8× 32 GB cards that is 26.11 GiB of weights per
card, leaving **3.97 GB per card** for KV, activations and scratch. At 4.0 bpw it is 276.0 GB —
**2.50 GB per card short**, i.e. it does not fit at all. So "552B-class capacity mode" is exactly the
mechanism that makes the 4.0–4.5 bpw range runnable: weights split into VRAM-resident and
DDR/NVMe-resident tiers with a per-step bandwidth budget.

Link budget used throughout (computed):

| Link | Raw | At 85 % | 16 KiB message |
|---|---|---|---|
| PCIe 4.0 ×16 | 31.51 GB/s | 26.78 GB/s | 0.61 µs |
| 25 GbE | 3.125 GB/s | 2.97 GB/s (95 %) | 5.52 µs |
| 100 GbE | 12.5 GB/s | 11.88 GB/s (95 %) | 1.38 µs |

Consequence for VJ-401's acceptance (`2-node TP AR < 6 µs`): a 16 KiB fp16 hidden state over 25 GbE
costs 5.52 µs of wire time alone. **The 6 µs figure is only reachable as a latency number
(small messages / ping-pong) or at 100 GbE.** §3.3 restates the gate so it is physically checkable.

---

## 1. Contract headers Phase D adds

`docs/archive/briefs/A0_contracts_claude.md` already specifies `include/vegajet/` with `HwProfile`, `Plan`,
`PackFormat`, `ModelGraph`, `OffloadBackend`, `Transport`, REST. None of it exists in the tree yet
(`git ls-tree lane/contracts-planner` shows only the brief). Phase D needs three headers frozen
before code starts, one `contract:` PR each, all approved by the owner under VJ-104:

| Header | Owner | Phase D additions |
|---|---|---|
| `include/vegajet/planner.hpp` | VJ-200 (solver), VJ-400 (capacity) | `Plan`, `Residency` (VRAM/DDR/NVMe per tensor and per expert), `CapacityPlan` (cold fraction budget, predicted tok/s, `refuse[]` reasons), `explain()` |
| `include/vegajet/transport.hpp` | VJ-401 | `ITransport` (init/reg/allreduce/allgather/sendrecv/fence/progress/stats), `Kind{Loopback, Tcp, Xgmi, RocE}`, `Buffer`, `Reg`, `Stats` |
| `include/vegajet/ir.hpp` | VJ-204 | **No change.** Phase D consumes it. The KV handoff is a scheduler + transport concern; if an IR marker is ever needed it goes through the VJ-204 op-registration hook, not a header edit |

Rules for all three (from `docs/specs/DOCKING_SDK.md`): no C++ types in a C-facing header, opaque
handles, `uint32_t struct_size` first field in every struct passed across the boundary, no
exceptions across the boundary, no ownership ambiguity (every pointer is explicitly borrowed or
owned), and semver from `sdk-v1`.

---

## 2. VJ-400 — 552B-class capacity mode: Engram loader + DDR activation shipping

### 2.1 Current state

* **Loader:** `mmap` + per-tensor `upload_to_vram`. Single-threaded, page-cache dependent, 4 MiB
  chunk copies, no overlap between NVMe read and DMA. Cold start for 224 GB is bounded by page
  cache behaviour, not by the device.
* **Engram:** `core/offload/engram.cpp` opens `O_RDONLY|O_DIRECT`, keeps a buffered fd for the
  fallback, allocates one `HostArena` of `row_bytes * capacity` (`mlock`ed), registers every slot
  as an io_uring buffer (`IoUringOptions::registered_buffers`), then issues one batch per step
  (`submit()`/`poll()`), one SQE per row (`IORING_OP_READV`, upgraded to `READ_FIXED`).
  Limits: `capacity <= 65535`, `row_bytes % 4096 == 0`, `row_bytes <= UINT32_MAX`, one outstanding
  batch, no prefetch distance, no way to say "these 4 of 64 rows are on the critical path".
* **Expert spill:** `moe_offload` handles it well for one file layout (layer×expert blobs) with a
  fixed staging pool; it has no notion of a per-step deadline or of how much DDR traffic the step
  budget can absorb.
* **Activation shipping:** only the CPU tier (`core/offload/host.cpp` `CpuTier`, AVX2/512 over
  `Matrix`/`Activation`). The GPU never reads activations out of DDR; `host_pinned_arena()` and
  `alloc_userptr_pinned()` exist (`kfd_runtime.cpp:645`) but are used only for AllReduce mailboxes.

### 2.1a Done in branch `p/vj400` (CPU slice)

* `core/row_source.*`: immutable fixed-row model-file view, table-window mmap or
  O_DIRECT reads into aligned slots. Unaligned tensor offsets use covering reads;
  short tails/errors retry the logical row via buffered `preadv_full`. Direct mode
  and source fallbacks are reported, not silently hidden. The file must remain
  immutable while mapped/in flight; no model parsing or quantization is implied.
* `core/weight_loader.*`: reuses `offload::HostArena` (2 MiB alignment, best-effort
  mlock) and the existing raw-syscall `prefetch::IoUringBackend`. Slots are registered
  once in approximately 2 MiB regions without splitting a row. Registered-region
  containment selects existing READ_FIXED; unavailable rings use existing inline
  preadv. No second ring implementation. Fixed slots, bounded prefetch queue,
  demand priority, completion validation, resident-expert LRU and accounting.
  Views expire on the next mutating call: this is **not** a GPU upload lease.
* `core/capacity_plan.*`: internal exact-byte planning API, no SDK/header change.
  Reuses planner inventory validation, Hamilton sharding and VJ-209 cold ordering.
  Deterministic hot-first residency (VRAM, DDR, then optional disk), explicit per-card
  KV/scratch/runtime reserves and host reserve/staging budget. This is a byte-level
  placement estimate, not tensor-row executable placement or a globally optimal
  knapsack. Bandwidth inputs are caller-supplied measurements, not probed here.
  Refuses invalid inventories, dense overflow, exhausted reserves, disk-disabled
  overflow, unmeasured used tiers, and traffic above RAM_BW/(GPU_BW * 0.85).
  `capacity_fits` distinguishes byte fit from `accepted()`; any refusal gives zero
  predicted tok/s. Accepted tok/s is an optimistic bandwidth roofline, not a
  measured serving, latency or quality promise.
* Arithmetic: 552e9 * (13/4) / 8 = **224250000000 bytes = 224.25 decimal GB**.
  **26.11 GiB/card is the eight-card division, not three-card division.** For the
  three MI50-32 fixture (32 GiB physical/card, explicit 2 GiB/card reserve,
  4.25 GB dense + 220 synthetic 1 GB experts), VRAM weights are 96.25 GB,
  DDR weights 128.00 GB and disk 0; host RAM is 256 decimal GB, with a 16 GB
  reserve and 64 MiB staging window. At uniform expert touches and 850 GB/s/card,
  40 GB/s DDR: cold fraction 0.581818 > cap 0.0184544, so memory fits but bandwidth
  **refuses**, with tok/s=0. Synthetic bytes are not a claim about a real model's
  expert geometry or routing. The eight-card decimal-32-GB fixture separately
  verifies the original 3.96875 GB/card headroom arithmetic.
* `tests/test_vj400_loader.cpp`: regular-file and tmpfs byte parity vs independent
  pread (512 B, 4 KiB, unaligned rows/offsets/tails and 1 MiB rows), direct-error
  repair, truncation refusal, overflow/invalid geometry, fixed arena/queue/depth,
  LRU eviction and a 400-route trace (100% ready prefetch hits vs 0% without
  prefetch). Real registered io_uring plus runtime-degradation test; return 77
  cleanly skips if setup/registration is refused. `test_vj400_capacity.cpp` checks
  the arithmetic and 40 card/RAM fixtures plus refusal and unequal-card bounds.
* CPU verification: Release `-Werror` build, all three `test_vj400_*` tests pass
  locally (real io_uring available, no skip); existing `planner_unit` and
  `planner_python_parity` pass. Local synthetic file of 67,108,900 bytes including
  an unaligned tail: direct registered / forced preadv / mmap bandwidth was
  0.128 / 0.624 / 0.961 GB/s with four slots; the default 32-slot rig-wrapper
  smoke recorded 1.018 GB/s. These are VM-local observations, not rig results or
  a comparison with fio; cache and queue depth materially affect the numbers.
* `vj_loader_bench --model FILE --load-only [--slots N] [--mmap|--fallback]`
  reports decimal GB/s, exact bytes including the tail, backend/direct/pinning/
  registration flags and peak fixed-arena bytes. It is a microbenchmark, not a test.
  `ops/rig_jobs/VJ-400.sh` runs it against `VEGAJET_MODEL_PATH` with **no GPU queue**;
  MANUAL_RUN runs it after VJ-201 verification and records `VJ-400-loader.txt`.

Reproduce the CPU gate (only lane targets, `-j2`):

```bash
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
cmake --build build-lane --target test_vj400_loader test_vj400_capacity vj_loader_bench vj_planner_test vj_planner_probe -j2
ctest --test-dir build-lane -R '^test_vj400_' --output-on-failure
ctest --test-dir build-lane -R '^planner_(unit|python_parity)$' --output-on-failure
bash ops/rig_jobs/VJ-400.sh
```

**Exact next step:** owner runs the CPU/disk job on the rig and records GB/s; then
D400-5 implements the KFD/SDMA H2D upload adapter behind the same `UploadQueue`
lease protocol (registering host buffers itself; the lease, not `mlock`, is what
holds a row) and wires `DdrBackend` into the cold-expert dispatch
(`detail::offload_ffn`) for a real-model A/B. No CLI serving integration, GPU
upload, GPU queue run, serving parity, ECC or rig-throughput qualification is
claimed by the CPU slices.

### 2.1b Done in branch `p/vj400b` (upload leases + DDR offload backend, CPU only)

* `core/weight_loader.*`: exclusive `RowLease` on top of the existing loader.
  `lease()` returns `LoaderBusy` instead of blocking when the row is already
  leased, leased slots are never chosen for eviction, `release()` validates
  issuer, generation and index, and `wait_idle()` refuses a queue that can never
  drain because every slot is leased. Ordinary `fetch()` views keep their old
  "valid until the next mutating call" semantics; the lease is the only
  guarantee an upstream device can rely on.
* `core/load_upload.*`: `UploadQueue` owns the loader and an injectable
  `transport::Transport`. `submit()` leases the row, issues one H2D copy (H2H
  when the caller passes a host destination) and returns a generation-checked
  token; `wait()` drives the device and releases the host lease only on a
  terminal completion, so Pending, a timeout or a throwing `wait()` keep the row
  borrowed. Tokens are issuer-local; stale/foreign/double releases are refused.
  Entries are fixed at construction (bounded in-flight uploads), a full entry
  table or an all-leased loader returns `Busy` instead of blocking, device
  submit rejection and asynchronous failure both give the lease back, and
  destruction drains accepted uploads before the loader dies. Best-effort
  `mlock`/io_uring registration is explicitly **not** device registration: a
  real adapter must register the host buffers itself.
* `core/offload/ddr_backend.*`: `DdrBackend` implements the frozen
  `vegajet::cut::OffloadBackend` over an accepted `planning::CapacityPlan` and an
  explicit expert→loader-row mapping. VRAM experts are refused, DDR experts are
  copied once into owned host storage bounded by `plan.ddr_bytes` (later fills
  are cache hits), and disk experts keep one bounded loader lease until
  `release()`; the single loader slot count therefore bounds concurrent disk
  experts with `Busy` rather than unbounded staging. Compute is one fixed worker
  running the same F32 unbiased SwiGLU as `ir/cpu.cpp` (columns ascending,
  `silu(gate)*up`, then the down projection), so outputs are bit-identical to
  the CPU reference under `-ffp-contract=off`. Tickets are issuer-local and
  repeatable until release; `release()` refuses an in-flight slot; borrowed
  `fill(WeightsView)` and `fill_from_loader()` are separate entry points.
* `tests/test_vj400_upload.cpp`: an asynchronous CPU mock device (bounded queue,
  hold gate, injectable submit refusal and copy failure) copies every row, so a
  host buffer released early shows up as a corrupted destination. Covers the
  turn-taking rules (release during flight, Pending is not cancellation,
  repeatable terminal waits, stale generations), destination/submit validation,
  failure propagation with lease recovery, destruction draining and a 4-thread ×
  60-upload concurrency run with byte-exact destinations.
  `tests/test_vj400_ddr.cpp`: Qwen3MoE-shaped (hidden 512, intermediate 2048) and
  Mixtral-shaped (256/1024) synthetic experts with a real capacity plan that
  places experts in all three tiers; every expert is served through
  `fill_from_loader` and compared bit-for-bit with an independent reference,
  plus DDR preload-once / disk re-read-after-eviction, bounded disk leases,
  borrowed-`fill` equality, refusals (VRAM, dtype, geometry, hidden width,
  aliasing, stale slots, foreign tickets) and queued in-flight release guards.
* CPU verification: Release `-Werror` build; `test_vj400_loader`,
  `test_vj400_capacity`, `test_vj400_upload`, `test_vj400_ddr` pass (0.4–3.3 s
  each). The upload test also runs clean under ThreadSanitizer
  (`-DVJ400_TSAN=ON`, `setarch -R` needed on kernels where TSan reports
  "unexpected memory mapping"). TSan is a race detector, not proof of device
  ordering.
* Rig: `ops/rig_jobs/VJ-400.sh` now also runs the two CPU test binaries next to
  the bench; MANUAL_RUN adds `VJ-400-cpu` and skips the H2D uploader
  (`VJ-400-upload-h2d`) because no KFD adapter exists in this branch.

Reproduce this slice:

```bash
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
cmake --build build-lane --target test_vj400_upload test_vj400_ddr -j2
ctest --test-dir build-lane -R '^test_vj400_(upload|ddr)$' --output-on-failure
# TSan, optional:
cmake -S . -B build-lane-tsan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVEGAJET_CPU_ONLY=ON -DVJ400_TSAN=ON
cmake --build build-lane-tsan --target test_vj400_upload -j2
setarch $(uname -m) -R ./build-lane-tsan/test_vj400_upload build-lane-tsan
```

### 2.2 Target design

```
NVMe (model.GGUF or .vjpack)
  │  io_uring, O_DIRECT, registered 2 MiB-aligned arena, iodepth 32..128
  ▼
pinned staging arena (mlock, 2 MiB huge pages when available) ──► VRAM (BO)   [cold start, plan-driven]
  │                                                                 ▲
  │  userptr BO (alloc_userptr_pinned)                              │ SDMA/memcpy 4 MiB chunks
  ▼                                                                 │
GPU kernels read activations / expert rows directly over PCIe ──────┘   [decode step, no copy]
```

Three independent pieces, each shippable alone:

**(a) Enram/loader v2 — `core/row_source.{hpp,cpp}` + `core/weight_loader.{hpp,cpp}`**

```cpp
namespace vegajet::load {
struct RowSource {                  // one file, aligned fixed-size rows
    static std::unique_ptr<RowSource> open(const std::string& path, uint64_t row_bytes,
                                           uint64_t n_rows, bool direct, std::string* why);
    int fd() const;                 // O_DIRECT fd, or buffered when the fs refuses
    bool direct() const;
    uint64_t row_bytes() const, n_rows() const;
};

struct LoadPlan {                   // produced by planner::capacity_plan()
    std::vector<Range> vram;        // {offset, bytes, vram_va, gpu_mask}
    std::vector<Range> ddr;         // pinned arena destinations
    std::vector<Range> nvme;        // stay on disk, Engram-style
    uint32_t iodepth = 64;          // clamped to the registered window
};

struct LoadStats { uint64_t bytes, reads, short_reads, fallbacks; double gbs; uint64_t ms; };
bool run_load(RowSource&, const LoadPlan&, kfd::Runtime&, LoadStats*, std::string* err);
}
```

Design decisions that matter:

* **Alignment.** `O_DIRECT` requires offset, length and buffer aligned to the logical block size
  (512 or 4096). GGUF tensor offsets are `general.alignment`-aligned (default 32), not 4096. Two
  paths:
  * **`.vjpack` (AutoPack, VJ-201) is the fast path.** `specs/AUTOPACK.md` already stores one
    pre-swizzled `shard.<r>.bin` per rank, 2 MiB aligned and ready for DMA, so the loader reads
    rank *r*'s shard **sequentially** with no bounce buffer and no scatter — this is the design the
    capacity mode wants, and it is the argument for shipping VJ-400 after VJ-201 rather than before.
  * **Plain GGUF** reads `[floor(off/4096), ceil((off+len)/4096))` into an aligned bounce row and
    copies the slice.
  Never silently drop `O_DIRECT`: `RowSource::direct()` is reported in `LoadStats` and in
  `vegajet inspect`. The spec's `mmap → 4 MiB SDMA` load path stays as the fallback when the pack
  is absent; streaming replaces it on the capacity path.
* **Registration granularity.** Register the whole staging arena once
  (`IORING_REGISTER_BUFFERS` over N iovecs of 2 MiB, or one iovec per arena chunk), not one entry per
  row. A row that spans two iovecs falls back to `READV` for that SQE — the existing backend already
  detects "iovec entirely inside a registered region" (`async_table_prefetch.cpp:404-410`), so the
  only change is to expose the arena's iovec list in `IoUringOptions` instead of per-row entries.
* **Queue depth and overlap.** `iodepth` = min(registered_rows, 128). The loader keeps
  `iodepth` reads in flight, reaps completions, and immediately starts the VRAM copy of completed
  rows from the same pinned slot (double-buffered: slot is reusable only after its DMA completes).
  This is what turns "224 GB at whatever the page cache gives" into "224 GB at the device's
  sequential rate".
* **Skip the copy when possible.** `kfd::Runtime::upload_to_vram` copies from any host pointer into
  a VRAM BO. Add `upload_from_registered(size_t gpu, uint64_t vram_va, const Buffer&, uint64_t off,
  uint64_t bytes)` that (i) uses the existing pinned userptr BO mapping when the source already lives
  in `host_pinned_arena()`, and (ii) otherwise falls back to the current chunked copy. On gfx906 the
  copy is the only portable option; the win is removing the *second* copy (NVMe→heap→VRAM becomes
  NVMe→pinned→VRAM).

**(b) Capacity planner — `core/capacity_plan.cpp` behind `planner::capacity_plan()`**

Inputs: `hw::Profile` (per-card `vram_bytes`, `bw_gbs`, link kinds), `ModelFit` (per-tensor bytes and
per-expert bytes, already parsed by the existing fit code), measured `RAM_BW` (see below), KV budget
from `kv::plan` (`core/kv_cache.hpp`), and the step budget from the target tok/s.

The decision is a knapsack with three tiers and one side constraint:

```
maximize  predicted_tok_s
subject to  Σ_vram bytes ≤ vram_usable
            Σ_ddr  bytes ≤ pinned_budget
            cold_fraction ≤ RAM_BW / (GPU_BW_agg × 0.85)      ← the audit's law, rig-wide
            kv_bytes + scratch ≤ vram_usable − Σ_vram
```

with `cold_fraction = (bytes of expert rows touched per token that live outside VRAM) / (bytes of
expert rows touched per token)`. The cap is the whole point: it is what the plan *refuses* rather
than over-promises. `CapacityPlan::refuse[]` carries a human sentence ("this rig needs 8-channel
memory or one more card") — the behaviour the audit asked for in §7.

`RAM_BW` is measured at startup, not assumed: a 3 × 256 MiB `memcpy` over the pinned arena
(after `mlock`), reported in `vegajet doctor` and cached in `hw_profile`. It is a 5-line probe and it
converts a guess into a number.

**(c) DDR activation shipping — `core/offload/ddr.{hpp,cpp}` (new `OffloadBackend`)**

The A0 brief already specifies `OffloadBackend::submit(layer, expert_set, hidden) → future`.
Implementation for the DDR tier:

1. Allocate one pinned userptr BO, mapped to every participating GPU (`alloc_userptr_pinned(size,
   buf, /*map_all_gpus=*/true)`), carved into per-layer slot rings.
2. `submit()` writes the hidden state into the next ring slot on the *producing* GPU (a 16 KB
   `dispatch` copy or a direct kernel output pointer into that slot) and publishes a doorbell in
   pinned memory.
3. The consuming GPU's kernel takes the slot VA as a kernel argument. No host copy, no staging:
   the kernel reads DDR over PCIe with `MTYPE_UC`.
4. `poll()`/`future` completes when the consumer's AQL packet signals its completion signal
   (`AmdSignal`), which the runtime already supports.

Cost model (computed): 8192-wide fp16 hidden × 60 layers = 960 KiB per token; at 20 tok/s and batch
8 that is **157 MB/s** — trivial next to PCIe 4.0. Activation shipping is *not* the bottleneck;
weight streaming is. Keep the ring small (2 slots per layer) and the code will be simple.

**(d) What "20 tok/s" really requires.** With 8 cards the aggregate HBM bandwidth is ~8 TB/s and
DDR is 40–150 GB/s, so the cold fraction is bounded by tens of a percent at best — which is exactly
why the plan must cap it and why the acceptance in `ISSUES_v3_SPRINT.csv` needs the emulation path.

### 2.3 Files and interfaces

| Action | Path | Symbols |
|---|---|---|
| add | `core/row_source.hpp/.cpp` | `load::RowSource`, alignment probe, bounce rows |
| add | `core/weight_loader.hpp/.cpp` | `load::LoadPlan`, `run_load()`, `LoadStats` |
| extend | `core/async_table_prefetch.hpp/.cpp` | `IoUringOptions::arena` (iovec list + register-once flag), `IoUringBackend::registered_bytes()` |
| extend | `core/offload/engram.hpp/.cpp` | `submit(ids, priorities)`, `poll(wait_us)`, `prefetch_distance`, row size up to 1 MiB, capacity from bytes not slots |
| add | `core/offload/ddr.hpp/.cpp` | `DdrBackend : OffloadBackend` (submit/future/poll/stats) |
| extend | `core/offload/executor.hpp/.cpp` | accept `MissBackends::ddr`, route by `FetchPlan` |
| add | `core/capacity_plan.hpp/.cpp` | `capacity_plan(HwProfile, ModelFit, KvBudget, StepBudget) -> CapacityPlan` |
| extend | `core/kfd_runtime.hpp/.cpp` | `upload_from_registered()`, `userptr_va_for(Buffer)` |
| extend | `include/vegajet/planner.hpp` | `Residency`, `CapacityPlan`, `explain()` |
| extend | `core/metrics.cpp` | `vj_offload_cold_fraction`, `vj_ddr_bytes_total`, `vj_offload_stall_seconds` |
| add | `tools/vj_capacity_bench.cpp` | `--load-only` (streaming-load throughput, no serving) and tok/s at B=1..8 for a plan; prints the predicted/measured table |

### 2.4 PR-sized steps (≤600 lines each)

| PR | Content | Depends on | LOC |
|---|---|---|---|
| D400-1 | `core/row_source.*`: `O_DIRECT` open, block-size probe, aligned bounce row, `direct()` report + `tests/test_row_source.cpp` (regular file, 512/4096/unaligned cases) | — | 380 + 180 |
| D400-2 | Registered-arena io_uring: `IoUringOptions::arena`, register-once, span fallback, `tests/test_io_uring_arena.cpp` (honest skip when setup fails) | D400-1 | 300 + 200 |
| D400-3 | `core/weight_loader.*`: plan-driven streaming, double-buffered slots, `LoadStats`, wiring behind `--loader=stream` in `cli/serve_cmd.*`; GGUF and `.vjpack` paths | D400-2 | 520 |
| D400-4 | `Runtime::upload_from_registered` + `userptr_va_for`; chunked fallback preserved | D400-3 | 260 |
| D400-5 | `include/vegajet/planner.hpp` (`Residency`, `CapacityPlan`) as a `contract:` PR + `core/capacity_plan.*` + 40 fixtures in `tests/test_capacity_plan.cpp` | VJ-104 approval | 240 + 380 |
| D400-6 | `core/offload/ddr.*` + `MissBackends::ddr` + unit test with a fake device (no `/dev/kfd`) | D400-4, D400-5 | 420 |
| D400-7 | `tools/vj_capacity_bench.cpp`, metrics, `vegajet inspect` residency table | D400-6 | 320 |

### 2.5 CPU-testable (no GPU, no `/dev/kfd`)

```bash
cmake -S . -B build-cpu -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-cpu -j"$(( $(nproc)/2 ))"
ctest --test-dir build-cpu -R 'test_row_source|test_io_uring_arena|test_offload_engram|test_capacity_plan|test_offload_ddr' --output-on-failure
```

Pass criteria, per test:

* `test_row_source` — 4096-aligned read of N rows returns byte-identical content vs `pread` of the
  same file; an unaligned tail record is still exactly recovered through the bounce path; a
  filesystem that refuses `O_DIRECT` (tmpfs is the natural case) yields `direct()==false` and the
  same bytes. No CPU test may assert `direct()==true`: tmpfs does not support `O_DIRECT`, so the
  test must assert *equality of content*, not the mode.
* `test_io_uring_arena` — with the ring available: registering 8 × 2 MiB and reading 64 rows of
  16 KiB yields `registered_bytes()==16 MiB`, zero fallbacks; with `IoUringOptions::simulate_unavailable`
  the same reads succeed through `PreadvBackend`. Both paths must produce identical bytes.
* `test_offload_engram` (extended) — 4096-row table, 1 MiB rows, capacity 8: `submit(ids)` then
  `poll()` returns complete batches; a short direct read is repaired through the buffered fd
  (already covered by the existing test — extend it to the new row size, not rewrite it).
* `test_capacity_plan` — 40 recorded `HwProfile`/`ModelFit` fixtures: (i) 8× 32 GB at 3.25 bpw
  produces `cold_fraction == 0` and no refusal; (ii) at 4.0 bpw it produces a DDR residency and a
  predicted tok/s; (iii) a 3-card dual-channel fixture with a cold fraction above the cap returns
  `refuse` with a non-empty explanation and `predicted_tok_s == 0`; (iv) plan bytes never exceed
  `vram_usable` or `pinned_budget`.
* `test_offload_ddr` — fake `OffloadBackend` transport (memcpy into the "pinned" region): submit →
  future → read produces the same hidden state; two in-flight slots do not alias; teardown drains.

### 2.6 Rig-only

```bash
# loader throughput vs the device's sequential ceiling
sudo fio --name=seq --filename=<model-file> --rw=read --bs=1M --direct=1 --iodepth=32 --runtime=30 --output-format=json > /tmp/fio.json
tools/rig_queue.sh --cards 0 -- ./build/vj_capacity_bench --model <model-file> --load-only --json   # D400-7
tools/rig_queue.sh --cards 0 -- ./build/vj_capacity_bench --model <model-file> --vram-gib 30 --batch 1,4,8
```

* **Loader:** measured GB/s ≥ 0.90 × the `fio` sequential result on the same file; cold-start time
  ≤ 1.15 × `file_bytes / measured_GBs`; zero `short_reads` growth after the first chunk.
* **Capacity mode, emulated (this is the honest version of the issue's "or emulated"):** on the 3-card
  rig, force spill with `--vram-gib` below the model size and compare against the all-VRAM run of the
  same model: efficiency `tok/s_capacity / tok/s_all_vram` ≥ 0.90 at the planner's declared cold
  fraction, and the planner's predicted tok/s within ±10 % of measured (the standing gate in
  `03_ROADMAP_v2.md`). B=1 and B=8 both recorded.
* **DDR activation shipping:** per-step `stall_us` (time the decode loop waits on a DDR read) ≤ 2 %
  of the step budget at the planned cold fraction; `vj_ddr_bytes_total` moves when and only when the
  plan says cold rows were touched.
* **ECC:** 0 UE / 0 DE delta across six blocks for the whole job (queue JSON attached to the PR).

### 2.7 Iteration loop

1. Unit tests on the CPU build (fast, every edit).
2. `test_offload_engram` + `test_io_uring_arena` under `strace -c -f` when a regression appears:
   syscall count per 64 rows should stay ≈ 2 (one `io_uring_enter` submit + one reap), which
   immediately distinguishes "we regressed to preadv" from "the ring is slower".
3. One-card rig run (`--cards 0`), 30 s, `vj_capacity_bench` only — never a whole-rig job during the
   day.
4. Nightly emulated capacity matrix (3 cards, 3 VRAM caps × B=1,4,8) into `rig-results/`.
5. Publish the predicted-vs-measured table in the PR; a >10 % miss is a planner bug, not a bench bug.

### 2.8 Risks and fallbacks

| Risk | Mitigation / fallback |
|---|---|
| `O_DIRECT` refused (overlayfs, tmpfs, some network fs) | buffered path already exists in `Engram`; loader records `direct()==false` and still works, just slower |
| Registration fails (RLIMIT_MEMLOCK, `io_uring_disabled`) | per-row `READV` + `PreadvBackend`; tested by `simulate_unavailable` |
| Pinned budget too small for a useful window | shard the arena (register 64 MiB at a time, two windows, ping-pong) |
| Copy from pinned to VRAM is the real bottleneck | measure both; if the copy dominates, use an SDMA copy kernel instead of `memcpy` (`kfd` already owns the queues) |
| Planner over-predicts → user-visible lie | hard refusal path + ±10 % gate; prediction is printed with the plan, always |
| Capacity mode misses 20 tok/s | publish the curve; the issue is only green when either ≥20 tok/s at B≥4 *or* the planner refuses, and the release notes state which |

### 2.9 Sources

* io_uring fixed buffers, `pin_user_pages_fast`, `IORING_OP_READ_FIXED`, `io_mapped_ubuf` —
  <https://kernel-internals.org/io-uring/fixed-buffers>
* io_uring for DBMSs (when registration pays, queue depth) — <https://arxiv.org/html/2512.04859v1>
* AMDKFD userptr/HMM page tracking, `ALLOC_MEMORY_OF_GPU` variants — <https://lwn.net/Articles/1052806/>
* Audit §7 (the RAM-bandwidth law this plan encodes) — `docs/archive/masterplan/02_AUDIT.md`

---

## 3. VJ-401 — RoCEv2 multi-node transport

### 3.1 Current state

`AllReduceTransport{None, PeerBarP2P, HostPinnedUserptr}`; mailboxes are BOs whose VAs are handed to
kernels (`ar_flag_va`, `ar_rx_base_va`, `mailbox_payload_gpu_va`); the protocol is push-only:
rank *r* writes its payload slice into every peer's payload region, then sets a 64 B flag line; the
consumer spins on flags with an epoch counter. `kMaxGpus = 4`. No socket, no verbs, no host-side
progress thread anywhere in the data path (`core/server.cpp:628` sets `TCP_NODELAY` for HTTP only).

So the *protocol* is already transport-agnostic in shape; the *data movement* is the gap.

### 3.2 Target design

`include/vegajet/transport.hpp` (new, `contract:` PR):

```cpp
namespace vegajet::transport {

enum class Kind : uint8_t { Loopback = 0, Tcp = 1, Xgmi = 2, RocE = 3 };
enum class Dtype : uint8_t { F16 = 0, BF16 = 1, F32 = 2, I32 = 3 };

struct Config {
    Kind kind = Kind::Loopback;
    uint32_t rank = 0, world = 1;
    std::string device;      // verbs device name, or "lo" for loopback
    std::string gid;         // RoCEv2 GID (index or address), empty = auto
    std::string peer;        // tcp: host:port list; roce: address list
    uint32_t qp_depth = 64, mtu = 4096, traffic_class = 96;
    uint32_t timeout_ms = 2000;
};

struct Buffer { void* ptr = nullptr; uint64_t bytes = 0; uint32_t flags = 0; };  // flags: device-resident
struct Reg    { uint32_t id = 0; void* key = nullptr; };                          // mr / rkey bundle

struct Stats { uint64_t bytes_sent, bytes_recv, ops, retries, timeouts; double us_last, us_p50; };

class ITransport {                       // one instance per rank, single progress thread
public:
    virtual ~ITransport() = default;
    virtual bool init(const Config&, std::string* err) = 0;
    virtual void shutdown() = 0;
    virtual bool reg(const Buffer&, Reg*, std::string* err) = 0;      // pin/register once
    virtual void dereg(Reg&) = 0;
    // In-place sum over count elements at reg offset; completes asynchronously, fence() waits.
    virtual bool allreduce_sum(uint64_t off, uint64_t count, Dtype, bool inplace) = 0;
    virtual bool allgather(uint64_t send_off, uint64_t recv_off, uint64_t bytes) = 0;
    virtual bool send(uint32_t dst, uint64_t off, uint64_t bytes, uint32_t tag) = 0;
    virtual bool recv(uint32_t src, uint64_t off, uint64_t bytes, uint32_t tag) = 0;
    virtual bool fence(uint64_t timeout_us) = 0;                     // all outstanding done
    virtual void progress() = 0;                                     // poll CQ / socket, non-blocking
    virtual Stats stats() const = 0;
    virtual const char* name() const = 0;
};
std::unique_ptr<ITransport> make_transport(Kind, std::string* why);
}
```

Design:

* **Keep the mailbox protocol, swap the wire.** A RoCE backend performs the same logical steps:
  `RDMA WRITE` the payload slice into the peer's registered payload region, then `RDMA
  WRITE_WITH_IMM` (or a 8-byte `WRITE`) into the peer's 64 B flag line. The peer's existing
  flag-poll loop keeps working unchanged; only the writer changes. That is the smallest possible
  diff to a working collective and it keeps parity tests meaningful.
* **Registration target, in order of preference:**
  1. The pinned userptr BO (`host_pinned_arena()` / `alloc_userptr_pinned`) → `ibv_reg_mr` on the
     same CPU VA. Zero copy on the GPU side (kernels already read that VA over PCIe), no dma-buf
     dependency, works on any NIC. **This is the v1 path.**
  2. A VRAM BO exported with `AMDKFD_IOC_EXPORT_DMABUF`
     (`struct kfd_ioctl_export_dmabuf_args{handle, flags, dmabuf_fd}`, `kfd_ioctl.h:506`, exported
     through `amdgpu_gem_prime_export` with `DRM_RDWR` when the BO is writable) → `ibv_reg_mr` on the
     dma-buf fd, which requires a NIC driver with dma-buf/peer-mem support (AMD documents exactly
     this for its own NICs, and RCCL's path is `NCCL_DMABUF_ENABLE=1`). **Spike first, then v2.**
     Runtime-probe: `ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &args)`; `ENOTTY`/`EINVAL` means "not this
     kernel/BO" and must degrade to (1), never fail the run.
* **Hierarchical allreduce for 8 cards / 2 nodes.** Two levels: intra-hive over XGMI/PCIe P2P (the
  existing push-only mailbox, ranks 0–3 / 4–7), then one 2-rank exchange over RoCE, then intra-hive
  broadcast. This is also the answer to `kMaxGpus = 4`: extend `AllReduceFlags`/`kMaxGpus` to 8 and
  keep the intra-hive algorithm unchanged. `planner::Plan` gains `tp_groups` (VJ-200 already models
  "a swarm of TP groups", `core/topology_planner.hpp:17-19`).
* **Progress thread.** One per rank, poll-on-CQ with a `sched_yield` backoff; no signals, no
  `ibv_get_cq_event` (fewer moving parts, and at 6 µs latencies the event path costs more than it
  saves).
* **Small-message path.** AllReduce payloads of 16 KiB must not go through a scatter/gather list;
  one WR per peer, `IBV_WR_RDMA_WRITE`, inline send when `≤ max_inline_data` (usually 220 B — so
  not inline at 16 KiB; keep the payload in a registered MR and post one WR).

### 3.3 Restated gate (physically checkable)

`2-node TP AR < 6 µs` becomes two numbers:

| Metric | Gate | Why |
|---|---|---|
| 4 KiB allreduce, 2 nodes, p50 | ≤ 6 µs | latency-dominated; achievable on 25 GbE |
| 16 KiB allreduce (one fp16 hidden), 2 nodes, p50 | ≤ 6 µs + bytes / measured_line_rate, and measured ≥ 0.9 × 2.97 GB/s at 25 GbE | transfer-dominated; 25 GbE floor is 5.52 µs wire |
| 2-node allreduce at 100 GbE, 16 KiB | ≤ 3 µs | the number that makes 6 µs meaningful |
| Correctness | sum of 2 ranks bit-identical to CPU reference at every size 4 B…8 MiB; 10⁴ iterations, zero retries | no silent numeric drift |

The PR must report the NIC and the measured line rate; a 25 GbE result is valid but must be labelled
as such, and the release note says "6 µs requires 100 GbE for ≥16 KiB messages".

### 3.4 Files and interfaces

| Action | Path | Symbols |
|---|---|---|
| add | `include/vegajet/transport.hpp` | `ITransport`, `Config`, `Buffer`, `Reg`, `Stats` |
| add | `core/transport/loopback.{hpp,cpp}` | two in-process ranks, shared-memory flags, injected latency |
| add | `core/transport/tcp.{hpp,cpp}` | blocking sockets, length-prefixed frames, `MSG_MORE`-free simple path |
| add | `core/transport/roce.{hpp,cpp}` | `#ifdef VJ_WITH_IBVERBS`, RC QPs, CQ poll, retry/timeout |
| add | `core/transport/registry.cpp` | `make_transport`, `VJ_TRANSPORT` env override |
| add | `tests/transport_conformance.hpp` | one conformance suite every backend must pass |
| extend | `core/kfd_runtime.hpp/.cpp` | `kMaxGpus = 8`; `export_dmabuf(KfdBuffer)`; `register_peer(...)` hand-off to a transport |
| extend | `core/topology_planner.hpp/.cpp` | `Plan::tp_groups`, `LinkKind::RocE` (or a separate `InterNode` flag) |
| extend | `CMakeLists.txt` | `option(VJ_WITH_IBVERBS OFF)`, `find_package`-less `find_library(ibverbs)` |

### 3.5 PR-sized steps

| PR | Content | Depends on | LOC |
|---|---|---|---|
| D401-1 | `transport.hpp` contract + `LoopbackTransport` + `transport_conformance.hpp` + `tests/test_transport_loopback.cpp` | VJ-104 | 220 + 260 + 180 |
| D401-2 | `TcpTransport` (same conformance suite) + `tests/test_transport_tcp.cpp` using `127.0.0.1` ephemeral ports | D401-1 | 420 |
| D401-3 | `kMaxGpus = 8`, hierarchical allreduce skeleton over the loopback transport, parity vs the current 2-rank result | D401-1 | 380 |
| D401-4 | `RoceTransport` part 1: device/GID discovery, QP create/connect, `reg_mr` on pinned arena, single `WRITE` + `fence` | D401-2 | 560 |
| D401-5 | `RoceTransport` part 2: allreduce (WRITE + WRITE_WITH_IMM flag), retries, `Stats`, timeout → fall back to TCP | D401-4 | 480 |
| D401-6 | dma-buf spike + `export_dmabuf()` (default OFF behind `--transport=roce-dmabuf`) | D401-5, rig | 300 |
| D401-7 | wire into `Runtime` behind `--tp-transport`; planner reports the chosen transport | D401-5 | 260 |

### 3.6 CPU-testable

```bash
ctest --test-dir build-cpu -R 'test_transport_loopback|test_transport_tcp|test_transport_conformance' --output-on-failure
VJ_TRANSPORT=tcp ./build/test_transport_tcp --ranks 2 --bytes 4,64,4096,16384,1048576 --iters 1000
```

* Conformance (all backends): allreduce sum equals the CPU reference for every size; `send/recv`
  with tags does not interleave; `fence()` returns only after completion; `stats().bytes_sent`
  equals the arithmetic expectation; `shutdown()` is idempotent; a second `init()` on the same
  config fails cleanly.
* Loopback: injected 5 µs latency produces `stats().us_p50` within ±20 %; a 0-latency run must not
  deadlock with 2 threads and 10⁴ iterations (this is the deadlock soak that catches flag-protocol
  bugs before any rig time).
* TCP: two processes over `127.0.0.1`, 8 MiB payload, byte-identical; killing the peer mid-transfer
  returns `false` with an error string and no hang (10 s cap).
* Hierarchical allreduce (D401-3): 8 loopback ranks summing a 16 KiB buffer equal the 8-way reference;
  forcing `tp_groups=4+4` produces the same result as one 8-rank group.

### 3.7 Rig-only

```bash
# 2 nodes, 25 GbE, one card each
tools/rig_queue.sh --cards 0 -- ./build/vj_ar_bench --transport roce --ranks 2 --bytes 4096 --iters 20000
tools/rig_queue.sh --cards 0 -- ./build/vj_ar_bench --transport roce --ranks 2 --bytes 16384 --iters 20000
# 8 cards in one node: hierarchical vs flat
tools/rig_queue.sh --rig -- ./build/vj_ar_bench --transport xgmi --ranks 8 --group 4 --bytes 16384
```

* Pass: the §3.3 table, plus `ib_write_bw` from `rdma-core` perftest on the same pair as the
  independent line-rate reference (`-s 16384 -q 4 -F`), and zero retries across 20 000 iterations.
* RoCEv2 requires a lossless fabric (PFC on the priority used, ECN marking on the switches). If the
  switches cannot do PFC, the run is invalid, not slow: record `retries > 0` as a failure and do not
  tune around it.
* Hardware gate: the issue is `hw:roce-nics`. Until the NICs exist, D401-1/2/3 land code-complete and
  the release note says "code-complete, not qualified" (AGENTS.md wording rule).

### 3.8 Iteration loop

1. Loopback conformance on every edit (seconds).
2. TCP two-process on every transport-touching edit (seconds).
3. One-card RoCE ping-pong once per day on the rig (`--cards 0`), 20 000 iterations, latency
   histogram in the PR.
4. Nightly 2-node AR matrix (4 KiB/16 KiB/1 MiB × 1 QP/4 QPs) when the second box exists.
5. Any `retries > 0` on a "green" run invalidates that run; investigate PFC/MTU before touching code.

### 3.9 Risks and fallbacks

| Risk | Fallback |
|---|---|
| No RoCE NICs in the window | TCP transport is the same interface and ships code-complete; loopback is the correctness oracle |
| `AMDKFD_IOC_EXPORT_DMABUF` unsupported for a BO type | pinned-host registration (path 1) is the default; dma-buf is an opt-in fast path |
| NIC has no dma-buf/peer-mem support | same: pinned host, GPU reads over PCIe (costs one extra hop, measured, not assumed) |
| PFC unavailable on the switch | TCP only; report it, don't pretend |
| 2-level allreduce bugs | keep flat ≤4 ranks as the default; `--tp-groups` opt-in until parity is proven |
| Latency gate unreachable at 25 GbE | restated gate (§3.3) with the line-rate term; escalate the NIC decision to the owner (VJ-103) |

### 3.10 Sources

* RoCEv2 needs a lossless fabric (PFC, ECN) — <https://enterprise-support.nvidia.com/s/article/roce-v2-considerations>,
  <https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-59/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE>
* GPUDirect RDMA on AMD via dma-buf (`--use_rocm_dmabuf`, `NCCL_DMABUF_ENABLE=1`) —
  <https://docs.amd.com/r/en-US/ug1801-ai-nic-pollara-400-ops-guide/GDR-using-DMA-BUF>
* `AMDKFD_IOC_EXPORT_DMABUF` → `amdgpu_gem_prime_export` —
  <https://www.mail-archive.com/amd-gfx@lists.freedesktop.org/msg85395.html>,
  <https://github.com/torvalds/linux/blob/master/include/uapi/linux/kfd_ioctl.h>
* Kernel P2P DMA provider model — <https://docs.kernel.org/driver-api/pci/p2pdma.html>
* Disaggregated-KV transport that made the same choices (RDMA, multi-NIC, DRAM/VRAM targets) —
  <https://kvcache-ai.github.io/Mooncake/design/architecture.html>

### 3.11 Done in branch `p/vj401` (CPU, verified here)

Landed against the *shipped* transport contract (`include/vegajet/transport.hpp` + the VJ-311
`pp::Link` frame ring), not the `ITransport` sketch in §3.4 — that sketch is not what the tree
builds, and the frozen header is owned elsewhere.

* `core/transport/verbs.hpp` — injectable verbs interface (`roce::Verbs`): device/GID discovery,
  PD/CQ/QP, `modify_qp` state transitions, MR registration, `post_send`/`post_recv`/`poll_cq`, all
  in VegaJet's own POD vocabulary. `roce::system_verbs()` resolves `libibverbs.so.1` with
  `dlopen`; `core/transport/verbs.cpp` mirrors the rdma-core 34 ABI locally (no rdma-core headers
  at build time) and compile-asserts it against `<infiniband/verbs.h>` wherever those headers
  exist. The fast-path verbs (`ibv_post_send`, `ibv_post_recv`, `ibv_poll_cq`) are `static inline`
  in rdma-core ≥ 17 and are *not* exported symbols, so the provider dispatch table
  (`ibv_context::ops`) is mirrored and called instead.
* `core/transport/roce_transport.{hpp,cpp}` — `RoceTransport : pp::Link`. Frames travel as RDMA
  SEND into a posted receive ring; the contract Copy face travels as single-sided RDMA WRITE into
  the peer's registered buffer and completes on the local CQ entry. A control TCP socket carries
  the QP parameters and registration table at `start()` and, after that, the small ACK/NACK that
  makes a SEND ticket mean "the peer has the frame" as the contract requires. MR registration
  cache keyed by (address, length); QP driven RESET→INIT→RTR→RTS; `wait()` reaps the CQ inline so a
  single WRITE stays inside the microsecond budget.
* Refusals carry new VJ-E codes: `VJ-E0049` (libibverbs unavailable), `VJ-E0050` (no device),
  `VJ-E0051` (no RoCEv2 GID), `VJ-E0052` (path MTU mismatch — local port or peer). Codes are in
  `docs/errors.json`, `core/error_catalog_data.inc` is regenerated, and `docs/TROUBLESHOOTING.md`
  has the four entries.
* Tests: `tests/fake_verbs.hpp` (in-process verbs backend with the VJ-311 `LinkModel` as its wire)
  plus `tests/test_transport_roce.cpp`, which runs the *same* suite the loopback and TCP links run
  (`tests/transport_conformance.hpp`, extracted from `tests/test_pp_transport.cpp`) and adds the
  RoCE-specific checks: the QP transition trace, MR cache reuse/deregistration, a direct RDMA
  WRITE, and the refusal paths. On a host with libibverbs but no port (like this VM) the dlopen
  path itself is exercised and `VJ-E0050` is asserted.
* `tools/vj_roce_ar_bench.cpp` — two-rank allreduce over RDMA WRITE (ring of receive slots, tag
  last). `--fake` proves it on CPU; `ops/rig_jobs/VJ-401.sh` carries the rig job with the < 6 µs
  4 KiB gate, and `MANUAL_RUN.sh` skips it as `hw:roce-nics`.

Not done here, by design: soft-RoCE was not created (needs root) so no rxe run happened; the
allreduce is a two-rank bench, not the D401-3 hierarchical collective in the engine; and
GPUDirect/dma-buf registration is still VJ-402/VJ-403 work.

Exact next step: on a host with two RoCE ports (or one `rxe` pair created as root), run job A from
`ops/rig_jobs/VJ-401.sh` with rank 1 on the second host; the gate is `avg_us < 6.0` at `--bytes
4096` with zero retries. After that, wire `RoceTransport` into the pipeline stage loop in place of
`TcpTransport` for the cross-node stage boundary and re-run `test_pp_pipeline`.

---

## 4. VJ-402 — disaggregated prefill/decode + radix prefix cache

### 4.1 Current state

Already built, and better than the issue assumes:

* `prefix::RadixCache` (`core/prefix_cache.hpp`) — block-aligned token-prefix tree, `match()` /
  `release()` / `insert()` / `alloc_snapshot()`, node-end snapshots for GDN/SSM recurrent state,
  refcounted `BlockPool` with LRU eviction of unpinned leaves.
* `paged::PagedKv` (`core/paged_kv.hpp`) — second, device-table-side prefix map with a hash chain
  (`chain(prev, tokens)`), COW of partial blocks, `KvStats{prefix_hit_tokens, evictions, cow_copies}`.
* `sched::RequestScheduler` (`core/request_scheduler.hpp`) — chunked prefill interleaved with decode,
  FCFS admission, prefix attach on admission, preemption with recompute, cancellation.
* `batch::ContinuousBatcher` (`core/cont_batch.hpp`) — the engine-side step loop with `check_invariants()`.
* `core/server.cpp` — OpenAI/Anthropic routes, SSE, `/metrics` with prefix-hit gauges defined in `core/metrics.hpp` (fed by whoever owns the cache).

Missing: a role split, a KV handoff, cross-node block identity, and a scheduler that can start a
sequence with N tokens already "computed elsewhere".

### 4.2 Target design

```
        ┌────────────── prefill node ──────────────┐        ┌────────────── decode node ─────────────┐
 req ──►│ Tokenize → RadixCache.match()            │        │ RadixCache.match() (grows over time)   │
        │  hit ? reuse locally : prefill chunk(s)   │        │  miss → accept shipped prefix          │
        │  insert(blocks) → export manifest         │──KV───►│  import blocks → insert() → decode     │
        └───────────────────────────────────────────┘  wire  └────────────────────────────────────────┘
                        ▲                                                    │
                        └──────────── prefix hit rate is the product ────────┘
```

Three pieces:

**(a) Role split, one binary.** `--role=hybrid|prefill|decode` in `cli/serve_cmd.cpp`
(`ServeConfig`), mapping to: hybrid = today; prefill = accept requests, prefill, ship, never sample
beyond the first token; decode = never prefill, wait for a manifest, then run `RequestScheduler` in
decode-only mode. Both roles run the same `OpenAiServer`, so the proxy story is a router recipe, not
new code.

**(b) KV handoff protocol — `core/kv_ship.{hpp,cpp}`**

```cpp
namespace vegajet::kvship {
struct Header {                     // fixed, little-endian, versioned, 48 B (static_assert)
    uint32_t magic = 0x564A4B56;    // 'VJKV'
    uint16_t version = 1, flags = 0;
    uint32_t block_tokens = 0, n_blocks = 0, n_tokens = 0;
    uint32_t kv_tier = 0;           // core/kv_cache.hpp KvTier: F16/Q8_0/Q4_0/TQ3
    uint32_t snap_bytes = 0;        // GDN/SSM state, 0 when absent
    uint64_t bytes_per_block = 0;
    uint64_t token_hash = 0;        // chain hash of the last full block (identity check)
    uint32_t reserved[4] = {};      // explicit padding: 48 B, 8-byte aligned
};
// Sends n_blocks contiguous device blocks + optional snapshot over ITransport.
bool ship(transport::ITransport&, const KvSource&, uint32_t dst_rank, const Header&, std::string*);
// Receives into freshly allocated BlockPool blocks and inserts into RadixCache.
bool receive(transport::ITransport&, prefix::RadixCache&, prefix::BlockPool&, const Header&,
             std::vector<prefix::BlockId>* out, std::string* err);
}
```

Rules:

* **Identity.** The token stream travels with the blocks (or its chain hash does); the receiver
  re-derives the chain and compares. Mismatch = discard, prefill locally, count
  `vj_kv_ship_rejected`. Never trust a remote hash as identity for token content (a 64-bit chain
  can collide; `paged_kv` already compares tokens for exactly this reason).
* **Layout.** Blocks are shipped in their storage order with a stride from the engine (the engine
  knows its KV block layout: `n_kv_heads × head_dim × 2 × block_tokens × dtype_bytes`). The manifest
  carries `bytes_per_block` and the receiver validates it against its own layout before allocating;
  a mismatch is a hard rejection, not a partial copy.
* **Compression.** Ship the tier the receiver will decode with — `core/kv_cache.hpp` already defines
  `KvTier{F16, Q8_0, Q4_0, TQ3}` and `kv::bytes_per_element`. Shipping F16 into a Q8_0 cache means
  requantizing on arrival (do it on the prefill node, before shipping).
* **Fallback always exists.** `--kv-ship=off` (default until proven) and any failure path
  (timeout, reject, transport error) falls back to local prefill. Disaggregation must never be the
  reason a request fails.

**(c) Scheduler + radix changes**

* `SchedulerConfig` gains `role`, `remote_prefix` (bool), `ship_timeout_ms`, `max_ship_in_flight`;
  `WorkItem` gains `prefix_ready_tokens` (tokens already resident, from either cache).
* Decode node admission: instead of `prefill_chunk` it issues `wait_prefix` work items; a sequence
  becomes schedulable when `prefix_ready_tokens == |prompt|` (or the fallback fires).
* Radix identity across nodes: `insert(tokens, n, blocks, snap, snap_tokens)` already takes the token
  array, so no API change is needed — the only requirement is that the *block content* matches
  `block_tokens` exactly.
* Metrics: `vj_kv_ship_bytes_total`, `vj_kv_ship_seconds`, `vj_kv_ship_rejected_total`,
  `vj_prefix_hit_tokens_total` (exists), plus TTFT split prefill-vs-wait.

### 4.3 Does it pay? (computed, this is the design's justification)

KV per token = `2 × layers × kv_heads × head_dim × dtype_bytes`. For 60 layers, 8 KV heads,
head_dim 128: 245 760 B/token = 240 KiB.

| Prompt | F16 KV | Q8_0 (~1.06 B/elem) | Prefill time @ 500 tok/s | Ship @ 25 GbE | Ship @ 100 GbE |
|---|---|---|---|---|---|
| 8 K | 1.88 GiB | 1.00 GiB | 16.4 s | 0.36 s | 0.09 s |
| 32 K | 7.50 GiB | 3.98 GiB | 65.5 s | 1.44 s | 0.36 s |

Columns 4–6 assume a 500 tok/s prefill (replace with the rig's measured rate) and ship the Q8_0 tier.
So shipping costs 2.2 % (25 GbE, Q8_0) to 4.1 % (F16) of the prefill it replaces — *provided* the decode
node does not then throw the blocks away. That is why the radix cache, not the transport, is the
feature: the second request with the same 32 K system prompt ships zero bytes and starts decoding
immediately.

### 4.4 Files and interfaces

| Action | Path | Symbols |
|---|---|---|
| add | `core/kv_ship.{hpp,cpp}` | `Header`, `ship()`, `receive()`, `KvSource` |
| extend | `core/request_scheduler.hpp/.cpp` | `SchedulerConfig::role/remote_prefix/ship_timeout_ms`, `WorkItem::prefix_ready_tokens`, decode-only path |
| extend | `core/prefix_cache.hpp/.cpp` | `insert_remote()` convenience, `stats().rejected` |
| extend | `cli/serve_cmd.hpp/.cpp` | `--role`, `--kv-ship=off|tcp|roce`, `--ship-timeout-ms`, `--peer` |
| add | `tools/vj_disagg_bench.cpp` | 2-process local disagg over loopback/TCP, TTFT + hit-rate report |
| extend | `core/metrics.{hpp,cpp}` | ship bytes/seconds/rejected, TTFT split |
| add | `tests/test_kv_ship.cpp`, `tests/test_scheduler_remote.cpp` | see below |

### 4.5 PR-sized steps

| PR | Content | Depends on | LOC |
|---|---|---|---|
| D402-1 | `kv_ship` header + encode/decode + `Header` validation + `tests/test_kv_ship.cpp` (round-trip, reject cases) | — | 240 + 220 |
| D402-2 | In-process handoff: two `BlockPool`s, one `RadixCache` each, ship/receive via a memcpy "wire"; assert identical block contents + `match()` equivalence | D402-1 | 320 |
| D402-3 | `SchedulerConfig::role` + decode-only admission + `prefix_ready_tokens`; CPU test with `MockBatchEngine` | D402-2 | 420 |
| D402-4 | `--role`, `--kv-ship`, `--peer` plumbing; `tools/vj_disagg_bench.cpp` two-process on `127.0.0.1` | D402-3, D401-2 | 380 |
| D402-5 | Real KV bytes: `download_from_vram` → ship → `upload_to_vram` → `insert`; rig test | D402-4 | 300 |
| D402-6 | RoCE path, metrics, TTFT split, dashboard rows | D402-5, D401-5 | 260 |
| D402-7 | Prefix-hit replay test: 8 requests sharing a 32 K prefix, decode node hit rate ≥ 0.9 from request 2 on | D402-6 | 200 |

`ir.hpp` is not touched. If a marker is ever needed for a "shipped prefix" boundary, it is a new op
registered through the VJ-204 hook, in its own PR.

### 4.6 CPU-testable (this is where most of VJ-402 is proven)

```bash
ctest --test-dir build-cpu -R 'test_kv_ship|test_scheduler_remote|test_prefix_cache|test_request_scheduler' --output-on-failure
./build/vj_disagg_bench --role-pair --transport loopback --prefix-tokens 32768 --requests 8 --mock
```

* `test_kv_ship`: encode→decode is byte-identical for `n_blocks ∈ {1, 2, 255}`; a wrong
  `bytes_per_block` is rejected with a specific error; a truncated stream is rejected without
  allocating; a version mismatch is rejected; `Header` is exactly 48 bytes (static_assert) and
  `offsetof(bytes_per_block) % 8 == 0`.
* `test_scheduler_remote`: a decode-only scheduler given `prefix_ready_tokens == |prompt|` never emits
  a prefill chunk; a timeout path emits local prefill and the sequence completes; cancellation during
  `wait_prefix` releases everything (`check_invariants()`).
* Radix handoff (D402-2): after import, `match()` on the same token prefix returns the same number of
  blocks; block contents are identical; a second import of the same prefix inserts zero new blocks
  (idempotent) and does not leak refs (`BlockPool::free_count()` unchanged).
* `vj_disagg_bench --mock`: 8 requests, 32 K shared prefix → hit rate from request 2 ≥ 0.9, and total
  prefill work drops by ≥ 5× vs no-cache. This is a *pure CPU* number and belongs in CI.

### 4.7 Rig-only

```bash
# same node, two processes (no NIC needed)
tools/rig_queue.sh --cards 0 -- ./build/vegajet serve <model-file> --role=prefill --port 8010 --kv-ship=tcp
tools/rig_queue.sh --cards 1 -- ./build/vegajet serve <model-file> --role=decode  --port 8020 --kv-ship=tcp --peer 127.0.0.1:8010
tools/rig_queue.sh --cards 2 -- python3 tools/vj_batch_client.py --url http://127.0.0.1:8020/v1/chat/completions --prompt "$(cat <32k-prefix>)" -n 200
```

* Pass: TTFT(disagg) ≤ TTFT(hybrid) × 1.05 for a 32 K prompt with a cold cache; with a warm decode-node
  cache, TTFT(disagg, hit) ≤ 0.5 × TTFT(hybrid) (the case the feature exists for); `vj_kv_ship_rejected_total == 0`;
  zero request failures across 200 requests.
* Byte-level check: decode output tokens for the same prompt+seed identical with `--kv-ship=on` and
  `off` (lossless handoff, no numeric change). Any divergence is a blocker, not a tolerance.

### 4.8 Iteration loop

1. `kv_ship` round-trip + radix handoff tests (milliseconds) on every edit.
2. `vj_disagg_bench --mock` in CI (hit-rate + prefill-work assertions).
3. Two-process TCP on one card pair once per day, 200 requests, record TTFT distribution.
4. RoCE path only after D401-5 is green; otherwise the WAN variant is untested and must be labelled so.

### 4.9 Risks and fallbacks

| Risk | Fallback |
|---|---|
| Shipping 32 K KV is slower than prefilling on the decode node | measure both; the router recipe only enables disagg for `prompt_tokens > threshold` read from `/vj/v1/plan` |
| Block layout changes between nodes (different TP degree, different KvTier) | reject on `bytes_per_block`/`kv_tier` mismatch, local prefill |
| Radix identity drift (hash chain differs) | token array comparison at insert time; count rejects in metrics |
| Decode node dies holding imported refs | refcounts are local; a new node re-prefills. No cross-process ownership |
| Prefix cache thrashes at 32 K × 8 slots | `evict_blocks()` exists; expose `--kv-blocks` and report the planned pool in `/vj/v1/plan` |

### 4.10 Done in branch (CPU part)

Landed on `p/vj402`, CPU only (no GPU on the lane). The GPU two-node run stays open; see the next step.

* **Role split, one binary.** `Config::role` (`--role both|prefill|decode`, `VJ_ROLE`, `role` file key; default
  `both`, validated in `core/config.cpp`) maps to `sched::Role`. `SchedulerConfig` gains `role` and
  `ship_timeout_ms`; `WorkItem` gains `prefix_ready_tokens`; `StepPlan` gains
  `awaiting_prefix`; `SchedulerStats` gains `prefix_waits`, `prefix_fallbacks`, `shipped_prefix_tokens`.
  `serve` keeps the role on the batch path and notes + runs as `both` without one.
* **Prefill role**: prefills, samples the first token, then finishes with `length` — it never decodes, because the
  KV belongs to the decode node.
* **Decode role**: `submit_remote(prompt, first_token, max)` parks the request in `wait_prefix` (listed in
  `plan.awaiting_prefix`, `awaiting_prefix()`); `prefix_ready(id, n)` with `n == |prompt|` makes it schedulable
  and it decodes from KV it never computed (no prefill chunk, `prefill_tokens == 0`). A partial prefix or a
  `ship_timeout_ms` expiry drops the shipped token and prefills locally, so disaggregation never fails a request.
* **`core/kv_ship.{hpp,cpp}`** — the 48 B manifest (`sizeof`/offset `static_assert`s) with request id, layer
  range (`layer_first`/`layer_last`), token range (`token_first`/`token_count`), `dtype` (the `kv::KvTier` the
  pages are stored in), `page_size`, `n_pages` and a CRC-32C `checksum` over the pages (plus magic/version/flags).
  This is the field set the lane brief names; §4.2(b)'s earlier sketch carried `token_hash`/`snap_bytes` instead,
  and identity is the token array, not a hash. `Geometry::page_bytes()` derives the receiver's expected page from
  its own layout, `validate()` rejects a magic/version/tier/page-size/range mismatch before any page is copied,
  `receive()` recomputes the CRC and refuses a bad payload.
* **Shipping** rides `transport::pp::Link` (the TCP and loopback endpoints of the contract): one frame per page,
  `FrameKind::Hidden` — a `Tensor` frame is resolved into a pre-registered destination buffer by the transport and
  never reaches `poll()`. The sender takes the pages from a `paged_kv` block table (so a non-contiguous table needs
  no gather), retries `Busy` until the deadline and reports `busy_retries`; a peer that stops draining ends in a
  `Timeout`, never a silent partial import.
* **Import**: `receive()` places a shipment only at the end of the prefix the decode node's `RadixCache` already
  holds (`match().tokens == token_first`), allocates from the `BlockPool` (evicting unpinned leaves when tight) and
  inserts the assembled prefix. Blocks of an already resident prefix are reused, so a second request with the same
  prefix allocates nothing and the prefill node ships only `[covered, |prompt|)`.
* **Tests** (`cmake/lanes/vj402.cmake`): `test_kv_ship` (manifest layout/validation, CRC agreement with
  `pp::crc32c`, page transfer over the real loopback link, suffix-only shipment behind a resident prefix, a
  corrupted manifest and a corrupted page — both rejected with nothing imported, an untrusted gap, an idempotent
  re-ship, `Busy` retries then a `Timeout`, an undersized page store) and `test_scheduler_remote` (mock model whose
  KV bytes are a pure function of token and position and whose next token depends on the stored prefix, so decode
  output equality is evidence: prefill role stops after one token, shipped pages equal both the source and a
  single-node local computation byte for byte, decode output equals the single-node continuation, second request
  ships fewer bytes and reuses 8 prefix blocks, timeout fallback reproduces the reference without the shipped
  token, cancel while waiting). Observed: `4 tests passed` for
  `ctest -R '^(test_kv_ship|test_scheduler_remote|test_request_scheduler|test_serve_cli)$'`.

**Exact next step (owner/GPU lane):** add the peer endpoint to `cli/serve_cmd.cpp` (`--kv-ship=prefill|decode` +
`--kv-peer HOST:PORT`, `--kv-ship-timeout-ms`, `--kv-ship=off` default) that drives, outside the engine step:
prefill node → after the request finishes, `kvship::ship()` of its block table; decode node → `kvship::receive()`
into a `BlockPool`/`RadixCache` sized by `--kv-blocks`, then `prefix_ready(id, |prompt|)`. Then queue
`ops/rig_jobs/VJ-402.sh` (two boxes, same model, `--role prefill` / `--role decode`) and compare TTFT/tok-per-s on
the pair against the single-node run at 32 K and 8 K prompts.

### 4.11 Sources

* DistServe (goodput, phase interference, placement by bandwidth) — <https://arxiv.org/abs/2401.09670>,
  <https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>
* Mooncake / vLLM disaggregated prefill-decode (producer/consumer roles, transfer engine) —
  <https://kvcache-ai.github.io/Mooncake/design/architecture.html>,
  <https://docs.vllm.ai/en/latest/features/mooncake_connector_usage/>
* vLLM automatic prefix caching (block hash = parent hash + block tokens + extra, only full blocks) —
  <https://docs.vllm.ai/en/stable/design/prefix_caching>
* SGLang radix cache / unified radix cache (hybrid models: FULL, SWA, MAMBA state) —
  <https://www.sglang.io/blog/unified-radix-cache>,
  <https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py>
* SGLang paper (RadixAttention) — <https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf>

---

## 5. VJ-403 — extract `libvegajet-kfd` + freeze `sdk-v1`

### 5.1 Current state

* `kfd::Runtime` (`core/kfd_runtime.hpp:272`) is a single class with 50+ methods spanning three
  layers: **device** (`open`, `init`, `scan_gfx906_topology`, `alloc_vram`, `alloc_userptr_pinned`,
  `map_to_gpus`, `create_aql_queue`, `enqueue_kernel`, `submit_batch`, `dispatch_sync/async`,
  `upload_to_vram`, `download_from_vram`, `load_hsaco*`, `wait_idle`), **memory policy**
  (`KfdArena` tiers, `reserve_va`, `Mark/rollback`), and **engine glue** (`execute(ops::OpGraph)`,
  `execute_plan(ops::StepPlan, OpBinderFn)`).
* 19 translation units include `kfd_runtime.hpp` (all of `models/ornith/*`, `cli/*`, `core/*`, 6
  tests). No `include/` directory exists. `vegajet_core` is a STATIC library; no visibility flags, no
  version script, no SONAME, no ABI check in `.github/workflows/`.
* `VEGAJET_CPU_ONLY=1` stubs every entry point (`kfd_runtime.cpp:261,288,299`), which is what makes a
  CPU-only build possible — and what makes the ABI testable without a GPU.

### 5.2 Target design — the cut, then the package

**Layer cut (the actual work):**

```
libvegajet-kfd (SHARED, AGPL, C ABI)        libvegajet / vegajet (static, internal C++)
├── KfdDevice                               ├── Runtime  (facade, keeps 19 call sites unchanged)
│   open/init/scan/topology                 │     └── owns a KfdDevice
│   bo alloc/free/map/unmap/userptr         ├── execute()/execute_plan()  ← ops::* stays here
│   arena tiers, reserve_va                 ├── models/*, scheduler, server
│   aql queue create/destroy/dispatch       └── transport glue
│   hsaco load/validate (0-spill assert)
│   export_dmabuf, sync
└── vj_kfd_* C ABI (C ABI-1)
```

`Runtime` becomes a thin facade: every existing method forwards to `KfdDevice`, so the 19 consumers
do not change in the same PR (that is what keeps the diff reviewable). `execute`/`execute_plan` stay
in `Runtime` and are implemented with `KfdDevice` primitives; they are *not* exported.

**C ABI — `include/vegajet/kfd.h`:**

```c
#define VJ_KFD_ABI_VERSION 1
typedef struct vj_kfd_device vj_kfd_device;   /* opaque */

typedef struct vj_kfd_device_info {
    uint32_t struct_size;      /* = sizeof(vj_kfd_device_info) */
    uint32_t gpu_id;
    uint32_t cu_count;
    uint32_t isa;              /* VJ_KFD_ISA_GFX906 | GFX908 | GFX900 */
    uint64_t vram_bytes;
    uint64_t unique_id;
    uint32_t link_mask;        /* bit i: direct link to device i */
    uint32_t flags;
} vj_kfd_device_info;

typedef struct vj_kfd_buffer { uint64_t va; uint64_t bytes; uint32_t gpu_mask; uint32_t flags; } vj_kfd_buffer;
typedef struct vj_kfd_dispatch {
    uint32_t struct_size;
    uint32_t gpu_id;
    const char* kernel_name;
    const void* kernarg;  uint32_t kernarg_bytes;
    uint32_t grid[3], block[3];
    uint32_t flags;
} vj_kfd_dispatch;

int  vj_kfd_open(vj_kfd_device** out, uint32_t gpu_id, char* err, size_t err_cap);
void vj_kfd_close(vj_kfd_device*);
int  vj_kfd_info(const vj_kfd_device*, vj_kfd_device_info*);
int  vj_kfd_alloc(vj_kfd_device*, uint64_t bytes, uint32_t flags, vj_kfd_buffer*);
void vj_kfd_free(vj_kfd_device*, vj_kfd_buffer*);
int  vj_kfd_upload(vj_kfd_device*, const vj_kfd_buffer*, uint64_t off, const void* src, uint64_t n);
int  vj_kfd_download(vj_kfd_device*, const vj_kfd_buffer*, uint64_t off, void* dst, uint64_t n);
int  vj_kfd_dispatch(vj_kfd_device*, const vj_kfd_dispatch*, uint64_t* signal_out);
int  vj_kfd_wait(vj_kfd_device*, uint64_t signal, uint64_t timeout_ns);
int  vj_kfd_export_dmabuf(vj_kfd_device*, const vj_kfd_buffer*, int* fd_out);
const char* vj_kfd_last_error(void);   /* thread-local, valid until the next call */
```

Non-negotiables: no C++ in the header, no exceptions across the boundary (every entry point is
`noexcept`-wrapped in the .cpp), `struct_size` in every struct the caller passes, opaque handle only,
ownership documented per call ("`vj_kfd_alloc` returns a buffer the caller must `vj_kfd_free`"),
thread-safety stated per function (dispatch is thread-safe, `vj_kfd_close` is not).

**Packaging and ABI freeze:**

```
sdk/
├── abi/libvegajet-kfd-1.0.abidump      # abidw baseline, committed
├── libvegajet-kfd.map                  # version script
├── include/vegajet/kfd.h               # mirror of include/vegajet/kfd.h (installed)
└── examples/alloc_dispatch.c           # built in CI against the shared lib
```

`CMakeLists.txt`:

```cmake
add_library(vegajet_kfd SHARED core/kfd_device.cpp core/kfd_capi.cpp)
target_compile_options(vegajet_kfd PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
target_link_options(vegajet_kfd PRIVATE
    -Wl,--version-script=${CMAKE_SOURCE_DIR}/sdk/libvegajet-kfd.map -Wl,-soname,libvegajet-kfd.so.1)
set_target_properties(vegajet_kfd PROPERTIES VERSION 1.0.0 SOVERSION 1)
```

Version script:

```
VJ_KFD_1.0 { global: vj_kfd_*; local: *; };
```

ABI gate in CI (deterministic, no GPU):

```bash
abidw --no-show-locs build/libvegajet-kfd.so.1.0.0 > /tmp/current.abidump
abidiff --suppressions sdk/abi/suppressions.txt sdk/abi/libvegajet-kfd-1.0.abidump /tmp/current.abidump
nm -D --defined-only build/libvegajet-kfd.so.1.0.0 | awk '{print $3}' | sort > /tmp/exports
diff -u sdk/abi/exports-1.0.txt /tmp/exports
```

Pass = `abidiff` omits removed/changed symbols and the `nm` list matches exactly (this catches
`std::` leakage, which `abidiff` alone tolerates). A deliberate break requires a new symbol version
(`VJ_KFD_2.0`) and goes in its own PR labelled `abi-break:`.

### 5.3 Files and interfaces

| Action | Path | Notes |
|---|---|---|
| move | `core/kfd_runtime.{hpp,cpp}` → `core/kfd_device.{hpp,cpp}` + facade in `core/kfd_runtime.*` | mechanics only, no behaviour change |
| add | `include/vegajet/kfd.h` | C ABI, `contract:` PR |
| add | `core/kfd_capi.cpp` | ABI impl over `KfdDevice`; error strings, no exceptions |
| add | `sdk/libvegajet-kfd.map`, `sdk/abi/*`, `sdk/examples/alloc_dispatch.c` | packaging |
| add | `scripts/abi_gate.sh` | abidw/abidiff/nm, exit non-zero on break |
| add | `.github/workflows/abi.yml` | runs on every PR touching `core/kfd_*`, `include/vegajet/**`, `sdk/**` |
| add | `docs/sdk/ABI_POLICY.md` | semver, deprecation (≥2 minor), what counts as a break |
| extend | `CMakeLists.txt` | shared lib target, install rules (`lib`, `include/vegajet`) |

### 5.4 PR-sized steps

| PR | Content | Depends on | LOC |
|---|---|---|---|
| D403-1 | Mechanical split: `core/kfd_device.{hpp,cpp}` (device half), `Runtime` facade forwards; **zero** behaviour change; CPU + one-card smoke | — | ~600 (move) |
| D403-2 | `include/vegajet/kfd.h` + `core/kfd_capi.cpp` for open/close/info/alloc/free/upload/download | D403-1, VJ-104 | 180 + 380 |
| D403-3 | Dispatch/wait/export_dmabuf in the ABI + `sdk/examples/alloc_dispatch.c` built and run in CI against a mock device | D403-2 | 300 |
| D403-4 | Shared-lib target, version script, visibility, SONAME, install rules; `nm -D` whitelist test | D403-2 | 160 |
| D403-5 | `scripts/abi_gate.sh` + `abi.yml` + first `abidump` baseline + `docs/sdk/ABI_POLICY.md` | D403-4 | 220 |
| D403-6 | `sdk-v1` tag (owner), docs page, CHANGELOG entry "ABI frozen at VJ_KFD_1.0" | D403-5, VJ-404 | 80 |

The split in D403-1 is a move, not a rewrite: `git diff -M` must show ≥90 % rename similarity, and the
PR description states "no behaviour change" with the parity evidence that proves it.

### 5.5 CPU-testable

```bash
cmake -S . -B build-cpu -DVEGAJET_CPU_ONLY=ON && cmake --build build-cpu -j
ctest --test-dir build-cpu -R 'test_kfd_capi|test_kfd_abi' --output-on-failure
./scripts/abi_gate.sh build-cpu
```

* `test_kfd_capi` — `vj_kfd_open` on a CPU-only build returns a device handle whose
  `vj_kfd_info` reports `isa=0`/`vram_bytes=0` and `vj_kfd_alloc` returns `VJ_KFD_ENODEV`; every
  entry point with a null handle returns an error instead of crashing; `vj_kfd_last_error()` is
  non-empty after a failure and stable until the next call.
* `test_kfd_abi` — `sizeof`/`offsetof` for every public struct asserted against a committed table
  (this is the guard that catches an accidental field insertion even before `abidiff` runs);
  `nm -D` contains only `vj_kfd_*`; `readelf -d` shows `SONAME libvegajet-kfd.so.1`.
* `sdk/examples/alloc_dispatch.c` compiles with `-std=c11 -Wall -Wextra -Werror` against
  `include/vegajet/kfd.h` alone (this proves the header is C-clean, which no C++ test can).
* `abidiff` against the committed baseline: exit 0 on an unchanged tree; a deliberately added field
  in a test branch must fail the gate (do this once, in a throwaway commit, and record the output).

### 5.6 Rig-only

```bash
tools/rig_queue.sh --cards 0 -- ./build/vj_kfd_abi_smoke        # open → alloc 256 MiB → upload/download → free
tools/rig_queue.sh --cards 0 -- LD_LIBRARY_PATH=build ./build/sdk_example_dispatch
```

* Pass: `vj_kfd_upload`/`download` round-trip 256 MiB byte-identical; dispatch+wait completes a
  trivial kernel with a signal; `export_dmabuf` returns a valid fd that `fstat` reports as a dma-buf
  (or `VJ_KFD_ENOTSUP`, which the test accepts and records); no leak across 100 open/close cycles
  (`/proc/self/fd` count stable, BO count from `amdgpu` debugfs unchanged if readable).

### 5.7 Iteration loop

1. `test_kfd_capi` + `test_kfd_abi` + `abi_gate.sh` on every edit (seconds, CPU).
2. One-card smoke after any change inside `core/kfd_device.*`.
3. Every ABI-affecting PR: `abi_gate.sh` in the PR body, plus a one-paragraph note in
   `docs/sdk/ABI_POLICY.md` if the policy itself needed interpretation.
4. Freeze: tag only after VJ-404's gate night, by the owner.

### 5.8 Risks and fallbacks

| Risk | Fallback |
|---|---|
| The split drags `ops::*` into the shared lib | the facade keeps `execute*` out of the ABI from day one; if a consumer needs it, it gets a separate `libvegajet` (C++) |
| `-fvisibility=hidden` breaks an internal use | internal targets link the static `vegajet_core`, not the shared lib |
| ABI gate too strict to iterate | policy: additive changes are fine within `VJ_KFD_1.0`; only removals/signature changes bump the version |
| Kernel uapi drift (`kfd_ioctl.h` fields) | ABI is ours, not the kernel's; the struct fields we expose are stable by construction |
| Licence tension | `libvegajet-kfd` is AGPL like the engine; permissive client headers only if VJ-103 picks option B (see §8) |

### 5.9 Sources

* `ld` VERSION script syntax (symbol versioning) — <https://sourceware.org/binutils/docs/ld/VERSION.html>
* libabigail `abidiff`/`abidw` practice, suppressions — <https://developers.redhat.com/articles/2024/05/20/application-binary-interface-compatibility-testing-libabigail>,
  <https://developers.redhat.com/blog/2020/04/02/how-to-write-an-abi-compliance-checker-using-libabigail>
* abi-compliance-checker / abi-dumper stack (secondary check) — <https://abicheck.github.io/abicheck/reference/examples/case13_symbol_versioning>
* Docking contract that this ABI implements — `docs/specs/DOCKING_SDK.md`

### 5.10 Done in branch — VJ-403

* `core/kfd_device.hpp` is ops-free; the existing device implementation remains
  in `core/kfd_runtime.cpp`, with device method bodies moved mechanically to
  `kfd::Device`. `core/kfd_runtime.hpp` retains the source-compatible inherited
  facade. `core/kfd_execute.cpp` keeps both executor bodies in `vegajet_core`,
  never in the shared object. Existing callers, including the frozen oracle,
  are unchanged. GPU behavior is not yet qualified.
* `cmake/lanes/vj403.cmake` adds real `vegajet_kfd` only for GPU builds and an
  always-available CPU `vegajet_kfd_stub`; hidden visibility, explicit version
  map `VEGAJET_KFD_1`, SONAME 1, no undefined symbols, and install rules.
* The task brief's v1 surface is `include/vegajet/kfd.h`: owned opaque context,
  buffer and queue handles; init/devices/alloc/map/free/load/launch/wait, sized
  descriptors, fixed error values and TLS errors. The larger engine draft in
  `c_api.h` stays draft. This implements the brief's surface rather than every
  illustrative future method in §5.2 (dma-buf export is not part of this v1).
* `abi/vegajet_kfd.symbols` and the generated public-only libabigail baseline
  freeze exports/layouts. `tools/abi_check.sh` always checks nm, optionally checks
  abidw/abidiff, or explicitly prints SKIP. C tests assert layouts and CPU errors;
  a fake device backend tests wrapper ownership/dispatch/timeout/retry without
  claiming GPU execution. Negative ABI tests reject unexpected symbols and a
  changed descriptor size. Independent fixtures also isolate one added export
  and one removed export while preserving all remaining symbol versions. Header
  dependency and symbol checks enforce layering. New C++ is clang-formatted.
* Rebased onto the current integration branch; retained VJ-217 packaging while
  keeping the VJ-403 build/ABI/enumeration steps directly after J0.
* `sdk/examples/kfd_devices.c` links only the shared library. MANUAL_RUN runs
  its build and the device-free ABI gate immediately after J0, then enumerates
  exactly one selected device through the queue. Standalone spec:
  `ops/rig_jobs/VJ-403.sh`. Policy: `docs/sdk/ABI_POLICY.md`.

**Exact next step:** owner runs `ops/rig_jobs/MANUAL_RUN.sh`, returns the
VJ-403 ABI/enumeration logs plus J2 parity/performance/ECC evidence, reviews the
new C contract, and only then creates the `sdk-v1` tag. No GPU run or tag was
performed by this branch.

---

## 6. VJ-404 — v1.0-rc gate (procedural)

**Gate night: Day 21, whole rig, conductor session. No agent tags anything.**

### 6.1 Entry conditions

* Dependencies green: VJ-400, VJ-402, VJ-403, VJ-313 (Phase C gate). Any red → the gate is deferred,
  the date moves, scope does not.
* `main` CI green on every ref; `git ls-remote --heads origin` shows only `main`; release branch cut
  the morning of the gate.

### 6.2 Gate checklist (each line has one owner and one artifact)

| # | Gate | Command | Pass | Artifact |
|---|---|---|---|---|
| 1 | Build matrix | `cmake -S . -B b -DVEGAJET_CPU_ONLY=ON` and the GPU build | both green, `-Werror` | CI link |
| 2 | Unit + integration | `ctest --test-dir build-cpu --output-on-failure` | 100 % pass | CI link |
| 3 | Parity | reference set run via `tools/rig_queue.sh --rig` | 129/129 bit-exact | rig JSON |
| 4 | Perf | scorecard vs v0.3.0 baseline | no regression > 1 % (or justified + owner-approved) | `scorecard.py` output |
| 5 | Zero spill | ELF audit + load-time assert | 0 B private segment on every kernel | `isa_audit.py` report |
| 6 | ECC | 6 RAS blocks during the gate job | 0 UE / 0 DE delta | rig JSON |
| 7 | Privacy | `tools/privacy_audit.sh` | exit 0, no findings (**currently fails on the `CLAUDE.md`/`GEMINI.md` symlinks — see §7**) | CI log |
| 8 | ABI | `./scripts/abi_gate.sh` | exit 0, `nm` whitelist exact | CI log |
| 9 | Capacity mode | `vj_capacity_bench` emulated plan | efficiency ≥ 0.90, prediction ±10 % **or** documented refusal | bench JSON |
| 10 | Disagg | `vj_disagg_bench` 200 requests | 0 failures, 0 rejects, TTFT gate §4.7 | bench JSON |
| 11 | Transport | 2-node AR matrix | §3.3 table, or "code-complete, unqualified" label | bench JSON |
| 12 | Docs | README numbers from scorecard only; `CHANGELOG.md`; release notes | no unsourced number | links |
| 13 | SDK | `sdk-v1` ABI dump committed, example builds | yes | link |

### 6.3 Release mechanics

1. `release/v1.0-rc` from `main`; freeze merges to that branch only.
2. Gate night: run 1–13 in order; any failure stops the sequence (no partial gate).
3. Owner reviews the report, then tags `v1.0-rc` and publishes the release with the AGPL text and the
   "code-complete vs qualified" table per hardware item.
4. Rollback: `v0.3.0` remains the supported release; the rc branch is deleted if the gate fails twice.

### 6.4 Failure policy

* A gate failure is either fixed or **downgraded in writing** (release note states it), never silent.
* No gate may be waived by an agent. Only the owner may downgrade, and only with the reason recorded
  in the release notes.

---

## 7. VJ-102 — hygiene sweep (procedural, with verified current state)

Verified today (read-only) against `github.com/VelaguezSzpiech/vegajet`:

| Item | State now | Remaining action |
|---|---|---|
| Remote branches | Only `refs/heads/main` | Done. Local worktrees still hold 35 branches — archive the merged ones as tags or delete them; never touch another agent's branch (AGENTS.md) |
| PR #1 | `release/v1.2` — **CLOSED** (not merged) | Done. Leave a one-line comment explaining why it was closed (superseded), so the history is legible |
| Discussions | Enabled (`hasDiscussionsEnabled: true`) | Post the "gfx906 testers wanted" thread with `doctor --report` instructions; pin it |
| AGPL release text | Latest release `v0.1.2-agpl` carries AGPL wording; `LICENSE` is AGPL-3.0; GitHub license detection = `agpl-3.0` | Done for v0.1.2. v0.1.0-alpha.1 pre-release is still published with the withdrawn bundle — delete the release **and** its tag |
| PolyForm text | 1 hit: `CONTRIBUTING.md:7` (relicensing provenance note) | Reword to "the previous noncommercial licence" so `grep -rn "PolyForm" .` returns 0 (the checklist gate) |
| METRICS_MANIFEST.json | Absent | Add: per-file counts (lines, tests, kernels) generated by a script (`tools/metrics_manifest.py`), README numbers generated from it, CI check that it is current |
| DCO | No DCO file, no bot, no `Signed-off-by` requirement; `CONTRIBUTING.md` says inbound=outbound | Add `.github/workflows/dco.yml` (or the Probot DCO app), require `Signed-off-by` in `CONTRIBUTING.md`, note the exception for the pre-relicensing history |
| Privacy audit | **Fails today**: `tools/privacy_audit.sh:39` rejects symlinks (`-f && ! -L`), and `CLAUDE.md`/`GEMINI.md` are committed symlinks to `AGENTS.md` (mode 120000, added by the fleet-kit setup step in `04_HARNESS_RUNBOOK.md` §2) | Fix one of: allow tracked symlinks whose realpath stays inside the repo (preferred: single source of truth), or replace them with real one-line pointer files. Re-run until `rc=0`; then add `abi` + `dco` to the same required-check list |

### 7.1 Exact commands and pass criteria

```bash
git fetch --all --prune && git ls-remote --heads origin        # → exactly one line: refs/heads/main
gh pr list -R VelaguezSzpiech/vegajet --state all              # → PR #1 CLOSED, comment present
gh release view v0.1.0-alpha.1 -R VelaguezSzpiech/vegajet       # → must 404 after deletion
gh release delete v0.1.0-alpha.1 -R VelaguezSzpiech/vegajet --yes --cleanup-tag
grep -rn "PolyForm" . ; echo "hits=$?"                         # → no output, exit 1 (grep: no match)
tools/privacy_audit.sh ; echo "rc=$?"                          # → rc=0 (today: rc=1, "unexpected non-file: CLAUDE.md")
# Discussions are GraphQL-only (no REST endpoint)
gh api graphql -f query='mutation($r:ID!,$c:ID!){createDiscussion(input:{repositoryId:$r,categoryId:$c,title:"gfx906 testers wanted",body:"..."}){discussion{url}}}' \
  -f r="$(gh api repos/VelaguezSzpiech/vegajet --jq .node_id)" -f c="<category-id>"
```

Pass: every line above matches its arrow; `gh run list --limit 20` shows green on `main`; the new
`dco` and `abi` checks are required on `main` (branch protection), and a test PR without
`Signed-off-by` is rejected by the DCO check (prove it once, close the PR).

Ordering: release/tag cleanup → CONTRIBUTING reword → DCO → METRICS_MANIFEST → Discussions post.
Each is a separate small PR except the release deletions (no code).

---

## 8. VJ-103 — owner: licensing decision + hardware order (procedural)

### 8.1 Licensing decision (blocks VJ-221, VJ-403 packaging, and every "dock anything" claim)

Input: `docs/specs/DOCKING_SDK.md` §"Licensing decision". Output: `LICENSING.md`, merged, with:

1. **Which option** — A (all AGPL, network API is the boundary), B (AGPL engine + permissive client
   SDKs/bindings/plugin headers — recommended), or C (AGPL + linking exception for the C ABI; needs
   sole authorship, which the provenance note in `CONTRIBUTING.md` establishes for pre-relicensing
   commits only — new contributions need a CLA for C).
2. **Consequence table**, one row per artifact: `libvegajet-kfd.so`, `include/vegajet/*.h`,
   Python/Rust bindings, plugin headers, the OpenAPI spec, the CLI. For each: licence, and whether a
   third party can link it from MIT code.
3. **Inbound rule**: DCO (recommended with A or B) or CLA (required for C). The DCO bot in §7 must
   match this decision — do not ship the bot before the decision.
4. **A one-paragraph "what we tell users"** for the README, so the answer is not buried in a spec.

Deadline matters: under option B, VJ-403's headers can be MIT while the `.so` stays AGPL, and that
changes what CI must check (SPDX per file). Under option A, `include/vegajet/*.h` carries AGPL and the
`SDK` section of the README must say "AGPL-compatible projects only".

### 8.2 Hardware order (blocks VJ-401 qualification, gfx908 parity, XGMI transport)

Order list, with the reason each one gates a specific acceptance:

| Item | Gates | Note |
|---|---|---|
| 2× 25/100 GbE RoCE NICs + switch ports with PFC | VJ-401 §3.3, §6 gate #11 | 100 GbE needed for the 16 KiB / ≤3 µs line; 25 GbE only proves latency |
| Second test box (same platform class) | VJ-401, VJ-402 real 2-node | loopback/TCP proves code, not fabric |
| 1× MI100 (gfx908) | VJ-204/405 gfx908 parity | new ISA: every `.hsaco` rebuilt and reverified |
| 1× MI60 or Radeon Pro VII | family profiles (VJ-210), 16 GB card behaviour | same ISA, different VRAM/board |
| XGMI bridge | XGMI transport >2 cards, 8-card hierarchical AR | rare and often costs more than a card; quote it separately (audit §5) |

Rules: no "supported" claim before a qualification record exists (AGENTS.md); orders are recorded in
`docs/specs/HARDWARE_SUPPORT.md` status column as `ordered`/`arriving`/`qualified`.

---

## 9. VJ-104 — owner: approve contracts (the only blocking human step)

Approve, in this order, within the 2 h SLA on Day 1:

1. `include/vegajet/planner.hpp` — `Plan`, `HwProfile` reference, `Residency`, `CapacityPlan`,
   `explain()`. Check: can `capacity_plan()` express every refusal this plan describes (§2.2b)?
2. `include/vegajet/transport.hpp` — `ITransport`, `Config`, `Buffer/Reg`, `Stats`. Check: is the
   pinned-host registration path expressible without a dma-buf dependency (§3.2)?
3. `include/vegajet/ir.hpp` — from VJ-204. Phase D adds nothing; approve only if the op-registration
   hook is enough for a KV-import marker.
4. `OffloadBackend` (from the A0 brief) with the DDR implementation sketched in §2.2c.

Review checklist for a contract PR: no C++ types in headers intended for C consumers; `struct_size`
first field; every pointer's ownership stated; thread-safety stated per function; no exceptions across
the boundary; no `std::string` in a C struct; a version constant; an `explain()`/error-string path for
every refusal.

**If VJ-104 slips:** D400-5, D401-1, D403-2 are blocked (they define the headers). D400-1/2, D401-2's
transport internals, D402-1/2, D403-1 can proceed — which is exactly why those are first in §10.

---

## 10. Integration order, test matrix, iteration loop

### 10.1 Order (fastest path, dependencies honoured)

```
week 1   D403-1 (split, no behaviour change)      D400-1 → D400-2 (loader I/O)
         D402-1 → D402-2 (kv_ship, in-process)    D401-1 (loopback + conformance)
week 2   D400-3 → D400-4 (streaming load)          D401-2 (tcp) → D401-3 (hierarchical AR)
         D402-3 → D402-4 (role split, 2-process)   D403-2 → D403-4 (C ABI + shared lib)
week 3   D400-5 → D400-6 (capacity plan + DDR)     D401-4 → D401-5 (RoCE, when NICs exist)
         D402-5 → D402-6 (real KV bytes, metrics)  D403-5 (ABI gate) → D403-6 (tag)
gate     VJ-404
```

Why this order: the three cheapest CPU-provable foundations (loader rows, loopback transport, KV
manifest) unblock the expensive parts; the ABI split is a move and must not wait for hardware; RoCE
and dma-buf are the only items that can be legitimately blocked on hardware.

### 10.2 Test matrix

| Layer | Runs on | Frequency | Time budget |
|---|---|---|---|
| Unit (row source, kv_ship, transport conformance, capi/abi, capacity plan) | CPU, CI | every push | < 60 s |
| Integration (2-process TCP, mock disagg, hierarchical AR on loopback) | CPU, CI | every push | < 120 s |
| One-card smoke (loader, ABI smoke, AR ping-pong) | rig, `--cards 0` | per PR | < 10 min |
| Emulated capacity matrix | rig, 3 cards, night | nightly | < 45 min |
| 2-node / 8-card / RoCE | rig, whole, night | nightly when hw present | < 60 min |

### 10.3 Iteration loop (per PR)

1. Red test first (unit, CPU) — no PR without a failing assertion it turns green.
2. `cmake --build build-cpu` + `ctest -R <new test>` (seconds).
3. Full CPU ctest (must stay 100 %).
4. `tools/privacy_audit.sh` (must be 0) and `clang-format`/lint.
5. If GPU-touching: one-card rig run, attach the queue JSON.
6. PR body per AGENTS.md template, with "Contract touched: none | link".
7. Handoff note: status, next step, blockers.

### 10.4 Definition of done (per task)

* New code has a CPU test that fails without it.
* Any rig claim has a queue JSON attached.
* Contract changes are in their own approved PR.
* Metrics exist for the new behaviour (if it can regress, it must be observable).
* A handoff note lets the next agent continue without reading the diff.

---

## 11. Risk register (Phase D, ranked)

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| 1 | Capacity mode cannot hit 20 tok/s at any honest cold fraction | VJ-400 headline fails | emulated gate + planner refusal path + published curve; the audit's law is enforced in code, not in prose |
| 2 | RoCE latency gate unreachable at 25 GbE | VJ-401 acceptance | restated gate (§3.3), NIC order in VJ-103 |
| 3 | No NICs / no second box | VJ-401/402 unqualified | TCP + loopback ship code-complete; label "code-complete, not qualified" |
| 4 | dma-buf registration unsupported by NIC or kernel | fast path unavailable | pinned-host registration is the default path; dma-buf opt-in |
| 5 | ABI extraction turns into a refactor | VJ-403 slips | facade keeps 19 call sites unchanged; move-only PR with rename detection |
| 6 | `O_DIRECT` semantics differ per filesystem | loader slow or fallback | content-equality tests, `direct()` reported, buffered path always available |
| 7 | KV shipping costs more than prefill | VJ-402 negative result | threshold from `/vj/v1/plan`, radix reuse is the actual win; measure, then gate the router recipe |
| 8 | Hybrid-model state (GDN/SSM) not ship-ready | disagg wrong for those models | `RadixCache` snapshots exist; ship `snap_bytes` in the manifest and reject when absent |
| 9 | Agent collisions on `kfd_runtime.*` (four lanes touch it) | merge pain | D403-1 lands first and owns the file; others rebase on it |
| 10 | Gate night fails on an unowned item | v1.0-rc slips | §6 checklist has one owner per line; entry conditions are explicit |

---

## 12. Sources (all read for this plan)

1. io_uring fixed buffers, registration/pinning, `READ_FIXED` — <https://kernel-internals.org/io-uring/fixed-buffers>
2. io_uring measured trade-offs (when registration and depth pay) — <https://arxiv.org/html/2512.04859v1>
3. AMDKFD userptr / HMM, `ALLOC_MEMORY_OF_GPU` batch — <https://lwn.net/Articles/1052806/>
4. Kernel P2P DMA provider model — <https://docs.kernel.org/driver-api/pci/p2pdma.html>
5. KFD uapi (`AMDKFD_IOC_EXPORT_DMABUF`) — <https://github.com/torvalds/linux/blob/master/include/uapi/linux/kfd_ioctl.h>
6. dma-buf export from KFD (implementation patch) — <https://www.mail-archive.com/amd-gfx@lists.freedesktop.org/msg85395.html>
7. AMD GPUDirect RDMA with dma-buf (`--use_rocm_dmabuf`) — <https://docs.amd.com/r/en-US/ug1801-ai-nic-pollara-400-ops-guide/GDR-using-DMA-BUF>
8. AMD GDR with peermem and dma-buf — <https://docs.amd.com/r/en-US/ug1854-vulcano-800-custom-ai-nic-ops-guide/GDR-with-peermem-and-DMA-BUF>
9. RoCEv2 lossless fabric requirements — <https://enterprise-support.nvidia.com/s/article/roce-v2-considerations>
10. RoCE QoS/PFC configuration reference — <https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-59/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE>
11. DistServe (OSDI'24) — <https://arxiv.org/abs/2401.09670>, <https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>
12. Mooncake architecture (RDMA transfer engine, DRAM/VRAM/NVMe pool) — <https://kvcache-ai.github.io/Mooncake/design/architecture.html>
13. vLLM disaggregated prefill/decode connector — <https://docs.vllm.ai/en/latest/features/mooncake_connector_usage/>
14. vLLM automatic prefix caching design (block hash chain) — <https://docs.vllm.ai/en/stable/design/prefix_caching>
15. SGLang unified radix cache (FULL/SWA/MAMBA components) — <https://www.sglang.io/blog/unified-radix-cache>
16. SGLang `radix_cache.py` — <https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py>
17. SGLang / RadixAttention paper — <https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf>
18. `ld` version scripts — <https://sourceware.org/binutils/docs/ld/VERSION.html>
19. libabigail ABI compatibility testing — <https://developers.redhat.com/articles/2024/05/20/application-binary-interface-compatibility-testing-libabigail>
20. Building an ABI checker with libabigail — <https://developers.redhat.com/blog/2020/04/02/how-to-write-an-abi-compliance-checker-using-libabigail>
21. abi-compliance-checker / symbol versioning case — <https://abicheck.github.io/abicheck/reference/examples/case13_symbol_versioning>

**In-repo references used throughout:** `AGENTS.md`, `docs/archive/masterplan/02_AUDIT.md` (§7 RAM law, §5
XGMI/hardware), `docs/archive/masterplan/03_ROADMAP_v2.md` (standing gates), `docs/archive/masterplan/03_ROADMAP_v3_SPRINT.md`
(Phase D window), `docs/specs/DOCKING_SDK.md` (licence options, three docking surfaces),
`docs/archive/briefs/A0_contracts_claude.md` (contract list), `backlog/ISSUES_v3_SPRINT.csv` (acceptance
strings), `backlog/WEEK1_CHECKLIST.md` (hygiene commands).
