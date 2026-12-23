// vj_engram_t0_prefetch.hpp -- t=0 asynchronous Engram prefetch for DeepSeek-V4.1-Flash.
//
// PROBLEM
//   The two Engram layers of DeepSeek-V4.1-Flash (config.json: "engram_layer_ids": [1, 14]) inject
//   n-gram rows into the residual stream at layer 1 and layer 14.  A row is 264 B (256 B F8_E4M3
//   payload + 8 B F8_E8M0 scales) and each position needs 2 x 24 rows.  The tables are ~202.8 GB and
//   are randomly addressed, so at t=0 -- the first token of a turn, or the first token after a long
//   think pause, when nothing of the table is warm anywhere -- the loader's synchronous read of those
//   two layers' hash windows sits squarely on the critical path of the first decode step.
//
// WHAT THIS ADDS
//   Two calls.  Submit everything both layers need before layer 0 launches, then join per layer:
//
//     vj::T0Prefetcher pf;
//     pf.open(sources, tables, cfg, &err);           // once, at model load
//     ...
//     pf.submit_t0_prefetch(token_ids);              // t=0, BEFORE layer 0   (never blocks)
//     ... layer 0 compute ...                        // the window the reads hide in
//     pf.await_layer_engram(1);                      // at layer 1  (no-op if it already landed)
//     pf.await_layer_engram(14);                     // at layer 14
//
//   await_layer_engram(1) returns as soon as LAYER 1's windows are in, even while layer 14's are
//   still on the device: completion is counted per layer, not per batch.
//
// DESIGN
//   1. Host-RAM LRU first.  Every (layer, row) is probed in the w9/w19 host-RAM row cache
//      (vj::RowLru, the exact class EngramPrefillCache uses, same key layout (layer_slot<<32)|row).
//      Rows that are resident are copied out of RAM in submit_t0_prefetch and issue NO I/O at all;
//      a step whose 48 rows are all resident issues zero SQEs and its await is pure bookkeeping.
//      Misses are inserted into the LRU when their layer is assembled, so a repeated token costs
//      nothing (measured: the "LRU-hit (0 I/O)" arm of bench_t0_prefetch).
//   2. Hash ids come from the existing vj::HashPlanner (bit-exact port of inference/engram.py), fed
//      the raw token ids, so what is prefetched is exactly what the model will index.
//   3. Row addressing comes from the existing EngramStreamer::split_address()/address(), i.e. the
//      same aligned-window math w19 already validated against the safetensors header: payload at
//      weight_offset + row*256, scales at scale_offset + row*8, each covered by its own aligned
//      window, scale windows coalesced by sharing the sector.
//   4. By default every window of BOTH layers goes into one io_uring submission
//      (a single io_uring_enter with to_submit = n_windows).  Two independent read sets, one queue
//      operation, so the device sees layer 1 and layer 14 together on its first pass instead of
//      paying two queue-warmup round trips.  Per-layer completion is tracked in user_data, so the
//      batch can be joined layer by layer. For multi-token misses split_layer_submit drives the
//      first source to CQ completion on the helper before issuing the second source.
//   5. Transport is plain IORING_OP_READ + O_DIRECT into our own aligned arena.  No fixed/registered
//      buffers are used anywhere in this translation unit, and no source file is opened with a
//      synchronous flag.
//      That is a hard requirement of the target volume: the deployment volume is ntfs3 (see `mount`),
//      which accepts open(O_DIRECT)/pread(O_DIRECT) but fails the registered-buffer opcode with
//      EFAULT.  w19's EngramStreamer used for the address math is therefore opened with
//      EngramStreamer::Config::registered_buffers = false, which pins its probe chain to
//      "io_uring+O_DIRECT" (plain READ).  See RESULTS.md.
//   6. Fallback: if io_uring_setup() fails (ENOSYS, seccomp, io_uring_disabled) or the target tree
//      refuses O_DIRECT, the same batch is served by one pread worker thread, so submit_t0_prefetch
//      keeps its non-blocking contract.  The fallback is announced once, loudly, on stderr, and is
//      reported by backend_name().
//
// STATE MACHINE (per decode step)
//
//        Idle --submit_t0_prefetch()--> InFlight --all windows reaped--> Ready
//          ^                              |                              |
//          |                              |  (second submit while        | await_layer_engram(last)
//          |                              |   InFlight is IGNORED:       |
//          |                              |   dup_submits_ignored++)    |
//          +------------------------------+------------------------------+
//
//   * Idle: no step in progress.  submit_t0_prefetch() builds the batch, issues it and moves to
//     InFlight (or straight to Ready when every row was an LRU hit and no I/O was needed).
//   * InFlight: the batch is queued.  submit_t0_prefetch() called again from any thread within the
//     same step returns immediately and issues nothing: the step is idempotent, there is no
//     double-issue and no second read of the same window.
//   * Ready: all windows of both layers have been reaped and assembled; awaits are pure state
//     checks.  A submit that arrives in Ready is treated as the next step (auto-reset): nothing is
//     in flight, so there is nothing it could double-issue.
//   * await_layer_engram(l) is legal in every state.  In Idle it is a documented no-op that only
//     bumps await_without_submit; awaiting a layer that already landed costs a state check plus the
//     copy of that layer's rows into the caller's buffer (no syscall at all, because completion is
//     read straight out of the shared CQ ring instead of through an enter() system call).
//   * discover, per step: which rows were LRU hits, how many windows were issued, when each layer
//     landed relative to the await, and the submit() cost (asserted small by the benchmark).
//
// THREADING
//   One T0Prefetcher per decode stream.  submit_t0_prefetch()/await_layer_engram() must be called
//   from the thread that owns the prefetcher unless T0Config::allow_cross_thread is set (it then
//   takes an internal mutex).  The pread fallback owns one internal worker thread.
#ifndef VJ_ENGRAM_T0_PREFETCH_HPP
#define VJ_ENGRAM_T0_PREFETCH_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/vj_engram_iouring.hpp"
#include "core/vj_engram_prefill_cache.hpp"  // vj::RowLru -- the w9/w19 host-RAM row cache

namespace vj {

struct T0Config {
  // Largest token_ids vector one submit may carry.  Windows per position = 2 layers x 24 cols x
  // (payload + scale) = up to 96, so 8 positions need up to 768 SQEs.  A turn's first token is 1.
  size_t max_positions = 8;
  // Ring capacity (rounded up to a power of two by the kernel).  Must be >= the window count of a
  // full batch, otherwise submit_t0_prefetch() refuses it: even split submits reserve the whole ticket.
  size_t ring_entries = 2048;
  size_t lru_bytes = size_t(64) << 20;  // host-RAM row cache; 0 disables it
  bool use_lru = true;
  // Synthetic-table support, same convention as PrefillCacheConfig::io_fold_rows: the I/O row for a
  // hash id is row_id % io_fold_rows[layer_slot] (0 = identity, the real checkpoint's case).  Dedup
  // and LRU keys always use the REAL hash id.  Empty => fold by TableSource::n_rows, which is a
  // no-op for a table whose row count matches the hash table.
  std::vector<uint64_t> io_fold_rows;
  bool force_pread = false;         // benchmark knob: exercise the fallback path
  // Run the single io_uring_enter() on an internal helper thread instead of on the caller.
  // This is not a micro-optimisation: on a filesystem whose O_DIRECT path does not advertise
  // nowait (this box's ext4 mount is one), the kernel issues a plain READ SQE inline in the thread
  // that calls enter(), so a 48-row batch blocks the caller for the whole device service time
  // (measured 0.7-5.0 ms).  With the flag on, submit_t0_prefetch() pays a hand-off (~2-10 us) and
  // the batch is on the wire while the caller runs layer 0.  On ntfs3 the same enter() already
  // returns in 30-400 us; the hand-off is then pure overhead but still only a few microseconds.
  bool submit_on_thread = true;
  // Alternative: mark every SQE IOSQE_ASYNC so the kernel offloads it to io-wq.  Keeps the submit
  // non-blocking without a helper thread, but on this hardware it costs a lot of batch latency
  // (io-wq workers issue blocking reads).  Measured; off by default.
  bool submit_offload = false;
  double submit_block_warn_us = 200.0;  // asserts in stats: submit_block_events
  bool verbose = false;             // report the chosen path and the fallback on stderr
  bool allow_cross_thread = false;  // takes an internal mutex around the API
  // Offline unit-test seam (never armed in production): while this returns true for a layer's
  // slot index, that layer's CQEs are parked on arrival without advancing its completion count,
  // so the other layer can be awaited and assembled independently exactly as if those reads were
  // still in flight on the device.
  bool (*test_hold_layer_fn)(void* ctx, size_t layer_slot) = nullptr;
  void* test_hold_layer_ctx = nullptr;
  // Prioritize the first source on multi-token, two-source misses. Wait for its
  // CQEs on the helper, then submit the tail without waiting for the caller.
  bool split_layer_submit = false;
  bool split_single = false;      // the same for one position (raw step): the second source is issued only when the first is complete
  bool trace_layer_wait = false;  // report first await per source, including helper join
  void (*test_before_second_submit)(void*) = nullptr;
  // At open, trade part of lru_bytes for immutable split-tensor scales. All sources must
  // fit with >=64 MiB left for rows; otherwise keep the original two-read miss path.
  bool preload_scales = false;
  // Shrink 256 B split payload windows only on descriptors that pass a direct
  // 512/1024 B read probe. Keep the original page-aligned arena and stride.
  bool sector_weights = false;
};

enum class T0State { Idle, InFlight, Ready };

struct T0LayerStats {
  uint64_t lookups = 0;      // 24 * n_pos
  uint64_t unique_rows = 0;  // after in-step dedup
  uint64_t lru_hits = 0;
  uint64_t windows = 0;      // SQEs issued for this layer
  uint64_t bytes = 0;        // aligned bytes requested for this layer
  uint64_t io_errors = 0;
  bool landed_before_await = false;  // the layer was already complete when await_layer_engram ran
  double submit_to_landed_us = 0;    // submit_t0_prefetch entry -> this layer's last CQE
  double await_us = 0;               // cost of await_layer_engram() for this layer
};

struct T0Stats {
  uint64_t steps = 0;                  // submits that actually issued a batch
  uint64_t dup_submits_ignored = 0;    // idempotent re-submits inside one step
  uint64_t await_without_submit = 0;   // awaits in state Idle
  uint64_t reads_issued = 0;
  uint64_t bytes_issued = 0;
  uint64_t lru_hits = 0;
  uint64_t lru_puts = 0;
  uint64_t no_io_steps = 0;            // batches that issued 0 SQEs (all rows resident)
  double last_submit_us = 0;           // wall time inside submit_t0_prefetch()
  double max_submit_us = 0;
  double last_submit_enter_us = 0;     // submission calls only, excluding any prefix GETEVENTS wait
  uint64_t submit_calls = 0;           // io_uring_enter submission calls (not GETEVENTS)
  uint64_t submit_block_events = 0;    // submits slower than submit_block_warn_us
  T0LayerStats layer[2];
};

class T0Prefetcher {
 public:
  T0Prefetcher();
  ~T0Prefetcher();
  T0Prefetcher(const T0Prefetcher&) = delete;
  T0Prefetcher& operator=(const T0Prefetcher&) = delete;

  // sources: one TableSource per engram layer, in the same order the hash tables list them
  // (layer 1 then layer 14 for the real checkpoint).  Both interleaved and split-tensor sources are
  // accepted; the split layout is what the real shards contain.
  bool open(const std::vector<TableSource>& sources, const HashTables& tables, const T0Config& cfg,
            std::string* err);
  void close();
  bool is_open() const;

  // ------------------------------------------------------------------ the two integration points
  // Submits both engram layers' reads for token_ids.  Returns after the single io_uring_enter (or
  // after handing the batch to the pread worker): it never waits for completion, and it never
  // blocks on the device.  Idempotent per step -- see the state machine above.
  void submit_t0_prefetch(const std::vector<int32_t>& token_ids);
  // Use [n_pos][n_layers][n_cols] row IDs from a shared external history planner instead.
  void submit_t0_prefetch_ids(const uint32_t* row_ids, size_t n_pos);

  // Joins the layer identified by its MODEL layer id (1 or 14).  Returns as soon as that layer's
  // rows are in host RAM, even if the other layer is still on the device.  Costs nothing but a state
  // check when the layer already landed.
  void await_layer_engram(int layer_id);

  // ------------------------------------------------------------------------ additive inspection
  // Layer rows, [n_pos][n_cols] of row_bytes (264) each, assembled and owned by the prefetcher.
  // Valid from the matching await_layer_engram() until the next submit that starts a new step.
  bool layer_rows(int layer_id, const uint8_t** rows, size_t* n_pos, size_t* n_cols) const;
  // Non-blocking, syscall-free completion check straight off the shared CQ ring.
  bool layer_complete_now(int layer_id) const;

  // Sequence position the next token_ids are hashed at (the reference implementation's start_pos).
  // Default 0; reset_sequence() also forgets the n-gram history.
  void set_sequence_position(size_t pos);
  void reset_sequence();
  // Forces the next submit to be treated as a new step (only needed by a caller that deliberately
  // never awaits one of the two layers).
  void reset_step();

  T0State state() const;
  const T0Stats& stats() const;
  T0Stats stats_snapshot() const;  // safe between layer joins on the pread fallback
  void reset_stats();
  const std::string& last_error() const;
  const char* backend_name() const;  // "io_uring(O_DIRECT,READ)" or "pread(worker)"
  const std::string& io_path() const;
  size_t align() const;
  size_t slot_bytes() const;
  size_t ring_entries() const;
  bool using_lru() const;
  size_t lru_size() const;
  double now_us() const;

 private:
  void submit(const int32_t* tokens, const uint32_t* row_ids, size_t n_pos);
  struct Impl;
  Impl* p_ = nullptr;
};

}  // namespace vj

#endif  // VJ_ENGRAM_T0_PREFETCH_HPP
