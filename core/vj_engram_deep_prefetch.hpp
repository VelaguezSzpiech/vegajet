// vj_engram_deep_prefetch.hpp -- multi-ticket (2..4 deep) asynchronous Engram prefetch pipeline.
//
// WHAT THIS ADDS OVER vj_engram_t0_prefetch
//   The t0 prefetcher owns one io_uring ticket at a time.  Every new batch drains the previous one
//   (awaiting both layers and inserting into the row LRU) before its own SQEs are issued, so the
//   NVMe service time of a root hint or of the next prompt chunk serialises in front of the next
//   batch's reads.  On ntfs3 its helper thread also serialises layer 14 behind layer 1 completions
//   (split_layer_submit waits for the whole prefix before issuing the tail).
//
//   This engine keeps up to `depth` (2..4) independent tickets alive at once:
//     * each ticket owns a private landing arena (quad-buffered host RAM) and its own per-layer
//       completion state; SQE user_data is tagged (ticket slot, generation, layer, window);
//     * every ticket is issued as ONE io_uring_enter with all windows of both layers, queued on a
//       FIFO helper so issue latency of a younger ticket overlaps GPU compute of an older one;
//     * row-level in-flight dedup: a row already requested by an older live ticket is not issued
//       again; the younger ticket records a dependency and copies the assembled row when it lands;
//     * a hot-n-gram RAM ring cache (set-associative, fixed size, separate L1/L14 budgets) sits in
//       front of the big LRU so recurring 4-gram rows cost no hash-shard probe and never wait on a
//       cold stream; landed rows are still inserted into the LRU for long-term residency.
//
// Transport is identical to the t0 engine: plain IORING_OP_READ + O_DIRECT (never READ_FIXED; the
// deployment volume is ntfs3), split-tensor two-region addressing from EngramStreamer, optional
// scale preload and sector-granule weight windows, with a pread worker fallback when io_uring is
// unavailable.  No liburing dependency; raw syscalls only.

#ifndef VJ_ENGRAM_DEEP_PREFETCH_HPP
#define VJ_ENGRAM_DEEP_PREFETCH_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/vj_engram_iouring.hpp"

namespace vj {

struct DeepConfig {
  size_t max_positions = 16;   // largest n_pos one ticket may carry
  size_t depth = 3;            // concurrent tickets, clamped to 2..4
  size_t lru_bytes = 0;        // host-RAM RowLru budget; 0 disables it
  size_t hot_l1_rows = 8192;   // hot-n-gram ring entries for source slot 0 (model layer 1)
  size_t hot_other_rows = 2048; // hot-n-gram ring entries for the remaining layer slots
  std::vector<uint64_t> io_fold_rows;  // same synthetic folding convention as T0Config
  bool force_pread = false;
  bool submit_on_thread = true;
  bool preload_scales = false;
  bool sector_weights = false;
  bool verbose = false;
  // Offline test seam: while this returns true for a layer slot, that layer's CQEs are parked on
  // arrival without advancing its completion count (proves per-layer isolation and that both
  // layers were submitted before any wait).
  bool (*test_hold_layer_fn)(void* ctx, size_t layer_slot) = nullptr;
  void* test_hold_layer_ctx = nullptr;
};

struct DeepLayerStats {
  uint64_t lookups = 0;
  uint64_t unique_rows = 0;
  uint64_t lru_hits = 0;
  uint64_t hot_hits = 0;
  uint64_t dedup_hits = 0;   // rows served by an older in-flight/landed ticket
  uint64_t windows = 0;
  uint64_t bytes = 0;
  uint64_t io_errors = 0;
  bool landed_before_await = false;
  double await_us = 0;
};

struct DeepStats {
  uint64_t tickets = 0;
  uint64_t tickets_released = 0;
  uint64_t reads_issued = 0;
  uint64_t bytes_issued = 0;
  uint64_t lru_hits = 0;
  uint64_t hot_hits = 0;
  uint64_t dedup_hits = 0;
  uint64_t submits = 0;        // io_uring_enter submission calls (0 for all-hit tickets)
  uint64_t no_io_tickets = 0;  // tickets that issued 0 SQEs
  uint64_t max_in_flight = 0;  // high-water concurrent live tickets
  uint64_t creates = 0;
  uint64_t hold_events = 0;
  DeepLayerStats layer[4];
};

class DeepPrefetcher {
 public:
  DeepPrefetcher();
  ~DeepPrefetcher();
  DeepPrefetcher(const DeepPrefetcher&) = delete;
  DeepPrefetcher& operator=(const DeepPrefetcher&) = delete;

  bool open(const std::vector<TableSource>& sources, const HashTables& tables, const DeepConfig& cfg,
            std::string* err);
  void close();
  bool is_open() const;

  // ids layout matches HashPlanner: [n_pos][n_layers][n_hash_cols].  Non-blocking apart from
  // planning/dedup/window build on the caller thread.  Returns a ticket handle >= 0, or -1 on
  // error.  When all `depth` slots are occupied the oldest ticket is drained to make room.
  int submit_ids(const uint32_t* ids, size_t n_pos, std::string* err);

  // Per-layer completion.  `wait_layer` reaps the shared CQ ring, waits only for this layer's
  // completions (and any older ticket this one depends on), assembles the layer rows and inserts
  // them into the caches.  `layer_complete_now` is a syscall-free CQ peek; a layer whose rows are
  // all host hits or resolved dependencies is complete immediately.
  bool wait_layer(int ticket, size_t layer_slot, std::string* err);
  bool layer_complete_now(int ticket, size_t layer_slot) const;
  // Contiguous assembled [n_pos][n_cols][row_bytes] view; valid until release(ticket).
  bool layer_rows(int ticket, size_t layer_slot, const uint8_t** rows, size_t* n_pos, size_t* n_cols) const;

  // Non-blocking.  The slot stays allocated until every outstanding CQE of the ticket has been
  // reaped and assembled into the caches; a later submit()/wait_layer()/poll() recycles it.
  void release(int ticket);
  void poll();  // reap posted completions and recycle finished retired tickets
  // True while `ticket` names a live slot/generation (a handle evicted by backpressure is stale).
  bool ticket_alive(int ticket) const;

  DeepStats stats_snapshot() const;
  void reset_stats();
  const std::string& last_error() const;
  const char* backend_name() const;
  size_t depth() const;
  size_t max_positions() const;
  size_t max_ticket_windows() const;
  size_t ticket_arena_bytes() const;

 private:
  struct Impl;
  Impl* p_ = nullptr;
};

}  // namespace vj

#endif  // VJ_ENGRAM_DEEP_PREFETCH_HPP
