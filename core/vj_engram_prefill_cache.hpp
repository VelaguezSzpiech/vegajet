// vj_engram_prefill_cache.hpp -- chunk-deduplicated, LBA-sorted, double-buffered Engram prefill
// reads with a host-RAM hot-n-gram LRU, layered on w5's vj::EngramStreamer (io_uring O_DIRECT).
//
//   chunk k tokens --HashPlanner--> M x 2 x 24 (layer,row) lookups
//        |  dedup inside the chunk            (M*48 -> U unique keys)
//        |  host-RAM LRU probe                (U -> misses; hit payloads are copied out immediately)
//        |  misses -> EngramStreamer::prefetch_rows, ascending (file, offset), shared windows
//        v
//   wait_and_gather_chunk(): wait CQEs, insert misses into the LRU, scatter to every duplicate slot
//
// Intended prefill loop (chunk k+1 NVMe reads hide behind chunk k GPU compute):
//
//   ChunkHandle h = cache.prefetch_chunk_async(ids[0]);                 // before chunk 0 starts
//   for k: cache.wait_and_gather_chunk(h, pinned_dst);                  // ~0 when the window was long enough
//          cache.release_chunk(h);
//          if (k + 1 < n) h = cache.prefetch_chunk_async(ids[k+1]);     // issue BEFORE launching chunk k
//          launch_gpu_chunk(k, pinned_dst);                             // ~250 ms
//
// The same API serves decode (M = 1 / M = 6): a chunk whose 48*M rows are all LRU hits submits no I/O
// at all and wait_and_gather_chunk returns after the memcpy.
//
// Threading: one chunk producer thread per cache (prefetch/wait/gather/release from one thread).  With
// Config::async_submit the cache additionally owns one internal worker that is the only thread that
// submits to / waits on the EngramStreamer; the producer only touches the streamer (row_at/release)
// for a chunk that has already landed, under an internal lock.
// The LRU itself is sharded; every shard has a mutex.  Config::single_writer = true removes the
// locks when the caller guarantees one thread (the fast path).  lookup_row() is safe to call from
// other threads only when single_writer is false.
//
// SPLIT-TENSOR SOURCES (w19)
//   The cache is layout-agnostic: it stores 264-byte entries either way.  When the streamer's
//   sources are split tensors (payload + scales in two tensors, as the real checkpoint stores them),
//   wait_and_gather_chunk() assembles `weight[256] || scale[8]` from the two pool pointers into the
//   LRU slab and into the gathered buffer, so row()/lookup_row() consumers are unchanged.
#ifndef VJ_ENGRAM_PREFILL_CACHE_HPP
#define VJ_ENGRAM_PREFILL_CACHE_HPP

#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <string>
#include <vector>

#include "core/vj_engram_iouring.hpp"

namespace vj {

// ---------------------------------------------------------------------------- host-RAM LRU
// Fixed-size rows, exact LRU per shard, O(1) get/put (intrusive doubly-linked list + chained hash).
// Memory per entry = row_bytes + 24 (node) + ~4..8 (bucket).  Slab and node array are malloc'd, not
// zeroed: pages are only touched as the cache fills.
class RowLru {
 public:
  RowLru() = default;
  ~RowLru();
  RowLru(const RowLru&) = delete;
  RowLru& operator=(const RowLru&) = delete;

  // capacity_bytes is the total footprint budget (slab + nodes + buckets).
  bool init(size_t capacity_bytes, size_t row_bytes, size_t shards, bool single_writer);

  // key = (layer_slot << 32) | row_id.  get() copies the payload to dst and promotes to MRU.
  bool get(uint64_t key, uint8_t* dst);
  // put() inserts (evicting the LRU tail when full); an existing key is promoted and overwritten.
  void put(uint64_t key, const uint8_t* src);
  // Residency probe: no copy, no MRU promotion (the following get() promotes).  Used by the T0
  // planner so an all-hit step copies each row exactly once (straight into the assembled buffer).
  bool contains(uint64_t key);

  size_t capacity_entries() const { return capacity_entries_; }
  size_t size() const;
  size_t bytes_per_entry() const { return bytes_per_entry_; }
  uint64_t evictions() const;
  void clear();

 private:
  struct Node {
    uint64_t key;
    int32_t prev, next, hnext;
    int32_t pad_;
  };
  struct Shard {
    std::mutex mu;
    uint8_t* slab = nullptr;
    Node* nodes = nullptr;
    int32_t* buckets = nullptr;
    size_t cap = 0, used = 0, count = 0, nbuckets = 0;
    int32_t head = -1, tail = -1;  // head = MRU
    uint64_t evictions = 0;
  };
  static uint64_t mix(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ull;
    k ^= k >> 33;
    return k;
  }
  Shard& shard_of(uint64_t h) { return *shards_[(h >> 48) % shards_.size()]; }
  void unlink(Shard& s, int32_t i);
  void push_front(Shard& s, int32_t i);
  bool get_locked(Shard& s, uint64_t key, uint64_t h, uint8_t* dst);
  void put_locked(Shard& s, uint64_t key, uint64_t h, const uint8_t* src);

  std::vector<std::unique_ptr<Shard>> shards_;
  size_t row_bytes_ = 0, bytes_per_entry_ = 0, capacity_entries_ = 0;
  bool single_writer_ = false;
};

// ---------------------------------------------------------------------------- chunk cache
struct PrefillCacheConfig {
  size_t lru_bytes = size_t(1) << 30;  // 0 disables the LRU (dedup + sorted reads only)
  size_t lru_shards = 1;
  bool single_writer = false;          // true: LRU takes no locks
  bool dedup = true;                   // false only for ablation benchmarks
  // true: a worker thread owns io_uring submission + completion wait, so prefetch_chunk_async returns
  // after dedup + LRU probe (CPU, ~ms).  false: the caller's thread submits (io_uring_enter blocks for
  // roughly the whole batch once it exceeds the device queue depth: measured 190-330 ms at M=512/1024
  // on SATA), i.e. NOT asynchronous for big chunks.
  bool async_submit = true;
  // Benchmark / synthetic-table support: I/O row = row_id % io_fold_rows[layer_slot] (0 = identity).
  // Dedup and LRU keys always use the REAL row id.
  std::vector<uint64_t> io_fold_rows;
};

struct PrefillCacheStats {
  uint64_t chunks = 0;
  uint64_t lookups = 0;        // sum M*layers*cols
  uint64_t unique = 0;         // after in-chunk dedup
  uint64_t lru_hits = 0;       // unique rows served from RAM
  uint64_t misses = 0;         // unique rows sent to NVMe
  uint64_t nvme_reads = 0;     // io_uring reads actually issued (after window sharing)
  uint64_t bytes_read = 0;     // aligned bytes requested from the device
  uint64_t no_io_chunks = 0;   // chunks that needed no NVMe at all
  // [w19] split-tensor accounting: every miss is a payload read plus a scale read, and scale rows
  // sharing a 512 B sector collapse into one of those reads.
  uint64_t weight_reads = 0;
  uint64_t scale_reads = 0;
  uint64_t two_region_chunks = 0;
  double plan_us = 0, dedup_us = 0, probe_us = 0, submit_us = 0, wait_us = 0, insert_us = 0, scatter_us = 0;
};

using ChunkHandle = int32_t;  // -1 = invalid

class EngramPrefillCache {
 public:
  EngramPrefillCache();
  ~EngramPrefillCache();
  void stop_worker();
  EngramPrefillCache(const EngramPrefillCache&) = delete;
  EngramPrefillCache& operator=(const EngramPrefillCache&) = delete;

  // `streamer` and `tables` must outlive the cache.  The streamer's pool (Config::queue_depth, max
  // 65535 slots) must hold the misses of every chunk in flight.
  bool open(EngramStreamer* streamer, const HashTables* tables, const PrefillCacheConfig& cfg, std::string* err);

  // Forget the n-gram history (new request).  Does NOT clear the LRU: rows are keyed by table row,
  // not by request, so they stay valid across requests.
  void reset_sequence();

  // Hash the tokens (HashPlanner, bit-exact with engram.py) and start the chunk.  Non-blocking
  // apart from planning/dedup/probe (CPU, ~ms at M=1024) and the io_uring submit.
  bool prefetch_chunk_async(const uint32_t* input_ids, size_t n_pos, size_t start_pos, const uint8_t* token_mask,
                            ChunkHandle* h, std::string* err);
  // Same, from precomputed ids [n_pos][n_layers][n_hash_cols] (what HashPlanner::plan returns).
  bool prefetch_chunk_ids_async(const uint32_t* hash_ids, size_t n_pos, ChunkHandle* h, std::string* err);

  // Non-blocking completion poll (drives the CQ).
  bool chunk_ready(ChunkHandle h, std::string* err);

  // Block until the chunk's reads landed, insert them into the LRU, and make rows addressable.
  // If dst != nullptr also scatter to dst[n_pos][n_layers][n_cols][row_bytes] (dst_bytes must fit).
  bool wait_and_gather_chunk(ChunkHandle h, uint8_t* dst, size_t dst_bytes, std::string* err);

  // Zero-copy row after wait_and_gather_chunk(); valid until release_chunk().
  const uint8_t* row(ChunkHandle h, size_t pos, size_t layer_slot, size_t col) const;

  void release_chunk(ChunkHandle h);

  // Single-row LRU probe (e.g. decode-time re-use outside a chunk).  Returns false on miss.
  bool lookup_row(uint32_t layer_slot, uint32_t row_id, uint8_t* dst);

  size_t row_bytes() const { return row_bytes_; }
  size_t chunk_bytes(size_t n_pos) const { return n_pos * n_layers_ * n_cols_ * row_bytes_; }
  size_t lru_capacity_entries() const;
  size_t lru_size() const;
  uint64_t lru_evictions() const;
  void clear_lru();

  // Last chunk's measured counters (valid after prefetch_chunk_async returned).
  struct ChunkInfo {
    size_t lookups = 0, unique = 0, hits = 0, misses = 0, reads = 0;
    // [w19] split-tensor sources report the two halves of `reads` separately.
    size_t weight_reads = 0, scale_reads = 0;
    double dedup_factor = 0;  // lookups / unique
  };
  bool chunk_info(ChunkHandle h, ChunkInfo* out) const;

  const PrefillCacheStats& stats() const { return stats_; }
  void reset_stats() { stats_ = PrefillCacheStats{}; }

 private:
  struct Chunk;
  EngramStreamer* streamer_ = nullptr;
  const HashTables* tables_ = nullptr;
  PrefillCacheConfig cfg_;
  HashPlanner planner_;
  RowLru lru_;
  bool lru_on_ = false;
  size_t n_layers_ = 0, n_cols_ = 0, row_bytes_ = 0;
  std::vector<std::unique_ptr<Chunk>> chunks_;
  std::vector<uint32_t> plan_scratch_;
  PrefillCacheStats stats_;
  struct Job {
    Chunk* c;
    std::vector<EngramStreamer::RowKey> keys;
  };
  void worker_main();
  std::thread worker_;
  std::mutex mu_, stream_mu_;
  std::condition_variable cv_;
  std::deque<Job> jobs_;
  bool stop_ = false;
  bool start_chunk(const uint32_t* ids, size_t n_pos, ChunkHandle* h, std::string* err);
};

}  // namespace vj

#endif  // VJ_ENGRAM_PREFILL_CACHE_HPP
