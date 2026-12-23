// vj_engram_prefill_cache.cpp -- see vj_engram_prefill_cache.hpp.
#include "core/vj_engram_prefill_cache.hpp"

#include <time.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace vj {
namespace {
inline double now_us() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}
inline size_t next_pow2(size_t v) {
  size_t p = 1;
  while (p < v) p <<= 1;
  return p;
}
constexpr uint64_t kEmpty = ~0ull;
}  // namespace

// =============================================================================== RowLru
RowLru::~RowLru() {
  for (auto& s : shards_) {
    ::free(s->slab);
    ::free(s->nodes);
    ::free(s->buckets);
  }
}

bool RowLru::init(size_t capacity_bytes, size_t row_bytes, size_t shards, bool single_writer) {
  for (auto& s : shards_) {
    ::free(s->slab);
    ::free(s->nodes);
    ::free(s->buckets);
  }
  shards_.clear();
  row_bytes_ = row_bytes;
  single_writer_ = single_writer;
  bytes_per_entry_ = row_bytes + sizeof(Node) + 8;  // payload + node + ~bucket share (pow2 rounding)
  if (shards == 0) shards = 1;
  const size_t cap_total = capacity_bytes / bytes_per_entry_;
  const size_t cap = cap_total / shards;
  if (cap == 0 || cap > 0x7FFFFFF0u) return false;
  capacity_entries_ = cap * shards;
  for (size_t i = 0; i < shards; ++i) {
    auto s = std::make_unique<Shard>();
    s->cap = cap;
    s->nbuckets = next_pow2(cap);
    s->slab = static_cast<uint8_t*>(::malloc(cap * row_bytes));
    s->nodes = static_cast<Node*>(::malloc(cap * sizeof(Node)));
    s->buckets = static_cast<int32_t*>(::malloc(s->nbuckets * sizeof(int32_t)));
    if (!s->slab || !s->nodes || !s->buckets) {
      ::free(s->slab);
      ::free(s->nodes);
      ::free(s->buckets);
      return false;
    }
    memset(s->buckets, 0xFF, s->nbuckets * sizeof(int32_t));
    shards_.push_back(std::move(s));
  }
  return true;
}

void RowLru::unlink(Shard& s, int32_t i) {
  Node& n = s.nodes[i];
  if (n.prev >= 0) s.nodes[n.prev].next = n.next; else s.head = n.next;
  if (n.next >= 0) s.nodes[n.next].prev = n.prev; else s.tail = n.prev;
}
void RowLru::push_front(Shard& s, int32_t i) {
  Node& n = s.nodes[i];
  n.prev = -1;
  n.next = s.head;
  if (s.head >= 0) s.nodes[s.head].prev = i;
  s.head = i;
  if (s.tail < 0) s.tail = i;
}

bool RowLru::get_locked(Shard& s, uint64_t key, uint64_t h, uint8_t* dst) {
  int32_t i = s.buckets[h & (s.nbuckets - 1)];
  while (i >= 0 && s.nodes[i].key != key) i = s.nodes[i].hnext;
  if (i < 0) return false;
  memcpy(dst, s.slab + static_cast<size_t>(i) * row_bytes_, row_bytes_);
  if (s.head != i) {
    unlink(s, i);
    push_front(s, i);
  }
  return true;
}

void RowLru::put_locked(Shard& s, uint64_t key, uint64_t h, const uint8_t* src) {
  const size_t b = h & (s.nbuckets - 1);
  for (int32_t i = s.buckets[b]; i >= 0; i = s.nodes[i].hnext)
    if (s.nodes[i].key == key) {
      memcpy(s.slab + static_cast<size_t>(i) * row_bytes_, src, row_bytes_);
      if (s.head != i) {
        unlink(s, i);
        push_front(s, i);
      }
      return;
    }
  int32_t idx;
  if (s.used < s.cap) {
    idx = static_cast<int32_t>(s.used++);
  } else {  // evict the LRU tail
    idx = s.tail;
    Node& t = s.nodes[idx];
    const size_t tb = mix(t.key) & (s.nbuckets - 1);
    int32_t* link = &s.buckets[tb];
    while (*link != idx) link = &s.nodes[*link].hnext;
    *link = t.hnext;
    unlink(s, idx);
    --s.count;
    ++s.evictions;
  }
  Node& n = s.nodes[idx];
  n.key = key;
  n.hnext = s.buckets[b];
  s.buckets[b] = idx;
  memcpy(s.slab + static_cast<size_t>(idx) * row_bytes_, src, row_bytes_);
  push_front(s, idx);
  ++s.count;
}

bool RowLru::get(uint64_t key, uint8_t* dst) {
  if (shards_.empty()) return false;
  const uint64_t h = mix(key);
  Shard& s = shard_of(h);
  std::unique_lock<std::mutex> lk(s.mu, std::defer_lock);
  if (!single_writer_) lk.lock();
  return get_locked(s, key, h, dst);
}
bool RowLru::contains(uint64_t key) {
  if (shards_.empty()) return false;
  const uint64_t h = mix(key);
  Shard& s = shard_of(h);
  std::unique_lock<std::mutex> lk(s.mu, std::defer_lock);
  if (!single_writer_) lk.lock();
  int32_t i = s.buckets[h & (s.nbuckets - 1)];
  while (i >= 0 && s.nodes[i].key != key) i = s.nodes[i].hnext;
  return i >= 0;
}
void RowLru::put(uint64_t key, const uint8_t* src) {
  if (shards_.empty()) return;
  const uint64_t h = mix(key);
  Shard& s = shard_of(h);
  std::unique_lock<std::mutex> lk(s.mu, std::defer_lock);
  if (!single_writer_) lk.lock();
  put_locked(s, key, h, src);
}
size_t RowLru::size() const {
  size_t n = 0;
  for (auto& s : shards_) n += s->count;
  return n;
}
uint64_t RowLru::evictions() const {
  uint64_t n = 0;
  for (auto& s : shards_) n += s->evictions;
  return n;
}
void RowLru::clear() {
  for (auto& s : shards_) {
    memset(s->buckets, 0xFF, s->nbuckets * sizeof(int32_t));
    s->used = s->count = 0;
    s->head = s->tail = -1;
    s->evictions = 0;
  }
}

// =============================================================================== chunk cache
struct EngramPrefillCache::Chunk {
  bool in_use = false;
  bool gathered = false;
  bool has_ticket = false;
  bool async = false;
  int state = 0;                 // async only, under mu_: 0 = in flight, 1 = landed, -1 = failed
  std::string error;
  uint64_t reads = 0, bytes = 0; // filled by the worker
  uint64_t w_reads = 0, s_reads = 0;  // [w19] split-tensor: payload reads / scale reads
  uint64_t ticket = 0;
  size_t n_pos = 0;
  std::vector<uint32_t> uidx;    // lookup -> unique index
  std::vector<uint64_t> ukeys;   // real (layer<<32|row) per unique
  std::vector<uint8_t> rows;     // unique * row_bytes
  std::vector<uint32_t> miss_u;  // unique indices sent to NVMe, in RowKey order
  ChunkInfo info;
};

EngramPrefillCache::EngramPrefillCache() = default;
void EngramPrefillCache::stop_worker() {
  if (worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    worker_.join();
  }
}

void EngramPrefillCache::worker_main() {
  for (;;) {
    Job j;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
      if (jobs_.empty()) return;  // stop_ and drained
      j = std::move(jobs_.front());
      jobs_.pop_front();
    }
    std::string err;
    bool ok;
    uint64_t ticket = 0, r0 = 0, b0 = 0, r1 = 0, b1 = 0, w0 = 0, s0 = 0, w1 = 0, s1 = 0;
    {
      std::lock_guard<std::mutex> sl(stream_mu_);  // submit allocates slots / tickets: exclusive
      r0 = streamer_->stats().reads;
      b0 = streamer_->stats().bytes_requested;
      w0 = streamer_->stats().weight_reads;
      s0 = streamer_->stats().scale_reads;
      ok = streamer_->prefetch_rows(j.keys.data(), j.keys.size(), &ticket, &err);
      r1 = streamer_->stats().reads;
      b1 = streamer_->stats().bytes_requested;
      w1 = streamer_->stats().weight_reads;
      s1 = streamer_->stats().scale_reads;
    }
    if (ok) ok = streamer_->wait(ticket, &err);  // blocks in the kernel; producer may row_at other tickets
    {
      std::lock_guard<std::mutex> lk(mu_);
      j.c->ticket = ticket;
      j.c->has_ticket = true;
      j.c->reads = r1 - r0;
      j.c->bytes = b1 - b0;
      j.c->w_reads = w1 - w0;
      j.c->s_reads = s1 - s0;
      j.c->error = err;
      j.c->state = ok ? 1 : -1;
    }
    cv_.notify_all();
  }
}

EngramPrefillCache::~EngramPrefillCache() {
  stop_worker();
  for (auto& c : chunks_)
    if (c && c->in_use && c->has_ticket && streamer_) streamer_->release(c->ticket);
}

bool EngramPrefillCache::open(EngramStreamer* streamer, const HashTables* tables, const PrefillCacheConfig& cfg,
                              std::string* err) {
  if (!streamer || !streamer->is_open() || !tables || !tables->loaded()) {
    *err = "EngramPrefillCache::open: streamer/tables not open";
    return false;
  }
  streamer_ = streamer;
  tables_ = tables;
  cfg_ = cfg;
  n_layers_ = tables->n_layers();
  n_cols_ = tables->n_hash_cols();
  row_bytes_ = tables->row_bytes();
  if (!planner_.init(*tables, size_t(1) << 20, err)) return false;
  lru_on_ = cfg.lru_bytes > 0;
  if (lru_on_ && !lru_.init(cfg.lru_bytes, row_bytes_, cfg.lru_shards, cfg.single_writer)) {
    *err = "EngramPrefillCache::open: LRU allocation failed (" + std::to_string(cfg.lru_bytes) + " B)";
    return false;
  }
  chunks_.clear();
  stats_ = PrefillCacheStats{};
  stop_ = false;
  jobs_.clear();
  if (cfg.async_submit) worker_ = std::thread([this] { worker_main(); });
  return true;
}

void EngramPrefillCache::reset_sequence() { planner_.reset(); }
size_t EngramPrefillCache::lru_capacity_entries() const { return lru_on_ ? lru_.capacity_entries() : 0; }
size_t EngramPrefillCache::lru_size() const { return lru_on_ ? lru_.size() : 0; }
uint64_t EngramPrefillCache::lru_evictions() const { return lru_on_ ? lru_.evictions() : 0; }
void EngramPrefillCache::clear_lru() {
  if (lru_on_) lru_.clear();
}

bool EngramPrefillCache::lookup_row(uint32_t layer_slot, uint32_t row_id, uint8_t* dst) {
  return lru_on_ && lru_.get((static_cast<uint64_t>(layer_slot) << 32) | row_id, dst);
}

bool EngramPrefillCache::prefetch_chunk_async(const uint32_t* input_ids, size_t n_pos, size_t start_pos,
                                              const uint8_t* token_mask, ChunkHandle* h, std::string* err) {
  const double t0 = now_us();
  plan_scratch_.resize(n_pos * n_layers_ * n_cols_);
  planner_.plan(input_ids, n_pos, start_pos, token_mask, plan_scratch_.data());
  stats_.plan_us += now_us() - t0;
  return start_chunk(plan_scratch_.data(), n_pos, h, err);
}

bool EngramPrefillCache::prefetch_chunk_ids_async(const uint32_t* hash_ids, size_t n_pos, ChunkHandle* h,
                                                  std::string* err) {
  return start_chunk(hash_ids, n_pos, h, err);
}

bool EngramPrefillCache::start_chunk(const uint32_t* ids, size_t n_pos, ChunkHandle* h, std::string* err) {
  if (n_pos == 0) {
    *err = "prefetch_chunk: n_pos is zero";
    return false;
  }
  int32_t ci = -1;
  for (size_t i = 0; i < chunks_.size(); ++i)
    if (!chunks_[i]->in_use) {
      ci = static_cast<int32_t>(i);
      break;
    }
  if (ci < 0) {
    chunks_.push_back(std::make_unique<Chunk>());
    ci = static_cast<int32_t>(chunks_.size() - 1);
  }
  Chunk& c = *chunks_[ci];
  c = Chunk{};
  const size_t n = n_pos * n_layers_ * n_cols_;
  c.n_pos = n_pos;

  // ---- dedup: (layer, row) -> unique index, open addressing, first occurrence order
  double t = now_us();
  c.uidx.resize(n);
  c.ukeys.reserve(n);
  if (cfg_.dedup) {
    const size_t tsz = next_pow2(n * 2 + 16);
    static thread_local std::vector<uint64_t> tk;
    static thread_local std::vector<uint32_t> tv;
    tk.assign(tsz, kEmpty);
    tv.resize(tsz);
    for (size_t i = 0; i < n; ++i) {
      const size_t li = (i / n_cols_) % n_layers_;
      const uint64_t key = (static_cast<uint64_t>(li) << 32) | ids[i];
      size_t b = (key * 0x9E3779B97F4A7C15ull) >> 20;
      for (;; ++b) {
        b &= tsz - 1;
        if (tk[b] == kEmpty) {
          tk[b] = key;
          tv[b] = static_cast<uint32_t>(c.ukeys.size());
          c.ukeys.push_back(key);
          c.uidx[i] = tv[b];
          break;
        }
        if (tk[b] == key) {
          c.uidx[i] = tv[b];
          break;
        }
      }
    }
  } else {
    for (size_t i = 0; i < n; ++i) {
      const size_t li = (i / n_cols_) % n_layers_;
      c.ukeys.push_back((static_cast<uint64_t>(li) << 32) | ids[i]);
      c.uidx[i] = static_cast<uint32_t>(i);
    }
  }
  const size_t U = c.ukeys.size();
  stats_.dedup_us += now_us() - t;

  // ---- LRU probe: hits are copied out NOW, so a later eviction cannot invalidate them
  t = now_us();
  c.rows.resize(U * row_bytes_);
  std::vector<EngramStreamer::RowKey> keys;
  for (size_t u = 0; u < U; ++u) {
    const uint64_t key = c.ukeys[u];
    if (lru_on_ && lru_.get(key, c.rows.data() + u * row_bytes_)) continue;
    const uint32_t ls = static_cast<uint32_t>(key >> 32);
    uint64_t rid = key & 0xFFFFFFFFull;
    if (ls < cfg_.io_fold_rows.size() && cfg_.io_fold_rows[ls]) rid %= cfg_.io_fold_rows[ls];
    c.miss_u.push_back(static_cast<uint32_t>(u));
    keys.push_back({ls, static_cast<uint32_t>(rid)});
  }
  stats_.probe_us += now_us() - t;

  // ---- submit misses (ascending LBA, window sharing happens inside prefetch_rows)
  t = now_us();
  size_t reads = 0;
  c.in_use = true;
  if (!keys.empty() && cfg_.async_submit) {
    c.async = true;
    {
      std::lock_guard<std::mutex> lk(mu_);
      jobs_.push_back({&c, std::move(keys)});
    }
    cv_.notify_all();
  } else if (!keys.empty()) {
    const uint64_t r0 = streamer_->stats().reads, b0 = streamer_->stats().bytes_requested;
    const uint64_t w0 = streamer_->stats().weight_reads, s0 = streamer_->stats().scale_reads;
    if (!streamer_->prefetch_rows(keys.data(), keys.size(), &c.ticket, err)) {
      c.in_use = false;
      return false;
    }
    c.has_ticket = true;
    reads = streamer_->stats().reads - r0;
    c.reads = reads;
    c.bytes = streamer_->stats().bytes_requested - b0;
    c.w_reads = streamer_->stats().weight_reads - w0;
    c.s_reads = streamer_->stats().scale_reads - s0;
  } else {
    stats_.no_io_chunks++;
  }
  stats_.submit_us += now_us() - t;

  c.info = {n, U, U - c.miss_u.size(), c.miss_u.size(), reads, c.w_reads, c.s_reads,
            static_cast<double>(n) / static_cast<double>(U)};
  stats_.chunks++;
  stats_.lookups += n;
  stats_.unique += U;
  stats_.lru_hits += U - c.miss_u.size();
  stats_.misses += c.miss_u.size();
  if (!c.miss_u.empty() && streamer_->is_two_region(static_cast<size_t>(c.ukeys[0] >> 32)))
    stats_.two_region_chunks++;
  *h = ci;
  return true;
}

bool EngramPrefillCache::chunk_ready(ChunkHandle h, std::string* err) {
  if (h < 0 || static_cast<size_t>(h) >= chunks_.size() || !chunks_[h]->in_use) {
    *err = "chunk_ready: stale handle";
    return false;
  }
  Chunk& c = *chunks_[h];
  if (c.async) {
    std::lock_guard<std::mutex> lk(mu_);
    if (c.state < 0) *err = c.error;
    return c.state > 0;
  }
  return !c.has_ticket || c.gathered || streamer_->ready(c.ticket, err);
}

bool EngramPrefillCache::wait_and_gather_chunk(ChunkHandle h, uint8_t* dst, size_t dst_bytes, std::string* err) {
  if (h < 0 || static_cast<size_t>(h) >= chunks_.size() || !chunks_[h]->in_use) {
    *err = "wait_and_gather_chunk: stale handle";
    return false;
  }
  Chunk& c = *chunks_[h];
  const size_t n = c.uidx.size();
  if (dst && dst_bytes < n * row_bytes_) {
    *err = "wait_and_gather_chunk: dst too small";
    return false;
  }
  if (c.async && !c.gathered) {
    const double t = now_us();
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return c.state != 0; });
    if (c.state < 0) {
      *err = "engram chunk read failed: " + c.error;
      return false;
    }
    stats_.wait_us += now_us() - t;
  }
  if (c.has_ticket && !c.gathered) {
    double t = now_us();
    if (!c.async && !streamer_->wait(c.ticket, err)) return false;
    if (!c.async) stats_.wait_us += now_us() - t;
    std::lock_guard<std::mutex> sl(stream_mu_);
    stats_.nvme_reads += c.reads;
    stats_.bytes_read += c.bytes;
    stats_.weight_reads += c.w_reads;
    stats_.scale_reads += c.s_reads;
    c.info.reads = c.reads;
    c.info.weight_reads = c.w_reads;
    c.info.scale_reads = c.s_reads;
    t = now_us();
    for (size_t j = 0; j < c.miss_u.size(); ++j) {
      const uint32_t u = c.miss_u[j];
      uint8_t* dst_row = c.rows.data() + static_cast<size_t>(u) * row_bytes_;
      // [w19] Split tensors: stitch weight[256] || scale[8] right here, in host RAM, so the LRU,
      // row() and lookup_row() all hand out the same contiguous 264-byte entry the interleaved
      // layout used to hold on disk.
      if (!streamer_->assemble_row_at(c.ticket, j, dst_row, row_bytes_)) {
        *err = "wait_and_gather_chunk: row assembly failed for a landed read";
        return false;
      }
      if (lru_on_) lru_.put(c.ukeys[u], dst_row);
    }
    streamer_->release(c.ticket);
    c.has_ticket = false;
    stats_.insert_us += now_us() - t;
  }
  c.gathered = true;
  if (dst) {
    const double t = now_us();
    for (size_t i = 0; i < n; ++i)
      memcpy(dst + i * row_bytes_, c.rows.data() + static_cast<size_t>(c.uidx[i]) * row_bytes_, row_bytes_);
    stats_.scatter_us += now_us() - t;
  }
  return true;
}

const uint8_t* EngramPrefillCache::row(ChunkHandle h, size_t pos, size_t layer_slot, size_t col) const {
  if (h < 0 || static_cast<size_t>(h) >= chunks_.size() || !chunks_[h]->in_use || !chunks_[h]->gathered) return nullptr;
  const Chunk& c = *chunks_[h];
  if (pos >= c.n_pos || layer_slot >= n_layers_ || col >= n_cols_) return nullptr;
  return c.rows.data() + static_cast<size_t>(c.uidx[(pos * n_layers_ + layer_slot) * n_cols_ + col]) * row_bytes_;
}

void EngramPrefillCache::release_chunk(ChunkHandle h) {
  if (h < 0 || static_cast<size_t>(h) >= chunks_.size() || !chunks_[h]->in_use) return;
  Chunk& c = *chunks_[h];
  if (c.async) {  // never free a chunk the worker may still be filling
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return c.state != 0; });
  }
  if (c.has_ticket) {
    std::lock_guard<std::mutex> sl(stream_mu_);
    streamer_->release(c.ticket);
  }
  c = Chunk{};
}

bool EngramPrefillCache::chunk_info(ChunkHandle h, ChunkInfo* out) const {
  if (h < 0 || static_cast<size_t>(h) >= chunks_.size() || !chunks_[h]->in_use) return false;
  *out = chunks_[h]->info;
  return true;
}

}  // namespace vj
