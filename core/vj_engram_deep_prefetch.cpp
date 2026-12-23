// vj_engram_deep_prefetch.cpp -- 2..4-deep multi-ticket O_DIRECT io_uring Engram prefetcher.
// See the header for the contract.  Raw syscalls only; no liburing; plain IORING_OP_READ.
#include "core/vj_engram_deep_prefetch.hpp"

#include "core/vj_engram_prefill_cache.hpp"  // vj::RowLru

#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vj {
namespace {

double mono_us() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
}

std::string err_msg(int e, const char* what) { return std::string(what) + ": " + strerror(e); }

size_t pow2_ge(size_t v) {
  size_t p = 1;
  while (p < v) p <<= 1;
  return p;
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#else
  std::this_thread::yield();
#endif
}

inline uint64_t mix64(uint64_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdull;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ull;
  k ^= k >> 33;
  return k;
}

// ---------------------------------------------------------------------------------------- ring
struct Ring {
  int fd = -1;
  unsigned entries = 0;
  void* sq_ptr = nullptr;
  void* cq_ptr = nullptr;
  size_t sq_sz = 0, cq_sz = 0;
  io_uring_sqe* sqes = nullptr;
  size_t sqes_sz = 0;
  unsigned* sq_head = nullptr;
  unsigned* sq_tail = nullptr;
  unsigned* sq_mask = nullptr;
  unsigned* sq_array = nullptr;
  unsigned* cq_head = nullptr;
  unsigned* cq_tail = nullptr;
  unsigned* cq_mask = nullptr;
  io_uring_cqe* cqes = nullptr;
  bool single_mmap = false;

  bool init(unsigned want, std::string* err) {
    close_ring();
    io_uring_params p;
    memset(&p, 0, sizeof(p));
    const int fd_ = static_cast<int>(syscall(__NR_io_uring_setup, pow2_ge(want), &p));
    if (fd_ < 0) {
      *err = err_msg(errno, "io_uring_setup");
      return false;
    }
    fd = fd_;
    entries = p.sq_entries;
    single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    const size_t sq_bytes = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    const size_t cq_bytes = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    sq_sz = sq_bytes;
    cq_sz = cq_bytes;
    if (single_mmap) sq_sz = cq_sz = std::max(sq_bytes, cq_bytes);
    void* sq = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (sq == MAP_FAILED) {
      *err = err_msg(errno, "mmap SQ ring");
      close_ring();
      return false;
    }
    sq_ptr = sq;
    if (single_mmap) {
      cq_ptr = sq;
    } else {
      void* cq = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
      if (cq == MAP_FAILED) {
        *err = err_msg(errno, "mmap CQ ring");
        close_ring();
        return false;
      }
      cq_ptr = cq;
    }
    sqes_sz = p.sq_entries * sizeof(io_uring_sqe);
    void* sqe = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sqe == MAP_FAILED) {
      *err = err_msg(errno, "mmap SQEs");
      close_ring();
      return false;
    }
    sqes = static_cast<io_uring_sqe*>(sqe);
    char* s = static_cast<char*>(sq_ptr);
    char* c = static_cast<char*>(cq_ptr);
    sq_head = reinterpret_cast<unsigned*>(s + p.sq_off.head);
    sq_tail = reinterpret_cast<unsigned*>(s + p.sq_off.tail);
    sq_mask = reinterpret_cast<unsigned*>(s + p.sq_off.ring_mask);
    sq_array = reinterpret_cast<unsigned*>(s + p.sq_off.array);
    cq_head = reinterpret_cast<unsigned*>(c + p.cq_off.head);
    cq_tail = reinterpret_cast<unsigned*>(c + p.cq_off.tail);
    cq_mask = reinterpret_cast<unsigned*>(c + p.cq_off.ring_mask);
    cqes = reinterpret_cast<io_uring_cqe*>(c + p.cq_off.cqes);
    return true;
  }

  void close_ring() {
    if (sqes) {
      munmap(sqes, sqes_sz);
      sqes = nullptr;
    }
    if (cq_ptr && !single_mmap) munmap(cq_ptr, cq_sz);
    if (sq_ptr) munmap(sq_ptr, sq_sz);
    sq_ptr = cq_ptr = nullptr;
    cq_head = cq_tail = cq_mask = nullptr;
    cqes = nullptr;
    sq_head = sq_tail = sq_mask = sq_array = nullptr;
    single_mmap = false;
    if (fd >= 0) ::close(fd);
    fd = -1;
  }

  unsigned sq_space() const {
    const unsigned tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
    const unsigned head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
    return entries - (tail - head);
  }

  io_uring_sqe* reserve(unsigned tail) {
    io_uring_sqe* s = &sqes[tail & *sq_mask];
    memset(s, 0, sizeof(*s));
    return s;
  }

  unsigned submit(unsigned new_tail, unsigned n, std::string* err, unsigned* enters) {
    __atomic_store_n(sq_tail, new_tail, __ATOMIC_RELEASE);
    unsigned submitted = 0, calls = 0;
    while (submitted < n) {
      ++calls;
      const int r = static_cast<int>(syscall(__NR_io_uring_enter, fd, n - submitted, 0u, 0u, nullptr, 0u));
      if (r < 0) {
        if (errno == EINTR) continue;
        *err = err_msg(errno, "io_uring_enter(submit)");
        if (enters) *enters = calls;
        return submitted;
      }
      if (r == 0) {
        *err = "io_uring_enter(submit) returned 0";
        if (enters) *enters = calls;
        return submitted;
      }
      submitted += static_cast<unsigned>(r);
    }
    if (enters) *enters = calls;
    return submitted;
  }

  bool wait_cq(unsigned min_complete, std::string* err) {
    for (;;) {
      const int r =
          static_cast<int>(syscall(__NR_io_uring_enter, fd, 0u, min_complete, IORING_ENTER_GETEVENTS, nullptr, 0u));
      if (r < 0) {
        if (errno == EINTR) continue;
        *err = err_msg(errno, "io_uring_enter(wait)");
        return false;
      }
      return true;
    }
  }
};

// ------------------------------------------------------------------ hot n-gram RAM ring cache
// Fixed-size set-associative ring: 4 ways per set, per-set round-robin replacement.  O(1) probe,
// no heap traffic, no per-shard mutex.  Separate instances per layer slot so a cold L14 stream
// cannot evict the hot L1 (layer 1) working set.
class HotRowRing {
 public:
  void init(size_t rows, size_t row_bytes) {
    row_bytes_ = row_bytes;
    ways_ = 16;
    sets_ = std::max<size_t>(1, pow2_ge(std::max<size_t>(1, rows / ways_)));
    slots_ = sets_ * ways_;
    tags_.assign(slots_, 0);
    data_.assign(slots_ * row_bytes, 0);
    next_.assign(sets_, 0);
  }
  bool enabled() const { return slots_ != 0; }
  size_t rows() const { return slots_; }
  bool get(uint64_t key, uint8_t* dst) const {
    if (!slots_) return false;
    const uint64_t tag = key + 1u;  // 0 = empty
    const size_t base = (mix64(key) & (sets_ - 1)) * ways_;
    for (size_t w = 0; w < ways_; ++w) {
      if (tags_[base + w] == tag) {
        memcpy(dst, data_.data() + (base + w) * row_bytes_, row_bytes_);
        return true;
      }
    }
    return false;
  }
  void put(uint64_t key, const uint8_t* src) {
    if (!slots_) return;
    const uint64_t tag = key + 1u;
    const size_t set = mix64(key) & (sets_ - 1);
    const size_t base = set * ways_;
    size_t victim = base + next_[set];
    for (size_t w = 0; w < ways_; ++w)
      if (tags_[base + w] == tag) {
        victim = base + w;
        break;
      }
    tags_[victim] = tag;
    memcpy(data_.data() + victim * row_bytes_, src, row_bytes_);
    next_[set] = static_cast<uint8_t>((next_[set] + 1u) % ways_);
  }
  void clear() {
    std::fill(tags_.begin(), tags_.end(), 0);
  }

 private:
  size_t row_bytes_ = 0, ways_ = 4, sets_ = 0, slots_ = 0;
  std::vector<uint64_t> tags_;
  std::vector<uint8_t> data_;
  std::vector<uint8_t> next_;
};

}  // namespace

// ---------------------------------------------------------------------------------------- Impl
struct DeepPrefetcher::Impl {
  static constexpr size_t kMaxLayers = 4;
  static constexpr uint32_t kMaxDepth = 4;

  struct Win {
    uint32_t layer = 0;
    uint32_t file_index = 0;
    uint64_t off = 0;
    uint32_t len = 0;
    uint32_t slot_index = 0;  // index inside the ticket's private arena slice
  };
  struct Row {
    uint32_t real_row = 0;
    int32_t w_win = -1;
    int32_t s_win = -1;
    uint32_t w_in = 0;
    uint32_t s_in = 0;
    uint8_t src = 0;  // 0 = window read, 1 = hot ring, 2 = LRU, 3 = older ticket dependency
    uint32_t dep_slot = 0, dep_gen = 0, dep_row = 0;
  };
  struct Ticket {
    bool alive = false;
    bool accepting = false;
    bool retired = false;
    bool failed = false;
    bool enter_counted = false;
    uint32_t gen = 1;
    size_t n_pos = 0;
    size_t rows_off[kMaxLayers + 1]{};
    std::vector<Row> rows;
    std::vector<uint32_t> refs;  // [n_layers][n_pos][n_cols] -> row index within that layer
    std::vector<Win> wins;
    std::vector<uint8_t> win_done;
    size_t pending[kMaxLayers]{};
    bool assembled[kMaxLayers]{};
    bool failed_layer[kMaxLayers]{};
    double landed_us[kMaxLayers]{};
    double step_start_us = 0;
    std::vector<uint8_t> rows_buf;
    std::vector<uint8_t> layer_buf;
    uint32_t dependents = 0;
    std::vector<std::pair<uint32_t, uint32_t>> deps;  // (ticket slot, generation) older tickets referenced
    uint32_t dep_layer_mask = 0;
    std::atomic<uint8_t> submit_state{0};  // 0 pending, 1 submitted ok, 2 submit error
    unsigned enter_calls = 0;
    unsigned submitted_n = 0;
    std::string submit_err;
    uint64_t seq = 0;
  };
  struct InflightRef {
    uint32_t slot = 0, gen = 0, layer = 0, row = 0;
  };
  struct HeldCqe {
    uint32_t slot = 0, gen = 0, win = 0, layer = 0;
    int32_t res = 0;
  };
  struct SubmitJob {
    uint32_t slot = 0, gen = 0;
    unsigned tail = 0, n = 0;
  };
  struct PreadJob {
    uint32_t slot = 0, gen = 0;
  };

  DeepConfig cfg;
  const HashTables* tables = nullptr;
  std::vector<TableSource> sources;
  size_t n_slots = 0, n_cols = 0, row_bytes = 264, emb_bytes = 256, scale_bytes = 8;
  size_t align = 4096, slot_bytes = 8192;
  size_t max_pos = 16, depth = 3, window_slots = 0, ticket_arena_stride = 0;
  bool direct = true, pread_mode = false, lru_on = false, opened = false, ring_faulted = false;
  bool sector_weights[kMaxLayers]{};
  std::string err;

  EngramStreamer addr_streamer;
  std::vector<int> fds;
  std::unique_ptr<uint8_t, decltype(&std::free)> scales{nullptr, &std::free};
  size_t scale_base[kMaxLayers]{};
  RowLru lru;
  HotRowRing hot[kMaxLayers];

  Ring ring;
  unsigned ring_entries = 0;
  unsigned fill_tail = 0;
  uint8_t* arena = nullptr;
  size_t arena_bytes = 0;

  std::array<Ticket, kMaxDepth> tickets;
  std::unordered_map<uint64_t, InflightRef> inflight;
  std::vector<HeldCqe> held_cqes;
  uint64_t next_seq = 0;
  DeepStats stats;

  std::thread submit_thread;
  std::mutex submit_mu;
  std::condition_variable submit_cv;
  std::deque<SubmitJob> submit_jobs;
  bool stop_submit = false;

  std::thread pread_thread;
  std::mutex io_mu;
  std::condition_variable io_cv;
  std::deque<PreadJob> pread_jobs;
  bool stop_pread = false;

  // ---------------------------------------------------------------- helpers
  double now() const { return mono_us(); }
  uint8_t* arena_base(size_t slot) const { return arena + slot * ticket_arena_stride; }
  uint32_t io_row_for(size_t slot, uint32_t real_row) const {
    uint64_t fold = slot < cfg.io_fold_rows.size() ? cfg.io_fold_rows[slot] : 0;
    if (fold == 0 && slot < sources.size()) fold = sources[slot].n_rows;
    if (fold == 0) return real_row;
    return static_cast<uint32_t>(static_cast<uint64_t>(real_row) % fold);
  }
  static uint64_t lru_key(size_t layer, uint32_t row) {
    return (static_cast<uint64_t>(layer) << 32) | static_cast<uint64_t>(row);
  }
  static uint64_t pack_ud(uint32_t idx, uint32_t layer, uint32_t slot, uint32_t gen) {
    return (static_cast<uint64_t>(idx) & 0xFFFFull) | ((static_cast<uint64_t>(layer) & 0xFull) << 16) |
           ((static_cast<uint64_t>(slot) & 0xFull) << 20) | ((static_cast<uint64_t>(gen) & 0xFFFFFull) << 24);
  }
  static void unpack_ud(uint64_t ud, uint32_t* idx, uint32_t* layer, uint32_t* slot, uint32_t* gen) {
    *idx = static_cast<uint32_t>(ud & 0xFFFFull);
    *layer = static_cast<uint32_t>((ud >> 16) & 0xFull);
    *slot = static_cast<uint32_t>((ud >> 20) & 0xFull);
    *gen = static_cast<uint32_t>((ud >> 24) & 0xFFFFFull);
  }
  static int make_handle(uint32_t slot, uint32_t gen) { return static_cast<int>((gen << 3) | (slot & 7u)); }
  Ticket* decode(int handle) {
    if (handle < 0) return nullptr;
    const uint32_t slot = static_cast<uint32_t>(handle) & 7u;
    const uint32_t gen = static_cast<uint32_t>(handle) >> 3;
    if (slot >= depth) return nullptr;
    Ticket& T = tickets[slot];
    if (!T.alive || T.gen != gen) return nullptr;
    return &T;
  }

  bool probe_sector_weights(size_t k) const {
    const auto& s = sources[k];
    if (!direct || align != 4096 || slot_bytes % 4096 || !s.two_region || s.weight_row_bytes != 256) return false;
    alignas(4096) uint8_t page[4096], part[1024];
    const off_t off = static_cast<off_t>(s.weight_offset & ~uint64_t(4095));
    if (::pread(fds[k], page, sizeof(page), off) != static_cast<ssize_t>(sizeof(page))) return false;
    for (size_t len : {512u, 1024u})
      if (::pread(fds[k], part, len, off + 512) != static_cast<ssize_t>(len) || memcmp(part, page + 512, len)) return false;
    return true;
  }

  // Load immutable split-tensor scale bytes into host RAM (same policy as T0Prefetcher).
  size_t preload_scales() {
    constexpr size_t page = 4096, chunk = 8u << 20, row_floor = 64u << 20;
    if (!lru_on || cfg.lru_bytes <= row_floor) return 0;
    struct Span {
      uint64_t off;
      size_t need, len;
    } spans[kMaxLayers]{};
    size_t total = 0;
    for (size_t k = 0; k < n_slots; ++k) {
      const auto& s = sources[k];
      const uint64_t n = k < cfg.io_fold_rows.size() && cfg.io_fold_rows[k] ? cfg.io_fold_rows[k] : s.n_rows;
      if (!s.two_region || !s.scale_row_bytes || !n || n > s.n_rows) return 0;
      struct stat st {};
      if (fstat(fds[k], &st) || st.st_size < 0 || s.scale_offset > uint64_t(st.st_size) ||
          n > (uint64_t(st.st_size) - s.scale_offset) / s.scale_row_bytes)
        return 0;
      const size_t lead = s.scale_offset % page;
      const uint64_t need = lead + n * s.scale_row_bytes;
      const uint64_t len = (need + page - 1) / page * page;
      if (len > cfg.lru_bytes - row_floor - total) return 0;
      spans[k] = {s.scale_offset - lead, size_t(need), size_t(len)};
      scale_base[k] = total + lead;
      total += size_t(len);
    }
    void* buf = nullptr;
    if (posix_memalign(&buf, page, total)) return 0;
    decltype(scales) staged(static_cast<uint8_t*>(buf), &std::free);
    size_t base = 0;
    for (size_t k = 0; k < n_slots; ++k) {
      const auto& s = spans[k];
      for (size_t i = 0; i < s.need; i += chunk) {
        ssize_t got;
        do {
          got = ::pread(fds[k], staged.get() + base + i, std::min(chunk, s.len - i), static_cast<off_t>(s.off + i));
        } while (got < 0 && errno == EINTR);
        if (got < 0 || size_t(got) < std::min(chunk, s.need - i)) return 0;
      }
      base += s.len;
    }
    scales = std::move(staged);
    return total;
  }

  void drop_inflight_keys(uint32_t slot, uint32_t gen) {
    for (auto it = inflight.begin(); it != inflight.end();) {
      if (it->second.slot == slot && it->second.gen == gen)
        it = inflight.erase(it);
      else
        ++it;
    }
  }

  void fail_ticket(Ticket& T, const std::string& msg) {
    if (T.failed) return;
    T.failed = true;
    T.accepting = false;
    T.retired = true;
    if (err.empty()) err = msg;
    drop_inflight_keys(static_cast<uint32_t>(&T - tickets.data()), T.gen);
  }

  void complete_win(Ticket& T, uint32_t slot, uint32_t idx, uint32_t layer, int32_t res) {
    if (idx >= T.wins.size() || T.win_done[idx]) return;
    const Win& w = T.wins[idx];
    if (w.layer != layer) return;
    T.win_done[idx] = 1;
    if (res < 0) {
      stats.layer[w.layer].io_errors++;
      T.failed_layer[w.layer] = true;
      if (err.empty()) err = "engram deep read failed on layer " + std::to_string(w.layer) + ": " + strerror(-res);
    } else if (static_cast<uint32_t>(res) != w.len) {
      stats.layer[w.layer].io_errors++;
      T.failed_layer[w.layer] = true;
      if (err.empty())
        err = "engram deep short read on layer " + std::to_string(w.layer) + ": " + std::to_string(res) + " of " +
              std::to_string(w.len);
    } else {
      stats.layer[w.layer].bytes += w.len;
      stats.bytes_issued += w.len;
      stats.reads_issued++;
    }
    if (T.pending[w.layer] > 0) --T.pending[w.layer];
    if (T.pending[w.layer] == 0 && T.landed_us[w.layer] == 0) T.landed_us[w.layer] = now() - T.step_start_us;
    (void)slot;
  }

  void release_held_cqes() {
    if (held_cqes.empty()) return;
    std::vector<HeldCqe> keep;
    for (const HeldCqe& h : held_cqes) {
      if (h.slot >= depth) continue;
      Ticket& T = tickets[h.slot];
      if (T.alive && T.gen == h.gen && cfg.test_hold_layer_fn &&
          cfg.test_hold_layer_fn(cfg.test_hold_layer_ctx, h.layer)) {
        keep.push_back(h);
        continue;
      }
      if (T.alive && T.gen == h.gen) complete_win(T, h.slot, h.win, h.layer, h.res);
    }
    held_cqes.swap(keep);
  }

  void reap_posted() {
    release_held_cqes();
    if (pread_mode || !ring.cqes) return;
    unsigned head = __atomic_load_n(ring.cq_head, __ATOMIC_RELAXED);
    const unsigned tail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
    if (head == tail) return;
    while (head != tail) {
      const io_uring_cqe c = ring.cqes[head & *ring.cq_mask];
      ++head;
      uint32_t idx = 0, layer = 0, slot = 0, gen = 0;
      unpack_ud(c.user_data, &idx, &layer, &slot, &gen);
      if (slot >= depth) continue;
      Ticket& T = tickets[slot];
      if (!T.alive || T.gen != gen || idx >= T.wins.size() || T.win_done[idx] || T.wins[idx].layer != layer) continue;
      if (cfg.test_hold_layer_fn && cfg.test_hold_layer_fn(cfg.test_hold_layer_ctx, layer)) {
        ++stats.hold_events;
        held_cqes.push_back({slot, gen, idx, layer, c.res});
        continue;
      }
      complete_win(T, slot, idx, layer, c.res);
    }
    __atomic_store_n(ring.cq_head, head, __ATOMIC_RELEASE);
  }

  void account_submit(Ticket& T) {
    if (T.enter_counted) return;
    if (T.submit_state.load(std::memory_order_acquire) == 0) return;
    T.enter_counted = true;
    stats.submits += T.enter_calls;
  }

  void finish_layer(Ticket& T, size_t k) {
    if (T.assembled[k] || T.failed_layer[k]) return;
    const size_t rb = row_bytes;
    const size_t base_row = T.rows_off[k];
    const size_t nrows = T.rows_off[k + 1] - base_row;
    for (size_t r = 0; r < nrows; ++r) {
      Row& R = T.rows[base_row + r];
      uint8_t* dst = T.rows_buf.data() + (base_row + r) * rb;
      if (R.src == 0) {
        if (R.w_win >= 0) {
          const Win& w = T.wins[static_cast<size_t>(R.w_win)];
          const uint8_t* slide = arena_base(static_cast<uint32_t>(&T - tickets.data())) +
                                 static_cast<size_t>(w.slot_index) * slot_bytes;
          const size_t copy_w = sources[k].two_region ? emb_bytes : rb;
          memcpy(dst, slide + R.w_in, copy_w);
        }
        if (R.s_win >= 0) {
          const Win& w = T.wins[static_cast<size_t>(R.s_win)];
          const uint8_t* slide = arena_base(static_cast<uint32_t>(&T - tickets.data())) +
                                 static_cast<size_t>(w.slot_index) * slot_bytes;
          memcpy(dst + emb_bytes, slide + R.s_in, scale_bytes);
        } else if (scales && R.w_win >= 0 && sources[k].two_region) {
          const uint32_t io_row = io_row_for(k, R.real_row);
          memcpy(dst + emb_bytes, scales.get() + scale_base[k] + size_t(io_row) * scale_bytes, scale_bytes);
        }
        const uint64_t key = lru_key(k, R.real_row);
        if (lru_on) lru.put(key, dst);
        hot[k].put(key, dst);
      } else if (R.src == 3) {
        Ticket& O = tickets[R.dep_slot];
        if (!O.alive || O.gen != R.dep_gen || !O.assembled[k] || R.dep_row >= O.rows.size()) {
          T.failed_layer[k] = true;
          if (err.empty()) err = "engram deep dependency missing";
          return;
        }
        memcpy(dst, O.rows_buf.data() + size_t(R.dep_row) * rb, rb);
        if (O.dependents > 0) --O.dependents;
        const uint64_t key = lru_key(k, R.real_row);
        if (lru_on && !lru.contains(key)) lru.put(key, dst);
        hot[k].put(key, dst);
      } else {
        // hot ring / LRU bytes were copied during planning; promote the LRU entry.
        (void)R;
      }
    }
    // Scatter into the contiguous [n_pos][n_cols][row_bytes] layer view.
    const size_t layer_stride = max_pos * n_cols * rb;
    uint8_t* lb = T.layer_buf.data() + k * layer_stride;
    for (size_t p = 0; p < T.n_pos; ++p)
      for (size_t c = 0; c < n_cols; ++c) {
        const uint32_t ref = T.refs[(k * T.n_pos + p) * n_cols + c];
        memcpy(lb + (p * n_cols + c) * rb, T.rows_buf.data() + (base_row + ref) * rb, rb);
      }
    T.assembled[k] = true;
  }

  bool deps_ready(const Ticket& T, size_t k) const {
    if (!(T.dep_layer_mask & (1u << k))) return true;
    for (const auto& d : T.deps) {
      if (d.first >= depth) return false;
      const Ticket& O = tickets[d.first];
      if (!O.alive || O.gen != d.second) return false;
      if (!O.assembled[k] || O.failed_layer[k]) return false;
    }
    return true;
  }

  // Finish any layer whose windows landed (pending == 0) and whose dependencies are assembled.
  void try_finish_ready() {
    for (size_t slot = 0; slot < depth; ++slot) {
      Ticket& T = tickets[slot];
      if (!T.alive || T.failed) continue;
      for (size_t k = 0; k < n_slots; ++k) {
        if (T.assembled[k] || T.failed_layer[k] || T.pending[k] != 0) continue;
        if (!deps_ready(T, k)) continue;
        finish_layer(T, k);
      }
    }
  }

  void try_free_slots() {
    for (size_t slot = 0; slot < depth; ++slot) {
      Ticket& T = tickets[slot];
      if (!T.alive) continue;
      if (!T.retired && !T.failed) continue;
      if (T.dependents != 0) continue;
      account_submit(T);
      bool drained = true;
      for (size_t k = 0; k < n_slots; ++k)
        if (T.pending[k] != 0) drained = false;
      if (!drained) continue;
      bool done = true;
      for (size_t k = 0; k < n_slots; ++k)
        if (!T.assembled[k] && !T.failed_layer[k]) done = false;
      if (!done) continue;
      drop_inflight_keys(static_cast<uint32_t>(slot), T.gen);
      T.alive = false;
      T.accepting = false;
      T.retired = false;
      T.failed = false;
      T.rows.clear();
      T.wins.clear();
      T.deps.clear();
    }
  }

  // ------------------------------------------------------------------- threads
  void submit_worker_main() {
    for (;;) {
      SubmitJob job;
      {
        std::unique_lock<std::mutex> lk(submit_mu);
        submit_cv.wait(lk, [&] { return stop_submit || !submit_jobs.empty(); });
        if (stop_submit && submit_jobs.empty()) return;
        job = submit_jobs.front();
        submit_jobs.pop_front();
      }
      std::string serr;
      unsigned enters = 0;
      const unsigned accepted = ring.submit(job.tail, job.n, &serr, &enters);
      if (job.slot < depth) {
        Ticket& T = tickets[job.slot];
        T.enter_calls = enters;
        T.submitted_n = accepted;
        T.submit_err = serr;
        const bool bad = !serr.empty() || accepted < job.n;
        T.submit_state.store(bad ? 2 : 1, std::memory_order_release);
      }
    }
  }

  void pread_worker_main() {
    std::unique_lock<std::mutex> lk(io_mu);
    for (;;) {
      io_cv.wait(lk, [&] { return stop_pread || !pread_jobs.empty(); });
      if (stop_pread && pread_jobs.empty()) return;
      const PreadJob job = pread_jobs.front();
      pread_jobs.pop_front();
      if (job.slot >= depth) continue;
      Ticket& T = tickets[job.slot];
      if (!T.alive || T.gen != job.gen) continue;
      // Snapshot the windows of this ticket; the slot's arena slice stays private until drained.
      std::vector<Win> wins = T.wins;
      uint8_t* base = arena_base(job.slot);
      size_t nw = wins.size();
      std::vector<int32_t> res(nw, 0);
      lk.unlock();
      for (size_t i = 0; i < nw; ++i) {
        const Win& w = wins[i];
        uint8_t* dst = base + size_t(w.slot_index) * slot_bytes;
        uint32_t got = 0;
        int32_t rc = 0;
        while (got < w.len) {
          const ssize_t r = ::pread(fds[w.file_index], dst + got, w.len - got, static_cast<off_t>(w.off + got));
          if (r < 0) {
            if (errno == EINTR) continue;
            rc = -errno;
            break;
          }
          if (r == 0) {
            rc = -ENODATA;
            break;
          }
          got += static_cast<uint32_t>(r);
        }
        res[i] = rc ? rc : static_cast<int32_t>(got);
      }
      lk.lock();
      if (job.slot < depth) {
        Ticket& T2 = tickets[job.slot];
        if (T2.alive && T2.gen == job.gen) {
          for (size_t i = 0; i < nw && i < T2.wins.size(); ++i)
            complete_win(T2, job.slot, static_cast<uint32_t>(i), T2.wins[i].layer, res[i]);
        }
      }
      io_cv.notify_all();
    }
  }

  // ---------------------------------------------------------------- lifecycle
  void teardown() {
    {
      std::lock_guard<std::mutex> lk(submit_mu);
      stop_submit = true;
    }
    submit_cv.notify_all();
    if (submit_thread.joinable()) submit_thread.join();
    {
      std::lock_guard<std::mutex> lk(io_mu);
      stop_pread = true;
    }
    io_cv.notify_all();
    if (pread_thread.joinable()) pread_thread.join();
    ring.close_ring();
    if (arena) {
      std::free(arena);
      arena = nullptr;
    }
    for (int fd : fds)
      if (fd >= 0) ::close(fd);
    fds.clear();
    scales.reset();
    addr_streamer.close();
    for (size_t s = 0; s < kMaxDepth; ++s) {
      tickets[s].alive = false;
      tickets[s].accepting = false;
      tickets[s].retired = false;
      tickets[s].failed = false;
      tickets[s].pending[0] = tickets[s].pending[1] = tickets[s].pending[2] = tickets[s].pending[3] = 0;
    }
    inflight.clear();
    held_cqes.clear();
    stop_submit = false;
    stop_pread = false;
    opened = false;
  }
};

// ------------------------------------------------------------------------------------- public
DeepPrefetcher::DeepPrefetcher() : p_(new Impl()) {}
DeepPrefetcher::~DeepPrefetcher() {
  close();
  delete p_;
  p_ = nullptr;
}

bool DeepPrefetcher::open(const std::vector<TableSource>& sources, const HashTables& tables, const DeepConfig& cfg,
                          std::string* err) {
  Impl& I = *p_;
  I.teardown();
  I.cfg = cfg;
  I.tables = &tables;
  I.sources = sources;
  I.n_slots = sources.size();
  I.max_pos = std::max<size_t>(1, cfg.max_positions);
  I.depth = std::min<size_t>(Impl::kMaxDepth, std::max<size_t>(2, cfg.depth));
  I.err.clear();
  I.ring_faulted = false;
  I.stats = DeepStats{};
  auto fail = [&](const std::string& m) {
    I.err = m;
    if (err) *err = m;
    I.teardown();
    return false;
  };
  if (I.n_slots == 0) return fail("DeepPrefetcher::open: no sources");
  if (I.n_slots > Impl::kMaxLayers) return fail("DeepPrefetcher::open: too many layer slots");

  EngramStreamer::Config scfg;
  scfg.queue_depth = 64;
  scfg.direct_io = true;
  scfg.allow_row_count_mismatch = true;
  scfg.scale_align = 512;
  scfg.verbose = cfg.verbose;
  std::string serr;
  if (!I.addr_streamer.open(sources, tables, scfg, &serr)) return fail("DeepPrefetcher::open: addressing: " + serr);
  I.align = I.addr_streamer.align();
  I.slot_bytes = I.addr_streamer.slot_bytes();
  I.n_cols = tables.n_hash_cols();
  I.row_bytes = tables.row_bytes();
  I.emb_bytes = tables.emb_bytes();
  I.scale_bytes = 0;
  for (const auto& s : sources) {
    if (s.two_region) {
      I.emb_bytes = s.weight_row_bytes;
      I.scale_bytes = s.scale_row_bytes;
      break;
    }
  }
  if (I.scale_bytes == 0) I.scale_bytes = I.row_bytes > I.emb_bytes ? I.row_bytes - I.emb_bytes : 0;
  if (I.emb_bytes + I.scale_bytes > I.row_bytes) return fail("DeepPrefetcher::open: payload+scale exceed row_bytes");

  I.direct = true;
  for (const auto& s : sources) {
    int fd = ::open(s.path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
      fd = ::open(s.path.c_str(), O_RDONLY);
      I.direct = false;
    }
    if (fd < 0) return fail("DeepPrefetcher::open: " + err_msg(errno, s.path.c_str()));
    I.fds.push_back(fd);
  }
  for (size_t k = 0; k < I.n_slots; ++k) I.sector_weights[k] = cfg.sector_weights && I.probe_sector_weights(k);

  I.window_slots = I.max_pos * I.n_slots * I.n_cols * 2;
  I.ticket_arena_stride = I.window_slots * I.slot_bytes;
  I.arena_bytes = I.depth * I.ticket_arena_stride;
  void* arena = nullptr;
  if (posix_memalign(&arena, std::max<size_t>(4096, I.align), I.arena_bytes) != 0 || !arena)
    return fail("DeepPrefetcher::open: posix_memalign(arena) failed");
  I.arena = static_cast<uint8_t*>(arena);
  memset(I.arena, 0, I.arena_bytes);

  // CQ must hold every window of every live ticket (kernel gives cq_entries >= 2*sq_entries).
  const size_t want_entries = pow2_ge(std::max<size_t>(256, I.depth * I.window_slots));
  I.pread_mode = cfg.force_pread;
  if (!I.pread_mode) {
    std::string rerr;
    if (I.ring.init(static_cast<unsigned>(want_entries), &rerr)) {
      I.ring_entries = I.ring.entries;
    } else {
      I.pread_mode = true;
      I.ring_entries = static_cast<unsigned>(want_entries);
    }
  } else {
    I.ring_entries = static_cast<unsigned>(want_entries);
  }

  I.fill_tail = 0;
  I.lru_on = cfg.lru_bytes > 0;
  size_t row_budget = cfg.lru_bytes;
  if (cfg.preload_scales) {
    const size_t bytes = I.preload_scales();
    if (bytes > row_budget) row_budget = 0;
    else row_budget -= bytes;
  }
  if (I.lru_on && !I.lru.init(row_budget, I.row_bytes, 8, /*single_writer=*/true))
    return fail("DeepPrefetcher::open: LRU init failed");

  for (size_t k = 0; k < Impl::kMaxLayers; ++k) {
    const size_t rows = k < I.n_slots ? (k == 0 ? cfg.hot_l1_rows : cfg.hot_other_rows) : 0;
    I.hot[k].init(rows, I.row_bytes);
  }

  for (size_t s = 0; s < Impl::kMaxDepth; ++s) {
    I.tickets[s].alive = false;
    I.tickets[s].gen = 0;
  }
  if (I.pread_mode) {
    I.pread_thread = std::thread([&I] { I.pread_worker_main(); });
  } else if (cfg.submit_on_thread) {
    I.submit_thread = std::thread([&I] { I.submit_worker_main(); });
  }
  I.opened = true;
  if (cfg.verbose)
    fprintf(stderr, "[engram-deep] open: layers=%zu depth=%zu max_pos=%zu windows/ticket=%zu ring=%u hot(L1=%zu,L14=%zu) lru=%zu MiB backend=%s\n",
            I.n_slots, I.depth, I.max_pos, I.window_slots, I.ring_entries, I.hot[0].rows(),
            I.n_slots > 1 ? I.hot[1].rows() : 0, (I.lru_on ? row_budget : 0) >> 20,
            I.pread_mode ? "pread(worker)" : "io_uring(O_DIRECT,READ)");
  return true;
}

void DeepPrefetcher::close() { p_->teardown(); }
bool DeepPrefetcher::is_open() const { return p_->opened; }

int DeepPrefetcher::submit_ids(const uint32_t* ids, size_t n_pos, std::string* err_out) {
  Impl& I = *p_;
  auto fail = [&](const std::string& m) {
    I.err = m;
    if (err_out) *err_out = m;
    return -1;
  };
  if (!I.opened) return fail("DeepPrefetcher::submit_ids: not open");
  if (I.ring_faulted) return fail("DeepPrefetcher::submit_ids: io_uring quarantined after a previous failure");
  if (!ids || n_pos == 0 || n_pos > I.max_pos)
    return fail("DeepPrefetcher::submit_ids: invalid ids/n_pos (max " + std::to_string(I.max_pos) + ")");

  I.reap_posted();
  I.try_finish_ready();
  I.try_free_slots();

  size_t slot = I.depth;
  for (size_t s = 0; s < I.depth; ++s)
    if (!I.tickets[s].alive) {
      slot = s;
      break;
    }
  if (slot == I.depth) {
    // Backpressure: drain the oldest live ticket so its slot can be recycled.
    size_t oldest = 0;
    uint64_t seq = UINT64_MAX;
    for (size_t s = 0; s < I.depth; ++s)
      if (I.tickets[s].alive && I.tickets[s].seq < seq) {
        seq = I.tickets[s].seq;
        oldest = s;
      }
    int h = Impl::make_handle(static_cast<uint32_t>(oldest), I.tickets[oldest].gen);
    std::string werr;
    for (size_t k = 0; k < I.n_slots; ++k) (void)wait_layer(h, k, &werr);
    Impl::Ticket& O = I.tickets[oldest];
    O.accepting = false;
    O.retired = true;
    I.stats.tickets_released++;
    I.try_free_slots();
    for (size_t s = 0; s < I.depth; ++s)
      if (!I.tickets[s].alive) {
        slot = s;
        break;
      }
    if (slot == I.depth) return fail("DeepPrefetcher::submit_ids: no recyclable ticket slot");
  }

  Impl::Ticket& T = I.tickets[slot];
  T.gen += 1;
  if (T.gen == 0 || T.gen >= (1u << 20)) T.gen = 1;
  T.alive = true;
  T.accepting = true;
  T.retired = false;
  T.failed = false;
  T.enter_counted = false;
  T.n_pos = n_pos;
  T.seq = ++I.next_seq;
  T.step_start_us = I.now();
  T.rows.clear();
  T.wins.clear();
  T.deps.clear();
  T.dep_layer_mask = 0;
  T.dependents = 0;
  auto abort_plan = [&](const std::string& m) {
    // Undo any dependency references taken while planning this aborted ticket.
    for (const auto& d : T.deps)
      if (d.first < I.depth) {
        Impl::Ticket& O = I.tickets[d.first];
        if (O.alive && O.gen == d.second && O.dependents > 0) --O.dependents;
      }
    I.drop_inflight_keys(static_cast<uint32_t>(slot), T.gen);
    T.rows.clear();
    T.wins.clear();
    T.deps.clear();
    T.refs.clear();
    T.win_done.clear();
    T.alive = false;
    T.accepting = false;
    T.retired = false;
    T.failed = false;
    for (size_t k = 0; k < Impl::kMaxLayers; ++k) {
      T.pending[k] = 0;
      T.assembled[k] = false;
      T.failed_layer[k] = false;
    }
    return fail(m);
  };
  T.submit_state.store(0, std::memory_order_relaxed);
  T.enter_calls = 0;
  T.submitted_n = 0;
  T.submit_err.clear();
  T.win_done.clear();
  for (size_t k = 0; k < Impl::kMaxLayers; ++k) {
    T.pending[k] = 0;
    T.assembled[k] = false;
    T.failed_layer[k] = false;
    T.landed_us[k] = 0;
    T.rows_off[k] = 0;
  }
  T.rows_off[Impl::kMaxLayers] = 0;
  const size_t max_rows = n_pos * I.n_slots * I.n_cols;
  const size_t max_layer = I.max_pos * I.n_cols * I.row_bytes;
  T.rows_buf.resize(std::max<size_t>(1, max_rows) * I.row_bytes);
  T.layer_buf.resize(I.n_slots * max_layer);
  T.refs.assign(I.n_slots * n_pos * I.n_cols, 0u);
  if (T.wins.capacity() < I.window_slots) T.wins.reserve(I.window_slots);

  const uint32_t nl = static_cast<uint32_t>(I.n_slots);
  std::unordered_map<uint32_t, uint32_t> seen;
  for (size_t k = 0; k < I.n_slots; ++k) {
    T.rows_off[k] = T.rows.size();
    seen.clear();
    seen.reserve(n_pos * I.n_cols * 2);
    I.stats.layer[k].lookups += static_cast<uint64_t>(n_pos) * I.n_cols;
    for (size_t p = 0; p < n_pos; ++p)
      for (size_t c = 0; c < I.n_cols; ++c) {
        const uint32_t real_row = ids[(p * nl + static_cast<uint32_t>(k)) * I.n_cols + c];
        auto it = seen.find(real_row);
        if (it != seen.end()) {
          T.refs[(k * n_pos + p) * I.n_cols + c] = it->second;
          continue;
        }
        const uint32_t local_idx = static_cast<uint32_t>(seen.size());
        seen.emplace(real_row, local_idx);
        T.refs[(k * n_pos + p) * I.n_cols + c] = local_idx;
        Impl::Row R;
        R.real_row = real_row;
        const uint64_t key = Impl::lru_key(k, real_row);
        uint8_t* dest = T.rows_buf.data() + (T.rows.size()) * I.row_bytes;
        if (I.hot[k].get(key, dest)) {
          R.src = 1;
          I.stats.layer[k].hot_hits++;
          I.stats.hot_hits++;
          T.rows.push_back(R);
          continue;
        }
        auto fit = I.inflight.find(key);
        if (fit != I.inflight.end()) {
          Impl::Ticket& O = I.tickets[fit->second.slot];
          if (O.alive && O.gen == fit->second.gen && O.accepting) {
            R.src = 3;
            R.dep_slot = fit->second.slot;
            R.dep_gen = fit->second.gen;
            R.dep_row = fit->second.row;
            R.w_in = fit->second.layer;  // unused for dep
            T.deps.push_back({fit->second.slot, fit->second.gen});
            T.dep_layer_mask |= (1u << k);
            O.dependents++;
            I.stats.layer[k].dedup_hits++;
            I.stats.dedup_hits++;
            T.rows.push_back(R);
            continue;
          }
        }
        if (I.lru_on && I.lru.get(key, dest)) {
          R.src = 2;
          I.stats.layer[k].lru_hits++;
          I.stats.lru_hits++;
          I.hot[k].put(key, dest);
          T.rows.push_back(R);
          continue;
        }
        // Cold miss: build aligned window(s) for this row.
        const uint32_t io_row = I.io_row_for(k, real_row);
        std::string aerr;
        if (I.sources[k].two_region) {
          EngramStreamer::SplitAddress sa;
          if (!I.addr_streamer.split_address(k, io_row, &sa, &aerr))
            return abort_plan("DeepPrefetcher::submit_ids: " + aerr);
          if (I.sector_weights[k]) {
            sa.weight_in_slot = static_cast<uint32_t>(sa.weight_payload_off & 511u);
            sa.weight_window_off = sa.weight_payload_off - sa.weight_in_slot;
            sa.weight_window_len = sa.weight_in_slot <= 256u ? 512u : 1024u;
          }
          if (sa.weight_window_len > I.slot_bytes || sa.scale_window_len > I.slot_bytes)
            return abort_plan("DeepPrefetcher::submit_ids: window larger than arena slot");
          R.w_in = sa.weight_in_slot;
          R.w_win = static_cast<int32_t>(T.wins.size());
          T.wins.push_back({static_cast<uint32_t>(k), sa.file_index, sa.weight_window_off, sa.weight_window_len, 0});
          if (!I.scales) {
            R.s_in = sa.scale_in_slot;
            R.s_win = static_cast<int32_t>(T.wins.size());
            T.wins.push_back(
                {static_cast<uint32_t>(k), sa.file_index, sa.scale_window_off, sa.scale_window_len, 0});
          }
        } else {
          EngramStreamer::RowAddress ra;
          if (!I.addr_streamer.address(k, io_row, &ra, &aerr))
            return abort_plan("DeepPrefetcher::submit_ids: " + aerr);
          if (ra.window_len > I.slot_bytes) return abort_plan("DeepPrefetcher::submit_ids: window larger than arena slot");
          R.w_in = ra.in_slot;
          R.w_win = static_cast<int32_t>(T.wins.size());
          T.wins.push_back({static_cast<uint32_t>(k), ra.file_index, ra.window_off, ra.window_len, 0});
        }
        T.rows.push_back(R);
      }
    T.rows_off[k + 1] = T.rows.size();
    const uint64_t uniq = T.rows_off[k + 1] - T.rows_off[k];
    I.stats.layer[k].unique_rows += uniq;
    if (uniq > 0 && T.rows_off[k] >= max_rows) return abort_plan("DeepPrefetcher::submit_ids: internal row overflow");
  }

  // Coalesce identical windows within this ticket and order them by (layer, file, offset).
  if (!T.wins.empty()) {
    if (T.wins.size() > I.window_slots) return abort_plan("DeepPrefetcher::submit_ids: ticket windows exceed arena slice");
    for (size_t i = 0; i < T.wins.size(); ++i) T.wins[i].slot_index = static_cast<uint32_t>(i);
    const auto key = [](const Impl::Win& w) { return std::tie(w.layer, w.file_index, w.off, w.len); };
    std::sort(T.wins.begin(), T.wins.end(), [&](const auto& a, const auto& b) { return key(a) < key(b); });
    std::vector<int32_t> remap(T.wins.size(), 0);
    size_t count = 0;
    for (auto w : T.wins) {
      const uint32_t original = w.slot_index;
      if (!count || key(w) != key(T.wins[count - 1])) {
        w.slot_index = static_cast<uint32_t>(count);
        T.wins[count++] = w;
      }
      remap[original] = static_cast<int32_t>(count - 1);
    }
    T.wins.resize(count);
    for (auto& R : T.rows) {
      if (R.w_win >= 0) R.w_win = remap[static_cast<size_t>(R.w_win)];
      if (R.s_win >= 0) R.s_win = remap[static_cast<size_t>(R.s_win)];
    }
  }
  T.win_done.assign(T.wins.size(), 0);
  for (const auto& w : T.wins) {
    T.pending[w.layer]++;
    I.stats.layer[w.layer].windows++;
  }

  // Register this ticket's rows for younger in-flight dedup (only if still accepting).
  if (T.accepting) {
    for (size_t k = 0; k < I.n_slots; ++k)
      for (size_t r = T.rows_off[k]; r < T.rows_off[k + 1]; ++r) {
        const uint64_t key = Impl::lru_key(k, T.rows[r].real_row);
        if (I.inflight.find(key) == I.inflight.end())
          I.inflight.emplace(key, Impl::InflightRef{static_cast<uint32_t>(slot), T.gen, static_cast<uint32_t>(k),
                                                    static_cast<uint32_t>(r)});
      }
  }

  // Layers with zero windows and no pending dependencies complete immediately.
  for (size_t k = 0; k < I.n_slots; ++k)
    if (T.pending[k] == 0 && I.deps_ready(T, k)) I.finish_layer(T, k);
  // A ticket whose every row is already dependency-free and assembled with no I/O is ready now.
  bool all_done = true;
  for (size_t k = 0; k < I.n_slots; ++k)
    if (!T.assembled[k] && !T.failed_layer[k]) all_done = false;

  if (!T.wins.empty()) {
    if (I.pread_mode) {
      {
        std::lock_guard<std::mutex> g(I.io_mu);
        I.pread_jobs.push_back({static_cast<uint32_t>(slot), T.gen});
      }
      I.io_cv.notify_all();
    } else {
      const unsigned sq_head = __atomic_load_n(I.ring.sq_head, __ATOMIC_ACQUIRE);
      if (I.ring.entries - (I.fill_tail - sq_head) < T.wins.size())
        return abort_plan("DeepPrefetcher::submit_ids: SQ ring has no room for the ticket");
      uint8_t* base = I.arena_base(slot);
      unsigned tail = I.fill_tail;
      for (size_t i = 0; i < T.wins.size(); ++i) {
        const Impl::Win& w = T.wins[i];
        io_uring_sqe* sqe = I.ring.reserve(tail);
        sqe->opcode = IORING_OP_READ;
        sqe->fd = I.fds[w.file_index];
        sqe->off = w.off;
        sqe->addr = reinterpret_cast<uint64_t>(base + size_t(w.slot_index) * I.slot_bytes);
        sqe->len = w.len;
        sqe->user_data = Impl::pack_ud(static_cast<uint32_t>(i), w.layer, static_cast<uint32_t>(slot), T.gen);
        I.ring.sq_array[tail & *I.ring.sq_mask] = tail & *I.ring.sq_mask;
        ++tail;
      }
      I.fill_tail = tail;
      const unsigned n = static_cast<unsigned>(T.wins.size());
      if (I.cfg.submit_on_thread && I.submit_thread.joinable()) {
        {
          std::lock_guard<std::mutex> g(I.submit_mu);
          I.submit_jobs.push_back({static_cast<uint32_t>(slot), T.gen, tail, n});
        }
        I.submit_cv.notify_one();
      } else {
        std::string serr;
        unsigned enters = 0;
        const unsigned accepted = I.ring.submit(tail, n, &serr, &enters);
        T.enter_calls = enters;
        T.submitted_n = accepted;
        T.submit_err = serr;
        const bool bad = !serr.empty() || accepted < n;
        T.submit_state.store(bad ? 2 : 1, std::memory_order_release);
        if (bad) {
          I.ring_faulted = true;
          unsigned drained = 0;
          std::string werr;
          while (drained < accepted) {
            I.reap_posted();
            drained = 0;
            for (uint8_t d : T.win_done) drained += d ? 1u : 0u;
            if (drained >= accepted) break;
            if (!I.ring.wait_cq(1, &werr)) break;
          }
          const std::string m = serr.empty() ? "io_uring_enter(submit): partial submission" : serr;
          return abort_plan(m);
        }
      }
    }
  }

  I.account_submit(T);
  I.stats.tickets++;
  if (T.wins.empty()) I.stats.no_io_tickets++;
  size_t live = 0;
  for (const auto& X : I.tickets)
    if (X.alive) ++live;
  if (live > I.stats.max_in_flight) I.stats.max_in_flight = live;
  I.try_finish_ready();
  I.try_free_slots();
  (void)all_done;
  return Impl::make_handle(static_cast<uint32_t>(slot), T.gen);
}

bool DeepPrefetcher::wait_layer(int ticket, size_t layer_slot, std::string* err_out) {
  Impl& I = *p_;
  Impl::Ticket* Tp = I.decode(ticket);
  if (!Tp) {
    if (err_out) *err_out = "DeepPrefetcher::wait_layer: stale or invalid ticket";
    return false;
  }
  if (layer_slot >= I.n_slots) {
    if (err_out) *err_out = "DeepPrefetcher::wait_layer: layer slot out of range";
    return false;
  }
  Impl::Ticket& T = *Tp;
  const double t0 = I.now();
  if (T.failed_layer[layer_slot]) {
    if (err_out) *err_out = I.err;
    return false;
  }
  if (T.assembled[layer_slot]) return true;

  // Make sure the helper thread has issued this ticket's SQEs before waiting on CQEs.
  if (!T.wins.empty() && !I.pread_mode && I.cfg.submit_on_thread && I.submit_thread.joinable()) {
    while (T.submit_state.load(std::memory_order_acquire) == 0) cpu_relax();
    const uint8_t st = T.submit_state.load(std::memory_order_acquire);
    I.account_submit(T);
    if (st == 2 || T.submitted_n < T.wins.size()) {
      I.ring_faulted = true;
      unsigned drained = 0;
      std::string werr;
      while (drained < T.submitted_n) {
        I.reap_posted();
        drained = 0;
        for (uint8_t d : T.win_done) drained += d ? 1u : 0u;
        if (drained >= T.submitted_n) break;
        if (!I.ring.wait_cq(1, &werr)) break;
      }
      const std::string m = T.submit_err.empty() ? "io_uring_enter(submit): partial submission" : T.submit_err;
      if (err_out) *err_out = m;
      if (I.err.empty()) I.err = m;
      T.failed = true;
      T.accepting = false;
      for (size_t k = 0; k < I.n_slots; ++k) T.failed_layer[k] = true;
      return false;
    }
  }

  if (T.pending[layer_slot] != 0) {
    if (!I.pread_mode) {
      I.reap_posted();
      while (T.pending[layer_slot] != 0) {
        std::string werr;
        if (!I.ring.wait_cq(1, &werr)) {
          I.ring_faulted = true;
          if (I.err.empty()) I.err = werr;
          if (err_out) *err_out = werr;
          T.failed = true;
          T.accepting = false;
          for (size_t k = 0; k < I.n_slots; ++k) T.failed_layer[k] = true;
          for (size_t k = 0; k < I.n_slots; ++k) T.pending[k] = 0;
          return false;
        }
        I.reap_posted();
      }
    } else {
      std::unique_lock<std::mutex> lk(I.io_mu);
      I.io_cv.wait(lk, [&] { return T.pending[layer_slot] == 0; });
      if (T.pending[layer_slot] == 0 && T.landed_us[layer_slot] > 0) {
        // accounted by the pread worker
      }
    }
  } else {
    I.stats.layer[layer_slot].landed_before_await = true;
  }

  if (T.failed_layer[layer_slot]) {
    I.stats.layer[layer_slot].await_us += I.now() - t0;
    if (err_out) *err_out = I.err;
    return false;
  }

  // Resolve dependencies on older tickets for this layer before copying rows.
  if (T.dep_layer_mask & (1u << layer_slot)) {
    std::vector<std::pair<uint32_t, uint32_t>> deps = T.deps;
    for (const auto& d : deps) {
      if (d.first >= I.depth) continue;
      Impl::Ticket& O = I.tickets[d.first];
      if (!O.alive || O.gen != d.second) continue;
      const int oh = Impl::make_handle(d.first, d.second);
      std::string werr;
      if (!wait_layer(oh, layer_slot, &werr)) {
        T.failed_layer[layer_slot] = true;
        if (I.err.empty()) I.err = werr;
        if (err_out) *err_out = werr;
        I.stats.layer[layer_slot].await_us += I.now() - t0;
        return false;
      }
    }
  }
  if (!T.assembled[layer_slot]) I.finish_layer(T, layer_slot);
  const double us = I.now() - t0;
  I.stats.layer[layer_slot].await_us += us;
  if (T.failed_layer[layer_slot]) {
    I.try_finish_ready();
    I.try_free_slots();
    if (err_out) *err_out = I.err;
    return false;
  }
  I.try_finish_ready();
  I.try_free_slots();
  return true;
}

bool DeepPrefetcher::layer_complete_now(int ticket, size_t layer_slot) const {
  Impl& I = *const_cast<Impl*>(p_);
  Impl::Ticket* Tp = I.decode(ticket);
  if (!Tp) return false;
  const Impl::Ticket& T = *Tp;
  if (layer_slot >= I.n_slots) return false;
  if (T.failed_layer[layer_slot]) return false;
  if (T.assembled[layer_slot]) return true;
  if (T.pending[layer_slot] == 0) return I.deps_ready(T, layer_slot);
  if (I.pread_mode) {
    std::unique_lock<std::mutex> g(I.io_mu, std::try_to_lock);
    return g.owns_lock() && T.pending[layer_slot] == 0 && I.deps_ready(T, layer_slot);
  }
  if (!I.ring.cqes) return false;
  const uint32_t slot = static_cast<uint32_t>(&T - I.tickets.data());
  const uint32_t gen = T.gen;
  const unsigned head = __atomic_load_n(I.ring.cq_head, __ATOMIC_RELAXED);
  const unsigned tail = __atomic_load_n(I.ring.cq_tail, __ATOMIC_ACQUIRE);
  uint32_t done = 0;
  for (unsigned h = head; h != tail; ++h) {
    const io_uring_cqe& c = I.ring.cqes[h & *I.ring.cq_mask];
    uint32_t idx = 0, layer = 0, cs = 0, cg = 0;
    Impl::unpack_ud(c.user_data, &idx, &layer, &cs, &cg);
    if (cs == slot && cg == gen && layer == layer_slot && idx < T.wins.size() && !T.win_done[idx] &&
        T.wins[idx].layer == layer_slot)
      ++done;
  }
  if (done < T.pending[layer_slot]) return false;
  return I.deps_ready(T, layer_slot);
}

bool DeepPrefetcher::layer_rows(int ticket, size_t layer_slot, const uint8_t** rows, size_t* n_pos,
                                size_t* n_cols) const {
  Impl& I = *const_cast<Impl*>(p_);
  Impl::Ticket* Tp = I.decode(ticket);
  if (!Tp) return false;
  const Impl::Ticket& T = *Tp;
  if (layer_slot >= I.n_slots || T.failed_layer[layer_slot] || !T.assembled[layer_slot]) return false;
  const size_t layer_stride = I.max_pos * I.n_cols * I.row_bytes;
  if (rows) *rows = T.layer_buf.data() + layer_slot * layer_stride;
  if (n_pos) *n_pos = T.n_pos;
  if (n_cols) *n_cols = I.n_cols;
  return true;
}

void DeepPrefetcher::release(int ticket) {
  Impl& I = *p_;
  Impl::Ticket* T = I.decode(ticket);
  if (!T) return;
  const uint32_t slot = static_cast<uint32_t>(ticket) & 7u;
  T->accepting = false;
  T->retired = true;
  I.drop_inflight_keys(slot, T->gen);
  I.stats.tickets_released++;
  I.reap_posted();
  I.try_finish_ready();
  I.try_free_slots();
}

bool DeepPrefetcher::ticket_alive(int ticket) const { return p_->decode(ticket) != nullptr; }

void DeepPrefetcher::poll() {
  Impl& I = *p_;
  I.reap_posted();
  I.try_finish_ready();
  I.try_free_slots();
}

DeepStats DeepPrefetcher::stats_snapshot() const {
  Impl& I = *const_cast<Impl*>(p_);
  std::unique_lock<std::mutex> lk(I.io_mu, std::defer_lock);
  if (I.pread_mode) lk.lock();
  return I.stats;
}

void DeepPrefetcher::reset_stats() {
  Impl& I = *p_;
  std::unique_lock<std::mutex> lk(I.io_mu, std::defer_lock);
  if (I.pread_mode) lk.lock();
  I.stats = DeepStats{};
}

const std::string& DeepPrefetcher::last_error() const { return p_->err; }
const char* DeepPrefetcher::backend_name() const {
  return p_->pread_mode ? "pread(deep,worker)" : "io_uring(deep,O_DIRECT,READ)";
}
size_t DeepPrefetcher::depth() const { return p_->depth; }
size_t DeepPrefetcher::max_positions() const { return p_->max_pos; }
size_t DeepPrefetcher::max_ticket_windows() const { return p_->window_slots; }
size_t DeepPrefetcher::ticket_arena_bytes() const { return p_->ticket_arena_stride; }

}  // namespace vj
