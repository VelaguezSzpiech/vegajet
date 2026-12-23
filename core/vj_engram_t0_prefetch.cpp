// vj_engram_t0_prefetch.cpp -- t=0 asynchronous Engram prefetch.  See the header for the design.
//
// Transport, stated once and enforced by construction:
//   * plain IORING_OP_READ into our own 4096-aligned arena,
//   * O_DIRECT open (buffered only if the filesystem refuses O_DIRECT),
//   * no fixed/registered buffers and no synchronous open flag anywhere in this file, because the
//     deployment volume (ntfs3) and does not support the registered-buffer opcode.
// Everything below goes through raw syscalls on the kernel UAPI header; no liburing dependency,
// same as w19's streamer.
//
// One ticket covers BOTH layers. Staged verify can prioritize the first source on the helper;
// the caller still owns CQ consumption and validates every layer-tagged completion.

#include "core/vj_engram_t0_prefetch.hpp"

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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

std::string sys_err(int e, const char* what) {
  return std::string(what) + ": " + strerror(e);
}

size_t next_pow2(size_t v) {
  size_t p = 1;
  while (p < v) p <<= 1;
  return p;
}

// ---------------------------------------------------------------------------------------- ring
// Minimal single-ring io_uring driver: setup, batched submit, syscall-free CQE peeking,
// blocking wait.  Deliberately no buffer-registration path.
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
    const int fd_ = static_cast<int>(syscall(__NR_io_uring_setup, next_pow2(want), &p));
    if (fd_ < 0) {
      *err = sys_err(errno, "io_uring_setup");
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
    void* sq = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                    IORING_OFF_SQ_RING);
    if (sq == MAP_FAILED) {
      *err = sys_err(errno, "mmap SQ ring");
      close_ring();
      return false;
    }
    sq_ptr = sq;
    if (single_mmap) {
      cq_ptr = sq;
    } else {
      void* cq = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                      IORING_OFF_CQ_RING);
      if (cq == MAP_FAILED) {
        *err = sys_err(errno, "mmap CQ ring");
        close_ring();
        return false;
      }
      cq_ptr = cq;
    }
    sqes_sz = p.sq_entries * sizeof(io_uring_sqe);
    void* sqe = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                     IORING_OFF_SQES);
    if (sqe == MAP_FAILED) {
      *err = sys_err(errno, "mmap SQEs");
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

  // Publish the batch: `new_tail` is the already-advanced tail (the caller filled sq_tail..new_tail),
  // then drive it with io_uring_enter(to_submit=n, min_complete=0) -- no GETEVENTS, so this call
  // does not wait for a single completion.
  unsigned submit(unsigned new_tail, unsigned n, std::string* err, unsigned* enters) {
    __atomic_store_n(sq_tail, new_tail, __ATOMIC_RELEASE);
    unsigned submitted = 0;
    unsigned calls = 0;
    while (submitted < n) {
      ++calls;
      const int r =
          static_cast<int>(syscall(__NR_io_uring_enter, fd, n - submitted, 0u, 0u, nullptr, 0u));
      if (r < 0) {
        if (errno == EINTR) continue;
        *err = sys_err(errno, "io_uring_enter(submit)");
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

  // Completions the kernel already posted, read out of the shared ring.  No system call.
  unsigned peek_cq() const {
    const unsigned head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
    const unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
    return tail - head;
  }

  // GETEVENTS can return early. Use only before releasing the sole CQ consumer:
  // the head stays fixed and the CQ can hold the entire ticket.
  bool wait_posted(unsigned count, std::string* err) {
    while (peek_cq() < count)
      if (!wait_cq(count, err)) return false;
    return true;
  }

  bool wait_cq(unsigned min_complete, std::string* err) {
    for (;;) {
      const int r = static_cast<int>(
          syscall(__NR_io_uring_enter, fd, 0u, min_complete, IORING_ENTER_GETEVENTS, nullptr, 0u));
      if (r < 0) {
        if (errno == EINTR) continue;
        *err = sys_err(errno, "io_uring_enter(wait)");
        return false;
      }
      return true;
    }
  }
};

}  // namespace

// ------------------------------------------------------------------------------------ Impl
struct T0Prefetcher::Impl {
  struct Win {
    uint32_t layer = 0;
    uint32_t file_index = 0;
    uint64_t off = 0;
    uint32_t len = 0;
    uint32_t slot_index = 0;
  };
  struct Row {
    uint32_t real_row = 0;
    int32_t w_win = -1;  // -1 => satisfied without I/O (host-RAM hit)
    int32_t s_win = -1;
    uint32_t w_in = 0;
    uint32_t s_in = 0;
    bool from_lru = false;
  };

  // ---- configuration / geometry
  T0Config cfg;
  const HashTables* tables = nullptr;
  std::vector<TableSource> sources;
  size_t n_slots = 0;
  size_t n_cols = 0;
  size_t row_bytes = 264, emb_bytes = 256, scale_bytes = 8;
  size_t align = 4096, slot_bytes = 8192;
  size_t max_pos = 8, refs_per_layer = 24;
  bool direct = true;
  bool sector_weights[2]{};
  bool pread_mode = false;
  bool lru_on = false;
  bool opened = false;

  // ---- addressing: reuses w19's split-tensor math (never submitted through)
  EngramStreamer addr_streamer;
  HashPlanner planner;
  std::vector<uint32_t> plan_scratch;
  std::vector<int> fds;

  // ---- host-RAM LRU (the same class the w9/w19 prefill cache uses)
  RowLru lru;
  std::unique_ptr<uint8_t, decltype(&std::free)> scales{nullptr, &std::free};
  size_t scale_base[2]{};  // offset of row zero in scales, including any leading alignment bytes
  // Per-step planning scratch, reused across steps (no heap traffic on the decode hot path).
  std::vector<std::vector<Row>> scratch_layers;
  std::unordered_map<uint32_t, int32_t> scratch_seen;

  // ---- io_uring
  Ring ring;
  uint8_t* arena = nullptr;
  size_t arena_bytes = 0;
  unsigned ring_entries = 0;

  // ---- submit helper thread (see the header: on this kernel plain O_DIRECT READs are issued
  //      inline by the submitting thread, so the one io_uring_enter() runs here instead)
  std::thread submit_thread;
  std::mutex submit_mu;
  std::condition_variable submit_cv;
  std::atomic<bool> submit_go{false};
  std::atomic<bool> submit_done{true};
  bool stop_submit = false;
  unsigned job_new_tail = 0, job_n = 0, job_prefix = 0;
  std::atomic<bool> prefix_submitted{false};
  double last_enter_us = 0;
  unsigned last_enter_calls = 0;
  unsigned last_submitted_n = 0;
  bool ring_faulted = false;
  bool enter_counted = false;
  std::string submit_err;

  // ---- pread fallback worker
  std::thread worker;
  std::mutex io_mu;
  std::mutex api_mu;
  std::condition_variable io_cv;
  bool stop = false;
  bool job_pending = false;

  // ---- per-batch windows and rows
  std::vector<Win> wins;
  std::vector<int32_t> remap;
  std::vector<Row> rows;
  std::vector<size_t> rows_off;
  std::vector<int32_t> refs;
  std::vector<size_t> refs_off;
  std::vector<uint8_t> rows_buf;
  std::vector<uint8_t> layer_buf;
  std::vector<uint32_t> pending;
  std::vector<uint32_t> win_layer_count;
  std::vector<uint8_t> win_done;
  struct HeldCqe {
    uint32_t idx = 0;
    int32_t res = 0;
  };
  std::vector<HeldCqe> held_cqes;  // only populated by the offline test hook below
  std::vector<bool> assembled, consumed, failed;
  std::vector<double> landed_us;

  // ---- step state
  T0State state = T0State::Idle;
  size_t last_n_pos = 0;
  size_t seq_pos = 0;
  double step_start_us = 0;
  T0Stats stats;
  std::string err;
  std::string io_path_str;
  bool warned_fallback = false;

  // ---------------------------------------------------------------- helpers
  double now() const { return mono_us(); }

  int slot_for_layer(int layer_id) const {
    for (size_t k = 0; k < sources.size(); ++k)
      if (static_cast<int>(sources[k].layer_id) == layer_id) return static_cast<int>(k);
    return -1;
  }

  uint64_t lru_key(uint32_t slot, uint32_t row) const {
    return (static_cast<uint64_t>(slot) << 32) | static_cast<uint64_t>(row);
  }

  uint32_t io_row_for(uint32_t slot, uint32_t real_row) const {
    uint64_t fold = slot < cfg.io_fold_rows.size() ? cfg.io_fold_rows[slot] : 0;
    if (fold == 0 && slot < sources.size()) fold = sources[slot].n_rows;
    if (fold == 0) return real_row;
    return static_cast<uint32_t>(static_cast<uint64_t>(real_row) % fold);
  }

  // Don't infer direct-I/O constraints of the second shard from the first
  // shard's scale test. Probe the actual descriptor at an odd sector offset
  // with both possible window lengths, comparing to an aligned page read.
  bool probe_sector_weights(size_t k) const {
    const auto& s = sources[k];
    if (!direct || align != 4096 || slot_bytes % 4096 || !s.two_region || s.weight_row_bytes != 256)
      return false;
    alignas(4096) uint8_t page[4096], part[1024];
    const off_t off = static_cast<off_t>(s.weight_offset & ~uint64_t(4095));
    if (::pread(fds[k], page, sizeof(page), off) != ssize_t(sizeof(page))) return false;
    for (size_t len : {512u, 1024u})
      if (::pread(fds[k], part, len, off + 512) != ssize_t(len) || memcmp(part, page + 512, len))
        return false;
    return true;
  }

  // Read once from the same immutable descriptors as the weight SQEs. Charge the aligned
  // allocation to the row cache and publish only after every scale byte has landed.
  size_t preload_scales() {
    constexpr size_t page = 4096, chunk = 8u << 20, row_floor = 64u << 20;
    if (!lru_on || cfg.lru_bytes <= row_floor) return 0;
    struct Span { uint64_t off; size_t need, len; } spans[2]{};
    size_t total = 0;
    for (size_t k = 0; k < n_slots; ++k) {
      const auto& s = sources[k];
      const uint64_t n = k < cfg.io_fold_rows.size() && cfg.io_fold_rows[k]
                             ? cfg.io_fold_rows[k] : s.n_rows;
      if (!s.two_region || !s.scale_row_bytes || !n || n > s.n_rows) return 0;
      struct stat st{};
      if (fstat(fds[k], &st) || st.st_size < 0 || s.scale_offset > uint64_t(st.st_size) ||
          n > (uint64_t(st.st_size) - s.scale_offset) / s.scale_row_bytes) return 0;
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
          got = ::pread(fds[k], staged.get() + base + i, std::min(chunk, s.len - i),
                        static_cast<off_t>(s.off + i));
        } while (got < 0 && errno == EINTR);
        // A final direct read may end at EOF before its alignment padding.
        if (got < 0 || size_t(got) < std::min(chunk, s.need - i)) return 0;
      }
      base += s.len;
    }
    scales = std::move(staged);
    return total;
  }

  void warn_fallback_once(const std::string& why) {
    if (warned_fallback) return;
    warned_fallback = true;
    fprintf(stderr,
            "[engram-t0] WARNING: io_uring/O_DIRECT unavailable (%s).\n"
            "[engram-t0] WARNING: falling back to the pread worker path.  The prefetch keeps its\n"
            "[engram-t0] WARNING: non-blocking contract, but one submit no longer means one\n"
            "[engram-t0] WARNING: io_uring_enter and device-side queueing is gone.\n",
            why.c_str());
  }

  void teardown() {
    if (submit_thread.joinable()) {
      {
        std::lock_guard<std::mutex> g(submit_mu);
        stop_submit = true;
      }
      submit_cv.notify_all();
      submit_thread.join();
    }
    if (worker.joinable()) {
      {
        std::lock_guard<std::mutex> g(io_mu);
        stop = true;
      }
      io_cv.notify_all();
      worker.join();
    }
    ring.close_ring();
    if (arena) {
      free(arena);
      arena = nullptr;
    }
    for (int fd : fds)
      if (fd >= 0) ::close(fd);
    fds.clear();
    scales.reset();
    addr_streamer.close();
    opened = false;
    state = T0State::Idle;
  }

  void reset_step() {
    state = T0State::Idle;
    wins.clear();
    held_cqes.clear();
    for (size_t k = 0; k < n_slots; ++k) {
      pending[k] = 0;
      win_layer_count[k] = 0;
      assembled[k] = false;
      consumed[k] = false;
      failed[k] = false;
      landed_us[k] = 0;
    }
  }

  // Assemble the rows of layer k out of the arena (or out of the copy taken at submit time for
  // host-RAM hits), scatter them to every (pos, col) that referenced them, and insert the misses
  // into the LRU.  Caller has established pending[k] == 0.
  void finish_layer(size_t k) {
    // A speculative root can be drained without a layer_rows() call. Never
    // poison its replacement batch's LRU with bytes from a failed window.
    if (assembled[k] || failed[k]) return;
    const size_t base = rows_off[k];
    const size_t nrows = rows_off[k + 1] - rows_off[k];
    uint8_t* lb = layer_buf.data() + k * refs_per_layer * row_bytes;
    for (size_t r = 0; r < nrows; ++r) {
      Row& R = rows[base + r];
      if (R.from_lru) continue;  // already in rows_buf, copied at submit time
      uint8_t* dst = rows_buf.data() + (base + r) * row_bytes;
      if (R.w_win >= 0) {
        const Win& w = wins[static_cast<size_t>(R.w_win)];
        memcpy(dst, arena + static_cast<size_t>(w.slot_index) * slot_bytes + R.w_in, emb_bytes);
      }
      if (R.s_win >= 0) {
        const Win& w = wins[static_cast<size_t>(R.s_win)];
        memcpy(dst + emb_bytes, arena + static_cast<size_t>(w.slot_index) * slot_bytes + R.s_in,
               scale_bytes);
      } else if (scales && R.w_win >= 0) {
        const size_t io_row = io_row_for(static_cast<uint32_t>(k), R.real_row);
        memcpy(dst + emb_bytes, scales.get() + scale_base[k] + io_row * scale_bytes, scale_bytes);
      }
      if (lru_on) {
        lru.put(lru_key(static_cast<uint32_t>(k), R.real_row), dst);
        stats.lru_puts++;
      }
    }
    for (size_t i = refs_off[k]; i < refs_off[k + 1]; ++i) {
      const int32_t r = refs[i];
      uint8_t* dst = lb + (i - refs_off[k]) * row_bytes;
      if (r < 0) {
        memset(dst, 0, row_bytes);
        continue;
      }
      memcpy(dst, rows_buf.data() + (base + static_cast<size_t>(r)) * row_bytes, row_bytes);
    }
    assembled[k] = true;
  }

  // Account one completion for its layer.  user_data is layer-tagged: (layer_slot << 32) | idx.
  void complete_win(unsigned idx, uint32_t tagged_layer, int32_t res) {
    if (idx >= wins.size() || win_done[idx]) return;
    const Win& w = wins[idx];
    if (w.layer != tagged_layer) return;  // stale/mismatched completion: never alias a newer batch
    win_done[idx] = 1;
    if (res < 0) {
      stats.layer[w.layer].io_errors++;
      failed[w.layer] = true;
      if (err.empty()) err = "engram t0 read failed: " + sys_err(-res, "read");
    } else if (static_cast<uint32_t>(res) != w.len) {
      stats.layer[w.layer].io_errors++;
      failed[w.layer] = true;
      if (err.empty())
        err = "engram t0 short read: " + std::to_string(res) + " of " + std::to_string(w.len);
    } else {
      stats.layer[w.layer].bytes += w.len;
      stats.bytes_issued += w.len;
      stats.reads_issued++;
    }
    if (pending[w.layer] > 0) --pending[w.layer];
    if (pending[w.layer] == 0 && landed_us[w.layer] == 0)
      landed_us[w.layer] = now() - step_start_us;
  }

  // Release parked completions (offline test hook only; a no-op with held_cqes empty).
  void release_held_cqes() {
    if (held_cqes.empty()) return;
    std::vector<HeldCqe> keep;
    for (const HeldCqe& h : held_cqes) {
      if (h.idx >= wins.size()) continue;
      const uint32_t layer = wins[h.idx].layer;
      if (cfg.test_hold_layer_fn && cfg.test_hold_layer_fn(cfg.test_hold_layer_ctx, layer)) {
        keep.push_back(h);
        continue;
      }
      complete_win(h.idx, layer, h.res);
    }
    held_cqes.swap(keep);
  }

  // Consume whatever completions the kernel has posted, without a system call.  Completions are
  // published per layer from the layer-tagged user_data, so reaping Layer 1 never waits for or
  // accounts Layer 14: Layer 14's reads stay in flight (or sit parked in the CQ ring) while the
  // caller decodes/uploaded Layer 1 and the GPU runs Layers 1..13.
  void reap_posted() {
    release_held_cqes();
    unsigned head = __atomic_load_n(ring.cq_head, __ATOMIC_RELAXED);
    const unsigned tail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
    if (head == tail) return;
    while (head != tail) {
      const io_uring_cqe c = ring.cqes[head & *ring.cq_mask];
      const uint64_t ud = c.user_data;
      const unsigned idx = static_cast<unsigned>(ud & 0xffffffffu);
      const uint32_t tagged_layer = static_cast<uint32_t>(ud >> 32);
      const int32_t res = c.res;
      ++head;
      if (idx >= wins.size() || win_done[idx] || wins[idx].layer != tagged_layer) continue;
      const uint32_t layer = wins[idx].layer;
      if (cfg.test_hold_layer_fn && cfg.test_hold_layer_fn(cfg.test_hold_layer_ctx, layer)) {
        held_cqes.push_back({idx, res});
        continue;
      }
      complete_win(idx, tagged_layer, res);
    }
    __atomic_store_n(ring.cq_head, head, __ATOMIC_RELEASE);
  }

  bool all_layers_done() const {
    for (size_t k = 0; k < n_slots; ++k)
      if (pending[k] != 0) return false;
    return true;
  }

  void submit_worker_main() {
    for (;;) {
      int spins = 0;
      while (!submit_go.load(std::memory_order_acquire)) {
        if (__atomic_load_n(&stop_submit, __ATOMIC_RELAXED)) return;
        if (++spins > 200000) {  // ~100-200 us of spin, then sleep
          std::unique_lock<std::mutex> lk(submit_mu);
          submit_cv.wait(lk, [&] { return submit_go.load(std::memory_order_acquire) || stop_submit; });
          if (stop_submit) return;
          spins = 0;
        } else {
          __builtin_ia32_pause();
        }
      }
      submit_go.store(false, std::memory_order_relaxed);
      const unsigned new_tail = job_new_tail, n = job_n;
      const double t0 = now();
      std::string e;
      unsigned calls = 0;
      const unsigned prefix = job_prefix;
      unsigned accepted = ring.submit(prefix ? new_tail - n + prefix : new_tail,
                                      prefix ? prefix : n, &e, &calls);
      double enter_us = now() - t0;
      // Driving the tail immediately can strand prefix completions behind a long
      // second enter. Until prefix_submitted or submit_done, the caller can peek
      // but cannot reap. Wait only for a fully accepted prefix; on wait failure
      // skip the tail and let await_layer_engram drain/quarantine the ticket.
      if (prefix && accepted == prefix && e.empty() && ring.wait_posted(prefix, &e)) {
        // The caller alone consumes and checks CQEs (including short/error reads).
        {
          std::lock_guard<std::mutex> g(submit_mu);
          prefix_submitted.store(true, std::memory_order_release);
        }
        submit_cv.notify_all();
        if (cfg.test_before_second_submit) cfg.test_before_second_submit(cfg.test_hold_layer_ctx);
        unsigned more_calls = 0;
        const double tail_start = now();
        accepted += ring.submit(new_tail, n - prefix, &e, &more_calls);
        enter_us += now() - tail_start;
        calls += more_calls;
      }
      last_enter_us = enter_us;
      last_enter_calls = calls;
      last_submitted_n = accepted;
      submit_err = e;
      // Publish under the waiter's mutex: otherwise a notify between the
      // predicate check and sleep can cost the entire 1 ms wait_for timeout.
      {
        std::lock_guard<std::mutex> g(submit_mu);
        submit_done.store(true, std::memory_order_release);
      }
      submit_cv.notify_all();
    }
  }

  void wait_submit_done(bool allow_prefix) {
    const auto ready = [&] {
      return submit_done.load(std::memory_order_acquire) ||
             (allow_prefix && prefix_submitted.load(std::memory_order_acquire));
    };
    int spins = 0;
    while (!ready()) {
      if (++spins > 5000) {
        std::unique_lock<std::mutex> lk(submit_mu);
        submit_cv.wait_for(lk, std::chrono::milliseconds(1), ready);
        spins = 0;
      } else {
        __builtin_ia32_pause();
      }
    }
  }

  void worker_main() {
    std::unique_lock<std::mutex> lk(io_mu);
    std::vector<Win> local;
    for (;;) {
      io_cv.wait(lk, [&] { return stop || job_pending; });
      if (stop) return;
      job_pending = false;
      local = wins;  // snapshot; the submitter does not touch the batch until both layers are done
      lk.unlock();
      for (size_t i = 0; i < local.size(); ++i) {
        const Win& w = local[i];
        uint8_t* dst = arena + static_cast<size_t>(w.slot_index) * slot_bytes;
        uint32_t got = 0;
        int32_t rc = 0;
        while (got < w.len) {
          const ssize_t r =
              ::pread(fds[w.file_index], dst + got, w.len - got, static_cast<off_t>(w.off + got));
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
        lk.lock();
        win_done[i] = 1;
        if (rc != 0) {
          stats.layer[w.layer].io_errors++;
          failed[w.layer] = true;
          if (err.empty()) err = "engram t0 pread failed: " + sys_err(-rc, "pread");
        } else {
          stats.layer[w.layer].bytes += w.len;
          stats.bytes_issued += w.len;
          stats.reads_issued++;
        }
        if (pending[w.layer] > 0) --pending[w.layer];
        if (pending[w.layer] == 0 && landed_us[w.layer] == 0)
          landed_us[w.layer] = now() - step_start_us;
        lk.unlock();
        io_cv.notify_all();
      }
      lk.lock();  // re-acquired for the next io_cv.wait(); never held across the preads
      io_cv.notify_all();
    }
  }
};

// ------------------------------------------------------------------------------------- ctor
T0Prefetcher::T0Prefetcher() : p_(new Impl()) {}

T0Prefetcher::~T0Prefetcher() {
  close();
  delete p_;
  p_ = nullptr;
}

bool T0Prefetcher::open(const std::vector<TableSource>& sources, const HashTables& tables,
                        const T0Config& cfg, std::string* err) {
  Impl& I = *p_;
  I.teardown();
  I.cfg = cfg;
  I.tables = &tables;
  I.sources = sources;
  I.n_slots = sources.size();
  I.max_pos = std::max<size_t>(1, cfg.max_positions);
  I.err.clear();
  I.stats = T0Stats{};
  auto fail = [&](const std::string& m) {
    I.err = m;
    if (err) *err = m;
    I.teardown();
    return false;
  };
  if (I.n_slots == 0) return fail("T0Prefetcher::open: no sources");
  if (I.n_slots > 2) return fail("T0Prefetcher::open: at most two engram layers are supported");

  I.pending.assign(I.n_slots, 0);
  I.win_layer_count.assign(I.n_slots, 0);
  I.assembled.assign(I.n_slots, false);
  I.consumed.assign(I.n_slots, false);
  I.failed.assign(I.n_slots, false);
  I.landed_us.assign(I.n_slots, 0.0);

  // 1. Address math from w19, opened WITHOUT the registration attempt so its probe chain is pinned
  //    to plain READ + O_DIRECT (the only transport ntfs3 accepts).
  EngramStreamer::Config scfg;
  scfg.queue_depth = 64;  // addressing + path validation only; no batch is submitted through it
  scfg.direct_io = true;
  scfg.allow_row_count_mismatch = true;
  scfg.scale_align = 512;
  scfg.verbose = cfg.verbose;
  std::string serr;
  if (!I.addr_streamer.open(sources, tables, scfg, &serr))
    return fail("T0Prefetcher::open: addressing streamer: " + serr);
  I.align = I.addr_streamer.align();
  I.slot_bytes = I.addr_streamer.slot_bytes();
  I.addr_streamer.io_path(&I.io_path_str);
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
  if (I.scale_bytes == 0) I.scale_bytes = I.row_bytes - I.emb_bytes;
  if (I.emb_bytes + I.scale_bytes > I.row_bytes)
    return fail("T0Prefetcher::open: payload+scale exceed row_bytes");

  // 2. Our own descriptors: read-only with O_DIRECT, never a synchronous flag.  A filesystem that
  //    refuses O_DIRECT
  //    still gets served, buffered, with a warning.
  I.direct = true;
  for (const auto& s : sources) {
    int fd = ::open(s.path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
      fd = ::open(s.path.c_str(), O_RDONLY);
      I.direct = false;
    }
    if (fd < 0) return fail("T0Prefetcher::open: " + sys_err(errno, s.path.c_str()));
    I.fds.push_back(fd);
  }
  if (!I.direct) I.warn_fallback_once("open(O_DIRECT) refused on the table files");

  for (size_t k = 0; k < I.n_slots; ++k) {
    I.sector_weights[k] = cfg.sector_weights && I.probe_sector_weights(k);
    if (cfg.sector_weights)
      fprintf(stderr, "[engram-t0] layer=%u weight granule=%zu\n", sources[k].layer_id,
              I.sector_weights[k] ? size_t(512) : I.align);
  }

  // 3. Ring + arena, or the pread worker.
  I.pread_mode = cfg.force_pread;
  if (I.pread_mode) {
    I.warn_fallback_once("T0Config::force_pread");
  } else {
    std::string rerr;
    if (I.ring.init(static_cast<unsigned>(std::max<size_t>(64, cfg.ring_entries)), &rerr)) {
      I.ring_entries = I.ring.entries;
    } else {
      I.pread_mode = true;
      I.ring_entries = std::max<size_t>(64, cfg.ring_entries);
      I.warn_fallback_once(rerr);
    }
  }
  if (I.pread_mode) I.ring_entries = std::max<size_t>(64, cfg.ring_entries);
  const size_t slots = std::max<size_t>(I.ring_entries, 64);
  if (I.max_pos * I.n_slots * I.n_cols * 2 > slots)
    return fail("T0Prefetcher::open: ring_entries too small for max_positions");
  I.arena_bytes = slots * I.slot_bytes;
  void* arena = nullptr;
  if (posix_memalign(&arena, std::max<size_t>(4096, I.align), I.arena_bytes) != 0 || !arena)
    return fail("T0Prefetcher::open: posix_memalign(arena) failed");
  I.arena = static_cast<uint8_t*>(arena);
  memset(I.arena, 0, I.arena_bytes);  // pre-touch, so first faults stay out of the measurement

  // 4. Host-RAM row cache.
  I.lru_on = cfg.use_lru && cfg.lru_bytes > 0;
  size_t row_budget = cfg.lru_bytes;
  if (cfg.preload_scales) {
    const double start = I.now();
    const size_t bytes = I.preload_scales();
    row_budget -= bytes;
    fprintf(stderr, "[engram-t0] scale preload: %s bytes=%zu row_budget=%zu time_ms=%.2f\n",
            bytes ? "resident" : "skipped (using shard reads)", bytes, row_budget, (I.now() - start) / 1e3);
  }
  if (I.lru_on && !I.lru.init(row_budget, I.row_bytes, 8, !cfg.allow_cross_thread))
    return fail("T0Prefetcher::open: LRU init failed");

  // 5. Planner + buffers.
  std::string perr;
  if (!I.planner.init(tables, 1u << 20, &perr)) return fail("T0Prefetcher::open: " + perr);
  I.refs_per_layer = I.max_pos * I.n_cols;
  I.rows_off.assign(I.n_slots + 1, 0);
  I.refs_off.assign(I.n_slots + 1, 0);
  for (size_t k = 0; k < I.n_slots; ++k) I.refs_off[k + 1] = I.refs_off[k] + I.refs_per_layer;
  I.refs.assign(I.refs_off[I.n_slots], -1);
  I.layer_buf.assign(I.n_slots * I.refs_per_layer * I.row_bytes, 0);

  // 6. helper threads.
  if (I.pread_mode) I.worker = std::thread([&I] { I.worker_main(); });
  if (!I.pread_mode && cfg.submit_on_thread) I.submit_thread = std::thread([&I] { I.submit_worker_main(); });
  I.state = T0State::Idle;
  I.opened = true;
  if (cfg.verbose)
    fprintf(stderr,
            "[engram-t0] open: %zu layers, backend=%s, align=%zu, slot_bytes=%zu, ring=%u, lru=%s\n",
            I.n_slots, T0Prefetcher::backend_name(), I.align, I.slot_bytes, I.ring_entries,
            I.lru_on ? "on" : "off");
  return true;
}

void T0Prefetcher::close() { p_->teardown(); }

// ------------------------------------------------------------------------------- submit path
void T0Prefetcher::submit_t0_prefetch(const std::vector<int32_t>& token_ids) {
  submit(token_ids.data(), nullptr, token_ids.size());
}

void T0Prefetcher::submit_t0_prefetch_ids(const uint32_t* row_ids, size_t n_pos) {
  submit(nullptr, row_ids, n_pos);
}

void T0Prefetcher::submit(const int32_t* tokens, const uint32_t* row_ids, size_t n_pos) {
  Impl& I = *p_;
  std::unique_lock<std::mutex> api_lock(I.api_mu, std::defer_lock);
  if (I.cfg.allow_cross_thread) api_lock.lock();
  if (!I.opened) {
    I.err = "submit_t0_prefetch: not open";
    return;
  }
  if (I.ring_faulted) {
    I.err = "submit_t0_prefetch: io_uring quarantined after previous submit failure";
    return;
  }
  const double t_enter = I.now();
  I.stats.last_submit_enter_us = 0;

  // ---- state machine: idempotent inside a step, auto-reset between steps
  if (I.state == T0State::InFlight) {
    I.stats.dup_submits_ignored++;
    return;
  }
  if (I.state == T0State::Ready) I.reset_step();
  if (!n_pos || (!tokens && !row_ids) || n_pos > I.max_pos) {
    I.err = "submit_t0_prefetch: invalid position count or null input";
    return;
  }
  I.last_n_pos = n_pos;
  I.step_start_us = t_enter;
  I.stats.steps++;

  // ---- 1. hash ids from the reference planner (bit-exact port of engram.py)
  const size_t nl = I.tables->n_layers();
  if (!row_ids) {
    I.plan_scratch.resize(n_pos * nl * I.n_cols);
    std::vector<uint32_t> ids(n_pos);
    for (size_t i = 0; i < n_pos; ++i) ids[i] = static_cast<uint32_t>(tokens[i]);
    I.planner.plan(ids.data(), n_pos, I.seq_pos, nullptr, I.plan_scratch.data());
    row_ids = I.plan_scratch.data();
  }

  // ---- 2. host-RAM LRU first, then unique rows, then windows
  I.wins.clear();
  I.held_cqes.clear();
  auto& per_layer = I.scratch_layers;
  if (per_layer.size() != I.n_slots) per_layer.resize(I.n_slots);
  size_t total_rows = 0;
  for (size_t k = 0; k < I.n_slots; ++k) {
    auto& seen = I.scratch_seen;
    seen.clear();
    per_layer[k].clear();
    per_layer[k].reserve(I.n_cols * n_pos);
    uint8_t tmp[512];
    for (size_t p = 0; p < n_pos; ++p) {
      for (size_t c = 0; c < I.n_cols; ++c) {
        const uint32_t real_row = row_ids[(p * nl + k) * I.n_cols + c];
        auto it = seen.find(real_row);
        if (it != seen.end()) {
          I.refs[I.refs_off[k] + p * I.n_cols + c] = it->second;
          continue;
        }
        const int32_t idx = static_cast<int32_t>(per_layer[k].size());
        seen.emplace(real_row, idx);
        I.refs[I.refs_off[k] + p * I.n_cols + c] = idx;
        Impl::Row R;
        R.real_row = real_row;
        const uint64_t lkey = I.lru_key(static_cast<uint32_t>(k), real_row);
        // Single-writer LRU: probe only.  A cross-thread LRU may be mutated between probe and
        // copy-out, so it keeps the defensive copy (the copy-out below then re-reads a resident row).
        if (I.lru_on && (I.cfg.allow_cross_thread ? I.lru.get(lkey, tmp) : I.lru.contains(lkey))) {
          // Resident in host RAM: no I/O for this row at all.  The single copy (and MRU promotion)
          // happens below straight into rows_buf; nothing can evict it in between (puts only run
          // on landed I/O of this step, after the copy-out).
          R.from_lru = true;
          per_layer[k].push_back(R);
          continue;
        }
        const uint32_t io_row = I.io_row_for(static_cast<uint32_t>(k), real_row);
        std::string aerr;
        bool ok = false;
        if (I.sources[k].two_region) {
          EngramStreamer::SplitAddress sa;
          ok = I.addr_streamer.split_address(k, io_row, &sa, &aerr);
          if (ok) {
            if (I.sector_weights[k]) {
              // A header can put a row across a sector (or page) boundary.
              // Rebase before dedup so offsets are relative to the actual SQE.
              sa.weight_in_slot = static_cast<uint32_t>(sa.weight_payload_off & 511u);
              sa.weight_window_off = sa.weight_payload_off - sa.weight_in_slot;
              sa.weight_window_len = sa.weight_in_slot <= 256u ? 512u : 1024u;
            }
            if (sa.weight_window_len > I.slot_bytes || sa.scale_window_len > I.slot_bytes) {
              I.err = "submit_t0_prefetch: window larger than arena slot";
              ok = false;
            } else {
              R.w_in = sa.weight_in_slot;
              R.w_win = static_cast<int32_t>(I.wins.size());
              I.wins.push_back({static_cast<uint32_t>(k), sa.file_index, sa.weight_window_off,
                                sa.weight_window_len, 0});
              if (!I.scales) {
                R.s_in = sa.scale_in_slot;
                R.s_win = static_cast<int32_t>(I.wins.size());
                I.wins.push_back({static_cast<uint32_t>(k), sa.file_index, sa.scale_window_off,
                                  sa.scale_window_len, 0});
              }
            }
          }
        } else {
          EngramStreamer::RowAddress ra;
          ok = I.addr_streamer.address(k, io_row, &ra, &aerr);
          if (ok) {
            if (ra.window_len > I.slot_bytes) {
              I.err = "submit_t0_prefetch: window larger than arena slot";
              ok = false;
            } else {
              R.w_in = ra.in_slot;
              R.w_win = static_cast<int32_t>(I.wins.size());
              I.wins.push_back(
                  {static_cast<uint32_t>(k), ra.file_index, ra.window_off, ra.window_len, 0});
            }
          }
        }
        if (!ok) {
          if (I.err.empty()) I.err = "submit_t0_prefetch: " + aerr;
          // No I/O has been submitted yet. Reject the entire ticket before
          // finish_layer can assemble/cache a zero row or expose stale peers.
          I.failed.assign(I.n_slots, true);
          I.state = T0State::Idle;
          return;
        }
        per_layer[k].push_back(R);
      }
    }
    total_rows += per_layer[k].size();
  }

  // ---- 3. coalesce identical windows (this is the scale-sector sharing w19 documents: 64
  //         consecutive scale rows are the same 512 B sector) and then order by (file, offset).
  //         An all-LRU-hit step has no window at all: skip the map/sort work entirely.
  if (!I.wins.empty()) {
    // Sort once and compact in place. Before compaction slot_index is the
    // original row-window reference; afterwards it is the arena/CQE slot.
    // Same-offset windows can differ in length (sector-straddling weights).
    auto& remap = I.remap;
    remap.resize(I.wins.size());
    for (size_t i = 0; i < I.wins.size(); ++i) I.wins[i].slot_index = static_cast<uint32_t>(i);
    const auto key = [](const Impl::Win& w) { return std::tie(w.layer, w.file_index, w.off, w.len); };
    std::sort(I.wins.begin(), I.wins.end(), [&](const auto& a, const auto& b) { return key(a) < key(b); });
    size_t count = 0;
    for (auto w : I.wins) {
      const uint32_t original = w.slot_index;
      if (!count || key(w) != key(I.wins[count - 1])) {
        w.slot_index = static_cast<uint32_t>(count);
        I.wins[count++] = w;
      }
      remap[original] = static_cast<int32_t>(count - 1);
    }
    I.wins.resize(count);
    for (auto& lr : per_layer)
      for (auto& R : lr) {
        if (R.w_win >= 0) R.w_win = remap[static_cast<size_t>(R.w_win)];
        if (R.s_win >= 0) R.s_win = remap[static_cast<size_t>(R.s_win)];
      }
  }

  // ---- 4. flatten, reset per-layer counters
  I.rows_off.assign(I.n_slots + 1, 0);
  for (size_t k = 0; k < I.n_slots; ++k) I.rows_off[k + 1] = I.rows_off[k] + per_layer[k].size();
  I.rows.clear();
  I.rows.reserve(total_rows);
  for (size_t k = 0; k < I.n_slots; ++k)
    for (const auto& R : per_layer[k]) I.rows.push_back(R);
  I.rows_buf.assign(std::max<size_t>(total_rows, 1) * I.row_bytes, 0);
  I.win_done.assign(I.wins.size(), 0);

  for (size_t k = 0; k < I.n_slots; ++k) {
    I.pending[k] = 0;
    I.win_layer_count[k] = 0;
    I.assembled[k] = false;
    I.consumed[k] = false;
    I.failed[k] = false;
    I.landed_us[k] = 0;
    I.stats.layer[k] = T0LayerStats{};
    I.stats.layer[k].lookups = I.n_cols * n_pos;
    I.stats.layer[k].unique_rows = per_layer[k].size();
    for (const auto& R : per_layer[k])
      if (R.from_lru) I.stats.layer[k].lru_hits++;
    I.stats.lru_hits += I.stats.layer[k].lru_hits;
  }
  for (const auto& w : I.wins) {
    I.pending[w.layer]++;
    I.win_layer_count[w.layer]++;
  }
  for (size_t k = 0; k < I.n_slots; ++k) I.stats.layer[k].windows = I.win_layer_count[k];

  // host-RAM hits are copied out now: no I/O, and their layer may already be complete
  for (size_t k = 0; k < I.n_slots; ++k)
    for (size_t r = 0; r < per_layer[k].size(); ++r) {
      const Impl::Row& R = per_layer[k][r];
      if (!R.from_lru) continue;
      if (!I.lru.get(I.lru_key(static_cast<uint32_t>(k), R.real_row),
                     I.rows_buf.data() + (I.rows_off[k] + r) * I.row_bytes)) {
        I.err = "submit_t0_prefetch: host LRU row evicted between probe and copy-out";
        I.failed[k] = true;
      }
    }

  if (I.wins.size() > I.ring_entries) {
    I.err = "submit_t0_prefetch: " + std::to_string(I.wins.size()) +
            " windows exceed ring capacity " + std::to_string(I.ring_entries) +
            " (a batch is one submission; refusing to split it)";
    I.pending.assign(I.n_slots, 0);
    I.state = T0State::Idle;
    return;
  }

  // ---- 5. One ticket carrying both layers; optionally publish the first source separately.
  I.enter_counted = false;
  I.job_prefix = 0;
  if (!I.pread_mode && !I.wins.empty()) {
    if (I.ring.sq_space() < I.wins.size()) {
      I.err = "submit_t0_prefetch: SQ ring has no room for the batch";
      I.pending.assign(I.n_slots, 0);
      I.state = T0State::Idle;
      return;
    }
    unsigned tail = __atomic_load_n(I.ring.sq_tail, __ATOMIC_RELAXED);
    for (size_t i = 0; i < I.wins.size(); ++i) {
      const Impl::Win& w = I.wins[i];
      io_uring_sqe* sqe = I.ring.reserve(tail);
      sqe->opcode = IORING_OP_READ;
      sqe->fd = I.fds[w.file_index];
      sqe->off = w.off;
      sqe->addr =
          reinterpret_cast<uint64_t>(I.arena + static_cast<size_t>(w.slot_index) * I.slot_bytes);
      sqe->len = w.len;
      // Layer-tagged user_data: high 32 bits layer slot, low 32 bits index into wins.  Reaping is
      // therefore independent per layer (Layer 1 never waits for Layer 14's CQEs).
      sqe->user_data = (uint64_t(w.layer) << 32) | static_cast<uint64_t>(i);
      if (I.cfg.submit_offload) sqe->flags |= IOSQE_ASYNC;  // io-wq offload; measured separately
      I.ring.sq_array[tail & *I.ring.sq_mask] = tail & *I.ring.sq_mask;
      ++tail;
    }
    const unsigned n = static_cast<unsigned>(I.wins.size());
    if (I.cfg.submit_on_thread && I.submit_thread.joinable()) {
      // The syscall goes to the helper thread: on this kernel a plain O_DIRECT READ is issued
      // inline by whoever calls enter(), so doing it here would put the whole device service time
      // of the batch on the caller.  These two stores plus the futex wake are all the caller pays.
      if ((n_pos > 1 ? I.cfg.split_layer_submit : I.cfg.split_single) && I.n_slots == 2 && I.pending[0] && I.pending[1] &&
          std::all_of(I.wins.begin(), I.wins.begin() + I.pending[0],
                      [](const Impl::Win& w) { return w.layer == 0; }))
        I.job_prefix = I.pending[0];
      I.prefix_submitted.store(false, std::memory_order_relaxed);
      I.submit_done.store(false, std::memory_order_release);
      I.job_new_tail = tail;
      I.job_n = n;
      {
        std::lock_guard<std::mutex> g(I.submit_mu);
        I.submit_go.store(true, std::memory_order_release);
      }
      I.submit_cv.notify_one();
    } else {
      const double t_pre = I.now();
      std::string serr;
      unsigned enters = 0;
      const unsigned accepted = I.ring.submit(tail, n, &serr, &enters);
      I.stats.submit_calls += enters;
      I.stats.last_submit_enter_us = I.now() - t_pre;
      if (!serr.empty() || accepted < n) {
        I.err = serr.empty() ? "io_uring_enter(submit): partial submission" : serr;
        I.ring_faulted = true;
        // Drain only the accepted prefix so we never reuse staging buffers with in-flight DMA
        // and never wait forever on unsubmitted SQEs.
        unsigned reaped = 0;
        std::string werr;
        while (reaped < accepted) {
          I.reap_posted();
          reaped = 0;
          for (uint8_t d : I.win_done) reaped += d ? 1u : 0u;
          if (reaped >= accepted) break;
          if (!I.ring.wait_cq(1, &werr)) break;
        }
        I.pending.assign(I.n_slots, 0);
        I.failed.assign(I.n_slots, true);
        I.state = T0State::Idle;
        return;
      }
    }
  }

  // ---- 6. a layer whose rows were all host-RAM hits is complete before any await
  for (size_t k = 0; k < I.n_slots; ++k)
    if (I.pending[k] == 0) I.finish_layer(k);

  I.state = I.all_layers_done() ? T0State::Ready : T0State::InFlight;
  if (I.wins.empty()) I.stats.no_io_steps++;
  double landed_now = I.now() - I.step_start_us;
  for (size_t k = 0; k < I.n_slots; ++k)
    if (I.pending[k] == 0 && I.landed_us[k] == 0) I.landed_us[k] = landed_now;

  // Publish only after the submitter is done inspecting pending/landed_us.
  if (I.pread_mode && !I.wins.empty()) {
    {
      std::lock_guard<std::mutex> g(I.io_mu);
      I.job_pending = true;
    }
    I.io_cv.notify_all();
  }
  I.stats.last_submit_us = I.now() - t_enter;
  I.stats.max_submit_us = std::max(I.stats.max_submit_us, I.stats.last_submit_us);
  if (I.stats.last_submit_us > I.cfg.submit_block_warn_us) I.stats.submit_block_events++;
}

// ------------------------------------------------------------------------------- await path
void T0Prefetcher::await_layer_engram(int layer_id) {
  Impl& I = *p_;
  std::unique_lock<std::mutex> api_lock(I.api_mu, std::defer_lock);
  if (I.cfg.allow_cross_thread) api_lock.lock();
  const double t0 = I.now();
  const int k = I.slot_for_layer(layer_id);
  if (k < 0) {
    I.err = "await_layer_engram: no such engram layer " + std::to_string(layer_id);
    return;
  }
  if (I.state == T0State::Idle) {
    I.stats.await_without_submit++;
    I.stats.layer[k].await_us = I.now() - t0;
    return;
  }
  std::unique_lock<std::mutex> pread_lock(I.io_mu, std::defer_lock);
  if (I.pread_mode) pread_lock.lock();
  const bool trace = I.cfg.trace_layer_wait && !I.consumed[k];
  double join_us = 0;
  // Reaping the prefix can also consume every tail CQE. Still join the
  // helper on the tail before allowing ticket reuse or reading its status.
  if ((I.pending[k] || (I.job_prefix && k != 0)) && !I.pread_mode && !I.wins.empty() &&
      I.submit_thread.joinable() && !I.enter_counted) {
    I.wait_submit_done(I.job_prefix && k == 0);
    if (trace) join_us = I.now() - t0;
    if (I.submit_done.load(std::memory_order_acquire)) {
      I.stats.submit_calls += I.last_enter_calls;
      I.stats.last_submit_enter_us = I.last_enter_us;
      if (!I.submit_err.empty() || I.last_submitted_n < I.wins.size()) {
        if (I.err.empty()) I.err = I.submit_err.empty() ? "io_uring_enter(submit): partial submission" : I.submit_err;
        I.ring_faulted = true;
        unsigned reaped = 0;
        std::string werr;
        while (reaped < I.last_submitted_n) {
          I.reap_posted();
          reaped = 0;
          for (uint8_t d : I.win_done) reaped += d ? 1u : 0u;
          if (reaped >= I.last_submitted_n) break;
          if (!I.ring.wait_cq(1, &werr)) break;
        }
        I.pending.assign(I.n_slots, 0);
        I.failed.assign(I.n_slots, true);
      }
      I.enter_counted = true;
    }
  }
  if (!(I.pending[k] == 0)) {
    if (!I.pread_mode) {
      // (a) completions the kernel already posted: read straight off the CQ ring, no syscall
      I.reap_posted();
      if (I.pending[k] == 0) I.stats.layer[k].landed_before_await = true;
      // (b) otherwise sleep in enter() until this layer's last CQE is in
      std::string werr;
      while (I.pending[k] != 0) {
        if (!I.ring.wait_cq(1, &werr)) {
          // CQ state is unknown: neither expose/cache the arena nor reuse
          // these slots on a later step with outstanding kernel writes.
          I.err = werr;
          I.ring_faulted = true;
          I.failed.assign(I.n_slots, true);
          I.pending.assign(I.n_slots, 0);
          break;
        }
        I.reap_posted();
      }
    } else {
      I.io_cv.wait(pread_lock, [&] { return I.pending[k] == 0; });
    }
  } else {
    I.stats.layer[k].landed_before_await = true;
  }
  I.finish_layer(static_cast<size_t>(k));
  I.consumed[k] = true;
  bool all_consumed = true;
  for (size_t j = 0; j < I.n_slots; ++j)
    if (!I.consumed[j]) all_consumed = false;
  if (all_consumed) I.state = T0State::Ready;  // next submit starts a fresh step
  I.stats.layer[k].submit_to_landed_us = I.landed_us[k];
  I.stats.layer[k].await_us = I.now() - t0;
  if (trace)
    std::fprintf(stderr, "[engram-wait] M=%zu layer=%d split=%d windows=%u lead_us=%.1f join_us=%.1f await_us=%.1f\n",
                 I.last_n_pos, layer_id, int(I.job_prefix != 0), I.win_layer_count[k], t0 - I.step_start_us,
                 join_us, I.stats.layer[k].await_us);
}

// ------------------------------------------------------------------------------------ misc
bool T0Prefetcher::is_open() const { return p_ && p_->opened; }

bool T0Prefetcher::layer_rows(int layer_id, const uint8_t** rows, size_t* n_pos,
                              size_t* n_cols) const {
  Impl& I = *p_;
  const int k = I.slot_for_layer(layer_id);
  if (k < 0 || I.last_n_pos == 0) return false;
  std::unique_lock<std::mutex> pread_lock(I.io_mu, std::defer_lock);
  if (I.pread_mode) pread_lock.lock(); // failed is bit-packed across layers
  if (I.failed[static_cast<size_t>(k)]) return false;  // never hand out rows of a failed read / copy-out
  if (rows) *rows = I.layer_buf.data() + static_cast<size_t>(k) * I.refs_per_layer * I.row_bytes;
  if (n_pos) *n_pos = I.last_n_pos;
  if (n_cols) *n_cols = I.n_cols;
  return true;
}

bool T0Prefetcher::layer_complete_now(int layer_id) const {
  Impl& I = *p_;
  const int k = I.slot_for_layer(layer_id);
  if (k < 0) return false;
  if (I.state == T0State::Idle) return false;
  if (I.pread_mode) {
    // The pread worker updates pending under io_mu. Never block a verify planner.
    std::unique_lock<std::mutex> g(I.io_mu, std::try_to_lock);
    return g.owns_lock() && I.pending[k] == 0;
  }
  if (I.assembled[k] && I.pending[k] == 0) return true;
  if (I.ring.cqes == nullptr) return false;
  const unsigned head = __atomic_load_n(I.ring.cq_head, __ATOMIC_RELAXED);
  const unsigned tail = __atomic_load_n(I.ring.cq_tail, __ATOMIC_ACQUIRE);
  uint32_t done = 0;
  for (unsigned h = head; h != tail; ++h) {
    const io_uring_cqe& c = I.ring.cqes[h & *I.ring.cq_mask];
    const uint64_t ud = c.user_data;
    const unsigned idx = static_cast<unsigned>(ud & 0xffffffffu);
    const uint32_t tagged_layer = static_cast<uint32_t>(ud >> 32);
    if (idx < I.wins.size() && tagged_layer == static_cast<uint32_t>(k) &&
        I.wins[idx].layer == static_cast<uint32_t>(k) && !I.win_done[idx])
      ++done;
  }
  return done >= I.pending[k];
}

void T0Prefetcher::set_sequence_position(size_t pos) { p_->seq_pos = pos; }

void T0Prefetcher::reset_sequence() {
  p_->seq_pos = 0;
  p_->planner.reset();
}

void T0Prefetcher::reset_step() { p_->reset_step(); }

T0State T0Prefetcher::state() const { return p_->state; }
const T0Stats& T0Prefetcher::stats() const { return p_->stats; }
T0Stats T0Prefetcher::stats_snapshot() const {
  std::unique_lock<std::mutex> lock(p_->io_mu, std::defer_lock);
  if (p_->pread_mode) lock.lock();
  return p_->stats;
}

void T0Prefetcher::reset_stats() {
  Impl& I = *p_;
  I.stats = T0Stats{};
  for (size_t k = 0; k < I.n_slots; ++k) I.stats.layer[k] = T0LayerStats{};
}

const std::string& T0Prefetcher::last_error() const { return p_->err; }
const char* T0Prefetcher::backend_name() const {
  return p_->pread_mode ? "pread(worker)" : "io_uring(O_DIRECT,READ)";
}
const std::string& T0Prefetcher::io_path() const { return p_->io_path_str; }
size_t T0Prefetcher::align() const { return p_->align; }
size_t T0Prefetcher::slot_bytes() const { return p_->slot_bytes; }
size_t T0Prefetcher::ring_entries() const { return p_->ring_entries; }
bool T0Prefetcher::using_lru() const { return p_->lru_on; }
size_t T0Prefetcher::lru_size() const { return const_cast<RowLru&>(p_->lru).size(); }
double T0Prefetcher::now_us() const { return p_->now(); }

}  // namespace vj
