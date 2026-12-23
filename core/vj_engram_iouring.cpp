// vj_engram_iouring.cpp -- see vj_engram_iouring.hpp for the contract and usage.
//
// Three layers, bottom up:
//   Ring / UringBackend / PreadBackend  raw I/O backends (io_uring via syscall(), or preadv threads)
//   HashTables / HashPlanner            the .bin loader and the bit-exact port of engram.py
//   EngramStreamer                      hash ids -> aligned windows -> one batched submit -> rows
//
// No CUDA, no ROCm, no GPU calls of any kind: this file is CPU + kernel I/O only.

#include "core/vj_engram_iouring.hpp"
#include "ops/kernels/vj_ds41_verify_tree.hpp"

#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace vj {
namespace {

constexpr const char* kVersion = "vj_engram_iouring 1.0 (raw-syscall io_uring, O_DIRECT)";

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }
inline uint64_t align_down(uint64_t v, uint64_t a) { return v & ~(a - 1); }

double now_us() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

std::string errno_str(int e, const char* what) {
  std::string s(what);
  s += ": ";
  s += strerror(e);
  return s;
}

// ------------------------------------------------------------------ crc32 (IEEE, reflected)
uint32_t crc32_ieee(const uint8_t* data, size_t n) {
  static uint32_t table[256];
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : (c >> 1);
      table[i] = c;
    }
    init = true;
  }
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) c = table[(c ^ data[i]) & 0xFF] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

// ---------------------------------------------------------------------------- io_uring ring
//
// Drives the kernel ABI directly: io_uring_setup/enter/register are syscalls 425/426/427 on
// x86-64.  The UAPI header supplies the structs and constants; liburing is not required.

class Ring {
 public:
  ~Ring() { close(); }

  bool init(unsigned entries, bool sqpoll, std::string* err, unsigned cq_entries = 0) {
    io_uring_params p;
    memset(&p, 0, sizeof(p));
    if (cq_entries) {  // [w9] explicit CQ size
      p.flags |= IORING_SETUP_CQSIZE;
      p.cq_entries = cq_entries;
    }
    if (sqpoll) {
      p.flags |= IORING_SETUP_SQPOLL;
      p.sq_thread_idle = 2000;
    }
    int fd = static_cast<int>(syscall(__NR_io_uring_setup, entries, &p));
    if (fd < 0 && cq_entries) {  // [w9] kernel refused the CQ size: retry with the default
      memset(&p, 0, sizeof(p));
      if (sqpoll) {
        p.flags |= IORING_SETUP_SQPOLL;
        p.sq_thread_idle = 2000;
      }
      fd = static_cast<int>(syscall(__NR_io_uring_setup, entries, &p));
    }
    if (fd < 0) {
      *err = errno_str(errno, "io_uring_setup");
      return false;
    }
    fd_ = fd;
    features_ = p.features;
    sq_entries_ = p.sq_entries;
    cq_entries_ = p.cq_entries;

    size_t sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    size_t cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    if (features_ & IORING_FEAT_SINGLE_MMAP) {
      size_t sz = std::max(sq_ring_sz, cq_ring_sz);
      void* base = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_,
                        IORING_OFF_SQ_RING);
      if (base == MAP_FAILED) {
        *err = errno_str(errno, "mmap sq/cq ring");
        close();
        return false;
      }
      sq_base_ = base;
      cq_base_ = base;
      sq_ring_sz_ = cq_ring_sz_ = sz;
    } else {
      sq_base_ = mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_,
                      IORING_OFF_SQ_RING);
      if (sq_base_ == MAP_FAILED) {
        *err = errno_str(errno, "mmap sq ring");
        close();
        return false;
      }
      cq_base_ = mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_,
                      IORING_OFF_CQ_RING);
      if (cq_base_ == MAP_FAILED) {
        *err = errno_str(errno, "mmap cq ring");
        close();
        return false;
      }
      sq_ring_sz_ = sq_ring_sz;
      cq_ring_sz_ = cq_ring_sz;
    }
    sqes_ = static_cast<io_uring_sqe*>(mmap(nullptr, p.sq_entries * sizeof(io_uring_sqe),
                                           PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_,
                                           IORING_OFF_SQES));
    if (sqes_ == MAP_FAILED) {
      *err = errno_str(errno, "mmap sqes");
      close();
      return false;
    }

    auto u32 = [](void* b) { return static_cast<uint32_t*>(b); };
    sq_head_ = u32(static_cast<char*>(sq_base_) + p.sq_off.head);
    sq_tail_ = u32(static_cast<char*>(sq_base_) + p.sq_off.tail);
    sq_mask_ = u32(static_cast<char*>(sq_base_) + p.sq_off.ring_mask);
    sq_array_ = u32(static_cast<char*>(sq_base_) + p.sq_off.array);
    cq_head_ = u32(static_cast<char*>(cq_base_) + p.cq_off.head);
    cq_tail_ = u32(static_cast<char*>(cq_base_) + p.cq_off.tail);
    cq_mask_ = u32(static_cast<char*>(cq_base_) + p.cq_off.ring_mask);
    cqes_ = reinterpret_cast<io_uring_cqe*>(static_cast<char*>(cq_base_) + p.cq_off.cqes);
    local_sq_tail_ = *sq_tail_;
    local_cq_head_ = *cq_head_;
    return true;
  }

  void close() {
    if (sqes_ && sqes_ != MAP_FAILED) munmap(sqes_, sq_entries_ * sizeof(io_uring_sqe));
    sqes_ = nullptr;
    bool single = (features_ & IORING_FEAT_SINGLE_MMAP) != 0;
    if (sq_base_ && sq_base_ != MAP_FAILED) munmap(sq_base_, sq_ring_sz_);
    sq_base_ = nullptr;
    if (!single && cq_base_ && cq_base_ != MAP_FAILED) munmap(cq_base_, cq_ring_sz_);
    cq_base_ = nullptr;
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
  }

  // Returns an SQE to fill, or nullptr when the submission queue is full (call flush()).
  io_uring_sqe* get_sqe() {
    if (local_sq_tail_ - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE) >= sq_entries_) return nullptr;
    const uint32_t idx = local_sq_tail_ & *sq_mask_;
    io_uring_sqe* sqe = &sqes_[idx];
    memset(sqe, 0, sizeof(*sqe));
    sq_array_[idx] = idx;
    __atomic_store_n(sq_tail_, local_sq_tail_ + 1, __ATOMIC_RELEASE);
    ++local_sq_tail_;
    return sqe;
  }

  // io_uring_enter: publish `to_submit` pending SQEs; min_complete>0 waits for that many CQEs.
  int flush(unsigned to_submit, unsigned min_complete, unsigned flags) {
    if (to_submit == 0 && min_complete == 0 && flags == 0) return 0;
    return static_cast<int>(syscall(__NR_io_uring_enter, fd_, to_submit, min_complete, flags,
                                    nullptr, 0));
  }

  bool peek_cqe(io_uring_cqe** out) {
    if (__atomic_load_n(cq_head_, __ATOMIC_ACQUIRE) == __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE))
      return false;
    *out = &cqes_[local_cq_head_ & *cq_mask_];
    return true;
  }
  void seen_cqe() {
    ++local_cq_head_;
    __atomic_store_n(cq_head_, local_cq_head_, __ATOMIC_RELEASE);
  }

  int fd() const { return fd_; }
  bool valid() const { return fd_ >= 0; }

 private:
  int fd_ = -1;
  unsigned features_ = 0, sq_entries_ = 0, cq_entries_ = 0;
  void* sq_base_ = nullptr;
  void* cq_base_ = nullptr;
  io_uring_sqe* sqes_ = nullptr;
  size_t sq_ring_sz_ = 0, cq_ring_sz_ = 0;
  uint32_t *sq_head_ = nullptr, *sq_tail_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
  uint32_t *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
  io_uring_cqe* cqes_ = nullptr;
  uint32_t local_sq_tail_ = 0, local_cq_head_ = 0;
};

// -------------------------------------------------------------------------- backend interface

struct ReadOp {
  uint32_t slot = 0;        // pool slot index
  uint32_t file_index = 0;  // index into the fd table
  uint64_t off = 0;         // aligned file offset
  uint32_t len = 0;         // aligned length
  uint32_t pad_ = 0;
  uint64_t user_data = 0;   // echoed back on completion: (ticket << 32) | read_index
};

// One completion: the caller's user_data plus the kernel's byte count for that read (<0 = errno).
struct ReapRec {
  uint64_t user_data = 0;
  int32_t res = 0;
};

class IoBackend {
 public:
  virtual ~IoBackend() = default;
  virtual bool init(const std::vector<int>& fds, size_t slot_bytes, std::string* err) = 0;
  virtual bool set_pool(void* base, size_t slot_bytes, size_t nslots, std::string* err) = 0;
  virtual bool submit(ReadOp* ops, size_t n, std::string* err) = 0;
  // Reap up to cap completions; returns the count.  block=false never sleeps.
  virtual size_t reap(ReapRec* out, size_t cap, bool block, std::string* err) = 0;
  virtual const char* name() const = 0;
};

// ------------------------------------------------------------------------------ io_uring impl

class UringBackend : public IoBackend {
 public:
  ~UringBackend() override = default;

  bool init(const std::vector<int>& fds, size_t slot_bytes, std::string* err) override {
    fds_ = fds;
    slot_bytes_ = slot_bytes;
    return ring_.init(entries_, false, err, cq_entries_);
  }

  // Plain IORING_OP_READ into the pool, always. Registered buffers / IORING_OP_READ_FIXED are deliberately not
  // implemented: ntfs3 (the Engram volume) returns -EFAULT for READ_FIXED on kernel 7.0.0-44 while honouring O_DIRECT.
  bool set_pool(void* base, size_t slot_bytes, size_t nslots, std::string* err) override {
    (void)err;
    slot_bytes_ = slot_bytes;
    nslots_ = nslots;
    pool_ = base;
    return true;
  }

  bool submit(ReadOp* ops, size_t n, std::string* err) override {
    for (size_t i = 0; i < n; ++i) {
      io_uring_sqe* sqe = ring_.get_sqe();
      if (!sqe) {
        if (ring_.flush(pending_, 0, 0) < 0) {
          *err = errno_str(errno, "io_uring_enter(submit)");
          return false;
        }
        pending_ = 0;
        sqe = ring_.get_sqe();
        if (!sqe) {
          *err = "submission queue still full after flush";
          return false;
        }
      }
      const ReadOp& op = ops[i];
      sqe->opcode = IORING_OP_READ;
      sqe->addr = reinterpret_cast<uint64_t>(static_cast<char*>(pool_) + static_cast<size_t>(op.slot) * slot_bytes_);
      sqe->fd = fds_[op.file_index];
      sqe->off = op.off;
      sqe->len = op.len;
      sqe->user_data = op.user_data;
      ++pending_;
      ++inflight_;
    }
    // Publish now: io_uring_enter with min_complete=0 returns as soon as the kernel has the SQEs,
    // so the device starts working while the caller goes off to do GPU compute.  Without this the
    // reads would only reach the device at the first reap(), and the prefetch would not overlap
    // anything (measured: a 1.2 ms compute window absorbed ~5% of the batch instead of ~40%).
    if (pending_ > 0) {
      if (ring_.flush(pending_, 0, 0) < 0) {
        *err = errno_str(errno, "io_uring_enter(start)");
        return false;
      }
      pending_ = 0;
    }
    return true;
  }

  size_t reap(ReapRec* out, size_t cap, bool block, std::string* err) override {
    if (block) {
      if (inflight_ == 0 && pending_ == 0) return 0;  // nothing can complete: do not sleep
      int rc = ring_.flush(pending_, 1, IORING_ENTER_GETEVENTS);
      pending_ = 0;
      if (rc < 0 && errno != EINTR && errno != EBUSY) {
        *err = errno_str(errno, "io_uring_enter(min_complete=1)");
        return 0;
      }
    } else if (pending_ > 0) {
      ring_.flush(pending_, 0, 0);
      pending_ = 0;
    }
    size_t got = 0;
    io_uring_cqe* cqe = nullptr;
    while (got < cap && ring_.peek_cqe(&cqe)) {
      out[got].user_data = cqe->user_data;
      out[got].res = cqe->res;
      ++got;
      if (inflight_ > 0) --inflight_;
      ring_.seen_cqe();
    }
    return got;
  }

  const char* name() const override {
    return direct_ ? "io_uring(O_DIRECT,READ)" : "io_uring(buffered,READ)";
  }
  void set_direct(bool d) { direct_ = d; }

 private:
  Ring ring_;
  std::vector<int> fds_;
  size_t slot_bytes_ = 0, nslots_ = 0;
  void* pool_ = nullptr;
  unsigned entries_ = 4096;       // [w9] was 512
  unsigned cq_entries_ = 65536;   // [w9] >= max in-flight reads (pool <= 65535 slots): CQ cannot overflow
  unsigned pending_ = 0;
  size_t inflight_ = 0;
  bool direct_ = true;
};

// -------------------------------------------------------------------------------- preadv impl

// Same shape as the uring backend: a bounded queue, N worker threads doing aligned pread, and a
// completion queue of user_data keys.  This is the fallback when io_uring is unavailable.
class PreadBackend : public IoBackend {
 public:
  ~PreadBackend() override { stop(); }

  bool init(const std::vector<int>& fds, size_t slot_bytes, std::string* err) override {
    (void)err;
    fds_ = fds;
    slot_bytes_ = slot_bytes;
    return true;
  }

  bool set_pool(void* base, size_t slot_bytes, size_t nslots, std::string* err) override {
    (void)nslots;
    (void)err;
    pool_ = base;
    slot_bytes_ = slot_bytes;
    return true;
  }

  void set_threads(size_t n) { threads_wanted_ = n ? n : 1; }

  bool submit(ReadOp* ops, size_t n, std::string* err) override {
    (void)err;
    start();
    {
      std::lock_guard<std::mutex> lk(m_);
      for (size_t i = 0; i < n; ++i) queue_.push_back(ops[i]);
      inflight_ += n;
    }
    cv_.notify_all();
    return true;
  }

  size_t reap(ReapRec* out, size_t cap, bool block, std::string* err) override {
    (void)err;
    std::unique_lock<std::mutex> lk(m_);
    if (block) done_cv_.wait(lk, [&] { return !done_.empty() || inflight_ == 0; });
    size_t got = 0;
    while (got < cap && !done_.empty()) {
      out[got++] = done_.front();
      done_.pop_front();
    }
    return got;
  }

  const char* name() const override { return "preadv(aligned,thread-pool)"; }

 private:
  void start() {
    if (running_) return;
    running_ = true;
    for (size_t i = 0; i < threads_wanted_; ++i) workers_.emplace_back([this] { worker(); });
  }
  void stop() {
    if (!running_) return;
    {
      std::lock_guard<std::mutex> lk(m_);
      quit_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
    workers_.clear();
    running_ = false;
  }
  void worker() {
    for (;;) {
      ReadOp op;
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return quit_ || !queue_.empty(); });
        if (queue_.empty()) return;
        op = queue_.front();
        queue_.pop_front();
      }
      char* dst = static_cast<char*>(pool_) + static_cast<size_t>(op.slot) * slot_bytes_;
      ssize_t got = ::pread(fds_[op.file_index], dst, op.len, static_cast<off_t>(op.off));
      {
        std::lock_guard<std::mutex> lk(m_);
        --inflight_;
        done_.push_back({op.user_data, static_cast<int32_t>(got)});
      }
      done_cv_.notify_all();
    }
  }

  std::vector<int> fds_;
  size_t slot_bytes_ = 0;
  void* pool_ = nullptr;
  size_t threads_wanted_ = 8, inflight_ = 0;
  std::deque<ReadOp> queue_;
  std::deque<ReapRec> done_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
  std::vector<std::thread> workers_;
  bool running_ = false, quit_ = false;
};

}  // namespace

TableSource TableSource::two_region_from_safetensors(const std::string& shard_path, uint32_t layer_id,
                                                    uint64_t weight_data_off, uint64_t scale_data_off,
                                                    uint64_t n_rows, uint64_t header_len,
                                                    uint64_t row_bytes_) {
  TableSource s;
  s.path = shard_path;
  s.layer_id = layer_id;
  s.n_rows = n_rows;
  s.row_bytes = row_bytes_;
  s.two_region = true;
  // safetensors data_offsets are relative to the end of the header: 8-byte length + header.
  const uint64_t base = 8 + header_len;
  s.weight_offset = base + weight_data_off;
  s.scale_offset = base + scale_data_off;
  s.weight_row_bytes = 256;
  s.scale_row_bytes = 8;
  s.data_offset = s.weight_offset;  // only used for diagnostics in this mode
  return s;
}

// ------------------------------------------------------------------------------ HashTables

HashTables::~HashTables() {
  if (map_) munmap(map_, map_bytes_);
}

bool HashTables::load(const std::string& path, std::string* err) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    *err = errno_str(errno, path.c_str());
    return false;
  }
  struct stat st;
  if (fstat(fd, &st) != 0) {
    *err = errno_str(errno, "fstat");
    ::close(fd);
    return false;
  }
  void* m = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (m == MAP_FAILED) {
    *err = errno_str(errno, "mmap hash tables");
    return false;
  }
  if (map_) munmap(map_, map_bytes_);
  map_ = m;
  map_bytes_ = static_cast<size_t>(st.st_size);

  const uint8_t* base = static_cast<const uint8_t*>(m);
  if (map_bytes_ < 2048 || memcmp(base, "VJENGTB\0", 8) != 0) {
    *err = "not an engram hash table blob (bad magic)";
    return false;
  }
  auto u32at = [&](size_t o) { return *reinterpret_cast<const uint32_t*>(base + o); };
  auto u64at = [&](size_t o) { return *reinterpret_cast<const uint64_t*>(base + o); };
  if (u32at(8) != 1) {
    *err = "unsupported hash table version";
    return false;
  }
  const uint32_t header_bytes = u32at(12);
  tokenizer_vocab_size_ = u32at(16);
  compressed_vocab_size_ = u32at(20);
  max_ngram_size_ = u32at(24);
  n_layers_ = u32at(28);
  n_heads_ = u32at(32);
  head_dim_ = u32at(36);
  n_hash_cols_ = u32at(40);
  engram_vocab_size_ = u32at(44);
  pad_compressed_id_ = u32at(52);
  row_bytes_ = u32at(56);
  emb_bytes_ = u32at(60);
  if (n_layers_ == 0 || n_layers_ > kMaxLayers || n_hash_cols_ > kMaxHashCols ||
      max_ngram_size_ > kMaxNgram || header_bytes < 512) {
    *err = "hash table blob has out-of-range dimensions";
    return false;
  }
  if (n_hash_cols_ != (max_ngram_size_ - 1) * n_heads_) {
    *err = "n_hash_cols != (max_ngram_size-1)*n_heads";
    return false;
  }
  for (size_t i = 0; i < kMaxLayers; ++i) {
    layer_ids_[i] = u32at(80 + 4 * i);
    num_embeddings_[i] = u32at(96 + 4 * i);
  }
  col_prime_ = reinterpret_cast<const uint32_t*>(base + 112);
  col_offset_ = reinterpret_cast<const uint32_t*>(base + 112 + 4 * kMaxLayers * kMaxHashCols);
  multipliers_ = reinterpret_cast<const uint64_t*>(base + 112 + 8 * kMaxLayers * kMaxHashCols);

  const uint64_t map_off = u64at(header_bytes - 24);
  const uint32_t map_bytes = u32at(header_bytes - 16);
  crc32_ = u32at(header_bytes - 12);
  if (map_off + map_bytes > map_bytes_ || map_bytes != tokenizer_vocab_size_ * 4u) {
    *err = "token map section out of bounds";
    return false;
  }
  token_map_ = reinterpret_cast<const uint32_t*>(base + map_off);
  if (crc32_ieee(base + map_off, map_bytes) != crc32_) {
    *err = "token map crc32 mismatch (blob corrupt)";
    return false;
  }

  // Structural invariants the hashing relies on: bucket ranges tile each layer's table exactly,
  // multipliers are odd and small enough that token*multiplier cannot overflow int64.
  // The bound uses the *compressed* vocab: that is what engram.compute_hash_multipliers divides by.
  const uint64_t mult_limit = (0x7FFFFFFFFFFFFFFFull / compressed_vocab_size_) / 2;
  for (uint32_t li = 0; li < n_layers_; ++li) {
    uint64_t sum = 0, expect_off = 0;
    for (uint32_t c = 0; c < n_hash_cols_; ++c) {
      if (col_offset_[li * kMaxHashCols + c] != expect_off) {
        *err = "column offsets are not a prefix sum of column moduli";
        return false;
      }
      const uint32_t p = col_prime_[li * kMaxHashCols + c];
      expect_off += p;
      sum += p;
    }
    if (sum != num_embeddings_[li]) {
      *err = "bucket moduli do not tile the layer's row count";
      return false;
    }
    for (uint32_t k = 0; k < max_ngram_size_; ++k) {
      const uint64_t mu = multipliers_[li * kMaxNgram + k];
      if ((mu & 1u) == 0 || mu > 2 * mult_limit) {
        *err = "hash multiplier out of range or not odd";
        return false;
      }
    }
  }
  return true;
}

// ------------------------------------------------------------------------------ HashPlanner

bool HashPlanner::init(const HashTables& tables, size_t max_seq_len, std::string* err) {
  if (!tables.loaded()) {
    *err = "HashPlanner::init: hash tables not loaded";
    return false;
  }
  t_ = &tables;
  cache_.assign(max_seq_len + tables.max_ngram_size() + 1, 0);
  have_ = 0;
  return true;
}

void HashPlanner::seed(const uint32_t* input_ids, size_t n_pos, size_t start_pos,
                       const uint8_t* token_mask) {
  if (!t_ || !input_ids || start_pos > cache_.size() || n_pos > cache_.size() - start_pos) return;
  for (size_t i = 0; i < n_pos; ++i) {
    int32_t v = static_cast<int32_t>(t_->token_map(input_ids[i]));
    if (token_mask && !token_mask[i]) v = kDead;
    cache_[start_pos + i] = v;
  }
  if (start_pos + n_pos > have_) have_ = start_pos + n_pos;
}

void HashPlanner::plan(const uint32_t* input_ids, size_t n_pos, size_t start_pos,
                       const uint8_t* token_mask, uint32_t* out_ids) {
  const uint32_t nl = t_->n_layers(), nc = t_->n_hash_cols(), ng = t_->max_ngram_size();
  const uint32_t nheads = t_->n_heads();
  const uint32_t pad = t_->pad_compressed_id();

  // compressed = token_map[input_ids]; token_mask false -> DEAD; cache[start:start+n] = that
  for (size_t i = 0; i < n_pos; ++i) {
    int32_t v = static_cast<int32_t>(t_->token_map(input_ids[i]));
    if (token_mask && !token_mask[i]) v = kDead;
    cache_[start_pos + i] = v;
  }
  if (start_pos + n_pos > have_) have_ = start_pos + n_pos;

  for (size_t i = 0; i < n_pos; ++i) {
    const size_t pos = start_pos + i;
    uint32_t tok[kMaxNgram];
    for (uint32_t k = 0; k < kMaxNgram; ++k) tok[k] = 0;
    bool blocked = false;
    for (uint32_t shift = 0; shift < ng; ++shift) {
      const size_t src_idx = pos > shift ? pos - shift : 0;  // gather(positions - shift, clamp 0)
      const int32_t source = cache_[src_idx];
      blocked = blocked || (pos < shift) || (source == kDead);
      tok[shift] = blocked ? pad : static_cast<uint32_t>(source);
    }
    uint32_t* dst = out_ids + i * nl * nc;
    for (uint32_t li = 0; li < nl; ++li) {
      // products[0] is the 1-gram, then each lookback XORs in the next n-gram; every step lands
      // in its own prime-sized bucket range.
      uint64_t rolling = static_cast<uint64_t>(tok[0]) * t_->multiplier(li, 0);
      for (uint32_t shift = 1; shift < ng; ++shift) {
        rolling ^= static_cast<uint64_t>(tok[shift]) * t_->multiplier(li, shift);
        const uint32_t base = (shift - 1) * nheads;
        for (uint32_t h = 0; h < nheads; ++h) {
          const uint32_t col = base + h;
          dst[li * nc + col] = static_cast<uint32_t>(rolling % t_->col_prime(li, col)) +
                               t_->col_offset(li, col);
        }
      }
    }
  }
}

void HashPlanner::plan_tree(const uint32_t* input_ids, size_t n_rows, size_t start_pos, uint64_t anc,
                            uint32_t* out_ids) {
  const uint32_t nl = t_->n_layers(), nc = t_->n_hash_cols(), ng = t_->max_ngram_size();
  const uint32_t nheads = t_->n_heads();
  const uint32_t pad = t_->pad_compressed_id();
  if (!n_rows || n_rows > vjds41tree::kMaxRows || start_pos >= cache_.size() ||
      (n_rows > vjds41tree::kLegacyRows && !(anc & vjds41tree::kWide))) return;
  int32_t comp[vjds41tree::kMaxRows];
  for (size_t i = 0; i < n_rows; ++i) comp[i] = static_cast<int32_t>(t_->token_map(input_ids[i]));
  cache_[start_pos] = comp[0];
  if (start_pos + 1 > have_) have_ = start_pos + 1;
  for (uint32_t i = 0; i < n_rows; ++i) {
    const uint32_t depth = vjds41tree::depth(anc, i);
    const size_t pos = start_pos + depth;
    uint32_t tok[kMaxNgram];
    for (uint32_t k = 0; k < kMaxNgram; ++k) tok[k] = 0;
    bool blocked = false;
    for (uint32_t shift = 0; shift < ng; ++shift) {
      int32_t source;
      if (shift <= depth) {
        source = comp[vjds41tree::at_depth(anc, i, depth - shift)];
      } else {
        source = cache_[pos > shift ? pos - shift : 0];
      }
      blocked = blocked || (pos < shift) || (source == kDead);
      tok[shift] = blocked ? pad : static_cast<uint32_t>(source);
    }
    uint32_t* dst = out_ids + i * nl * nc;
    for (uint32_t li = 0; li < nl; ++li) {
      uint64_t rolling = static_cast<uint64_t>(tok[0]) * t_->multiplier(li, 0);
      for (uint32_t shift = 1; shift < ng; ++shift) {
        rolling ^= static_cast<uint64_t>(tok[shift]) * t_->multiplier(li, shift);
        const uint32_t base = (shift - 1) * nheads;
        for (uint32_t h = 0; h < nheads; ++h) {
          const uint32_t col = base + h;
          dst[li * nc + col] = static_cast<uint32_t>(rolling % t_->col_prime(li, col)) + t_->col_offset(li, col);
        }
      }
    }
  }
}

// -------------------------------------------------------------------------------- streamer

struct EngramStreamer::Impl {
  Config cfg;
  EngramStreamer* owner = nullptr;  // [w19] for split_address() reuse inside the probes
  const HashTables* tables = nullptr;
  std::vector<TableSource> sources;
  std::vector<int> fds;
  HashPlanner planner;

  void* pool = nullptr;
  size_t pool_slots = 0;
  size_t slot_bytes = 0;
  size_t align = 512;
  size_t align_scale = 512;  // [w19] split-tensor scale region granule (<= align)
  std::vector<uint8_t> slot_busy;
  size_t slots_in_use = 0;
  bool warned_capacity = false;

  std::unique_ptr<IoBackend> backend;
  bool direct = true;

  struct ReadRef {
    uint32_t slot;
    uint32_t in_slot;
    uint32_t payload_len;
  };
  struct Ticket {
    bool in_use = false;
    bool complete = false;
    size_t n_pos = 0;
    size_t n_reads = 0;
    size_t done = 0;
    std::vector<uint32_t> ids;       // [pos][layer][col]
    std::vector<ReadRef> reads;      // per unique read
    std::vector<uint32_t> row_read;  // [pos][layer][col] -> read index (payload region)
    std::vector<uint32_t> row_in_slot;  // [w9] prefetch_rows(): payload offset inside the read's slot, per key
    // [w19] split-tensor mode: the scale half of each key.  Empty in interleaved mode.
    std::vector<uint32_t> row_scale_read;
    std::vector<uint32_t> row_scale_in_slot;
    std::vector<ReadOp> ops;         // per unique read (file/offset/len/user_data)
    double t0 = 0, t_wait = 0;
  };
  std::vector<Ticket> tickets;
  std::vector<uint32_t> plan_scratch;

  StreamStats stats;
  std::string last_error;

  ~Impl() { close_all(); }

  void close_all() {
    teardown();
    tickets.clear();
  }

  // Drop fds, pool and backend, keeping the configuration so the next attempt can rebuild.
  void teardown() {
    backend.reset();
    for (int fd : fds)
      if (fd >= 0) ::close(fd);
    fds.clear();
    if (pool) {
      ::free(pool);
      pool = nullptr;
    }
    pool_slots = 0;
    slots_in_use = 0;
    slot_busy.clear();
  }

  bool open_sources(std::string* err) {
    for (int fd : fds)
      if (fd >= 0) ::close(fd);
    fds.clear();
    for (auto& s : sources) {
      int fd = ::open(s.path.c_str(), O_RDONLY | (direct ? O_DIRECT : 0));
      if (fd < 0) {
        *err = errno_str(errno, s.path.c_str());
        return false;
      }
      struct stat st;
      if (fstat(fd, &st) == 0 && cfg.verbose) {
        const uint64_t need = s.data_offset + s.n_rows * s.row_bytes;
        if (static_cast<uint64_t>(st.st_size) < need)
          fprintf(stderr,
                  "[engram] warning: %s is %llu bytes but the table ends at %llu (partial "
                  "download?)\n",
                  s.path.c_str(), static_cast<unsigned long long>(st.st_size),
                  static_cast<unsigned long long>(need));
      }
      fds.push_back(fd);
    }
    return true;
  }

  bool setup_backend(bool use_uring, std::string* err) {
    backend.reset();
    if (use_uring) {
      auto ub = std::make_unique<UringBackend>();
      if (!ub->init(fds, slot_bytes, err)) return false;
      ub->set_direct(direct);
      backend = std::move(ub);
    } else {
      auto pb = std::make_unique<PreadBackend>();
      pb->set_threads(cfg.pread_threads);
      if (!pb->init(fds, slot_bytes, err)) return false;
      backend = std::move(pb);
    }
    return true;
  }

  // Issue one real read through the candidate path and check the byte count.  A path that cannot
  // deliver row 0 of the first table is useless, so this is the gate for choosing it.
  bool self_test(std::string* err) {
    if (!backend || pool_slots == 0) {
      *err = "self-test: backend or pool missing";
      return false;
    }
    const TableSource& s = sources[0];
    uint64_t window_off = 0;
    uint64_t payload = s.row_bytes;
    uint32_t in_slot = 0;
    if (s.two_region) {  // [w19] probe the payload tensor, not the interleaved stride
      SplitAddress a;
      std::string why;
      if (!owner->split_address(0, 0, &a, &why)) {
        *err = "self-test: " + why;
        return false;
      }
      window_off = a.weight_window_off;
      in_slot = a.weight_in_slot;
      payload = s.weight_row_bytes;
    } else {
      window_off = align_down(s.data_offset, align);
      in_slot = static_cast<uint32_t>(s.data_offset - window_off);
    }
    const uint32_t len = direct ? static_cast<uint32_t>(align_up(in_slot + payload, align))
                                : static_cast<uint32_t>(payload);
    if (len > slot_bytes) {
      *err = "self-test: window larger than the slot";
      return false;
    }
    ReadOp op{0, 0, window_off, len, 0, 0};
    if (!backend->submit(&op, 1, err)) return false;
    ReapRec rec;
    for (int spins = 0; spins < 1000000; ++spins) {
      const size_t got = backend->reap(&rec, 1, true, err);
      if (got == 1) break;
      if (!err->empty()) return false;
      if (spins == 999999) {
        *err = "self-test: completion never arrived";
        return false;
      }
    }
    if (rec.res < 0) {
      *err = errno_str(-rec.res, "self-test read");
      return false;
    }
    if (static_cast<uint32_t>(rec.res) != len) {
      *err = "self-test read returned " + std::to_string(rec.res) + " of " + std::to_string(len) +
             " bytes";
      return false;
    }
    return true;
  }

  // [w19] Pick the alignment the device really accepts for the 8 B scale region.  Reads row 0's
  // scale window through the live path and compares it with an independent buffered pread of the
  // same bytes: this validates the granule *and* the base-offset arithmetic in one step.
  bool scale_self_test(std::string* err) {
    size_t li = sources.size();
    for (size_t i = 0; i < sources.size(); ++i)
      if (sources[i].two_region) {
        li = i;
        break;
      }
    if (li == sources.size()) return true;
    const TableSource& s = sources[li];
    // try the granule open() asked for first -- possibly finer (512 B sector) or coarser (4096 B
    // sector) than the payload granule -- then fall back to the payload granule the weight self-test
    // already proved on this device
    std::vector<size_t> cands;
    cands.push_back(align_scale);
    if (align_scale != align) cands.push_back(align);
    int bfd = ::open(s.path.c_str(), O_RDONLY);  // buffered: independent of the O_DIRECT path
    if (bfd < 0) {
      *err = errno_str(errno, s.path.c_str());
      return false;
    }
    std::vector<uint8_t> ref(static_cast<size_t>(s.scale_row_bytes) + 8);
    std::string last_why;
    for (size_t cand : cands) {
      align_scale = cand;
      SplitAddress a;
      std::string why;
      if (!owner->split_address(li, 0, &a, &why)) {
        last_why = why;
        continue;
      }
      if (a.scale_window_len > slot_bytes) {
        last_why = "scale window larger than the slot";
        continue;
      }
      const ssize_t got = ::pread(bfd, ref.data(), s.scale_row_bytes,
                                  static_cast<off_t>(a.scale_payload_off));
      if (got != static_cast<ssize_t>(s.scale_row_bytes)) {
        last_why = "buffered reference pread failed";
        continue;
      }
      ReadOp op{0, 0, a.scale_window_off, a.scale_window_len, 0, 0};
      std::string e2;
      if (!backend->submit(&op, 1, &e2)) {
        last_why = e2;
        continue;
      }
      ReapRec rec;
      bool landed = false;
      for (int spins = 0; spins < 1000000; ++spins) {
        std::string e3;
        if (backend->reap(&rec, 1, true, &e3) == 1) {
          landed = true;
          break;
        }
        if (!e3.empty()) {
          last_why = e3;
          break;
        }
      }
      if (!landed) continue;
      if (rec.res != static_cast<int32_t>(a.scale_window_len)) {  // EINVAL for a refused granule
        last_why = "scale read returned " + std::to_string(rec.res) + " of " +
                   std::to_string(a.scale_window_len) + " bytes" +
                   (rec.res < 0 ? (" (" + std::string(strerror(-rec.res)) + ")") : "");
        continue;
      }
      const uint8_t* got_bytes = static_cast<const uint8_t*>(pool) + a.scale_in_slot;
      if (memcmp(got_bytes, ref.data(), s.scale_row_bytes) != 0) {
        last_why = "scale bytes do not match the buffered reference";
        continue;
      }
      ::close(bfd);
      return true;
    }
    ::close(bfd);
    *err = "split-tensor scale region unusable at any alignment: " + last_why;
    return false;
  }

  bool alloc_pool(size_t slots, std::string* err) {
    if (slots < 64) slots = 64;
    if (slots > 65535) slots = 65535;  // pool slot limit
    const size_t arena_align = std::max<size_t>(4096, align);
    slot_bytes = align_up(slot_bytes, std::max<size_t>(64, align));
    const size_t need = align_up(slot_bytes * slots, arena_align);
    void* p = nullptr;
    if (posix_memalign(&p, arena_align, need) != 0) {
      *err = "posix_memalign for the O_DIRECT pool failed";
      return false;
    }
    memset(p, 0, need);
    if (pool) ::free(pool);
    pool = p;
    pool_slots = slots;
    slot_busy.assign(slots, 0);
    slots_in_use = 0;
    slot_hint = 0;
    if (!backend->set_pool(pool, slot_bytes, pool_slots, err)) return false;
    return true;
  }

  // Charge one completion to its ticket and remember anything the kernel refused.
  //
  // [w19] A window can legally end past EOF: it is padded out to the alignment granule, and the tail
  // of a table is not align-sized.  The kernel then returns a short count with the bytes that exist,
  // which is enough as long as the caller's payload is inside them (need <= res), so that case is
  // counted but not treated as a failure.  A truly short read still is.
  void account(const ReapRec& r) {
    const uint64_t t = r.user_data >> 32;
    const uint32_t idx = static_cast<uint32_t>(r.user_data & 0xFFFFFFFFull);
    stats.completions++;
    if (t >= tickets.size() || !tickets[t].in_use) {
      stats.stale_completions++;
      return;
    }
    Ticket& tk = tickets[t];
    if (idx < tk.ops.size() && idx < tk.reads.size()) {
      const int64_t res = r.res;
      const int64_t need = static_cast<int64_t>(tk.reads[idx].in_slot) + tk.reads[idx].payload_len;
      if (res < 0) {
        if (stats.io_errors == 0) stats.first_error = r.res;
        stats.io_errors++;
      } else if (res < need) {
        if (stats.io_errors == 0) stats.first_error = -EIO;
        stats.io_errors++;  // short read: the row is incomplete
      } else if (res < static_cast<int64_t>(tk.ops[idx].len)) {
        stats.eof_short_reads++;  // window tail past EOF, payload complete
      }
    }
    tk.done++;
  }

  size_t slot_hint = 0;  // [w9] next-fit cursor
  int alloc_slot() {
    for (size_t n = 0; n < pool_slots; ++n) {
      const size_t i = (slot_hint + n) % pool_slots;
      if (!slot_busy[i]) {
        slot_busy[i] = 1;
        ++slots_in_use;
        slot_hint = i + 1;
        return static_cast<int>(i);
      }
    }
    return -1;
  }
  void free_slot(uint32_t i) {
    if (i < slot_busy.size() && slot_busy[i]) {
      slot_busy[i] = 0;
      --slots_in_use;
    }
  }
};

EngramStreamer::EngramStreamer() : p_(new Impl()) { p_->owner = this; }
EngramStreamer::~EngramStreamer() { delete p_; }

bool EngramStreamer::is_open() const { return p_ && p_->backend && !p_->sources.empty(); }

bool EngramStreamer::open(const std::vector<TableSource>& sources, const HashTables& tables,
                          const Config& cfg, std::string* err) {
  close();
  if (!tables.loaded()) {
    *err = "EngramStreamer::open: hash tables not loaded";
    return false;
  }
  if (sources.empty()) {
    *err = "EngramStreamer::open: no table sources";
    return false;
  }
  if (sources.size() > tables.n_layers()) {
    *err = "EngramStreamer::open: more sources than engram layers";
    return false;
  }
  for (size_t i = 0; i < sources.size(); ++i) {
    if (sources[i].layer_id != tables.layer_id(i)) {
      *err = "EngramStreamer::open: source " + std::to_string(i) + " layer_id " +
             std::to_string(sources[i].layer_id) + " != table layer id " +
             std::to_string(tables.layer_id(i));
      return false;
    }
    if (sources[i].n_rows != tables.n_rows(i)) {
      if (!cfg.allow_row_count_mismatch) {
        *err = "EngramStreamer::open: source " + std::to_string(i) + " row count " +
               std::to_string(sources[i].n_rows) + " != " + std::to_string(tables.n_rows(i));
        return false;
      }
      if (cfg.verbose)
        fprintf(stderr, "[engram] note: source %zu row count %llu != .bin %u (allowed)\n", i,
                static_cast<unsigned long long>(sources[i].n_rows), tables.n_rows(i));
    }
    if (sources[i].two_region) {  // [w19] the two tensors must add up to one .bin row
      const uint32_t wb = sources[i].weight_row_bytes, sb = sources[i].scale_row_bytes;
      if (wb != tables.emb_bytes() || uint64_t(wb) + sb != tables.row_bytes()) {
        *err = "EngramStreamer::open: source " + std::to_string(i) + " split-tensor geometry " +
               std::to_string(wb) + "+" + std::to_string(sb) + " does not match the table (" +
               std::to_string(tables.emb_bytes()) + "+" + std::to_string(tables.row_bytes() - tables.emb_bytes()) + ")";
        return false;
      }
    }
  }

  p_->cfg = cfg;
  p_->tables = &tables;
  p_->sources = sources;
  for (auto& s : p_->sources)
    if (s.row_bytes == 0) s.row_bytes = tables.row_bytes();
  if (!p_->planner.init(tables, 1u << 20, err)) return false;

  // Opening is adaptive: an I/O path is only accepted after a real read has been issued through
  // it and the bytes validated.  Filesystems differ wildly here -- ntfs3, for one, accepts
  // open(O_DIRECT) and synchronous pread(O_DIRECT) but fails fixed-buffer reads with EFAULT.
  // The chain is: plain O_DIRECT (IORING_OP_READ) -> buffered -> preadv threads. READ_FIXED is never attempted.
  struct Attempt {
    bool direct;
    bool uring;
    const char* label;
  };
  std::vector<Attempt> attempts;
  if (cfg.backend == Backend::Pread) {
    attempts.push_back({cfg.direct_io, false, "preadv"});
    if (cfg.direct_io) attempts.push_back({false, false, "preadv(buffered)"});
  } else {
    if (cfg.direct_io) {
      attempts.push_back({true, true, "io_uring+O_DIRECT"});
      attempts.push_back({false, true, "io_uring+buffered"});
      attempts.push_back({true, false, "preadv+O_DIRECT"});
    }
    attempts.push_back({false, true, "io_uring+buffered"});
    attempts.push_back({false, false, "preadv+buffered"});
  }

  std::string chain_note;
  bool ok = false;
  for (const Attempt& a : attempts) {
    std::string why;
    p_->direct = a.direct;
    // Alignment exists only for O_DIRECT.  A buffered read needs none, and keeping a forced granule
    // here would make every window larger than the payload: the slot holds row_bytes (264 B), so an
    // aligned window (up to 1024 B) would overrun it.  That was reachable in w5/w9 whenever a forced
    // Config::align survived into a buffered fallback, and it reads garbage, so it is forced to 1.
    p_->align = a.direct ? (cfg.align ? cfg.align : 4096u) : 1u;
    // the scale granule is independent of the payload granule: finer (64 rows per 512 B sector) or
    // coarser (512 rows per 4096 B sector).  scale_self_test() proves whichever is picked.
    p_->align_scale = a.direct ? (cfg.scale_align ? cfg.scale_align : p_->align) : 1u;
    p_->slot_bytes = a.direct ? (align_up(tables.row_bytes(), p_->align) + p_->align)
                              : tables.row_bytes();
    if (a.direct) {  // [w19] a split-tensor window must also fit: worst case in_slot = align-1
      size_t wmax = tables.row_bytes(), smax = tables.row_bytes();
      for (const auto& s : p_->sources)
        if (s.two_region) {
          wmax = std::max<size_t>(wmax, s.weight_row_bytes);
          smax = std::max<size_t>(smax, s.scale_row_bytes);
        }
      p_->slot_bytes = std::max(p_->slot_bytes,
                                std::max(align_up(wmax + p_->align - 1, p_->align),
                                         align_up(smax + p_->align_scale - 1, p_->align_scale)));
    }
    if (!p_->open_sources(&why) || !p_->setup_backend(a.uring, &why) ||
        !p_->alloc_pool(std::max<size_t>(cfg.queue_depth, 64), &why) || !p_->self_test(&why) ||
        !p_->scale_self_test(&why)) {
      chain_note += std::string(chain_note.empty() ? "" : "; ") + a.label + " -> " + why;
      p_->teardown();
      continue;
    }
    ok = true;
    if (cfg.verbose && &a != &attempts.front())
      fprintf(stderr, "[engram] fell back to %s (%s)\n", a.label, chain_note.c_str());
    break;
  }
  if (!ok) {
    *err = "EngramStreamer::open: no usable I/O path: " + chain_note;
    p_->close_all();
    return false;
  }

  p_->tickets.clear();
  p_->stats = StreamStats{};
  if (cfg.verbose)
    fprintf(stderr,
            "[engram] open: %zu layers, backend=%s align=%zu slot_bytes=%zu slots=%zu direct=%d%s\n",
            p_->sources.size(), p_->backend->name(), p_->align, p_->slot_bytes, p_->pool_slots,
            static_cast<int>(p_->direct),
            p_->sources[0].two_region
                ? (" split=weight(" + std::to_string(p_->sources[0].weight_row_bytes) + "B)+scale(" +
                   std::to_string(p_->sources[0].scale_row_bytes) + "B) scale_align=" +
                   std::to_string(p_->align_scale))
                      .c_str()
                : " interleaved");
  return true;
}

bool EngramStreamer::io_path(std::string* out) const {
  if (!p_ || !p_->backend) return false;
  char buf[224];
  snprintf(buf, sizeof(buf), "%s|align=%zu|scale_align=%zu|slot=%zu|direct=%d|registered=0|two_region=%d",
           p_->backend->name(), p_->align, p_->align_scale, p_->slot_bytes,
           static_cast<int>(p_->direct),
           static_cast<int>(!p_->sources.empty() && p_->sources[0].two_region));
  *out = buf;
  return true;
}

void EngramStreamer::close() {
  if (p_) p_->close_all();
}

bool EngramStreamer::address(size_t layer_slot, uint32_t row_id, RowAddress* out,
                             std::string* err) const {
  if (!p_ || layer_slot >= p_->sources.size()) {
    *err = "layer slot out of range";
    return false;
  }
  const TableSource& s = p_->sources[layer_slot];
  if (row_id >= s.n_rows) {
    *err = "hash id " + std::to_string(row_id) + " outside table (" + std::to_string(s.n_rows) +
           " rows)";
    return false;
  }
  const uint64_t payload_off = s.data_offset + static_cast<uint64_t>(row_id) * s.row_bytes;
  const uint64_t window_off = align_down(payload_off, p_->align);
  const uint32_t in_slot = static_cast<uint32_t>(payload_off - window_off);
  out->file_index = static_cast<uint32_t>(layer_slot);
  out->payload_off = payload_off;
  out->window_off = window_off;
  out->window_len = static_cast<uint32_t>(align_up(in_slot + s.row_bytes, p_->align));
  out->in_slot = in_slot;
  return true;
}

bool EngramStreamer::is_two_region(size_t layer_slot) const {
  return p_ && layer_slot < p_->sources.size() && p_->sources[layer_slot].two_region;
}

// [w19] Address of both tensor halves of one split-tensor row.  Each half gets its own aligned
// covering window: the payload granule is Config::align, the scale granule is usually finer (512 B
// holds 64 scale rows), which is what makes the sector coalescing in prefetch_rows() pay off.
bool EngramStreamer::split_address(size_t layer_slot, uint32_t row_id, SplitAddress* out,
                                   std::string* err) const {
  if (!p_ || layer_slot >= p_->sources.size()) {
    *err = "layer slot out of range";
    return false;
  }
  const TableSource& s = p_->sources[layer_slot];
  if (!s.two_region) {
    *err = "layer slot " + std::to_string(layer_slot) + " is not a split-tensor source";
    return false;
  }
  if (row_id >= s.n_rows) {
    *err = "hash id " + std::to_string(row_id) + " outside table (" + std::to_string(s.n_rows) +
           " rows)";
    return false;
  }
  out->file_index = static_cast<uint32_t>(layer_slot);
  out->weight_payload_off = s.weight_offset + static_cast<uint64_t>(row_id) * s.weight_row_bytes;
  out->weight_window_off = align_down(out->weight_payload_off, p_->align);
  out->weight_in_slot = static_cast<uint32_t>(out->weight_payload_off - out->weight_window_off);
  out->weight_window_len =
      static_cast<uint32_t>(align_up(out->weight_in_slot + s.weight_row_bytes, p_->align));
  out->scale_payload_off = s.scale_offset + static_cast<uint64_t>(row_id) * s.scale_row_bytes;
  out->scale_window_off = align_down(out->scale_payload_off, p_->align_scale);
  out->scale_in_slot = static_cast<uint32_t>(out->scale_payload_off - out->scale_window_off);
  out->scale_window_len =
      static_cast<uint32_t>(align_up(out->scale_in_slot + s.scale_row_bytes, p_->align_scale));
  return true;
}

bool EngramStreamer::prefetch(const uint32_t* input_ids, size_t n_pos, size_t start_pos,
                              const uint8_t* token_mask, uint64_t* ticket, std::string* err) {
  const auto* ids = plan_ids(input_ids, n_pos, start_pos, token_mask, err);
  return ids && prefetch_ids(ids, n_pos, ticket, err);
}

const uint32_t* EngramStreamer::plan_ids(const uint32_t* input_ids, size_t n_pos, size_t start_pos,
                                        const uint8_t* token_mask, std::string* err) {
  if (!is_open()) {
    *err = "EngramStreamer::prefetch: not open";
    return nullptr;
  }
  const size_t limit = p_->planner.max_seq_len();
  if (!input_ids || n_pos == 0 || start_pos > limit || n_pos > limit - start_pos) {
    *err = "EngramStreamer::prefetch: invalid position range or token buffer";
    return nullptr;
  }
  p_->plan_scratch.resize(n_pos * p_->tables->n_layers() * p_->tables->n_hash_cols());
  p_->planner.plan(input_ids, n_pos, start_pos, token_mask, p_->plan_scratch.data());
  return p_->plan_scratch.data();
}

const uint32_t* EngramStreamer::plan_tree_ids(const uint32_t* input_ids, size_t n_rows, size_t start_pos,
                                              uint64_t anc, std::string* err) {
  if (!is_open()) {
    *err = "EngramStreamer::plan_tree_ids: not open";
    return nullptr;
  }
  const size_t limit = p_->planner.max_seq_len();
  if (!input_ids || n_rows == 0 || n_rows > vjds41tree::kMaxRows || start_pos >= limit ||
      (n_rows > vjds41tree::kLegacyRows && !(anc & vjds41tree::kWide)) || vjds41tree::mask(anc, 0) != 1u) {
    *err = "EngramStreamer::plan_tree_ids: invalid tree, position or token buffer";
    return nullptr;
  }
  for (uint32_t i = 0; i < n_rows; ++i)
    if (vjds41tree::depth(anc, i) >= limit - start_pos) {
      *err = "EngramStreamer::plan_tree_ids: tree row beyond the planner history";
      return nullptr;
    }
  p_->plan_scratch.resize(n_rows * p_->tables->n_layers() * p_->tables->n_hash_cols());
  p_->planner.plan_tree(input_ids, n_rows, start_pos, anc, p_->plan_scratch.data());
  return p_->plan_scratch.data();
}

bool EngramStreamer::seed_history(const uint32_t* input_ids, size_t n_pos, size_t start_pos,
                                  std::string* err) {
  if (!is_open()) {
    if (err) *err = "EngramStreamer::seed_history: not open";
    return false;
  }
  const size_t limit = p_->planner.max_seq_len();
  if (n_pos == 0) return true;
  if (!input_ids || start_pos > limit || n_pos > limit - start_pos) {
    if (err) *err = "EngramStreamer::seed_history: invalid position range or token buffer";
    return false;
  }
  p_->planner.seed(input_ids, n_pos, start_pos, nullptr);
  return true;
}

bool EngramStreamer::prefetch_ids(const uint32_t* ids, size_t n_pos, uint64_t* ticket,
                                  std::string* err) {
  const double t0 = now_us();
  if (!is_open()) {
    *err = "EngramStreamer::prefetch_ids: not open";
    return false;
  }
  if (n_pos == 0) {
    *err = "EngramStreamer::prefetch_ids: n_pos is zero";
    return false;
  }
  size_t ti = SIZE_MAX;
  for (size_t i = 0; i < p_->tickets.size(); ++i)
    if (!p_->tickets[i].in_use) {
      ti = i;
      break;
    }
  if (ti == SIZE_MAX) {
    p_->tickets.emplace_back();
    ti = p_->tickets.size() - 1;
  }
  Impl::Ticket& tk = p_->tickets[ti];
  const size_t nl = p_->tables->n_layers(), nc = p_->tables->n_hash_cols();
  const size_t n_ids = n_pos * nl * nc;
  tk.ids.assign(ids, ids + n_ids);
  tk.row_read.resize(n_ids);
  tk.row_in_slot.resize(n_ids);
  tk.row_scale_read.clear();
  tk.row_scale_in_slot.clear();

  // Deduplicate identical rows inside the batch: pad-only n-grams and repeated contexts collapse
  // hard at the start of a sequence, so this is not a micro-optimisation.
  // [w19] In split-tensor mode a unique row is two reads (payload + scales), so the map stores the
  // pair of read indices rather than one.
  struct SeenRef {
    uint32_t w, s;
  };
  std::unordered_map<uint64_t, SeenRef> seen;
  seen.reserve(n_ids * 2);
  bool any_two = false;
  for (size_t li = 0; li < nl; ++li) any_two = any_two || p_->sources[li].two_region;
  if (any_two) {
    tk.row_scale_read.resize(n_ids);
    tk.row_scale_in_slot.resize(n_ids);
  }
  tk.reads.clear();
  tk.ops.clear();
  uint64_t n_weight_reads = 0, n_scale_reads = 0;
  for (size_t pos = 0; pos < n_pos; ++pos) {
    for (size_t li = 0; li < nl; ++li) {
      for (size_t c = 0; c < nc; ++c) {
        const size_t idx = (pos * nl + li) * nc + c;
        const uint64_t key = (static_cast<uint64_t>(li) << 32) | tk.ids[idx];
        auto it = seen.find(key);
        if (it != seen.end()) {
          tk.row_read[idx] = it->second.w;
          tk.row_in_slot[idx] = tk.reads[it->second.w].in_slot;
          if (any_two) {
            tk.row_scale_read[idx] = it->second.s;
            tk.row_scale_in_slot[idx] = tk.reads[it->second.s].in_slot;
          }
          continue;
        }
        if (p_->sources[li].two_region) {
          SplitAddress a;
          if (!split_address(li, tk.ids[idx], &a, err)) {
            tk.in_use = false;
            return false;
          }
          const uint32_t rw = static_cast<uint32_t>(tk.reads.size());
          tk.reads.push_back(
              {0, a.weight_in_slot, static_cast<uint32_t>(p_->sources[li].weight_row_bytes)});
          tk.ops.push_back({0, a.file_index, a.weight_window_off, a.weight_window_len, 0,
                            (static_cast<uint64_t>(ti) << 32) | rw});
          const uint32_t rs = static_cast<uint32_t>(tk.reads.size());
          tk.reads.push_back(
              {0, a.scale_in_slot, static_cast<uint32_t>(p_->sources[li].scale_row_bytes)});
          tk.ops.push_back({0, a.file_index, a.scale_window_off, a.scale_window_len, 0,
                            (static_cast<uint64_t>(ti) << 32) | rs});
          seen.emplace(key, SeenRef{rw, rs});
          tk.row_read[idx] = rw;
          tk.row_in_slot[idx] = a.weight_in_slot;
          tk.row_scale_read[idx] = rs;
          tk.row_scale_in_slot[idx] = a.scale_in_slot;
          ++n_weight_reads;
          ++n_scale_reads;
          continue;
        }
        RowAddress a;
        if (!address(li, tk.ids[idx], &a, err)) {
          tk.in_use = false;
          return false;
        }
        const uint32_t r = static_cast<uint32_t>(tk.reads.size());
        seen.emplace(key, SeenRef{r, r});
        tk.reads.push_back({0, a.in_slot, static_cast<uint32_t>(p_->sources[li].row_bytes)});
        tk.ops.push_back({0, a.file_index, a.window_off, a.window_len, 0,
                          (static_cast<uint64_t>(ti) << 32) | r});
        tk.row_read[idx] = r;
        tk.row_in_slot[idx] = a.in_slot;
        if (any_two) {
          tk.row_scale_read[idx] = r;
          tk.row_scale_in_slot[idx] = a.in_slot;
        }
        ++n_weight_reads;
      }
    }
  }

  // The pool must hold the whole batch: row data must stay resident until release(), so slots
  // cannot be recycled mid-batch.  Grow only when nothing is live (a realloc would pull the
  // arena out from under another ticket's rows); otherwise say what to raise.
  if (tk.reads.size() > p_->pool_slots) {
    if (p_->slots_in_use != 0) {
      *err = "batch needs " + std::to_string(tk.reads.size()) + " slots but the pool holds " +
             std::to_string(p_->pool_slots) +
             " and other tickets are live; raise Config::queue_depth above in-flight_batches * "
             "48 * n_pos";
      tk.in_use = false;
      return false;
    }
    if (!p_->alloc_pool(tk.reads.size() + 64, err)) {
      tk.in_use = false;
      return false;
    }
    if (p_->cfg.verbose && !p_->warned_capacity) {
      fprintf(stderr, "[engram] pool grown to %zu slots for a %zu-read batch\n", p_->pool_slots,
              tk.reads.size());
      p_->warned_capacity = true;
    }
  }
  for (size_t i = 0; i < tk.reads.size(); ++i) {
    int s = p_->alloc_slot();
    if (s < 0) {
      for (size_t j = 0; j < i; ++j) p_->free_slot(tk.reads[j].slot);
      tk.in_use = false;
      *err = "pool exhausted while reserving " + std::to_string(tk.reads.size()) +
             " slots (live slots: " + std::to_string(p_->slots_in_use) + "); raise queue_depth";
      return false;
    }
    tk.reads[i].slot = static_cast<uint32_t>(s);
    tk.ops[i].slot = static_cast<uint32_t>(s);
  }

  tk.in_use = true;
  tk.complete = false;
  tk.n_pos = n_pos;
  tk.n_reads = tk.reads.size();
  tk.done = 0;
  tk.t0 = t0;
  tk.t_wait = 0;

  if (!p_->backend->submit(tk.ops.data(), tk.ops.size(), err)) {
    for (auto& r : tk.reads) p_->free_slot(r.slot);
    tk.in_use = false;
    return false;
  }
  p_->stats.submits++;
  p_->stats.batches++;
  p_->stats.reads += tk.n_reads;
  p_->stats.weight_reads += n_weight_reads;
  p_->stats.scale_reads += n_scale_reads;
  p_->stats.max_batch_reads = std::max<uint64_t>(p_->stats.max_batch_reads, tk.n_reads);
  for (auto& op : tk.ops) p_->stats.bytes_requested += op.len;
  for (auto& r : tk.reads) p_->stats.bytes_payload += r.payload_len;
  p_->stats.submit_us += now_us() - t0;
  *ticket = ti;
  return true;
}

// [w9] Explicit-row batch: the caller has already deduplicated and filtered (cache hits removed).
// Reads are issued in ascending (file, window offset) order -- i.e. ascending LBA on a
// contiguous file -- and rows that live in one aligned window share a single read.
//
// [w19] Split-tensor sources are handled by running the same window-sharing pass twice: once over
// the payload windows and once over the scale windows.  8 B scale rows pack 64 to a 512 B sector,
// so the scale pass coalesces up to 64 rows into one read (up to 512 rows at a 4096 granule).
bool EngramStreamer::prefetch_rows(const RowKey* keys, size_t n, uint64_t* ticket, std::string* err) {
  const double t0 = now_us();
  if (!is_open()) {
    *err = "EngramStreamer::prefetch_rows: not open";
    return false;
  }
  if (n == 0) {
    *err = "EngramStreamer::prefetch_rows: n is zero";
    return false;
  }
  size_t ti = SIZE_MAX;
  for (size_t i = 0; i < p_->tickets.size(); ++i)
    if (!p_->tickets[i].in_use) {
      ti = i;
      break;
    }
  if (ti == SIZE_MAX) {
    p_->tickets.emplace_back();
    ti = p_->tickets.size() - 1;
  }
  Impl::Ticket& tk = p_->tickets[ti];
  struct Item {
    uint64_t woff;
    uint64_t soff;
    uint32_t file, wlen, slen, win, sin, idx;
    bool two;
  };
  std::vector<Item> items(n);
  for (size_t i = 0; i < n; ++i) {
    const TableSource& src = p_->sources[keys[i].layer_slot];
    if (src.two_region) {
      SplitAddress a;
      if (!split_address(keys[i].layer_slot, keys[i].row_id, &a, err)) {
        tk.in_use = false;
        return false;
      }
      items[i] = {a.weight_window_off,
                  a.scale_window_off,
                  a.file_index,
                  a.weight_window_len,
                  a.scale_window_len,
                  a.weight_in_slot,
                  a.scale_in_slot,
                  static_cast<uint32_t>(i),
                  true};
    } else {
      RowAddress a;
      if (!address(keys[i].layer_slot, keys[i].row_id, &a, err)) {
        tk.in_use = false;
        return false;
      }
      items[i] = {a.window_off, 0, a.file_index, a.window_len, 0, a.in_slot, 0,
                  static_cast<uint32_t>(i), false};
    }
  }
  auto by_lba = [](const Item& x, const Item& y) {
    if (x.file != y.file) return x.file < y.file;
    if (x.woff != y.woff) return x.woff < y.woff;
    if (x.wlen != y.wlen) return x.wlen > y.wlen;  // longest window first so shorter rows can share it
    return x.idx < y.idx;
  };
  auto by_scale_lba = [](const Item& x, const Item& y) {
    if (x.file != y.file) return x.file < y.file;
    if (x.soff != y.soff) return x.soff < y.soff;
    if (x.slen != y.slen) return x.slen > y.slen;
    return x.idx < y.idx;
  };
  if (p_->cfg.sort_by_lba) std::sort(items.begin(), items.end(), by_lba);
  tk.ids.clear();
  tk.reads.clear();
  tk.ops.clear();
  tk.row_read.assign(n, 0);
  tk.row_in_slot.assign(n, 0);
  tk.row_scale_read.clear();
  tk.row_scale_in_slot.clear();
  uint64_t n_weight = 0, n_weight_shared = 0, n_scale = 0, n_scale_shared = 0;

  // ---- pass 1: payload windows (interleaved rows are the payload, 264 B, as in w9)
  for (const Item& it : items) {
    const TableSource& src = p_->sources[it.file];
    const uint32_t payload = it.two ? src.weight_row_bytes : static_cast<uint32_t>(src.row_bytes);
    if (p_->cfg.sort_by_lba && !tk.ops.empty()) {
      const ReadOp& last = tk.ops.back();
      if (last.file_index == it.file && last.off == it.woff && it.win + payload <= last.len) {
        tk.row_read[it.idx] = static_cast<uint32_t>(tk.ops.size() - 1);
        tk.row_in_slot[it.idx] = it.win;
        ++n_weight_shared;
        continue;
      }
    }
    const uint32_t r = static_cast<uint32_t>(tk.reads.size());
    tk.reads.push_back({0, it.win, payload});
    tk.ops.push_back({0, it.file, it.woff, it.wlen, 0, (static_cast<uint64_t>(ti) << 32) | r});
    tk.row_read[it.idx] = r;
    tk.row_in_slot[it.idx] = it.win;
    ++n_weight;
  }

  // ---- pass 2: scale windows of the split-tensor keys, coalesced per sector
  bool any_two = false;
  std::vector<Item> two_items;
  for (const Item& it : items)
    if (it.two) {
      two_items.push_back(it);
      any_two = true;
    }
  if (any_two) {
    tk.row_scale_read.assign(n, 0);
    tk.row_scale_in_slot.assign(n, 0);
    if (p_->cfg.sort_by_lba) {
      std::sort(two_items.begin(), two_items.end(), by_scale_lba);
    } else {
      std::stable_sort(two_items.begin(), two_items.end(), [](const Item& x, const Item& y) {
        return x.idx < y.idx;
      });
    }
    size_t pass_start = tk.ops.size();
    for (const Item& it : two_items) {
      const uint32_t payload = p_->sources[it.file].scale_row_bytes;
      if (p_->cfg.sort_by_lba && tk.ops.size() > pass_start) {
        const ReadOp& last = tk.ops.back();
        if (last.file_index == it.file && last.off == it.soff && it.sin + payload <= last.len) {
          tk.row_scale_read[it.idx] = static_cast<uint32_t>(tk.ops.size() - 1);
          tk.row_scale_in_slot[it.idx] = it.sin;
          ++n_scale_shared;  // 64 consecutive rows share one 512 B sector
          continue;
        }
      }
      const uint32_t r = static_cast<uint32_t>(tk.reads.size());
      tk.reads.push_back({0, it.sin, payload});
      tk.ops.push_back({0, it.file, it.soff, it.slen, 0, (static_cast<uint64_t>(ti) << 32) | r});
      tk.row_scale_read[it.idx] = r;
      tk.row_scale_in_slot[it.idx] = it.sin;
      ++n_scale;
    }
  }
  if (tk.reads.size() > p_->pool_slots) {
    if (p_->slots_in_use != 0) {
      *err = "prefetch_rows: batch needs " + std::to_string(tk.reads.size()) + " slots but the pool holds " +
             std::to_string(p_->pool_slots) + " and other tickets are live; raise Config::queue_depth";
      tk.in_use = false;
      return false;
    }
    if (!p_->alloc_pool(tk.reads.size() + 64, err)) {
      tk.in_use = false;
      return false;
    }
  }
  for (size_t i = 0; i < tk.reads.size(); ++i) {
    int s = p_->alloc_slot();
    if (s < 0) {
      for (size_t j = 0; j < i; ++j) p_->free_slot(tk.reads[j].slot);
      tk.in_use = false;
      *err = "prefetch_rows: pool exhausted reserving " + std::to_string(tk.reads.size()) + " slots (live: " +
             std::to_string(p_->slots_in_use) + "); raise queue_depth (max 65535)";
      return false;
    }
    tk.reads[i].slot = static_cast<uint32_t>(s);
    tk.ops[i].slot = static_cast<uint32_t>(s);
  }
  tk.in_use = true;
  tk.complete = false;
  tk.n_pos = 0;
  tk.n_reads = tk.reads.size();
  tk.done = 0;
  tk.t0 = t0;
  tk.t_wait = 0;
  if (!p_->backend->submit(tk.ops.data(), tk.ops.size(), err)) {
    for (auto& r : tk.reads) p_->free_slot(r.slot);
    tk.in_use = false;
    return false;
  }
  p_->stats.submits++;
  p_->stats.batches++;
  p_->stats.reads += tk.n_reads;
  p_->stats.weight_reads += n_weight;
  p_->stats.scale_reads += n_scale;
  p_->stats.weight_window_hits += n_weight_shared;
  p_->stats.scale_sector_hits += n_scale_shared;
  p_->stats.max_batch_reads = std::max<uint64_t>(p_->stats.max_batch_reads, tk.n_reads);
  for (auto& op : tk.ops) p_->stats.bytes_requested += op.len;
  for (auto& r : tk.reads) p_->stats.bytes_payload += r.payload_len;
  p_->stats.submit_us += now_us() - t0;
  *ticket = ti;
  return true;
}

bool EngramStreamer::row_at(uint64_t ticket, size_t i, const uint8_t** data, size_t* len) const {
  if (ticket >= p_->tickets.size() || !p_->tickets[ticket].in_use) return false;
  const Impl::Ticket& tk = p_->tickets[ticket];
  if (i >= tk.row_read.size() || tk.row_in_slot.size() != tk.row_read.size()) return false;
  const Impl::ReadRef& ref = tk.reads[tk.row_read[i]];
  *data = static_cast<const uint8_t*>(p_->pool) + static_cast<size_t>(ref.slot) * p_->slot_bytes + tk.row_in_slot[i];
  *len = ref.payload_len;
  return true;
}

bool EngramStreamer::row_at_split(uint64_t ticket, size_t i, const uint8_t** weight,
                                  size_t* weight_len, const uint8_t** scale,
                                  size_t* scale_len) const {
  if (ticket >= p_->tickets.size() || !p_->tickets[ticket].in_use) return false;
  const Impl::Ticket& tk = p_->tickets[ticket];
  if (i >= tk.row_read.size() || tk.row_in_slot.size() != tk.row_read.size()) return false;
  const Impl::ReadRef& ref = tk.reads[tk.row_read[i]];
  *weight = static_cast<const uint8_t*>(p_->pool) + static_cast<size_t>(ref.slot) * p_->slot_bytes +
            tk.row_in_slot[i];
  *weight_len = ref.payload_len;
  *scale = nullptr;
  *scale_len = 0;
  if (!tk.row_scale_read.empty()) {
    const uint32_t sr = tk.row_scale_read[i];
    if (sr >= tk.reads.size()) return false;
    const Impl::ReadRef& sref = tk.reads[sr];
    *scale = static_cast<const uint8_t*>(p_->pool) + static_cast<size_t>(sref.slot) * p_->slot_bytes +
             tk.row_scale_in_slot[i];
    *scale_len = sref.payload_len;
  }
  return true;
}

// The assembly step.  For a split-tensor row this is the (weight[256], scale[8]) stitch; for an
// interleaved row it is the single memcpy of the already-contiguous 264 B payload.
bool EngramStreamer::assemble_row_at(uint64_t ticket, size_t i, uint8_t* dst,
                                     size_t dst_bytes) const {
  const uint8_t* w;
  const uint8_t* s;
  size_t wl, sl;
  if (!row_at_split(ticket, i, &w, &wl, &s, &sl)) return false;
  if (dst_bytes < wl + sl) return false;
  memcpy(dst, w, wl);
  if (sl) memcpy(dst + wl, s, sl);
  return true;
}

bool EngramStreamer::row_assembled(uint64_t ticket, size_t pos, size_t layer_slot, size_t col,
                                   uint8_t* dst, size_t dst_bytes, std::string* err) const {
  if (ticket >= p_->tickets.size() || !p_->tickets[ticket].in_use) {
    *err = "EngramStreamer::row_assembled: stale ticket";
    return false;
  }
  const Impl::Ticket& tk = p_->tickets[ticket];
  const size_t nl = p_->tables->n_layers(), nc = p_->tables->n_hash_cols();
  if (pos >= tk.n_pos || layer_slot >= nl || col >= nc) {
    *err = "EngramStreamer::row_assembled: index out of range";
    return false;
  }
  if (!assemble_row_at(ticket, (pos * nl + layer_slot) * nc + col, dst, dst_bytes)) {
    *err = "EngramStreamer::row_assembled: assembly failed (dst too small?)";
    return false;
  }
  return true;
}

namespace {
// OCP FP8 E4M3FN -> binary32 (exact for all non-NaN codes; 0x7F/0xFF are NaN).
inline float e4m3_to_f32(uint8_t x) {
  const uint8_t ax = x & 0x7Fu;
  if (ax == 0x7Fu) return std::numeric_limits<float>::quiet_NaN();
  const int exp = (ax >> 3) & 0x0F;
  const int man = ax & 0x07;
  const float v = exp == 0 ? std::ldexp(static_cast<float>(man), -9)
                           : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
  return (x & 0x80u) ? -v : v;
}
// OCP UE8M0 -> binary32: 2^(e - 127), 0xFF = NaN.
inline float e8m0_to_f32(uint8_t e) {
  if (e == 0xFFu) return std::numeric_limits<float>::quiet_NaN();
  return std::ldexp(1.0f, static_cast<int>(e) - 127);
}
// binary32 -> BF16 round-to-nearest-even, including the reference's NaN bit pattern.
inline uint16_t f32_to_bf16_rne(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  if ((u & 0x7F800000u) == 0x7F800000u) {
    if (u & 0x007FFFFFu) return 0xFFFFu;
    return static_cast<uint16_t>(u >> 16);
  }
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
}  // namespace

bool decode_row_bf16(const uint8_t* row, size_t row_bytes, uint16_t* out, size_t dim, uint32_t block) {
  if (!row || !out || dim == 0 || block == 0) return false;
  const size_t nblocks = (dim + block - 1) / block;
  if (row_bytes < dim + nblocks) return false;
  const uint8_t* scale = row + dim;
  // One scale per block. Cache only exact normal products: the least nonzero
  // E4M3 magnitude is 2^-9 and the largest is 448. Keep under/overflow and
  // exceptional scales on the original path (including the caller's FP mode).
  struct NormalProducts {
    enum : unsigned { first = 10, last = 245 };
    uint16_t bits[last - first + 1][256];
    NormalProducts() {
      float weights[256];
      for (unsigned x = 0; x < 256; ++x) weights[x] = e4m3_to_f32(x);
      for (unsigned e = first; e <= last; ++e) {
        const float s = e8m0_to_f32(e);
        for (unsigned x = 0; x < 256; ++x) bits[e - first][x] = f32_to_bf16_rne(weights[x] * s);
      }
    }
  };
  static const NormalProducts products;
  for (size_t b = 0, i = 0; b < nblocks; ++b) {
    const size_t end = i + std::min<size_t>(block, dim - i);
    const unsigned e = scale[b];
    if (e >= products.first && e <= products.last) {
      const auto* lut = products.bits[e - products.first];
      for (; i < end; ++i) out[i] = lut[row[i]];
    } else {
      const float s = e8m0_to_f32(e);
      for (; i < end; ++i) out[i] = f32_to_bf16_rne(e4m3_to_f32(row[i]) * s);
    }
  }
  return true;
}

bool EngramStreamer::row_bf16(uint64_t ticket, size_t pos, size_t layer_slot, size_t col, uint16_t* out,
                              size_t dim, std::string* err) const {
  if (!p_ || !out || dim == 0) {
    if (err) *err = "EngramStreamer::row_bf16: not open / bad operands";
    return false;
  }
  if (ticket >= p_->tickets.size() || !p_->tickets[ticket].in_use) {
    if (err) *err = "EngramStreamer::row_bf16: stale ticket";
    return false;
  }
  const Impl::Ticket& tk = p_->tickets[ticket];
  const size_t nl = p_->tables->n_layers(), nc = p_->tables->n_hash_cols();
  if (pos >= tk.n_pos || layer_slot >= nl || col >= nc) {
    if (err) *err = "EngramStreamer::row_bf16: index out of range";
    return false;
  }
  const size_t rb = p_->sources[layer_slot].row_bytes;
  std::vector<uint8_t> row(rb);
  if (!assemble_row_at(ticket, (pos * nl + layer_slot) * nc + col, row.data(), row.size())) {
    if (err) *err = "EngramStreamer::row_bf16: assembly failed";
    return false;
  }
  if (!decode_row_bf16(row.data(), row.size(), out, dim, 32)) {
    if (err) *err = "EngramStreamer::row_bf16: malformed row geometry";
    return false;
  }
  return true;
}

bool EngramStreamer::ready(uint64_t ticket, std::string* err) {
  if (ticket >= p_->tickets.size() || !p_->tickets[ticket].in_use) {
    *err = "EngramStreamer::ready: stale ticket";
    return false;
  }
  Impl::Ticket& tk = p_->tickets[ticket];
  if (tk.complete) return true;
  ReapRec ud[128];
  for (;;) {
    size_t got = p_->backend->reap(ud, 128, false, err);
    for (size_t i = 0; i < got; ++i) p_->account(ud[i]);
    tk.done = p_->tickets[ticket].done;
    if (got < 128) break;
  }
  if (tk.done >= tk.n_reads) tk.complete = true;
  if (p_->stats.io_errors && err->empty()) {
    *err = "prefetch batch had " + std::to_string(p_->stats.io_errors) + " failed/short reads (" +
           strerror(-p_->stats.first_error) + ")";
    return false;
  }
  return tk.complete;
}

bool EngramStreamer::wait(uint64_t ticket, std::string* err) {
  if (ticket >= p_->tickets.size() || !p_->tickets[ticket].in_use) {
    *err = "EngramStreamer::wait: stale ticket";
    return false;
  }
  Impl::Ticket& tk = p_->tickets[ticket];
  if (tk.complete) return true;
  const double t0 = now_us();
  const uint64_t errors_before = p_->stats.io_errors;
  ReapRec ud[128];
  while (tk.done < tk.n_reads) {
    size_t got = p_->backend->reap(ud, 128, /*block=*/true, err);
    for (size_t i = 0; i < got; ++i) p_->account(ud[i]);
    tk.done = p_->tickets[ticket].done;
    if (got == 0 && !err->empty()) return false;
  }
  if (p_->stats.io_errors != errors_before) {
    *err = "prefetch batch had " + std::to_string(p_->stats.io_errors - errors_before) +
           " failed or short reads; first: " + strerror(-p_->stats.first_error);
    return false;
  }
  tk.complete = true;
  tk.t_wait = now_us() - t0;
  p_->stats.wait_us += tk.t_wait;
  p_->stats.last_wait_us = tk.t_wait;
  p_->stats.last_total_us = now_us() - tk.t0;
  p_->stats.total_us += p_->stats.last_total_us;
  return true;
}

bool EngramStreamer::fetch(const uint32_t* input_ids, size_t n_pos, size_t start_pos,
                           const uint8_t* token_mask, uint64_t* ticket, std::string* err) {
  if (!prefetch(input_ids, n_pos, start_pos, token_mask, ticket, err)) return false;
  return wait(*ticket, err);
}

bool EngramStreamer::row(uint64_t ticket, size_t pos, size_t layer_slot, size_t col,
                         const uint8_t** data, size_t* len, std::string* err) const {
  if (ticket >= p_->tickets.size() || !p_->tickets[ticket].in_use) {
    *err = "EngramStreamer::row: stale ticket";
    return false;
  }
  const Impl::Ticket& tk = p_->tickets[ticket];
  const size_t nl = p_->tables->n_layers(), nc = p_->tables->n_hash_cols();
  if (pos >= tk.n_pos || layer_slot >= nl || col >= nc) {
    *err = "EngramStreamer::row: index out of range";
    return false;
  }
  const uint32_t r = tk.row_read[(pos * nl + layer_slot) * nc + col];
  const Impl::ReadRef& ref = tk.reads[r];
  *data = static_cast<const uint8_t*>(p_->pool) + static_cast<size_t>(ref.slot) * p_->slot_bytes +
          ref.in_slot;
  *len = ref.payload_len;
  return true;
}

bool EngramStreamer::copy_rows(uint64_t ticket, size_t pos, size_t layer_slot, uint8_t* dst,
                               size_t dst_stride) const {
  const size_t nc = p_->tables->n_hash_cols();
  if (ticket >= p_->tickets.size() || !p_->tickets[ticket].in_use) return false;
  const size_t nl = p_->tables->n_layers();
  for (size_t c = 0; c < nc; ++c) {
    // [w19] always the full entry: assembled from both tensors when the source is a split tensor
    const size_t i = (pos * nl + layer_slot) * nc + c;
    const size_t rb = p_->sources[layer_slot].row_bytes;
    if (!assemble_row_at(ticket, i, dst + c * dst_stride, rb)) return false;
  }
  return true;
}

const uint32_t* EngramStreamer::batch_ids(uint64_t ticket) const {
  if (ticket >= p_->tickets.size() || !p_->tickets[ticket].in_use) return nullptr;
  return p_->tickets[ticket].ids.data();
}

void EngramStreamer::release(uint64_t ticket) {
  if (!p_ || ticket >= p_->tickets.size() || !p_->tickets[ticket].in_use) return;
  Impl::Ticket& tk = p_->tickets[ticket];
  if (!tk.complete) {
    std::string ignored;
    wait(ticket, &ignored);
  }
  for (auto& r : tk.reads) p_->free_slot(r.slot);
  tk.in_use = false;
  tk.complete = false;
  tk.reads.clear();
  tk.ops.clear();
  tk.ids.clear();
  tk.row_read.clear();
  tk.row_in_slot.clear();
  tk.row_scale_read.clear();
  tk.row_scale_in_slot.clear();
}

const StreamStats& EngramStreamer::stats() const { return p_->stats; }
void EngramStreamer::reset_stats() { p_->stats = StreamStats{}; }
const char* EngramStreamer::backend_name() const {
  return p_->backend ? p_->backend->name() : "(closed)";
}
size_t EngramStreamer::align() const { return p_->align; }
size_t EngramStreamer::scale_align() const { return p_->align_scale; }
size_t EngramStreamer::slot_bytes() const { return p_->slot_bytes; }
const std::string& EngramStreamer::last_error() const { return p_->last_error; }

// ------------------------------------------------------------------------------------ probe

ProbeResult probe(const std::string& path_for_odirect_test) {
  ProbeResult r;
  io_uring_params p;
  memset(&p, 0, sizeof(p));
  int fd = static_cast<int>(syscall(__NR_io_uring_setup, 8, &p));
  if (fd < 0) {
    r.io_uring_error = errno_str(errno, "io_uring_setup");
  } else {
    r.io_uring_available = true;
    std::string dummy;
    Ring ring;
    if (!ring.init(8, false, &dummy)) r.io_uring_error = dummy;  // plain IORING_OP_READ only: nothing is registered
    ::close(fd);
  }
  if (!path_for_odirect_test.empty()) {
    for (size_t align : {4096u, 512u}) {
      int dfd = ::open(path_for_odirect_test.c_str(), O_RDONLY | O_DIRECT);
      if (dfd < 0) {
        r.odirect_error = errno_str(errno, "open(O_DIRECT)");
        continue;
      }
      void* b = nullptr;
      if (posix_memalign(&b, 4096, align) != 0) {
        ::close(dfd);
        continue;
      }
      errno = 0;
      ssize_t n = ::pread(dfd, b, align, 0);
      const int e = errno;
      ::free(b);
      ::close(dfd);
      if (n == static_cast<ssize_t>(align)) {
        r.odirect_align = align;
        break;
      }
      r.odirect_error = errno_str(e ? e : EINVAL, "pread(O_DIRECT)");
    }
  }
  return r;
}

const char* version_string() { return kVersion; }

}  // namespace vj
