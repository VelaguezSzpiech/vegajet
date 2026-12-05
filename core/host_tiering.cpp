// SPDX-License-Identifier: AGPL-3.0-only
#include "core/host_tiering.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__linux__)
#include <poll.h>
#include <sys/syscall.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#include <linux/io_uring.h>
#define VJ_HAVE_IO_URING 1
#endif
#endif

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace vegajet::tier {

namespace {
inline uint64_t align_down_u64(uint64_t v, uint64_t a) { return v & ~(a - 1); }
inline uint64_t align_up_u64(uint64_t v, uint64_t a) { return align_down_u64(v + a - 1, a); }
}  // namespace

// -------------------------------------------------------------------------------------------- host mapping
bool map_host_table(const std::string& path, HostTable* out, std::string* err) {
    if (!out) {
        if (err) *err = "map_host_table: no output";
        return false;
    }
    *out = HostTable{};
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = std::string("open ") + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat sb {};
    if (::fstat(fd, &sb) != 0 || sb.st_size <= 0) {
        if (err) *err = std::string("fstat ") + path + ": " + (sb.st_size <= 0 ? "empty file" : std::strerror(errno));
        ::close(fd);
        return false;
    }
    const uint64_t bytes = static_cast<uint64_t>(sb.st_size);
    // Read-only, shared, and deliberately NOT mlock()ed: the host table is multi-GB, so pinning it would
    // exhaust RLIMIT_MEMLOCK and block reclaim. WindowAdvisor steers residency per layer instead.
    void* map = ::mmap(nullptr, static_cast<size_t>(bytes), PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        if (err) *err = std::string("mmap ") + path + ": " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    out->fd = fd;
    out->map = map;
    out->bytes = bytes;
    return true;
}

void unmap_host_table(HostTable* table) {
    if (!table) return;
    if (table->map && table->bytes) ::munmap(table->map, static_cast<size_t>(table->bytes));
    if (table->fd >= 0) ::close(table->fd);
    *table = HostTable{};
}

// ------------------------------------------------------------------------------------------ madvise window
const char* advice_name(Advice advice) {
    switch (advice) {
        case Advice::WillNeed: return "WILLNEED";
        case Advice::PageOut: return "PAGEOUT";
        case Advice::Cold: return "COLD";
        case Advice::DontNeed: return "DONTNEED";
    }
    return "unknown";
}

WindowAdvisor::WindowAdvisor(void* map, uint64_t map_bytes, const std::vector<LayerRange>& layers,
                             uint32_t window)
    : map_(map), map_bytes_(map_bytes), layers_(layers) {
    window_ = std::min(std::max<uint32_t>(1, window), kMaxWindow);
}

bool WindowAdvisor::advise(uint64_t offset, uint64_t bytes, int advice, uint64_t* aligned, int* err) const {
    if (!map_ || !bytes || offset >= map_bytes_) {
        if (err) *err = EINVAL;
        return false;
    }
    const uint64_t begin = align_down_u64(offset, kPageBytes);
    uint64_t end = align_up_u64(offset + bytes, kPageBytes);
    if (end > map_bytes_) end = map_bytes_;
    if (end <= begin) {
        if (err) *err = EINVAL;
        return false;
    }
    if (aligned) *aligned = end - begin;
    uint8_t* base = static_cast<uint8_t*>(map_);
    if (::madvise(base + begin, static_cast<size_t>(end - begin), advice) == 0) {
        if (err) *err = 0;
        return true;
    }
    if (err) *err = errno;
    return false;
}

void WindowAdvisor::before_layer(uint32_t layer) {
    if (!map_ || layer >= layers_.size()) return;
    const uint32_t last = static_cast<uint32_t>(std::min<uint64_t>(layers_.size(), uint64_t(layer) + window_));
    for (uint32_t j = layer; j < last; ++j) {
        int err = 0;
        uint64_t bytes = 0;
        const bool done = advise(layers_[j].offset, layers_[j].bytes, MADV_WILLNEED, &bytes, &err);
        log_.push_back(AdviceRecord{j, Advice::WillNeed, align_down_u64(layers_[j].offset, kPageBytes), bytes,
                                    done ? 0 : err});
        if (done) willneed_bytes_ += bytes;
    }
}

void WindowAdvisor::after_upload(uint32_t layer) {
    if (!map_ || layer >= layers_.size()) return;
    const uint64_t offset = align_down_u64(layers_[layer].offset, kPageBytes);
    const uint64_t bytes = layers_[layer].bytes;
    int err = 0;
    uint64_t advised = 0;
    Advice used = Advice::PageOut;
    if (!advise(offset, bytes, MADV_PAGEOUT, &advised, &err)) {
        // Kernels before 5.4 have no MADV_PAGEOUT and tmpfs has no pageout at all: both answer EINVAL.
        ++fallback_count_;
        used = Advice::Cold;
        const int pageout_err = err;
        if (!advise(offset, bytes, MADV_COLD, &advised, &err)) {
            used = Advice::DontNeed;
            if (!advise(offset, bytes, MADV_DONTNEED, &advised, &err)) err = pageout_err;
        }
    }
    const bool done = err == 0;
    log_.push_back(AdviceRecord{layer, used, offset, advised, done ? 0 : err});
    if (done) released_bytes_ += advised;
}

// ------------------------------------------------------------------------------------------ stream reader
#ifdef VJ_HAVE_IO_URING
struct StreamRing {
    int fd = -1;
    void* sq_ptr = MAP_FAILED;
    size_t sq_size = 0;
    void* cq_ptr = MAP_FAILED;
    size_t cq_size = 0;
    io_uring_sqe* sqes = nullptr;
    size_t sqes_size = 0;
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_array = nullptr;
    uint32_t sq_mask = 0, sq_entries = 0;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t cq_mask = 0, cq_entries = 0;
    io_uring_cqe* cqes = nullptr;
    ~StreamRing() {
        if (sqes) ::munmap(sqes, sqes_size);
        if (cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) ::munmap(cq_ptr, cq_size);
        if (sq_ptr != MAP_FAILED) ::munmap(sq_ptr, sq_size);
        if (fd >= 0) ::close(fd);
    }
};
#else
struct StreamRing {};
#endif

namespace {
#ifdef VJ_HAVE_IO_URING
template <class T> inline T load_acq(const T* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
template <class T> inline void store_rel(T* p, T v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
long uring_setup_syscall(unsigned entries, io_uring_params* p) { return syscall(__NR_io_uring_setup, entries, p); }
long uring_enter_syscall(int fd, unsigned submit, unsigned wait, unsigned flags) {
    return syscall(__NR_io_uring_enter, fd, submit, wait, flags, nullptr, 0);
}

bool setup_ring(StreamRing& r, unsigned entries, std::string* err) {
    io_uring_params p {};
    p.flags = IORING_SETUP_CLAMP | IORING_SETUP_CQSIZE;
    p.cq_entries = 2 * std::max<unsigned>(1, entries);
    r.fd = static_cast<int>(uring_setup_syscall(std::max<unsigned>(1, entries), &p));
    if (r.fd < 0) {
        if (err) *err = std::string("io_uring_setup: ") + std::strerror(errno);
        return false;
    }
    r.sq_size = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    r.cq_size = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single) r.sq_size = r.cq_size = std::max(r.sq_size, r.cq_size);
    r.sq_ptr = ::mmap(nullptr, r.sq_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r.fd, IORING_OFF_SQ_RING);
    if (r.sq_ptr == MAP_FAILED) {
        if (err) *err = std::string("mmap SQ ring: ") + std::strerror(errno);
        return false;
    }
    r.cq_ptr = single ? r.sq_ptr
                      : ::mmap(nullptr, r.cq_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r.fd,
                               IORING_OFF_CQ_RING);
    if (r.cq_ptr == MAP_FAILED) {
        if (err) *err = std::string("mmap CQ ring: ") + std::strerror(errno);
        return false;
    }
    r.sqes_size = p.sq_entries * sizeof(io_uring_sqe);
    void* sq = ::mmap(nullptr, r.sqes_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r.fd, IORING_OFF_SQES);
    if (sq == MAP_FAILED) {
        if (err) *err = std::string("mmap SQEs: ") + std::strerror(errno);
        return false;
    }
    r.sqes = static_cast<io_uring_sqe*>(sq);
    uint8_t* sb = static_cast<uint8_t*>(r.sq_ptr);
    uint8_t* cb = static_cast<uint8_t*>(r.cq_ptr);
    r.sq_head = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
    r.sq_tail = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
    r.sq_mask = *reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
    r.sq_entries = *reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_entries);
    r.sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
    r.cq_head = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
    r.cq_tail = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
    r.cq_mask = *reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
    r.cq_entries = *reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_entries);
    r.cqes = reinterpret_cast<io_uring_cqe*>(cb + p.cq_off.cqes);
    for (uint32_t i = 0; i < r.sq_entries; ++i) r.sq_array[i] = i;  // identity: SQE slot = ring index
    return true;
}
#endif
}  // namespace

StreamReader::StreamReader(const std::string& path, StreamReaderOptions opt) : path_(path), opt_(opt) {
    std::string err;
    if (!open_backend(&err)) backend_error_ = err;
}

StreamReader::~StreamReader() {
    ring_.reset();
    if (bounce_) std::free(bounce_);
    if (fd_ >= 0) ::close(fd_);
}

bool StreamReader::open_backend(std::string* err) {
    uint32_t chunk = opt_.chunk_bytes;
    chunk &= ~static_cast<uint32_t>(kPageBytes - 1);
    opt_.chunk_bytes = chunk ? chunk : static_cast<uint32_t>(kStreamChunkBytes);

    if (opt_.direct) {
        fd_ = ::open(path_.c_str(), O_RDONLY | O_DIRECT);
        if (fd_ < 0) {
            const int e = errno;
            direct_note_ = std::string("O_DIRECT open failed: ") + std::strerror(e) + " (buffered fd)";
            fd_ = ::open(path_.c_str(), O_RDONLY);
        } else {
            const int flags = ::fcntl(fd_, F_GETFL);
            direct_ = flags >= 0 && (flags & O_DIRECT) != 0;
            if (!direct_) direct_note_ = "O_DIRECT silently dropped by the filesystem (buffered fd)";
        }
    } else {
        fd_ = ::open(path_.c_str(), O_RDONLY);
    }
    if (fd_ < 0) {
        if (err) *err = std::string("open ") + path_ + ": " + std::strerror(errno);
        return false;
    }
    struct stat sb {};
    if (::fstat(fd_, &sb) != 0) {
        if (err) *err = std::string("fstat ") + path_ + ": " + std::strerror(errno);
        return false;
    }
    file_bytes_ = static_cast<uint64_t>(sb.st_size);
    bounce_ = std::aligned_alloc(static_cast<size_t>(kStreamChunkBytes), static_cast<size_t>(kStreamChunkBytes));
    if (!bounce_) {
        if (err) *err = "aligned_alloc of the 2 MiB bounce buffer failed";
        return false;
    }
#ifdef VJ_HAVE_IO_URING
    if (opt_.simulate_unavailable) {
        backend_error_ = std::string("io_uring_setup: ") + std::strerror(ENOSYS) + " (simulated)";
        return true;
    }
    auto r = std::make_unique<StreamRing>();
    std::string why;
    if (setup_ring(*r, 8, &why)) ring_ = std::move(r);
    else backend_error_ = why;
#else
    backend_error_ = "io_uring is not available on this platform";
#endif
    return true;
}

bool StreamReader::ok(std::string* why) const {
    if (why) *why = fd_ < 0 ? backend_error_ : std::string();
    return fd_ >= 0;
}

const char* StreamReader::backend_name() const {
    const bool uring = ring_ != nullptr;
    if (uring && direct_) return "io_uring+O_DIRECT";
    if (uring) return "io_uring";
    if (direct_) return "preadv+O_DIRECT";
    return "preadv";
}

void StreamReader::degrade(int err) {
    ring_.reset();
    backend_error_ = std::string("io_uring failed: ") + std::strerror(err) + " (degraded to preadv)";
}

int64_t StreamReader::read_chunk_preadv(uint64_t offset, uint32_t len, void* buf) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    uint64_t done = 0;
    while (done < len) {
        struct iovec v {};
        v.iov_base = p + done;
        v.iov_len = static_cast<size_t>(len - done);
        const ssize_t n = ::preadv(fd_, &v, 1, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) break;  // end of file
        done += static_cast<uint64_t>(n);
    }
    ++st_.preadv_chunks;
    return static_cast<int64_t>(done);
}

int64_t StreamReader::read_chunk_uring(uint64_t offset, uint32_t len, void* buf) {
#ifdef VJ_HAVE_IO_URING
    if (!ring_) return read_chunk_preadv(offset, len, buf);
    StreamRing& r = *ring_;
    const uint32_t tail = load_acq(r.sq_tail);
    if (tail - load_acq(r.sq_head) >= r.sq_entries) return read_chunk_preadv(offset, len, buf);
    io_uring_sqe* sqe = &r.sqes[r.sq_array[tail & r.sq_mask]];
    std::memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_READ;
    sqe->fd = fd_;
    sqe->off = offset;
    sqe->addr = reinterpret_cast<uint64_t>(buf);
    sqe->len = len;
    sqe->user_data = 1;
    store_rel(r.sq_tail, tail + 1);
    int64_t result = -1;
    int failed = 0, ferr = 0;
    if (uring_enter_syscall(r.fd, 1, 1, IORING_ENTER_GETEVENTS) < 0) {
        failed = 1;
        ferr = errno;
    }
    for (int spins = 0; spins < 2000 && !failed && result < 0; ++spins) {
        const uint32_t head = load_acq(r.cq_head);
        if (load_acq(r.cq_tail) != head) {
            const io_uring_cqe cqe = r.cqes[head & r.cq_mask];
            store_rel(r.cq_head, head + 1);
            if (cqe.res < 0) {
                failed = 1;
                ferr = -cqe.res;
            } else {
                result = cqe.res;
            }
            break;
        }
        struct pollfd pf {};
        pf.fd = r.fd;
        pf.events = POLLIN;
        ::poll(&pf, 1, 50);
    }
    if (!failed && result < 0) {
        failed = 1;
        ferr = ETIME;
    }
    if (failed) {
        const int64_t out = read_chunk_preadv(offset, len, buf);
        degrade(ferr);
        return out;
    }
    ++st_.uring_chunks;
    return result;
#else
    return read_chunk_preadv(offset, len, buf);
#endif
}

int64_t StreamReader::read_chunk(uint64_t offset, uint32_t len, void* buf) {
    return ring_ ? read_chunk_uring(offset, len, buf) : read_chunk_preadv(offset, len, buf);
}

bool StreamReader::read(uint64_t offset, uint64_t len, void* dst, std::string* err) {
    ++st_.range_calls;
    if (fd_ < 0) {
        if (err) *err = "StreamReader: not open";
        return false;
    }
    if (len == 0) return true;
    if (!dst) {
        if (err) *err = "StreamReader: null destination";
        return false;
    }
    if (reinterpret_cast<uintptr_t>(dst) % kStreamChunkBytes) {
        if (err) *err = "StreamReader: destination must be 2 MiB aligned";
        return false;
    }
    if (offset + len < offset || offset + len > file_bytes_) {
        if (err)
            *err = "StreamReader: range " + std::to_string(offset) + "+" + std::to_string(len) + " outside " +
                   std::to_string(file_bytes_) + " bytes";
        return false;
    }
    uint8_t* base = static_cast<uint8_t*>(dst);
    uint8_t* bounce = static_cast<uint8_t*>(bounce_);
    const uint64_t begin = align_down_u64(offset, kPageBytes);
    const uint64_t end = align_up_u64(offset + len, kPageBytes);
    for (uint64_t pos = begin; pos < end; pos += opt_.chunk_bytes) {
        const uint64_t sz = std::min<uint64_t>(opt_.chunk_bytes, end - pos);
        const uint64_t need_from = std::max(pos, offset);
        const uint64_t need_to = std::min(pos + sz, offset + len);
        const bool direct_into =
            pos >= offset && pos + sz <= offset + len && ((pos - offset) % kPageBytes) == 0;
        uint8_t* target = direct_into ? base + (pos - offset) : bounce;
        const int64_t n = read_chunk(pos, static_cast<uint32_t>(sz), target);
        ++st_.chunks;
        if (n < 0) {
            if (err)
                *err = "StreamReader: read at " + std::to_string(pos) + ": " + std::strerror(static_cast<int>(-n));
            return false;
        }
        if (static_cast<uint64_t>(n) < need_to - pos) {
            if (err)
                *err = "StreamReader: short read at " + std::to_string(pos) + " (" + std::to_string(n) + " of " +
                       std::to_string(need_to - pos) + " needed bytes)";
            return false;
        }
        if (direct_into) {
            ++st_.direct_chunks;
        } else {
            ++st_.bounce_chunks;
            std::memcpy(base + (need_from - offset), bounce + (need_from - pos),
                        static_cast<size_t>(need_to - need_from));
        }
        st_.bytes += need_to - need_from;
        if (static_cast<uint64_t>(n) < sz) break;  // end of file: the requested bytes are already covered
    }
    // Repack hygiene: a buffered (non-O_DIRECT) read leaves the weight bytes in the page cache, where a 20+ GB model
    // being repacked in parallel would push the host into reclaim. Every range is read once at attach, so drop it.
    if (!direct_) {
        ::posix_fadvise(fd_, static_cast<off_t>(begin), static_cast<off_t>(end - begin), POSIX_FADV_DONTNEED);
        ++st_.dropped_ranges;
    }
    return true;
}

// ----------------------------------------------------------------------------------------------- gpu links
std::vector<uint32_t> bulk_h2d_gpus(const std::vector<GpuLink>& gpus) {
    std::vector<uint32_t> wide;
    for (const auto& g : gpus)
        if (g.pcie_width >= 16) wide.push_back(g.index);
    if (!wide.empty()) return wide;
    // No x16 card at all: a model must still load, so every card joins the bulk copy.
    std::vector<uint32_t> all;
    all.reserve(gpus.size());
    for (const auto& g : gpus) all.push_back(g.index);
    return all;
}

// ---------------------------------------------------------------------------------------------- tier plan
TieringPlan plan_tiering(uint64_t total_weight_bytes, uint64_t vram_bytes_total, uint64_t host_ram_budget_bytes,
                         uint64_t hot_bytes, uint64_t layer_bytes) {
    TieringPlan p;
    p.model_bytes = total_weight_bytes;
    p.vram_bytes = vram_bytes_total;
    p.host_ram_budget_bytes = host_ram_budget_bytes;
    p.layer_bytes = layer_bytes ? layer_bytes : kDefaultLayerBytes;
    p.hot_bytes = std::min(hot_bytes, total_weight_bytes);
    if (total_weight_bytes <= vram_bytes_total) {
        p.fits_vram = true;
        p.fits_host_ram = true;
        p.vram_resident_bytes = total_weight_bytes;
        p.reason = "weights fit in vram; nothing is streamed from the host";
        return p;
    }
    p.vram_resident_bytes = std::min(std::max<uint64_t>(vram_bytes_total, p.hot_bytes), total_weight_bytes);
    p.host_resident_bytes = total_weight_bytes - p.vram_resident_bytes;
    if (p.host_resident_bytes == 0) {
        p.fits_vram = true;
        p.fits_host_ram = true;
        p.reason = "the vram hot set already covers every weight";
        return p;
    }
    p.fits_host_ram = p.host_resident_bytes <= host_ram_budget_bytes;
    const uint64_t stream_budget = std::min(p.host_resident_bytes, host_ram_budget_bytes);
    // Half the streamed bytes, bounded by the budget, is read-ahead; the other half is the mapped cache.
    const uint64_t readahead = stream_budget / 2;
    const uint64_t window = readahead / p.layer_bytes;
    p.window = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(window, kMaxWindow)));
    p.window_bytes = p.window * p.layer_bytes;
    std::string why = "model exceeds vram by " + std::to_string(total_weight_bytes - vram_bytes_total) +
                      " bytes; host tier streams " + std::to_string(p.host_resident_bytes) + " bytes";
    if (!p.fits_host_ram)
        why += ", " + std::to_string(p.host_resident_bytes - host_ram_budget_bytes) + " bytes over the host ram budget";
    p.reason = why;
    return p;
}

}  // namespace vegajet::tier
