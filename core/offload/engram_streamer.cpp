// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/engram_streamer.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::offload {

// One read-only shared window. Refcounted across handles so N handles on the same table fault the same
// physical pages; unmapped with the last handle. Guarded by g_mu (a mapping is process state, not
// handle state) - handles themselves are not thread safe, exactly like the file streams next to them.
struct StreamerMapping {
    const uint8_t* base = nullptr;
    uint64_t window = 0;
    uint64_t begin = 0;
    uint64_t dev = 0;
    uint64_t ino = 0;
    uint32_t refs = 0;
};

namespace {

constexpr uint64_t kMaxChunkHints = 4096;
constexpr uint64_t kAlignment = EngramStreamer::kPageBytes;

std::mutex g_mu;
std::list<StreamerMapping*> g_maps;
uint64_t g_created = 0;

uint64_t align_down(uint64_t v) { return v & ~(kAlignment - 1); }
uint64_t align_up(uint64_t v) { return (v + kAlignment - 1) & ~(kAlignment - 1); }

} // namespace

EngramStreamer::EngramStreamer(std::string path, uint64_t table_bytes, uint64_t row_bytes,
                               Options opt, uint64_t table_offset)
    : path_(std::move(path)), table_bytes_(table_bytes), row_bytes_(row_bytes), table_offset_(table_offset),
      opt_(opt) {
    if (!table_bytes_ || !row_bytes_ || table_bytes_ % row_bytes_) {
        error_ = "table geometry: table_bytes must be a positive multiple of row_bytes";
        return;
    }
    rows_ = table_bytes_ / row_bytes_;
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        error_ = "open failed: " + std::string(std::strerror(errno));
        return;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) < table_offset_ + table_bytes_) {
        ::close(fd);
        error_ = "table does not fit a regular file";
        return;
    }
    const uint64_t begin = align_down(table_offset_);
    const uint64_t window = align_up(table_offset_ - begin + table_bytes_);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (StreamerMapping* m : g_maps) {
            if (m->dev == static_cast<uint64_t>(st.st_dev) && m->ino == static_cast<uint64_t>(st.st_ino) &&
                m->begin == begin && m->window == window) {
                ++m->refs;
                map_ = m;
                break;
            }
        }
        if (!map_) {
            void* p = ::mmap(nullptr, static_cast<size_t>(window), PROT_READ, MAP_SHARED, fd,
                             static_cast<off_t>(begin));
            if (p != MAP_FAILED) {
                auto* m = new StreamerMapping;
                m->base = static_cast<const uint8_t*>(p);
                m->window = window;
                m->begin = begin;
                m->dev = static_cast<uint64_t>(st.st_dev);
                m->ino = static_cast<uint64_t>(st.st_ino);
                m->refs = 1;
                g_maps.push_back(m);
                ++g_created;
                map_ = m;
            }
        }
    }
    ::close(fd);
    if (!map_) {
        error_ = "mmap(MAP_SHARED, PROT_READ) failed: " + std::string(std::strerror(errno));
        return;
    }
    base_ = map_->base + (table_offset_ - begin);
}

EngramStreamer::~EngramStreamer() {
    if (!map_) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (--map_->refs == 0) {
        ::munmap(const_cast<uint8_t*>(map_->base), static_cast<size_t>(map_->window));
        g_maps.remove(map_);
        delete map_;
    }
    map_ = nullptr;
}

const uint8_t* EngramStreamer::row(uint64_t r) const {
    if (!base_ || r >= rows_) return nullptr;
    return base_ + r * row_bytes_;
}

void EngramStreamer::evict_oldest() {
    if (lru_.empty() || !map_) return;
    const ChunkHint h = lru_.front();
    lru_.erase(lru_.begin());
    resident_bytes_ -= std::min(resident_bytes_, h.bytes);
    const uint64_t start = align_down(h.offset);
    uint64_t end = align_up(h.offset + h.bytes);
    if (end > map_->window) end = map_->window;
    if (end > start)
        ::madvise(const_cast<uint8_t*>(map_->base) + start, static_cast<size_t>(end - start), MADV_DONTNEED);
    ++stats_.chunks_evicted;
}

void EngramStreamer::note_chunk(uint64_t offset, uint64_t bytes) {
    auto it = std::find_if(lru_.begin(), lru_.end(), [offset](const ChunkHint& h) { return h.offset == offset; });
    if (it != lru_.end()) {
        resident_bytes_ -= std::min(resident_bytes_, it->bytes);
        lru_.erase(it);
    }
    lru_.push_back(ChunkHint{offset, bytes});
    resident_bytes_ += bytes;
    while (!lru_.empty() &&
           ((opt_.window_bytes != 0 && resident_bytes_ > opt_.window_bytes) || lru_.size() > kMaxChunkHints))
        evict_oldest();
}

uint64_t EngramStreamer::prefetch_bytes(uint64_t offset, uint64_t length) {
    if (!base_ || !length || offset >= table_bytes_) return 0;
    const uint64_t end = (length < table_bytes_ - offset) ? offset + length : table_bytes_;
    const uint64_t chunk = opt_.chunk_bytes ? opt_.chunk_bytes : kPageBytes;
    uint64_t touched = 0;
    ++stats_.prefetch_calls;
    for (uint64_t pos = offset; pos < end; pos += chunk) {
        const uint64_t n = std::min(chunk, end - pos);
        if (opt_.readahead_hint) {
            const uint64_t a = align_down(pos);
            uint64_t b = align_up(pos + n);
            if (b > map_->window) b = map_->window;
            if (b > a && ::madvise(const_cast<uint8_t*>(map_->base) + a, static_cast<size_t>(b - a),
                                   MADV_WILLNEED) == 0)
                stats_.hint_bytes += b - a;
        }
        // One touch per page: the value is irrelevant, the fault is the work.
        volatile const uint8_t* p = base_ + pos;
        for (uint64_t k = 0; k < n; k += kPageBytes) checksum_ += p[k];
        ++stats_.chunks_touched;
        stats_.bytes_prefetched += n;
        touched += n;
        note_chunk(pos, n);
    }
    return touched;
}

uint64_t EngramStreamer::prefetch_rows(uint64_t first_row, uint64_t count) {
    if (!base_ || first_row >= rows_ || !count) return 0;
    const uint64_t rows_left = rows_ - first_row;
    const uint64_t n_rows = std::min(count, rows_left);
    return prefetch_bytes(first_row * row_bytes_, n_rows * row_bytes_);
}

uint64_t EngramStreamer::mapping_refs() const {
    std::lock_guard<std::mutex> lk(g_mu);
    return map_ ? map_->refs : 0;
}

uint64_t EngramStreamer::mappings_live() {
    std::lock_guard<std::mutex> lk(g_mu);
    return static_cast<uint64_t>(g_maps.size());
}

uint64_t EngramStreamer::mappings_created() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_created;
}

} // namespace vegajet::offload
