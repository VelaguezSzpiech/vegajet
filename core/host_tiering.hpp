// SPDX-License-Identifier: AGPL-3.0-only
// Host weight tiering for models larger than the VRAM on the cards.
//
// The part of the weights that cannot sit in VRAM stays in ONE read-only, shared mapping of the weight
// file; the layers are walked in order and each layer's bytes are streamed into 2 MiB staging buffers
// just ahead of the layer that consumes it. Three pieces, all CPU-only (no device node, no queue):
//
//   map_host_table()  one PROT_READ / MAP_SHARED mapping of the file. Never mlock(): see below.
//   WindowAdvisor     per-layer MADV_WILLNEED of the W layers ahead and MADV_PAGEOUT of the layer just
//                     uploaded, so the resident set follows the walk instead of growing to the whole file.
//   StreamReader      reads [offset, offset + len) into caller 2 MiB-aligned staging buffers in 2 MiB
//                     chunks: io_uring first (through a second fd opened O_DIRECT when the filesystem
//                     allows it), preadv when io_uring is unavailable.
//
// The GPU side takes the bytes from the widest links only (bulk_h2d_gpus), and plan_tiering() decides how
// much stays host-resident and how far ahead the window reaches.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vegajet::tier {

constexpr uint64_t kPageBytes = 4096;
constexpr uint64_t kStreamChunkBytes = 2ull << 20;  // staging granularity and O_DIRECT-friendly alignment
constexpr uint32_t kMaxWindow = 32;
constexpr uint64_t kDefaultLayerBytes = 128ull << 20;  // used when a caller does not know the layer size

// ------------------------------------------------------------------------------------------- host mapping
struct HostTable {
    int fd = -1;
    void* map = nullptr;
    uint64_t bytes = 0;
};

// Opens the file read-only and maps it PROT_READ | MAP_SHARED (whole file).
// NEVER mlock() the result: a >96 GiB host table would pin the entire page cache against RLIMIT_MEMLOCK,
// block reclaim and turn the host tier into an OOM source. Residency is steered per layer by WindowAdvisor
// (WILLNEED ahead / PAGEOUT behind) instead, which degrades gracefully under memory pressure.
bool map_host_table(const std::string& path, HostTable* out, std::string* err = nullptr);
void unmap_host_table(HostTable* table);

// --------------------------------------------------------------------------------------- madvise window
enum class Advice : uint8_t { WillNeed = 0, PageOut = 1, Cold = 2, DontNeed = 3 };
const char* advice_name(Advice advice);

// A layer's byte range inside the mapping.
struct LayerRange {
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

// One madvise() call: the advice that succeeded for that layer, or the last one attempted with its errno.
struct AdviceRecord {
    uint32_t layer = 0;
    Advice advice = Advice::WillNeed;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    int err = 0;
};

// Walks the layer list of a mapped host table and keeps only a window of it resident.
//   before_layer(i): MADV_WILLNEED on layers i .. i + W - 1 (page aligned, clipped to the layer count).
//   after_upload(i): MADV_PAGEOUT on layer i. Kernels older than 5.4 (or a mapping with no pageout, e.g.
//                    tmpfs) answer EINVAL: fall back to MADV_COLD and then MADV_DONTNEED and record which
//                    advice was actually used. Every call is kept in log() for the tests.
class WindowAdvisor {
  public:
    WindowAdvisor(void* map, uint64_t map_bytes, const std::vector<LayerRange>& layers, uint32_t window);

    void before_layer(uint32_t layer);
    void after_upload(uint32_t layer);

    uint32_t window() const { return window_; }
    size_t layer_count() const { return layers_.size(); }
    const std::vector<AdviceRecord>& log() const { return log_; }
    uint64_t willneed_bytes() const { return willneed_bytes_; }
    uint64_t released_bytes() const { return released_bytes_; }
    uint32_t fallback_count() const { return fallback_count_; }

  private:
    bool advise(uint64_t offset, uint64_t bytes, int advice, uint64_t* aligned, int* err) const;

    void* map_ = nullptr;
    uint64_t map_bytes_ = 0;
    std::vector<LayerRange> layers_;
    uint32_t window_ = 1;
    std::vector<AdviceRecord> log_;
    uint64_t willneed_bytes_ = 0, released_bytes_ = 0;
    uint32_t fallback_count_ = 0;
};

// ----------------------------------------------------------------------------------------- stream reader
struct StreamReaderOptions {
    uint32_t chunk_bytes = static_cast<uint32_t>(kStreamChunkBytes);
    bool direct = true;                 // try a second fd opened O_DIRECT (buffered fd when it fails)
    bool simulate_unavailable = false;  // io_uring_setup fails with ENOSYS, like a locked-down kernel
};

struct StreamStats {
    uint64_t range_calls = 0;
    uint64_t bytes = 0;
    uint64_t chunks = 0;
    uint64_t direct_chunks = 0;  // read straight into the caller buffer
    uint64_t bounce_chunks = 0;  // read into the aligned bounce buffer, then copied out
    uint64_t uring_chunks = 0;
    uint64_t preadv_chunks = 0;
    uint64_t dropped_ranges = 0;  // buffered reads whose page-cache pages were dropped (POSIX_FADV_DONTNEED)
};

// Reads byte ranges of one file into caller-owned 2 MiB-aligned staging buffers, in 2 MiB chunks.
// backend_name() reports the pair actually in use: "io_uring+O_DIRECT", "io_uring", "preadv+O_DIRECT" or
// "preadv". A chunk that is not fully inside the requested range, or whose destination would not be page
// aligned (an unaligned offset), is read into an internal 2 MiB-aligned bounce buffer and copied out, so an
// unaligned head or tail is served by reading the aligned superset.
struct StreamRing;  // raw io_uring state, defined in host_tiering.cpp

class StreamReader {
  public:
    explicit StreamReader(const std::string& path, StreamReaderOptions opt = StreamReaderOptions());
    ~StreamReader();
    StreamReader(const StreamReader&) = delete;
    StreamReader& operator=(const StreamReader&) = delete;

    bool ok(std::string* why = nullptr) const;
    const char* backend_name() const;
    bool direct_io() const { return direct_; }
    const std::string& direct_note() const { return direct_note_; }
    const std::string& backend_error() const { return backend_error_; }
    uint64_t file_bytes() const { return file_bytes_; }
    int fd() const { return fd_; }
    const StreamStats& stats() const { return st_; }
    uint64_t bytes_read() const { return st_.bytes; }

    // Reads exactly len bytes (the range must exist) into dst, which must be 2 MiB aligned.
    bool read(uint64_t offset, uint64_t len, void* dst, std::string* err = nullptr);

  private:
    bool open_backend(std::string* err);
    void degrade(int err);
    int64_t read_chunk(uint64_t offset, uint32_t len, void* buf);
    int64_t read_chunk_preadv(uint64_t offset, uint32_t len, void* buf);
    int64_t read_chunk_uring(uint64_t offset, uint32_t len, void* buf);

    std::string path_;
    StreamReaderOptions opt_;
    int fd_ = -1;
    uint64_t file_bytes_ = 0;
    std::unique_ptr<StreamRing> ring_;
    void* bounce_ = nullptr;
    bool direct_ = false;
    std::string direct_note_;
    std::string backend_error_;
    StreamStats st_;
};

// --------------------------------------------------------------------------------------------- gpu links
struct GpuLink {
    uint32_t index = 0;
    uint32_t pcie_width = 0;  // negotiated link width, lanes
    std::string unique_id;
};

// Cards that carry bulk H2D traffic: width >= 16 (x16) only, x8 cards excluded. Empty input -> empty.
// When NO card is x16 the list is every index: a model must still load, and the copy then runs over the
// widest link that exists rather than failing the placement.
std::vector<uint32_t> bulk_h2d_gpus(const std::vector<GpuLink>& gpus);

// -------------------------------------------------------------------------------------------- tier plan
struct TieringPlan {
    uint64_t model_bytes = 0;
    uint64_t vram_bytes = 0;
    uint64_t hot_bytes = 0;            // bytes that must stay VRAM-resident (attention / dense core)
    uint64_t vram_resident_bytes = 0;
    uint64_t host_resident_bytes = 0;  // streamed from the host mapping, layer by layer
    uint64_t host_ram_budget_bytes = 0;
    uint64_t layer_bytes = 0;
    uint32_t window = 0;  // layers prefetched ahead (0 when nothing is streamed)
    uint64_t window_bytes = 0;
    bool fits_vram = false;
    bool fits_host_ram = false;
    std::string reason;
};

// Splits the weights between VRAM and the host tier and sizes the read-ahead window from the host-RAM
// budget: half of the streamed bytes (bounded by the budget) is read-ahead, the rest is the mapped cache.
// layer_bytes = 0 uses kDefaultLayerBytes. A model that fits VRAM streams nothing (window 0).
TieringPlan plan_tiering(uint64_t total_weight_bytes, uint64_t vram_bytes_total, uint64_t host_ram_budget_bytes,
                         uint64_t hot_bytes, uint64_t layer_bytes = 0);

}  // namespace vegajet::tier
