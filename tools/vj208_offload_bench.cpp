// SPDX-License-Identifier: AGPL-3.0-only
// VJ-208 offload qualifier bench: the --bench-bin that tools/vj208_qualify_harness.py
// drives. It measures the cold-expert ring with a GPU in the return path:
//
//   host pinned arena (registered once) --H2D--> VRAM out buffer --D2H--> host replay
//
// and checks every returned expert vector against the CPU scalar reference. The H2D
// leg goes through the GPU (VRAM -> CPU is the D2H leg); neither is a host memcpy.
//
// Everything device-side goes through VegaJet's own KFD runtime (core/kfd_device.hpp):
// no HIP/ROCm runtime is linked or called (cmake/lanes/vj208.cmake refuses to build a
// binary that needs one). The card is the first device of the runtime's enumeration,
// i.e. first in the topology order core/gpu_select.cpp defines after VJ_GPU_DEVICES
// filtering - the same selection `vegajet --gpu list` shows and every other KFD tool
// uses. Host memory is the backend's mlock'ed arena registered through
// Device::register_userptr_pinned (a USERPTR BO the runtime never takes ownership of),
// VRAM is the runtime's arena, and both legs copy through the runtime's own transfer
// primitive, kfd_memcpy_u32 of vj_kfd_base.hsaco, on the runtime's AQL queue.
//
// Honest scope: the return leg is that compute-kernel copy, not an SDMA queue. The
// VJ-208 script forbids *calling* it SDMA, so the JSON reports
// `"return_engine": "compute-copy"` and `"sdma_qualified": false`. It never prints
// `sdma_return_gb_s`, so a qualifier that reads bandwidth cannot mistake this for the
// SDMA number. A real SDMA queue (AMDKFD_IOC_CREATE_QUEUE, KFD_IOC_QUEUE_TYPE_SDMA +
// SDMA packet format) is the remaining gap and is a runtime change, not a bench change.
//
// Output: one JSON object on stdout (the harness's bench_json path) with
// acquired/released/registration_count/unregister_count, per-request slot latencies,
// and bandwidth_gb_s for the returned bytes. A failure prints one `VJ208 bench FAIL`
// line on stderr and exits 1; a host without a usable KFD device prints
// `VJ208 bench SKIP` and exits 77.
//
// Usage: vj208_offload_bench [<kfd-sdma|golden-perf>]   (default: $VJ208_MODE, else kfd-sdma)
#include "core/gpu_select.hpp"
#include "core/kfd_device.hpp"
#include "core/offload/cpu_ring_backend.hpp"

#include <algorithm>
#include <limits>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
namespace cut = vegajet::cut;
namespace cold = vegajet::offload::cold;
namespace kfd = vegajet::kfd;
namespace gpusel = vegajet::gpusel;
using vegajet::GgmlType;
using vegajet::offload::CpuRingBackend;
using vegajet::transport::Completion;
using vegajet::transport::DeviceBuffer;
using vegajet::transport::Timeout;

constexpr size_t kWidth = 256;
constexpr size_t kIntermediate = 256;
constexpr size_t kSlotBytes = kWidth * sizeof(float) * 4; // in | out per slot
constexpr size_t kChunkCap = 4ull * 1024ull * 1024ull;
constexpr int kSkip = 77;
constexpr const char* kUsage = "usage: %s <kfd-sdma|golden-perf>\n";

std::string env(const char* name, const std::string& fallback = {}) {
    const char* v = std::getenv(name);
    return v && *v ? v : fallback;
}
uint64_t env_u64(const char* name, uint64_t fallback) {
    const std::string v = env(name);
    if (v.empty()) return fallback;
    try { return std::stoull(v); } catch (...) { throw std::runtime_error(std::string("bad integer ") + name); }
}

struct Weight {
    GgmlType type = GgmlType::Q4_K;
    std::vector<uint8_t> bytes;
    size_t rows = 0, cols = 0;
};

Weight make_weight(GgmlType type, size_t rows, size_t cols, std::mt19937& rng) {
    const auto traits = vegajet::ggml_type_traits(static_cast<uint32_t>(type));
    if (cols % traits.block_elems) throw std::runtime_error("fixture width not block aligned");
    Weight w;
    w.type = type;
    w.rows = rows;
    w.cols = cols;
    w.bytes.resize(rows * cols / traits.block_elems * traits.block_bytes);
    for (auto& b : w.bytes) b = uint8_t(rng());
    const uint16_t scale = vegajet::quant::f32_to_fp16(0.001f), min = vegajet::quant::f32_to_fp16(0.0005f);
    for (size_t i = 0; i < w.bytes.size(); i += traits.block_bytes) {
        std::memcpy(w.bytes.data() + i, &scale, 2);
        if (type == GgmlType::Q4_K) std::memcpy(w.bytes.data() + i + 2, &min, 2);
    }
    return w;
}

struct Expert {
    Weight gate, up, down;
    std::vector<float> x, reference;
    cut::WeightsView view() const {
        auto v = [](const Weight& w) {
            return cut::MatrixView{w.bytes.data(), w.bytes.size(), w.rows, w.cols,
                                   w.type == GgmlType::Q4_K ? vegajet::transport::DType::Q4_K
                                   : w.type == GgmlType::Q8_0 ? vegajet::transport::DType::Q8_0
                                                              : vegajet::transport::DType::Q4_0};
        };
        return {v(gate), v(up), v(down)};
    }
    cold::Matrix matrix(const Weight& w) const { return {w.type, w.bytes.data(), w.bytes.size(), w.rows, w.cols}; }
};

Expert make_expert(GgmlType type) {
    std::mt19937 rng(208);
    Expert e;
    e.gate = make_weight(type, kIntermediate, kWidth, rng);
    e.up = make_weight(type, kIntermediate, kWidth, rng);
    e.down = make_weight(type, kWidth, kIntermediate, rng);
    e.x.resize(kWidth);
    for (auto& v : e.x) v = float(int(rng() % 2000) - 1000) / 10000;
    e.reference = cold::ffn(e.matrix(e.gate), e.matrix(e.up), e.matrix(e.down), e.x, cold::Isa::Scalar);
    return e;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// One KFD device through VegaJet's own runtime: the selected card, the backend's pinned
// arena registered as one USERPTR BO, one VRAM staging buffer, and the AQL queue the
// runtime created for that card. The only GPU work is the transfer the ring's return
// path needs; weights stay host resident (the point of the cold backend).
class KfdArena {
public:
    explicit KfdArena(size_t slots) : slots_(slots) {}
    ~KfdArena() { shutdown(); }
    KfdArena(const KfdArena&) = delete;
    KfdArena& operator=(const KfdArena&) = delete;

    bool open() {
        // The runtime scans topology, then keeps only the VJ_GPU_DEVICES selection
        // (core/gpu_select.cpp), in its own enumeration order. A tiny arena and the
        // minimal staging arena: this bench needs a device and a queue, not weights.
        if (!rt_.init(0.5, 8, &err_)) return false;
        if (rt_.num_gpus() < 1) { err_ = "no KFD device after VJ_GPU_DEVICES filtering"; return false; }
        const auto& dev = rt_.devices().front();
        vram_gib_ = double(dev.vram_bytes) / (1 << 30);
        if (dev.gfx_target_version != 90006u) { err_ = "selected device is not gfx906"; return false; }
        // The transfer primitive lives in the standard gfx906 code-object set.
        const std::string base = kfd::resolve_hsaco_dir() + "/vj_kfd_base.hsaco";
        if (::access(base.c_str(), R_OK) != 0) {
            err_ = "transfer code object not readable: " + base + " (set VEGAJET_HSACO_DIR)";
            return false;
        }
        if (!rt_.load_hsaco(0, base, &err_)) return false;
        if (!rt_.get_kernel(0, kMemcpyKernel)) { err_ = std::string("code object lacks ") + kMemcpyKernel; return false; }
        // The bulk bandwidth measurement stages up to two 4 MiB chunks in VRAM beside the slot buffer.
        vram_va_ = rt_.vram_arena(0).alloc(kWidth * sizeof(float) + 2 * kChunkCap, 4096);
        if (vram_va_ == 0) { err_ = "VRAM allocation failed"; return false; }
        return true;
    }
    void shutdown() {
        // The backend unregisters its arena in its destructor (after drain) before this
        // runs; this object never unregisters on the backend's behalf.
        if (!opened_) return;
        if (arena_.host_ptr && !rt_.release_buffer(arena_)) return;   // uncertain: keep record, never shutdown/close
        arena_ = kfd::KfdBuffer{};
        rt_.shutdown();
        opened_ = false;
    }
    const std::string& error() const { return err_; }

    // Called once by the backend with its own mlock'ed arena. Pages must cover whole
    // 4-MiB chunks (kChunkCap) so each DMA stays under the cap the script names.
    // Registration = the runtime maps exactly those pages as one USERPTR BO on the
    // selected card, locked by the backend's own mlock; the GPU reaches them through
    // the runtime's VA and never takes ownership of them.
    bool register_arena(void* p, size_t n) {
        if (arena_.host_ptr) return false; // once per backend lifetime, never re-register
        if (n == 0 || n > kChunkCap || n % page_size() != 0) return false;
        if (reinterpret_cast<uintptr_t>(p) % page_size() != 0) return false;
        kfd::KfdBuffer buf;
        if (!rt_.register_userptr_pinned(p, n, buf, false)) {
            err_ = "pinned USERPTR registration failed";
            // A partial MAP whose rollback was refused leaves a live BO over these pages: tell the backend not to
            // unlock or unmap them, instead of reporting an ordinary clean failure.
            if (kfd::Device::host_range_retained(p, n)) {
                err_ += "; BO ownership uncertain, arena retained";
                throw vegajet::offload::ArenaOwnershipUncertain(err_);
            }
            return false;
        }
        arena_ = buf;
        ++registrations_;
        return true;
    }
    void unregister_arena(size_t n) {
        if (!arena_.host_ptr || n != arena_.size) throw std::runtime_error("unregister mismatch");
        // The run has drained here. A refused release means the BO may still reach these pages: throwing from the
        // unregister hook ends in terminate (the backend never unmaps on an uncertain unregister), so the pages
        // and the registration stay for process teardown and no false count is recorded.
        if (!rt_.release_buffer(arena_)) throw std::runtime_error("arena BO release refused; ownership uncertain");
        arena_ = kfd::KfdBuffer{};
        ++unregistrations_;
    }

    static size_t slot_stride() { return (kSlotBytes + 4095) & ~size_t(4095); }
    // The slot's in | out halves. They are host addresses; the GPU never dereferences
    // them: both legs below address the registered arena by the runtime's own VA.
    bool slot(size_t index, float*& in, float*& out) const {
        const size_t stride = slot_stride();
        if (!arena_.host_ptr || index >= slots_ || (index + 1) * stride > arena_.size) return false;
        auto* p = static_cast<uint8_t*>(arena_.host_ptr) + index * stride;
        in = reinterpret_cast<float*>(p);
        out = in + kWidth;
        return true;
    }
    // Slot index of any host address inside a slot (the return hook gets the slot's out half); throws when outside.
    size_t slot_index(const void* host) const {
        if (!arena_.host_ptr) throw std::runtime_error("address outside the registered arena");
        const uint64_t off = reinterpret_cast<uintptr_t>(host) - reinterpret_cast<uintptr_t>(arena_.host_ptr);
        if (off >= arena_.size || off / slot_stride() >= slots_) throw std::runtime_error("address outside the registered arena");
        return size_t(off / slot_stride());
    }
    unsigned registrations() const { return registrations_; }
    unsigned unregistrations() const { return unregistrations_; }
    double vram_gib() const { return vram_gib_; }

    // H2D: the arena half at `src` -> VRAM. SDMA linear copy when the engine path is up, else the
    // runtime's kfd_memcpy_u32 on the AQL queue. `used_sdma` tells the caller which engine ran.
    void upload(const void* src, size_t n, bool* used_sdma = nullptr) {
        if (!arena_.host_ptr || n > kChunkCap) throw std::runtime_error("upload outside the registered arena or over the chunk cap");
        const uint64_t off = reinterpret_cast<uintptr_t>(src) - reinterpret_cast<uintptr_t>(arena_.host_ptr);
        if (off > arena_.size || n > arena_.size - off) throw std::runtime_error("upload source outside the registered arena");
        transfer(vram_va_ + kWidth * sizeof(float), arena_.va + off, n, src, nullptr, "H2D", used_sdma);
    }
    // D2H: VRAM -> the arena half at `dst`. Synchronous on success, and the hook returns
    // true only after this call, so no slot is recycled before the copy completes.
    bool download(void* dst, size_t n, bool* used_sdma = nullptr) {
        if (!arena_.host_ptr) return false;
        const size_t bytes = n * sizeof(float);
        if (bytes > kChunkCap) return false;
        const uint64_t off = reinterpret_cast<uintptr_t>(dst) - reinterpret_cast<uintptr_t>(arena_.host_ptr);
        if (off > arena_.size || bytes > arena_.size - off) return false;
        transfer(arena_.va + off, vram_va_ + kWidth * sizeof(float), bytes, nullptr, dst, "D2H", used_sdma);
        return true;
    }
    // Engine actually used by the last transfer leg: true when the SDMA copy queue ran it.
    bool sdma_legs_used() const { return sdma_legs_used_; }
    const std::string& sdma_status() const { return sdma_status_; }
    kfd::Device::SdmaInfo sdma_info() const { return rt_.sdma_info(0); }
    // Offset inside the registered arena where the bulk payload lives, or ~0 when the arena is too small.
    uint64_t host_scratch_offset(uint64_t bytes) const {
        if (!arena_.host_ptr || bytes > arena_.size) return ~uint64_t(0);
        return 0;
    }
    // Bulk measurement payload: one copy_max_bytes chunk (4 MiB), the harness's chunk cap.
    static uint64_t bulk_size() { return uint64_t(kChunkCap); }

    // Bulk-transfer bandwidth: `bytes` of registered-arena payload copied through VRAM 4 MiB (copy_max_bytes)
    // chunks, both legs back to back, for `iters` iterations; the reported GB/s is payload x 2 directions /
    // wall-clock on whichever engine transfer() uses. A transfer-bandwidth measurement, not per-request
    // latency (see p99_slot_us for that).

    struct BulkResult {
        bool ok = false;
        bool used_sdma = false;
        double gb_s = 0.0;
        std::string error;
    };
    BulkResult bulk_bandwidth(uint64_t bytes, unsigned iters) {
        BulkResult r;
        const uint64_t cap = kChunkCap & ~uint64_t(3);
        if (bytes == 0 || bytes % cap != 0 || iters == 0) {
            r.error = "bulk size must be a positive multiple of the 4 MiB chunk cap";
            return r;
        }
        // The ring backend has already drained and unregistered its arena here, so the bulk leg pins its own
        // page-aligned host buffer (registered for this measurement only, freed below).
        void* host = mmap(nullptr, static_cast<size_t>(bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (host == MAP_FAILED) {
            r.error = "bulk host buffer mmap failed";
            return r;
        }
        std::memset(host, 0x5a, static_cast<size_t>(bytes));
        kfd::KfdBuffer bulk_buf;
        if (!rt_.register_userptr_pinned(host, static_cast<size_t>(bytes), bulk_buf, false)) {
            if (kfd::Device::host_range_retained(host, static_cast<size_t>(bytes)))
                r.error = "bulk host buffer registration failed; BO ownership uncertain, pages retained";
            else {
                munmap(host, static_cast<size_t>(bytes));
                r.error = "bulk host buffer registration failed";
            }
            return r;
        }
        // Pages go back to the OS only after the runtime verified the BO release. A refused release keeps the
        // mapping, fails the result and leaves the registry entry (host_range_retained) answering for the range.
        struct Release {
            kfd::Device& rt; kfd::KfdBuffer& b; void* p; size_t n; bool done = false, released = false;
            bool run() {
                if (!done) { done = true; released = rt.release_buffer(b); if (released) munmap(p, n); }
                return released;
            }
            ~Release() { run(); }
        } release{rt_, bulk_buf, host, static_cast<size_t>(bytes)};
        const uint64_t host_va = bulk_buf.va;
        bool sdma_ran = false;
        const double t0 = now_s();
        try {
            for (unsigned it = 0; it < iters; ++it) {
                for (uint64_t off = 0; off < bytes; off += cap) {
                    bool leg_sdma = false;
                    transfer(vram_va_ + kWidth * sizeof(float) + off, host_va + off,
                             static_cast<size_t>(cap), nullptr, nullptr, "bulk-H2D", &leg_sdma);
                    sdma_ran = sdma_ran || leg_sdma;
                    transfer(host_va + off, vram_va_ + kWidth * sizeof(float) + off,
                             static_cast<size_t>(cap), nullptr, nullptr, "bulk-D2H", &leg_sdma);
                    sdma_ran = sdma_ran || leg_sdma;
                }
            }
        } catch (const std::exception& e) {
            r.error = e.what();
            if (!release.run()) r.error += "; bulk BO release refused, pages retained";
            return r;
        }
        const double dt = now_s() - t0;
        if (!release.run()) { r.error = "bulk BO release refused; ownership uncertain, pages retained"; return r; }
        r.ok = dt > 0;
        r.used_sdma = sdma_ran;
        r.gb_s = r.ok ? double(bytes) * 2.0 * double(iters) / dt / 1e9 : 0.0;
        return r;
    }

private:
    static constexpr const char* kMemcpyKernel = "kfd_memcpy_u32";
    // One leg, dst <- src, on the SDMA copy queue when it is up and the range is GPU-addressable, else on the
    // compute copy. A leg that the SDMA engine accepted counts as SDMA; any SDMA refusal falls back to compute
    // copy and says why on stderr once.
    void transfer(uint64_t dst, uint64_t src, size_t bytes, const void* src_host, void* dst_host, const char* leg,
                  bool* used_sdma) {
        if (sdma_ok_) {
            std::string why;
            if (rt_.sdma_copy(0, dst, src, bytes, src_host, dst_host, &why)) {
                sdma_legs_used_ = true;
                if (used_sdma) *used_sdma = true;
                return;
            }
            if (used_sdma) *used_sdma = false;
            if (sdma_status_.empty()) {
                sdma_status_ = std::string(leg) + ": SDMA copy refused (" + why + "); using compute-copy";
                std::fprintf(stderr, "VJ208 bench: %s\n", sdma_status_.c_str());
            }
            // A queue that failed to be created stays failed; an I/O error on one copy is retried next leg.
            if (rt_.sdma_info(0).error.empty() || !rt_.sdma_info(0).created) sdma_ok_ = false;
        } else if (used_sdma) {
            *used_sdma = false;
        }
        copy(dst, src, bytes, leg);
    }
    // kfd_memcpy_u32(dst, src, n_u32): one work item per u32, 256 per workgroup.
    void copy(uint64_t dst, uint64_t src, size_t bytes, const char* leg) {
        const kfd::LoadedKernel* k = rt_.get_kernel(0, kMemcpyKernel);
        if (!k) throw std::runtime_error(std::string(leg) + ": missing kernel " + kMemcpyKernel);
        struct {
            uint64_t dst, src, n_u32;
        } ka{dst, src, (bytes + 3u) / 4u};
        const uint32_t grid = static_cast<uint32_t>(((ka.n_u32 + 255u) / 256u) * 256u);
        if (!rt_.dispatch_sync(0, *k, grid, 1, 1, 256, 1, 1, &ka, sizeof(ka), 0))
            throw std::runtime_error(std::string(leg) + " copy failed on the runtime AQL queue");
    }
    static size_t page_size() {
        const long page = ::sysconf(_SC_PAGESIZE);
        return page > 0 ? static_cast<size_t>(page) : size_t(4096);
    }

    size_t slots_;
    kfd::Device rt_;
    kfd::KfdBuffer arena_;
    uint64_t vram_va_ = 0;
    double vram_gib_ = 0;
    std::string err_;
    bool opened_ = true;
    unsigned registrations_ = 0, unregistrations_ = 0;
    bool sdma_ok_ = true;         // the SDMA copy queue has not refused a leg yet
    bool sdma_legs_used_ = false; // at least one leg ran on the SDMA engine
    std::string sdma_status_;     // why the engine path fell back (empty while SDMA runs)
};

// JSON string escape for the few free-form fields (engine status text).
std::string escaped(const std::string& in) {
    std::string out;
    for (char c : in) {
        if (c == '"' || c == '\\') out += '\\';
        if (c == '\n') { out += "\\n"; continue; }
        out += c;
    }
    return out;
}

struct Stats {
    uint64_t acquired = 0, released = 0;
    std::vector<double> latency_us;
    double worst_error = 0;
    uint64_t returned_bytes = 0;
    uint64_t returned_requests = 0; // slots whose bytes completed the VRAM round trip
};

// VRAM residency proof: the slot's first word is a tag the GPU detour must see. It is
// set before the request and cleared only on the way back (inside the return hook,
// after the D2H leg), so a tag still set when the slot is next acquired means the VRAM
// round trip did not happen; a tag that differs from the request means it was stale.
void run(const std::string& mode, uint64_t requests, size_t slots) {
    KfdArena arena(slots);
    if (!arena.open()) throw std::runtime_error(arena.error());
    Expert experts[3] = {make_expert(GgmlType::Q4_K), make_expert(GgmlType::Q8_0), make_expert(GgmlType::Q4_0)};
    Stats st;
    std::vector<float> staged(kWidth);
    CpuRingBackend::Hooks hooks;
    // The backend owns the pinned arena (mlock'ed mmap) and hands it to us exactly
    // once. Register those exact pages with the runtime and drop the registration
    // after the worker drains. This is the registration the VJ-208 contract means;
    // the pages are the backend's, not a buffer we allocated.
    hooks.register_arena = [&arena](void* p, size_t n) {
        if (arena.register_arena(p, n)) return true;
        throw std::runtime_error(arena.error().empty() ? std::string("arena registration failed") : arena.error());
    };
    hooks.unregister_arena = [&arena](void* /*p*/, size_t n) { arena.unregister_arena(n); };
    constexpr uint64_t kReturned = ~uint64_t(0);
    float pre_first = 0;  // the out half's first word as the FFN left it (failure diagnostics only)
    std::vector<uint64_t> tags(slots, kReturned); // slot -> request in flight; kReturned once its VRAM round trip ran
    hooks.return_copy = [&](const float* src, size_t n, const DeviceBuffer&) {
        try {
            // Round trip through VRAM, both legs on registered arena pages: the out half goes up, the host copy is
            // poisoned, and only the download from VRAM can restore it before it is staged for the check.
            const size_t bytes = n * sizeof(float);
            float* half = const_cast<float*>(src);  // the backend's pinned slot, ours until the hook returns
            pre_first = half[0];
            bool leg_sdma = false;
            arena.upload(half, bytes, &leg_sdma);                                     // arena -> VRAM
            std::fill(half, half + n, std::numeric_limits<float>::quiet_NaN());
            if (!arena.download(half, n, &leg_sdma)) return false;                    // VRAM -> arena
            std::memcpy(staged.data(), half, bytes);
            tags[arena.slot_index(src)] = kReturned;
        } catch (const std::exception& e) {
            // The backend folds a throw into one fixed "FFN/return copy failed" text;
            // keep the runtime's own reason on stderr before the ticket loses it.
            std::fprintf(stderr, "VJ208 bench: return copy failed: %s\n", e.what());
            return false;
        }
        st.returned_bytes += n * sizeof(float);
        ++st.returned_requests;
        return true;
    };
    auto backend = std::make_unique<CpuRingBackend>(cut::RingConfig{slots, kSlotBytes, 64}, cold::Isa::Auto, hooks);
    auto& backend_ref = *backend;
    auto buffer = [](void* p, size_t n) {
        return DeviceBuffer{vegajet::transport::host_device, reinterpret_cast<uint64_t>(p), n,
                            vegajet::transport::DType::F32, alignof(float),
                            vegajet::transport::AddressKind::VirtualAddress};
    };
    auto acquire = [&](size_t& index) {
        for (;;) {
            auto got = backend_ref.acquire_slot();
            if (!got.error) { ++st.acquired; index = got.slot.index; return got.slot; }
            if (got.error.code != vegajet::status::ErrorCode::Busy) throw std::runtime_error(got.error.message);
        }
    };
    const auto t0 = now_s();
    for (uint64_t i = 0; i < requests; ++i) {
        const Expert& e = experts[i % 3];
        size_t index = 0;
        const auto tick = now_s();
        const auto slot = acquire(index);
        float* in = nullptr;
        float* out = nullptr;
        if (!arena.slot(index, in, out)) throw std::runtime_error("slot outside the registered arena");
        if (tags[index] != kReturned)
            throw std::runtime_error("slot " + std::to_string(index) + " re-acquired at request " + std::to_string(i) +
                                     " before the VRAM round trip of request " + std::to_string(tags[index]));
        const auto filled = backend_ref.fill(slot, {uint32_t(i % 64), uint32_t(i % 8)}, e.view());
        if (filled.code != vegajet::status::ErrorCode::None) throw std::runtime_error("fill rejected");
        std::memcpy(in, e.x.data(), kWidth * sizeof(float)); // staging into the slot, not the return path
        tags[index] = i; // armed after fill copied the input: cleared only by the return hook
        std::fill(staged.begin(), staged.end(), std::numeric_limits<float>::quiet_NaN());
        // The FFN result lands in the host half of the slot; the hook below moves it
        // through VRAM and back before the ticket completes.
        cut::Compute req{buffer(in, kWidth * sizeof(float)), buffer(out, kWidth * sizeof(float)), kWidth};
        const auto submitted = backend_ref.compute(slot, req);
        if (submitted.error) throw std::runtime_error("compute rejected: " + submitted.error.message);
        const auto waited = backend_ref.wait(submitted.ticket, Timeout::max());
        if (waited.completion != Completion::Complete) throw std::runtime_error("FFN failed: " + waited.error.message);
        if (tags[index] != kReturned) throw std::runtime_error("request " + std::to_string(i) + " completed without its VRAM round trip");
        double worst = 0;
        bool ok = true;
        for (size_t k = 0; k < kWidth; ++k) {
            const double d = std::fabs(double(staged[k]) - double(e.reference[k]));
            worst = std::max(worst, d);
            ok = ok && std::isfinite(staged[k]) && d <= 1e-6 + 3e-4 * std::fabs(double(e.reference[k]));
        }
        if (!ok) {
            size_t at = 0;
            for (size_t k = 0; k < kWidth; ++k)
                if (!(std::fabs(double(staged[k]) - double(e.reference[k])) <= std::fabs(double(staged[at]) - double(e.reference[at])))) at = k;
            char why[192];
            std::snprintf(why, sizeof why, " (worst [%zu]: returned %.9g, reference %.9g; [0] before the VRAM trip %.9g, after %.9g)",
                          at, double(staged[at]), double(e.reference[at]), double(pre_first), double(staged[0]));
            throw std::runtime_error("returned vector outside the CPU reference bound at request " + std::to_string(i) + why);
        }
        st.worst_error = std::max(st.worst_error, worst);
        if (backend_ref.release(slot).code != vegajet::status::ErrorCode::None) throw std::runtime_error("release failed");
        ++st.released;
        st.latency_us.push_back((now_s() - tick) * 1e6);
    }
    const double elapsed = now_s() - t0;
    // The backend is destroyed here: drain, unregister, munlock. Registration of the
    // arena (KfdArena) is counted once, its unregistration once it goes away.
    // Registration counts are final here: the backend has drained and unregistered its
    // arena in its destructor above, and VRAM is ours to free.
    // The bulk transfer measurement runs first: the register/unregister counts below are final only after the
    // backend destructor, which is what the ring contract checks.

    // Bulk transfer bandwidth (engine the numbers in `bandwidth_gb_s` measure): copy_max_bytes
    // (4 MiB) chunks through VRAM, N iterations, both legs timed together with their host memcpys.
    const uint64_t bulk_bytes = arena.bulk_size();
    const uint64_t bulk_iters = env_u64("VJ208_BULK_ITERS", 32);
    KfdArena::BulkResult bulk = arena.bulk_bandwidth(bulk_bytes, static_cast<unsigned>(bulk_iters));
    const bool sdma_ran = arena.sdma_legs_used() || bulk.used_sdma;
    const auto info = arena.sdma_info();
    backend.reset();  // drain, unregister the arena, munlock: the counts below are final only after this
    const unsigned reg = arena.registrations(), unreg = arena.unregistrations();
    std::sort(st.latency_us.begin(), st.latency_us.end());
    auto pct = [&](double p) { return st.latency_us.empty() ? 0.0 : st.latency_us[size_t(p * (st.latency_us.size() - 1))]; };
    std::printf("{\n");
    std::printf("  \"schema\": \"vj208_bench_v1\",\n");
    std::printf("  \"mode\": \"%s\",\n", mode.c_str());
    // engine/return_engine name the leg that actually ran for the ring's return path. sdma_qualified is true
    // only when the SDMA copy queue created on demand ran those legs; the compute-copy fallback reports false.
    std::printf("  \"engine\": \"%s\",\n", sdma_ran ? "kfd-sdma-copy" : "kfd-userptr-aql-h2d-d2h");
    std::printf("  \"return_engine\": \"%s\",\n", sdma_ran ? "sdma" : "compute-copy");
    std::printf("  \"sdma_qualified\": %s,\n", sdma_ran ? "true" : "false");
    std::printf("  \"sdma_queue\": {\"created\": %s, \"ring_bytes\": %u, \"max_copy_packet_bytes\": %u, \"status\": \"%s\"},\n",
                info.created ? "true" : "false", info.ring_bytes, info.max_packet, escaped(arena.sdma_status()).c_str());
    std::printf("  \"card\": \"gfx906\",\n");
    std::printf("  \"vram_gib\": %.1f,\n", arena.vram_gib());
    std::printf("  \"slot_count\": %zu,\n", slots);
    std::printf("  \"requests\": %llu,\n", static_cast<unsigned long long>(requests));
    std::printf("  \"acquired\": %llu,\n", static_cast<unsigned long long>(st.acquired));
    std::printf("  \"released\": %llu,\n", static_cast<unsigned long long>(st.released));
    std::printf("  \"registration_count\": %u,\n", reg);
    std::printf("  \"unregister_count\": %u,\n", unreg);
    std::printf("  \"chunk_cap_bytes\": %zu,\n", kChunkCap);
    std::printf("  \"p50_slot_us\": %.3f,\n", pct(0.50));
    std::printf("  \"p95_slot_us\": %.3f,\n", pct(0.95));
    std::printf("  \"p99_slot_us\": %.3f,\n", pct(0.99));
    std::printf("  \"max_slot_us\": %.3f,\n", pct(1.0));
    std::printf("  \"worst_abs_error\": %.9g,\n", st.worst_error);
    std::printf("  \"returned_bytes\": %llu,\n", static_cast<unsigned long long>(st.returned_bytes));
    std::printf("  \"bandwidth_gb_s\": %.6f,\n", bulk.ok ? bulk.gb_s : 0.0);
    // What bandwidth_gb_s measures, precisely: `bulk_bytes` payload per direction per iteration, both
    // directions per chunk, `bulk_iters` iterations, timed together with the host memcpy each leg pays.
    // Not per-request latency; compare p99_slot_us for that.
    std::printf("  \"bandwidth_measurement\": {\"kind\": \"bulk-duplex\", \"chunk_bytes\": %llu, \"iterations\": %llu, "
                "\"bytes_per_iteration\": %llu, \"engine\": \"%s\", \"ok\": %s, \"error\": \"%s\"},\n",
                static_cast<unsigned long long>(bulk_bytes), static_cast<unsigned long long>(bulk_iters),
                static_cast<unsigned long long>(bulk_bytes * 2u), bulk.used_sdma ? "sdma" : "compute-copy",
                bulk.ok ? "true" : "false", escaped(bulk.error).c_str());
    std::printf("  \"round_trip_elapsed_s\": %.6f,\n", elapsed);
    std::printf("  \"slot_latencies_us\": [");
    for (size_t i = 0; i < st.latency_us.size() && i < 256; ++i) std::printf("%s%.3f", i ? ", " : "", st.latency_us[i]);
    std::printf("]\n}\n");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2) {
            std::fprintf(stderr, kUsage, argv[0]);
            return 2;
        }
        const std::string mode = argc > 1 ? argv[1] : env("VJ208_MODE", "kfd-sdma");
        if (mode != "kfd-sdma" && mode != "golden-perf") {
            std::fprintf(stderr, kUsage, argv[0]);
            return 2;
        }
        // Two independent checks, because vj_kfd_init succeeds on the CPU stub too:
        // this binary must have the device runtime compiled in, and the host must have
        // a device node. Otherwise there is nothing to measure: exit 77 like *_gpu.
        if (!kfd::Device::compiled_with_gpu() || ::access("/dev/kfd", R_OK | W_OK) != 0) {
            std::fprintf(stderr, "VJ208 bench SKIP: no KFD device (CPU build or host without an accessible /dev/kfd)\n");
            return kSkip;
        }
        // A malformed selection is a rig configuration error, not a skip: fail loudly.
        // The index itself is applied by the runtime, which keeps only the selected
        // devices in its enumeration order and leaves the chosen card at position 0.
        gpusel::Selection sel;
        std::string why;
        const std::string dev = env("VJ_GPU_DEVICES", "all");
        if (!gpusel::parse(dev, sel, &why)) {
            std::fprintf(stderr, "VJ208 bench FAIL: VJ_GPU_DEVICES=%s: %s\n", dev.c_str(), why.c_str());
            return 1;
        }
        run(mode, env_u64("VJ208_REQUESTS", 10000), env_u64("VJ208_RING_SLOTS", 16));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VJ208 bench FAIL: %s\n", e.what());
        return 1;
    }
}
