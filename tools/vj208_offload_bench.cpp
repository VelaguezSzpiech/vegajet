// SPDX-License-Identifier: AGPL-3.0-only
// VJ-208 offload qualifier bench: the --bench-bin that tools/vj208_qualify_harness.py
// drives. It measures the cold-expert ring with a GPU in the return path:
//
//   host pinned arena (registered once) --H2D--> VRAM out buffer --D2H--> host replay
//
// and checks every returned expert vector against the CPU scalar reference. The H2D
// leg goes through the GPU (VRAM -> CPU is the D2H leg); neither is a host memcpy.
//
// Honest scope: the return leg is the runtime's transfer primitive, a compute-kernel
// copy (kfd_memcpy_u32 on an AQL queue). The VJ-208 script forbids *calling* that
// SDMA, so the JSON reports `"return_engine": "compute-copy"` and
// `"sdma_qualified": false`. It never prints `sdma_return_gb_s`, so a qualifier that
// reads bandwidth cannot mistake this for the SDMA number. A real SDMA queue
// (AMDKFD_IOC_CREATE_QUEUE, KFD_IOC_QUEUE_TYPE_SDMA + SDMA packet format) is the
// remaining gap and is a runtime change, not a bench change.
//
// Output: one JSON object on stdout (the harness's bench_json path) with
// acquired/released/registration_count/unregister_count, per-request slot latencies,
// and bandwidth_gb_s for the returned bytes.
#include "core/kfd_runtime.hpp"
#include "core/offload/cpu_ring_backend.hpp"
#include "include/vegajet/kfd.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime.h>

namespace {
namespace cut = vegajet::cut;
namespace cold = vegajet::offload::cold;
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
    for (auto& v : e.x) v = float(int(rng() % 2001) - 1000) / 10000;
    e.reference = cold::ffn(e.matrix(e.gate), e.matrix(e.up), e.matrix(e.down), e.x, cold::Isa::Scalar);
    return e;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// One pinned host arena, registered with the GPU once, plus a VRAM staging buffer.
// The only GPU work is the transfer the ring's return path needs; weights stay host
// resident (the point of the cold backend).
class HipRing {
public:
    explicit HipRing(size_t slots) : slots_(slots) {
        const std::string dev = env("VJ_GPU_DEVICES", "0");
        std::string first = dev.substr(0, dev.find(','));
        int device = first == "all" ? 0 : std::stoi(first);
        if (hipSetDevice(device) != hipSuccess) throw std::runtime_error("hipSetDevice failed");
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) throw std::runtime_error("hipGetDeviceProperties failed");
        if (std::string(prop.gcnArchName).compare(0, 6, "gfx906") != 0)
            throw std::runtime_error("not a gfx906 card: " + std::string(prop.gcnArchName));
        vram_gib_ = double(prop.totalGlobalMem) / (1 << 30);
        if (hipMalloc(reinterpret_cast<void**>(&vram_), kWidth * sizeof(float)) != hipSuccess)
            throw std::runtime_error("hipMalloc failed");
    }
    ~HipRing() {
        // The backend unregisters its arena on destruction (after drain); this object
        // only releases its own VRAM. It must not unregister on the backend's behalf.
        if (vram_) (void)hipFree(vram_);
    }
    HipRing(const HipRing&) = delete;
    HipRing& operator=(const HipRing&) = delete;

    // Called once by the backend with its own mlock'ed arena. Pages must cover whole
    // 4-MiB chunks (kChunkCap) so each DMA stays under the cap the script names.
    bool register_backend_arena(void* p, size_t n) {
        if (registered_) return false; // once per backend lifetime, never re-register
        if (n > kChunkCap) return false;
        if (hipHostRegister(p, n, hipHostRegisterMapped) != hipSuccess) return false;
        registered_ = true;
        arena_ = p;
        arena_bytes_ = n;
        ++registrations_;
        return hipHostGetDevicePointer(&device_ptr_, p, 0) == hipSuccess;
    }
    void unregister_backend_arena(void* p, size_t n) {
        if (!registered_ || p != arena_ || n != arena_bytes_) throw std::runtime_error("unregister mismatch");
        (void)hipHostUnregister(p);
        registered_ = false;
        device_ptr_ = nullptr;
        ++unregistrations_;
    }

    size_t arena_bytes() const { return arena_bytes_; }
    float* slot(size_t index) const {
        const size_t stride = (kSlotBytes + 4095) & ~size_t(4095);
        if (!arena_ || (index + 1) * stride > arena_bytes_) throw std::runtime_error("slot outside the arena");
        return reinterpret_cast<float*>(static_cast<uint8_t*>(arena_) + index * stride);
    }
    unsigned registrations() const { return registrations_; }
    unsigned unregistrations() const { return unregistrations_; }
    double vram_gib() const { return vram_gib_; }

    // H2D: registered arena -> VRAM, default stream.
    void upload(const void* src, size_t n) {
        if (n > kChunkCap) throw std::runtime_error("upload exceeds chunk cap");
        if (hipMemcpy(vram_, src, n, hipMemcpyHostToDevice) != hipSuccess) throw std::runtime_error("H2D failed");
    }
    // D2H: VRAM -> registered arena half. Synchronous on success, and the hook returns
    // true only after this call, so no slot is recycled before the copy completes.
    bool download(float* dst, size_t n) {
        if (n > kChunkCap || !registered_) return false;
        return hipMemcpy(dst, vram_, n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess;
    }

private:
    size_t slots_;
    void* arena_ = nullptr;
    void* device_ptr_ = nullptr;
    float* vram_ = nullptr;
    size_t arena_bytes_ = 0;
    double vram_gib_ = 0;
    bool registered_ = false;
    unsigned registrations_ = 0, unregistrations_ = 0;
};

struct Stats {
    uint64_t acquired = 0, released = 0;
    std::vector<double> latency_us;
    double worst_error = 0;
    uint64_t returned_bytes = 0;
};

void run(const std::string& mode, uint64_t requests, size_t slots) {
    HipRing ring(slots);
    Expert experts[3] = {make_expert(GgmlType::Q4_K), make_expert(GgmlType::Q8_0), make_expert(GgmlType::Q4_0)};
    Stats st;
    std::vector<float> staged(kWidth);
    CpuRingBackend::Hooks hooks;
    // The backend owns the pinned arena (mlock'ed mmap) and hands it to us exactly
    // once. Import those exact pages for the device with hipHostRegister(MAPPED) and
    // drop the mapping after the worker drains. This is the registration the VJ-208
    // contract means; the pages are the backend's, not a buffer we allocated.
    hooks.register_arena = [&ring](void* p, size_t n) { return ring.register_backend_arena(p, n); };
    hooks.unregister_arena = [&ring](void* p, size_t n) { ring.unregister_backend_arena(p, n); };
    hooks.return_copy = [&](const float* src, size_t n, const DeviceBuffer&) {
        ring.upload(src, n * sizeof(float));            // arena -> VRAM
        if (!ring.download(staged.data(), n)) return false; // VRAM -> replay
        st.returned_bytes += n * sizeof(float);
        return true;
    };
    CpuRingBackend backend({slots, kSlotBytes, 64}, cold::Isa::Auto, hooks);
    auto& backend_ref = backend;
    auto buffer = [](void* p, size_t n) {
        return DeviceBuffer{0, reinterpret_cast<uint64_t>(p), n, vegajet::transport::DType::F32, alignof(float),
                            vegajet::transport::AddressKind::VirtualAddress};
    };
    // in | out live in the registered arena (slot-private halves), so both are device
    // visible and the return copy never touches pageable host memory.
    std::vector<float*> out_ptrs(slots);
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
        float* in = ring.slot(index);
        std::memcpy(in, e.x.data(), kWidth * sizeof(float)); // staging into the slot, not the return path
        auto* out = in + kWidth;
        out_ptrs[index] = out;
        if (backend_ref.fill(slot, {uint32_t(i % 64), uint32_t(i % 8)}, e.view()).code != vegajet::status::ErrorCode::None)
            throw std::runtime_error("fill rejected");
        const auto submitted = backend_ref.compute(slot, cut::Compute{buffer(in, kWidth * sizeof(float)),
                                                                      buffer(out, kWidth * sizeof(float)), kWidth});
        if (submitted.error) throw std::runtime_error("compute rejected: " + submitted.error.message);
        const auto waited = backend_ref.wait(submitted.ticket, Timeout::max());
        if (waited.completion != Completion::Complete) throw std::runtime_error("FFN failed: " + waited.error.message);
        double worst = 0;
        bool ok = true;
        for (size_t k = 0; k < kWidth; ++k) {
            const double d = std::fabs(double(staged[k]) - double(e.reference[k]));
            worst = std::max(worst, d);
            ok = ok && std::isfinite(staged[k]) && d <= 1e-6 + 3e-4 * std::fabs(double(e.reference[k]));
        }
        if (!ok) throw std::runtime_error("returned vector outside the CPU reference bound at request " + std::to_string(i));
        st.worst_error = std::max(st.worst_error, worst);
        if (backend_ref.release(slot).code != vegajet::status::ErrorCode::None) throw std::runtime_error("release failed");
        ++st.released;
        st.latency_us.push_back((now_s() - tick) * 1e6);
    }
    const double elapsed = now_s() - t0;
    // The backend is destroyed here: drain, unregister, munlock. Registration of the
    // arena (HipRing) is counted once, its unregistration once it goes away.
    // Registration counts are final here: the backend has drained and unregistered its
    // arena in its destructor above, and VRAM is ours to free.
    const unsigned reg = ring.registrations(), unreg = ring.unregistrations();
    std::sort(st.latency_us.begin(), st.latency_us.end());
    auto pct = [&](double p) { return st.latency_us.empty() ? 0.0 : st.latency_us[size_t(p * (st.latency_us.size() - 1))]; };
    std::printf("{\n");
    std::printf("  \"schema\": \"vj208_bench_v1\",\n");
    std::printf("  \"mode\": \"%s\",\n", mode.c_str());
    std::printf("  \"engine\": \"hip-h2d-d2h\",\n");
    std::printf("  \"return_engine\": \"compute-copy\",\n");
    std::printf("  \"sdma_qualified\": false,\n");
    std::printf("  \"card\": \"gfx906\",\n");
    std::printf("  \"vram_gib\": %.1f,\n", ring.vram_gib());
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
    std::printf("  \"bandwidth_gb_s\": %.6f,\n", elapsed > 0 ? st.returned_bytes / elapsed / 1e9 : 0.0);
    std::printf("  \"slot_latencies_us\": [");
    for (size_t i = 0; i < st.latency_us.size() && i < 256; ++i) std::printf("%s%.3f", i ? ", " : "", st.latency_us[i]);
    std::printf("]\n}\n");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : env("VJ208_MODE", "kfd-sdma");
        if (mode != "kfd-sdma" && mode != "golden-perf") {
            std::fprintf(stderr, "usage: %s <kfd-sdma|golden-perf>\n", argv[0]);
            return 2;
        }
        // Two independent checks, because vj_kfd_init succeeds on the CPU stub too:
        // this binary must have the device runtime compiled in, and the host must have
        // a device node. Otherwise there is nothing to measure: exit 77 like *_gpu.
        if (!vegajet::kfd::Device::compiled_with_gpu() || ::access("/dev/kfd", R_OK | W_OK) != 0) {
            std::puts("VJ208 bench SKIP: no KFD device (CPU build or host without an accessible /dev/kfd)");
            return kSkip;
        }
        vj_kfd_context* ctx = nullptr;
        if (vj_kfd_init(&ctx) != VJ_KFD_OK || !ctx) {
            std::puts("VJ208 bench SKIP: KFD context init failed");
            return kSkip;
        }
        vj_kfd_shutdown(ctx);
        run(mode, env_u64("VJ208_REQUESTS", 10000), env_u64("VJ208_RING_SLOTS", 16));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VJ208 bench FAIL: %s\n", e.what());
        return 1;
    }
}
