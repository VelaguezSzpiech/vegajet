// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only synthetic measurement. Counts requested C++ new bytes, not RSS,
// malloc metadata, mmap, stack or allocations bypassing operator new.
#include "core/quant_repacker.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {
struct alignas(std::max_align_t) Header { size_t bytes; };
std::atomic<size_t> live{0}, peak{0};
void* allocate(size_t n) {
    if (n > SIZE_MAX - sizeof(Header)) throw std::bad_alloc();
    auto* h = static_cast<Header*>(std::malloc(sizeof(Header) + n));
    if (!h) throw std::bad_alloc();
    h->bytes = n;
    const size_t now = live.fetch_add(n) + n;
    size_t old = peak.load();
    while (old < now && !peak.compare_exchange_weak(old, now)) {}
    return h + 1;
}
void release(void* p) noexcept {
    if (!p) return;
    auto* h = static_cast<Header*>(p) - 1;
    live.fetch_sub(h->bytes);
    std::free(h);
}
}
void* operator new(size_t n) { return allocate(n); }
void* operator new[](size_t n) { return allocate(n); }
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, size_t) noexcept { release(p); }
void operator delete[](void* p, size_t) noexcept { release(p); }

int main() {
    using namespace vegajet::quant;
    constexpr uint32_t rows = 128, cols = 1024;
    constexpr auto type = DiskQuantType::IQ3_XXS;
    const auto* info = DecoderRegistry::instance().find(type);
    VJ_CHECK(info && cols % info->block_elems == 0);
    const size_t bytes = size_t(rows) * (cols / info->block_elems) * info->block_bytes;
    std::vector<uint8_t> disk(bytes);
    for (size_t i = 0; i < bytes; ++i) disk[i] = uint8_t((i * 73 + i / 7 + 19) & 255);
    // Prime the registry, allocator and paths; the legacy signature is a wrapper
    // around the checked implementation at this revision, not an old binary.
    { auto p = repack_to_vj_iq(type, disk.data(), rows, cols); VJ_CHECK(unpack_vj_iq_to_disk(p) == disk); }
    std::array<long long, 9> old_ns{}, checked_ns{};
    size_t old_peak = 0, checked_peak = 0, roundtrip_peak = 0;
    for (size_t iteration = 0; iteration < old_ns.size(); ++iteration) {
        for (int step = 0; step < 2; ++step) {
            const bool checked = ((iteration + step) & 1) != 0;
            const size_t baseline = live.load();
            peak.store(baseline);
            PackedVjIq packed;
            const auto start = std::chrono::steady_clock::now();
            if (checked) {
                VJ_CHECK(repack_to_vj_iq_checked(type, disk.data(), disk.size(), rows, cols, packed));
            } else {
                packed = repack_to_vj_iq(type, disk.data(), rows, cols);
            }
            const auto end = std::chrono::steady_clock::now();
            const size_t load_peak = peak.load() - baseline;
            auto restored = unpack_vj_iq_to_disk(packed);
            const size_t rt_peak = peak.load() - baseline;
            VJ_CHECK(restored == disk);
            // Packed planes contain exactly the disk bytes; inverse holds a
            // second copy simultaneously. Schema temporaries may add overhead.
            VJ_CHECK(load_peak >= bytes);
            VJ_CHECK(rt_peak >= 2 * bytes);
            if (checked) { checked_ns[iteration] = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count(); checked_peak = std::max(checked_peak, load_peak); }
            else { old_ns[iteration] = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count(); old_peak = std::max(old_peak, load_peak); }
            roundtrip_peak = std::max(roundtrip_peak, rt_peak);
        }
    }
    std::sort(old_ns.begin(), old_ns.end()); std::sort(checked_ns.begin(), checked_ns.end());
    std::printf("IQ3_XXS synthetic rows=%u cols=%u disk=%zu samples=9 median_ns prior=%lld checked=%lld delta=%lld peak_new_bytes prior=%zu checked=%zu roundtrip=%zu (input excluded)\n", rows, cols, bytes, old_ns[4], checked_ns[4], checked_ns[4]-old_ns[4], old_peak, checked_peak, roundtrip_peak);
}
