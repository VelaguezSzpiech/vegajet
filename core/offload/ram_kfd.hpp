// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/kfd_device.hpp"
#include "ram_links.hpp"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sys/mman.h>

namespace vegajet::ram {
// Check between chunks, not just before the loader starts. No pageable fallback.
inline bool host_room(size_t bytes) {
    std::ifstream in("/proc/meminfo");
    std::string name, unit;
    uint64_t value, avail = 0, total = UINT64_MAX, free = 0;
    while (in >> name >> value >> unit) {
        if (name == "MemAvailable:") avail = value;
        if (name == "SwapTotal:") total = value;
        if (name == "SwapFree:") { free = value; break; }
    }
    constexpr size_t reserve = 10ull << 30;
    return total == free && avail * 1024 >= reserve && bytes <= avail * 1024 - reserve;
}

namespace startup {
inline bool admissible(size_t bytes,bool warm) {
    return bytes && bytes <= ((warm ? 34ull : 32ull)<<30);
}
template<class Device>
bool warmup(Device& dev, uint64_t src, const std::vector<Slot>& slots) {
    const size_t ranks=dev.devices().size();
    if (!src || !ranks) return false;
    std::vector<uintptr_t> dst(ranks);
    for (auto s:slots) {
        if (s.rank>=ranks || s.bytes<4 || !s.data || (uintptr_t(s.data)&3)) return false;
        if (s.safe_tokens==SIZE_MAX && !dst[s.rank]) dst[s.rank]=uintptr_t(s.data);
    }
    if (std::find(dst.begin(),dst.end(),0)!=dst.end()) return false;
    for (size_t r=0;r<ranks;r++) {
        if (dev.drain_requested()) return false;
        using namespace std::chrono;
        auto start=steady_clock::now();
        bool ok=dev.sdma_warmup_word(r,dst[r],src);
        auto us=duration_cast<microseconds>(steady_clock::now()-start).count();
        std::fprintf(stderr,"MEASURED RAM startup rank=%zu warmup_us=%lld %s\n",r,
                     static_cast<long long>(us),ok ? "ok" : "FAILED");
        if (!ok) return false;
    }
    return !dev.drain_requested();
}
} // namespace startup

// Register in bounded BOs. Like Strata low-RAM mode only cold weights have
// backing. Mapped on all ranks; no page of it can move.
class Registered {
    kfd::Device& dev;
    std::vector<kfd::KfdBuffer> chunks;
    size_t cursor = 0, used = 0;
    // MEASURED: movable pages (plain userptr) let page migration under disk load stop every queue of the
    // process, up to 1.2 s at a time, or 5 s until the SDMA fence limit. So the store is driver-owned GTT, which
    // never moves, up to the TTM page limit less 3 GiB for queues and code; the rest is userptr and must be locked.
    static size_t owned_chunks() {
        if (const char* e = std::getenv("VJ_RAM_OWNED_GIB")) return std::strtoul(e,nullptr,10);
        size_t pages = 0;
        if (FILE* f = std::fopen("/sys/module/ttm/parameters/pages_limit","r")) {
            if (std::fscanf(f,"%zu",&pages) != 1) pages = 0;
            std::fclose(f);
        }
        size_t gib = pages >> 18;
        return gib > 3 ? gib-3 : 0;
    }
    bool owned(size_t n, kfd::KfdBuffer& b) {
        if (!dev.alloc_queue_gtt(0,n,0u,b)) return false;
        std::vector<uint32_t> ids;
        for (auto& d : dev.devices()) ids.push_back(d.gpu_id);
        if (dev.map_to_gpus(b,ids)) return true;
        (void) dev.release_buffer(b);
        return false;
    }
    bool locked(size_t n, kfd::KfdBuffer& b) {
        void* p = mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (p == MAP_FAILED) return false;
        madvise(p,n,MADV_NOHUGEPAGE);
        if (mlock(p,n)) {
            std::fprintf(stderr,"RAM store: cannot lock %zu MiB (RLIMIT_MEMLOCK): refused, movable pages stop the cards\n",n>>20);
            munmap(p,n);
            return false;
        }
        std::memset(p,0,n);
        if (dev.register_userptr_pinned(p,n,b,true)) return true;
        if (!dev.host_range_retained(p,n)) munmap(p,n);
        return false;
    }
  public:
    explicit Registered(kfd::Device& d) : dev(d) {}
    Registered(const Registered&) = delete;
    ~Registered() { close(); }
    bool close() {
        bool ok = true;
        for (auto& b : chunks) {
            void* p = b.host_ptr;
            size_t n = b.size;
            bool borrowed = b.borrowed_host;  // GTT pages leave with their BO
            if (!dev.release_buffer(b)) ok = false;
            if (borrowed && !dev.host_range_retained(p,n) && munmap(p,n)) ok = false;
        }
        chunks.clear();
        cursor = used = 0;
        return ok;
    }
    // Allocate scratch slots BEFORE registering. When supplied, the first
    // word in one slot per rank is clobbered. No concurrent queue users.
    bool open(size_t bytes,const std::vector<Slot>& slots = {}) {
        constexpr size_t chunk = 1ull << 30;
        if (!chunks.empty() || !startup::admissible(bytes,!slots.empty()) || dev.devices().empty() || !host_room(bytes)) return false;
        chunks.reserve((bytes+chunk-1)/chunk);
        while (bytes) {
            size_t n = std::min(bytes,chunk);
            size_t rounded = (n+4095)&~size_t(4095);
            if (!host_room(rounded)) return false;
            kfd::KfdBuffer b{};
            if (!(chunks.size() < owned_chunks() ? owned(rounded,b) : locked(rounded,b))) return false;
            chunks.push_back(b);
            bytes -= n;
        }
        if (!slots.empty() && !startup::warmup(dev,chunks.front().va,slots)) return false;
        return host_room(0);
    }
    // Include end-of-chunk slack in the loader budget. No blob spans BOs.
    void* take(size_t n) {
        if (!n || n > (1ull<<30)) return nullptr;
        while (cursor < chunks.size()) {
            auto& b = chunks[cursor];
            if (n <= b.size-used) {
                auto* p = static_cast<char*>(b.host_ptr)+used;
                used += (n+255)&~size_t(255);
                return p;
            }
            ++cursor;
            used = 0;
        }
        return nullptr;
    }
    uint64_t va(const void* src, size_t n) const {
        for (auto& b : chunks) {
            uintptr_t offset = uintptr_t(src)-uintptr_t(b.host_ptr);
            if (offset < b.size && n <= b.size-offset) return b.va+offset;
        }
        return 0;
    }
};

// After loader uploads, before creating Links: initialize lazy runtime queues
// serially. No other user of Device SDMA until Links is destroyed. Device,
// arena and slot storage outlive Links; drain Cache before tearing down Links.
inline bool prepare_slots(kfd::Device& dev, const Registered& arena, const void* seed,
                          const std::vector<Slot>& slots) {
    auto src = arena.va(seed,4);
    if (!src || slots.empty()) return false;
    for (auto s : slots) {
        if (s.safe_tokens!=SIZE_MAX) continue;
        if (!s.data || s.bytes<4 || s.rank>=dev.devices().size() ||
            !dev.sdma_copy(s.rank,uintptr_t(s.data),src,4)) return false;
    }
    return true;
}
struct Sdma {
    kfd::Device& dev;
    const Registered& arena;
    bool operator()(Slot dst,const void* src,size_t bytes) const {
        auto va = arena.va(src,bytes);
        return va && !dev.drain_requested() && dev.sdma_copy(dst.rank,uintptr_t(dst.data),va,bytes);
    }
};
} // namespace vegajet::ram
