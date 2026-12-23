// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/kfd_device.hpp"
#include <cinttypes>
#include <cstdio>
#include <memory>
#include <new>
#include <string>

namespace vegajet::kfd {

struct QueueSample {
    QueueSnapshot q;
    bool valid;

    void format(char (&out)[128]) const noexcept {
        if (!valid) {
            std::snprintf(out, sizeof out, "rptr=NA wptr=NA gap=NA sig=NA");
            return;
        }
        std::snprintf(out, sizeof out, "rptr=%" PRIu64 " wptr=%" PRIu64 " gap=%" PRIu64 " sig=%" PRId64,
                      q.rptr, q.wptr, q.wptr - q.rptr, q.sig);
    }
};

// Freeze the device-wide evidence at the wait site, not after returning to the VM.
// A group quarantine latches poison and can itself block on stderr.
template<class DeviceLike, class AfterCapture>
[[gnu::cold, gnu::noinline]] void report_queue_failure(const DeviceLike& dev, size_t n, size_t failed,
                                                       const char* phase, AfterCapture after_capture,
                                                       FILE* log = stderr) {
    QueueSample local[kMaxGpus];
    // Device activation can exceed the TP limit. Keep the normal failure path allocation-free.
    std::unique_ptr<QueueSample[]> extra(n > kMaxGpus ? new (std::nothrow) QueueSample[n] : nullptr);
    auto* samples = extra ? extra.get() : local;
    const size_t capacity = extra ? n : kMaxGpus;
    for (size_t g = 0; g < n; ++g) {
        QueueSnapshot discarded;
        const bool valid = dev.snapshot_queue_state(g, g < capacity ? samples[g].q : discarded);
        if (g < capacity) samples[g].valid = valid;
    }
    after_capture();
    std::fprintf(log, "[vegajet::kfd] %s failed GPU %zu\n", phase, failed);
    for (size_t g = 0; g < n; ++g) {
        char counters[128];
        if (g < capacity) samples[g].format(counters);
        else QueueSample{}.format(counters);
        std::fprintf(log, "[vegajet::kfd] wait snapshot rank=%zu %s phase=%s failed_gpu=%zu\n",
                     g, counters, phase, failed);
    }
}

} // namespace vegajet::kfd

namespace vegajet::vmengine {

// Capture all peers before stderr can block or a later wait changes the evidence.
// gap counts published packets not yet consumed, not unfinished kernels.
template<class Backend, class Replica, class Count>
[[gnu::cold, gnu::noinline]] void report_wait_failure(const Backend& be, const Replica& r, const char* phase,
                                                     uint32_t pos, Count count, FILE* log = stderr) {
    kfd::QueueSample samples[kfd::kMaxGpus];
    const size_t n = r.ranks.size();
    for (size_t t = 0; t < n && t < kfd::kMaxGpus; ++t)
        samples[t].valid = be.snapshot_queue_state(r.ranks[t], samples[t].q);
    for (size_t t = 0; t < n; ++t) {
        char counters[128];
        if (t < kfd::kMaxGpus) samples[t].format(counters);
        else kfd::QueueSample{}.format(counters);
        // Reconstructing the undo plan can allocate. Never interrupt a drain for metadata.
        char launches[24] = "NA";
        try {
            std::snprintf(launches, sizeof launches, "%zu", size_t(count(t)));
        } catch (const std::bad_alloc&) {}
        std::fprintf(log, "[vj] wait snapshot rank=%u %s phase=%s pos=%u launches=%s epoch_end=%u\n",
                     r.ranks[t], counters, phase, pos, launches, r.st[t].epoch);
    }
}

// Preserve the first error, but always drain every submitted rank.
template<class Ranks, class Wait, class OnFailure>
inline bool drain_with_snapshot(const Ranks& ranks, Wait wait, OnFailure first_failure, std::string* why) {
    bool drained = true;
    for (auto rank : ranks) {
        if (wait(rank, drained ? why : nullptr)) continue;
        if (drained) first_failure();
        drained = false;
    }
    return drained;
}

} // namespace vegajet::vmengine
