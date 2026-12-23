// SPDX-License-Identifier: AGPL-3.0-only
// CPU ticket-latency model, not an SSD or GPU throughput measurement.
#include "core/engram_io.hpp"
#include <cassert>

namespace {
using Clock = std::chrono::steady_clock;
struct Mock {
    uint32_t submits = 0, joins = 0, ends = 0, count = 0, start = 0;
    bool active = false, joined = false, fail = false;
    std::vector<uint32_t> ids;
    Clock::time_point ready;
    uint32_t max_batch() const { return 12; }
    uint32_t n_cols() const { return 1; }
    uint32_t head_dim() const { return 1; }
    size_t layers() const { return 2; }
    bool prefetch_batch(const uint32_t* p, uint32_t n, uint32_t pos, std::string*) {
        assert(!active && n && n <= max_batch());
        ++submits;
        active = true;
        joined = false;
        start = pos;
        count = n;
        ids.assign(p, p + n);
        ready = Clock::now() + std::chrono::microseconds(1000);
        return true;
    }
    bool begin(int32_t id, uint32_t pos, std::string* why) {
        const uint32_t u = id;
        return prefetch_batch(&u, 1, pos, why);
    }
    bool rows_batch(size_t e, uint32_t i, float* row, std::string*) {
        assert(active && i < count);
        if (!joined) {
            ++joins;
            std::this_thread::sleep_until(ready);
            joined = true;
        }
        *row = float(100 * (start + i) + 2 * ids[i] + e);
        return !fail;
    }
    bool rows(size_t e, float* row, std::string* why) { return rows_batch(e, 0, row, why); }
    void end() { assert(active); active = false; ++ends; }
};
}

int main() {
    using namespace vegajet::vmengine;
    std::vector<int32_t> ids(25);
    for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = 3 * i + 2;
    for (uint32_t M : {1u, 6u, 12u, 25u}) for (bool enabled : {false, true}) {
        ::setenv("VJ_ENGRAM_VERIFY_BATCH_PREFETCH", enabled ? "1" : "0", 1);
        assert(ds41_batch_prefetch_on(M) == (enabled && M > 1));
        Mock host;
        uint32_t seen = 0;
        const auto start = Clock::now();
        const bool ok = ds41_prefill_engram_rows(host, ids.data(), 7, M,
            [&](uint32_t m, size_t e, const std::vector<float>& row) {
                assert(seen == 2 * m + e && row[0] == 100 * (7 + m) + 2 * ids[m] + e);
                ++seen;
                return true;
            }, nullptr);
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
        assert(ok && seen == 2 * M && !host.active);
        assert(host.submits == (enabled ? (M + 11) / 12 : M));
        assert(host.joins == host.submits && host.ends == host.submits);
        std::printf("M=%u opt=%d tickets=%u mock_us=%lld\n", M, int(enabled), host.submits, (long long)us);
    }
    for (bool read_error : {false, true}) {
        Mock h;
        h.fail = read_error;
        const bool ok = ds41_prefill_engram_rows(h, ids.data(), 0, 25,
            [](uint32_t, size_t, const std::vector<float>&) { return false; }, nullptr);
        assert(!ok && !h.active && h.ends == 1 && h.submits == 1);
    }
    std::puts("test_engram_batch_prefetch_cpu: PASS");
}
