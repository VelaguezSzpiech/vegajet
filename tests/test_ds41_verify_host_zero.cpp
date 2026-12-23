// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only host parity checks for VJ_DS41_VERIFY_HOST_ZERO / VJ_DS41_VERIFY_ENGRAM_ASYNC:
//   * exact coalesced upload layout (last-writer-wins, adjacent VA merge, sorted disjoint segments);
//   * parallel 3-rank upload equivalence against the sequential upload order, including a concurrency barrier;
//   * in-place verify template patch parity vs legacy full expansion (reuses the real DS41 verify fixture).
#include "core/engram_io.hpp"
#include "core/vm_engine.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

int ds41_verify_host_zero_replay_test();

namespace {
using namespace vegajet::vmengine;
int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); ++failures; } } while (0)

std::vector<uint8_t> pattern(uint8_t seed, size_t n) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(seed + i * 7u);
    return out;
}

void test_coalesced_layout() {
    CoalescedUploadBatch batch;
    struct Req { uint64_t va; std::vector<uint8_t> bytes; };
    std::vector<std::vector<Req>> want(3);
    for (uint32_t r = 0; r < 3; ++r) {
        const uint64_t base = (uint64_t(r) + 1u) << 24;
        const auto a = pattern(uint8_t(0x10 + r), 0x100);
        const auto b = pattern(uint8_t(0x20 + r), 0x80);
        const auto c = pattern(uint8_t(0x30 + r), 0x40);
        const auto d = pattern(uint8_t(0x40 + r), 0x20);
        const auto e = pattern(uint8_t(0x50 + r), 0x80);
        // 5 requests per rank = 15 total; a|b and c|d are adjacent; e rewrites the b range.
        batch.add(r, base + 0x1000, a.data(), a.size());
        batch.add(r, base + 0x1100, b.data(), b.size());
        batch.add(r, base + 0x2000, c.data(), c.size());
        batch.add(r, base + 0x2040, d.data(), d.size());
        batch.add(r, base + 0x1100, e.data(), e.size());
        Req q1{base + 0x1000, a};
        q1.bytes.insert(q1.bytes.end(), e.begin(), e.end());
        want[r] = {q1, {base + 0x2000, [&] {
            std::vector<uint8_t> x = c;
            x.insert(x.end(), d.begin(), d.end());
            return x;
        }()}};
    }
    batch.finalize();
    CHECK(batch.plans().size() == 3u);
    for (size_t i = 0; i < batch.plans().size(); ++i) {
        const auto& p = batch.plans()[i];
        CHECK(p.rank == uint32_t(i));
        CHECK(p.segments.size() == 2u);
        if (p.segments.size() != 2u) continue;
        for (size_t k = 0; k < 2u; ++k) {
            CHECK(p.segments[k].va == want[i][k].va);
            CHECK(p.segments[k].bytes == want[i][k].bytes);
        }
    }
    UploadFlushStats stats;
    std::string why;
    const bool ok = batch.flush(
        [&](uint32_t, const std::vector<UploadSegment>&, std::string*) { return true; }, &stats, &why);
    CHECK(ok);
    CHECK(stats.raw_requests == 15u);
    CHECK(stats.rank_batches == 3u);
    CHECK(stats.coalesced_segments == 6u);
    CHECK(stats.bytes == 3u * (0x180u + 0x60u));
    CHECK(batch.empty());
}

void test_parallel_three_rank_equiv() {
    // Same request stream to a parallel batch and a sequential batch; stores are written via MockBackend.
    struct Req { uint32_t rank; uint64_t va; std::vector<uint8_t> bytes; };
    std::vector<Req> reqs;
    for (uint32_t r = 0; r < 3; ++r) {
        const uint64_t base = (uint64_t(r) + 1u) << 20;
        auto p0 = pattern(uint8_t(0x11 + r), 0x200);
        auto p1 = pattern(uint8_t(0x31 + r), 0x100);
        auto p2 = pattern(uint8_t(0x51 + r), 0x100);
        reqs.push_back({r, base + 0x1000, p0});
        reqs.push_back({r, base + 0x1200, p1}); // adjacent to p0
        reqs.push_back({r, base + 0x4000, p2}); // isolated
        // rewrite the middle of p0+p1; final bytes must match sequential semantics
        reqs.push_back({r, base + 0x1100, pattern(uint8_t(0x71 + r), 0x100)});
    }
    auto run = [&](bool parallel, bool require_concurrent) {
        auto be = std::make_shared<MockBackend>(3, 4ull << 20, [](const std::vector<int32_t>&) { return 0; });
        CoalescedUploadBatch batch;
        for (const auto& q : reqs) batch.add(q.rank, be->arena(q.rank).slab.va + q.va, q.bytes.data(), q.bytes.size());
        std::atomic<int> arrived{0};
        std::atomic<bool> concurrent_fail{false};
        UploadFlushStats stats;
        std::string why;
        const bool ok = batch.flush(
            [&](uint32_t rank, const std::vector<UploadSegment>& segs, std::string* err) {
                if (require_concurrent) {
                    arrived.fetch_add(1);
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                    while (arrived.load() < 3 && std::chrono::steady_clock::now() < deadline)
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    if (arrived.load() < 3) {
                        concurrent_fail = true;
                        if (err) *err = "ranks did not upload concurrently";
                        return false;
                    }
                }
                std::vector<Backend::UploadRange> ranges;
                ranges.reserve(segs.size());
                for (const auto& s : segs) ranges.push_back({s.va, s.bytes.data(), s.bytes.size()});
                return be->upload_ranges(rank, ranges.data(), ranges.size(), err);
            },
            &stats, &why, parallel);
        CHECK(ok);
        CHECK(!concurrent_fail.load());
        CHECK(stats.raw_requests == reqs.size());
        CHECK(stats.rank_batches == 3u);
        CHECK(stats.coalesced_segments == 6u); // 2 segments per rank: merged p0/p1, isolated p2
        return be;
    };
    auto par = run(true, true);
    auto seq = run(false, false);
    // Compare every rank's device memory byte-for-byte against the sequential baseline.
    for (uint32_t r = 0; r < 3; ++r) {
        const uint64_t base = par->arena(r).slab.va + ((uint64_t(r) + 1u) << 20);
        for (uint64_t off : {0x1000ull, 0x1200ull, 0x4000ull}) {
            const size_t n = off == 0x1000ull ? 0x200u : 0x100u;
            std::vector<uint8_t> a(n), b(n);
            CHECK(par->read(r, base + off, a.data(), a.size()));
            CHECK(seq->read(r, base + off, b.data(), b.size()));
            CHECK(a == b);
        }
    }
}

void test_engram_lru_helper() {
    ::unsetenv("VJ_DS41_VERIFY_ENGRAM_ASYNC");
    ::unsetenv("VJ_DS41_VERIFY_ENGRAM_LRU_MB");
    CHECK(ds41_verify_engram_lru_bytes(size_t(64) << 20) == (size_t(64) << 20));
    ::setenv("VJ_DS41_VERIFY_ENGRAM_ASYNC", "1", 1);
    CHECK(ds41_verify_engram_lru_bytes(size_t(64) << 20) == (size_t(512) << 20));
    ::setenv("VJ_DS41_VERIFY_ENGRAM_LRU_MB", "256", 1);
    CHECK(ds41_verify_engram_lru_bytes(size_t(64) << 20) == (size_t(256) << 20));
    ::unsetenv("VJ_DS41_VERIFY_ENGRAM_LRU_MB");
    ::unsetenv("VJ_DS41_VERIFY_ENGRAM_ASYNC");
}

}  // namespace

int main() {
    test_coalesced_layout();
    test_parallel_three_rank_equiv();
    test_engram_lru_helper();
    CHECK(ds41_verify_host_zero_replay_test() == 0);
    if (failures) {
        std::fprintf(stderr, "test_ds41_verify_host_zero: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("test_ds41_verify_host_zero: OK\n");
    return EXIT_SUCCESS;
}
