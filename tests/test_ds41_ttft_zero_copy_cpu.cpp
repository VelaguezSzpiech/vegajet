// SPDX-License-Identifier: AGPL-3.0-only
// CPU oracle for the batched zero-copy restore path and exact-hit metadata.
#include "core/prefix_cache_12g.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vegajet::prefix12g;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace {
struct Harness {
    Layout layout;
    uint8_t mem[3][5][128]{};
    StateIO io;
    unsigned batch_writes = 0, batch_range_writes = 0;
    unsigned batch_reads = 0, range_reads = 0;
    unsigned scalar_writes = 0, scalar_reads = 0;
    bool corrupt_rank2 = false;
    bool advance_generation = false;
    std::atomic<uint64_t> gen{1};
    RestoreRequirements req;

    Harness() {
        layout.regions = {{RegionKind::Window, 0, 1, 0, 128, 128},
                          {RegionKind::Cmp, 0, 4, 1, 0, 128},
                          {RegionKind::Ikey, 0, 2, 1, 0, 128},
                          {RegionKind::Pool, 0, 1, 0, 0, 128},
                          {RegionKind::Hidden, 0, 1, 0, 0, 128}};
        io.ranks = 3;
        io.verify_restore = io.verify_capture = true;
        io.read_rank = [&](uint32_t t, size_t r, uint64_t o, uint8_t* d, size_t n, std::string*) {
            ++scalar_reads;
            std::memcpy(d, mem[t][r] + o, n);
            return true;
        };
        io.read = [&](size_t r, uint64_t o, uint8_t* d, size_t n, std::string* w) {
            return io.read_rank(0, r, o, d, n, w);
        };
        io.write = [&](size_t r, uint64_t o, const uint8_t* d, size_t n, std::string*) {
            ++scalar_writes;
            for (auto& m : mem) std::memcpy(m[r] + o, d, n);
            return true;
        };
        req.prompt_tokens = 32;
        req.exact_fingerprint = 123;
        req.vocab_size = 128;
        req.slot_generation = &gen;
        req.expected_generation = 1;
    }
    void zero_counters() {
        batch_writes = batch_range_writes = batch_reads = range_reads = scalar_writes = scalar_reads = 0;
    }
    void install_batch() {
        io.write_batch = [&](const Layout& L, const RestoreWrite* ws, size_t n, std::string*) {
            ++batch_writes;
            batch_range_writes += unsigned(n);
            for (size_t i = 0; i < n; ++i) {
                const auto& w = ws[i];
                CHECK(w.offset + w.bytes <= L.regions[w.region_index].bytes);
                for (size_t t = 0; t < 3; ++t) std::memcpy(mem[t][w.region_index] + w.offset, w.src, w.bytes);
            }
            return true;
        };
        io.read_rank_batch = [&](uint32_t t, const Layout& L, const RestoreRead* rs, size_t n, std::string*) {
            ++batch_reads;
            range_reads += unsigned(n);
            for (size_t i = 0; i < n; ++i) {
                const auto& r = rs[i];
                CHECK(r.offset + r.bytes <= L.regions[r.region_index].bytes);
                std::memcpy(r.dst, mem[t][r.region_index] + r.offset, r.bytes);
                if (corrupt_rank2 && t == 2 && i == 0) r.dst[r.bytes - 1] ^= 1;
            }
            if (advance_generation) ++gen;
            return true;
        };
    }
};
}  // namespace

int main() {
    setenv("VJ_PREFIX_CACHE_RANK_CHECK", "1", 1);
    setenv("VJ_PREFIX_CACHE_VERIFY_RESTORE", "1", 1);
    setenv("VJ_DS41_TTFT_ZERO_COPY", "1", 1);
    Harness h;
    h.install_batch();
    PrefixCache cache(h.layout, 1 << 20);
    std::vector<int32_t> ids(32, 7);
    ids[3] = 9;
    std::string why;
    for (auto& m : h.mem)
        for (unsigned r = 0; r < 5; ++r) std::memset(m[r], int(10 + r), sizeof m[r]);

    // Exact turn capture with legacy disk format untouched (metadata is resident only).
    CHECK(cache.save_committed(ids.data(), 32, h.io, kAnchorDsparkSeeded, &why, true, nullptr,
                               ExactPrediction{123, 32, 41, true}));
    h.zero_counters();
    std::memset(h.mem, 0, sizeof h.mem);
    RestorePlan plan;
    CHECK(cache.restore(ids.data(), 32, h.io, nullptr, &plan, &why, h.req));
    CHECK(plan.anchor_tokens == 32 && plan.anchor_tokens == 32);
    CHECK(plan.exact_next_token == 41 && plan.replay_tokens == 0 && plan.net_skipped_tokens == 32);
    CHECK(plan.write_calls == 1);
    // One multi-range broadcast for the whole image; one batched read-back per rank.
    CHECK(h.batch_writes == 1 && h.batch_range_writes == 5);
    CHECK(h.batch_reads == 3 && h.range_reads == 15);
    CHECK(h.scalar_writes == 0 && h.scalar_reads == 0);
    CHECK(cache.check_invariants());

    // Ordinary replay: exact metadata not requested -> same batched writes, replay=1.
    h.zero_counters();
    std::memset(h.mem, 0, sizeof h.mem);
    RestoreRequirements req_plain = h.req;
    req_plain.exact_fingerprint = 0;
    RestorePlan plan2;
    CHECK(cache.restore(ids.data(), 32, h.io, nullptr, &plan2, &why, req_plain));
    CHECK(plan2.exact_next_token == -1 && plan2.replay_tokens == 1 && plan2.net_skipped_tokens == 31);
    CHECK(h.batch_writes == 1 && h.batch_range_writes == 5);
    CHECK(h.scalar_writes == 0 && h.scalar_reads == 0);

    // Rank-2 corruption is detected by the batched read-back and never commits a hit.
    h.zero_counters();
    h.corrupt_rank2 = true;
    RestorePlan plan3;
    const uint64_t hits = cache.stats().hits;
    CHECK(!cache.restore(ids.data(), 32, h.io, nullptr, &plan3, &why, h.req));
    CHECK(cache.stats().restore_verify_failures == 1 && cache.stats().hits == hits);
    h.corrupt_rank2 = false;

    // Generation change during a batched read-back cancels before commit.
    h.zero_counters();
    h.advance_generation = true;
    RestorePlan plan4;
    CHECK(!cache.restore(ids.data(), 32, h.io, nullptr, &plan4, &why, h.req));
    h.advance_generation = false;
    h.gen = h.req.expected_generation = 1;
    CHECK(cache.stats().hits == hits);

    // Changed suffix falls back to the ordinary path (no anchor at 32).
    std::vector<int32_t> changed = ids;
    changed.back() ^= 1;
    RestorePlan plan5;
    CHECK(cache.restore(changed.data(), 32, h.io, nullptr, &plan5, &why, h.req));
    CHECK(plan5.anchor_tokens == 0 && plan5.exact_next_token == -1);

    // exact_policy is fail-closed unless the opt-in flag is literal "1" and greedy target.
    const uint64_t fp = h.layout.fingerprint();
    CHECK(exact_policy("1", 0.f, false, false, "model", fp, false) != 0);
    CHECK(exact_policy(nullptr, 0.f, false, false, "model", fp, false) == 0);
    CHECK(exact_policy("0", 0.f, false, false, "model", fp, false) == 0);
    CHECK(exact_policy("true", 0.f, false, false, "model", fp, false) == 0);
    CHECK(exact_policy("1", 0.7f, false, false, "model", fp, false) == 0);
    CHECK(exact_policy("1", 0.f, true, false, "model", fp, false) == 0);
    CHECK(exact_policy("1", 0.f, false, true, "model", fp, false) == 0);

    std::puts("DS41 TTFT zero-copy: 1 batched broadcast, 3 batched read-backs, exact-hit replay=0, "
              "corrupt/generation/suffix fallbacks OK");
    return 0;
}
