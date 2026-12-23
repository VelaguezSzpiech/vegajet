// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU proof for the Engram verify overlap fix (task-1800):
//   (a) per-layer io_uring completion isolation: awaiting Layer 1 returns as soon as Layer 1's
//       layer-tagged CQEs land while Layer 14's CQEs remain parked/in flight (the test seam parks
//       Layer 14 completions on arrival, exactly like reads still on the device);
//   (b) smart ONE_SUBMIT vs staged cuts: an all-hit/ready batch stays single-submit, while a cold
//       miss automatically takes the staged overlap even with VJ_DS41_VERIFY_ONE_SUBMIT=1;
//   (c) bit-exact assembled Engram row bytes for both layers against the on-disk shard bytes.
//
// No device nodes, GPU queues, or network access.  Plain temp files + io_uring/pread only.
#include "core/vj_engram_iouring.hpp"
#include "core/vj_engram_prefill_cache.hpp"
#include "core/vj_engram_t0_prefetch.hpp"
#include "core/vm_ds41_engram_host.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
int fails = 0;
#define CHECK(c)                                                               \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);           \
            ++fails;                                                           \
        }                                                                      \
    } while (0)

std::string find_tables() {
    const std::string self = __FILE__;
    const size_t slash = self.find_last_of('/');
    std::vector<std::string> c;
    if (slash != std::string::npos) c.push_back(self.substr(0, slash) + "/data/engram_hash_tables.bin");
    c.insert(c.end(), {"tests/data/engram_hash_tables.bin", "../tests/data/engram_hash_tables.bin",
                       "../../tests/data/engram_hash_tables.bin"});
    for (const auto& p : c) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) return p;
    }
    return {};
}

uint8_t pat(uint64_t o) {
    uint64_t h = o * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return uint8_t(h);
}

struct HoldCtx {
    std::mutex mu;
    bool hold = true;
    std::condition_variable cv;
    bool second_enter = false, timed_out = false;
};

void block_second_enter(void* p) {
    auto& c = *static_cast<HoldCtx*>(p);
    std::unique_lock<std::mutex> lock(c.mu);
    c.second_enter = true;
    c.cv.notify_all();
    c.timed_out = !c.cv.wait_for(lock, std::chrono::seconds(3), [&] { return !c.hold; });
}

// Park only source slot 1 (model Layer 14).  Layer 1 (slot 0) always completes normally.
bool hold_layer14(void* p, size_t slot) {
    if (slot != 1) return false;
    auto* c = static_cast<HoldCtx*>(p);
    std::lock_guard<std::mutex> g(c->mu);
    return c->hold;
}

void smart_split_policy() {
    using namespace vegajet::vmds41;
    const std::vector<std::vector<uint32_t>> cuts{{12u, 340u}, {12u, 340u}, {12u, 340u}};
    // Cold miss: batch_ready()==false -> staged cuts even though ONE_SUBMIT is armed by default.
    const bool cold_ready = verify_engram_ready_unified(false, true);
    CHECK(!cold_ready);
    const auto cold_cuts = verify_engram_cuts(cold_ready, 2, 600, cuts);
    CHECK(!cold_cuts.empty() && cold_cuts == cuts[0]);
    // All-hit/ready: ONE_SUBMIT keeps the zero-sync single-submission fast path (no cuts/splits).
    const bool hit_ready = verify_engram_ready_unified(true, true);
    CHECK(hit_ready);
    CHECK(verify_engram_cuts(hit_ready, 2, 600, cuts).empty());
    // Explicit EN_HIT_UNIFIED=0 forces the staged split even when the batch is ready.
    const bool forced_split_ready = verify_engram_ready_unified(true, false);
    CHECK(!forced_split_ready);
    CHECK(!verify_engram_cuts(forced_split_ready, 2, 600, cuts).empty());
    // Invalid/rank-mismatched cuts still fall back to the single submission.
    auto bad = cuts;
    bad[2][1]++;
    CHECK(verify_engram_cuts(false, 2, 600, bad).empty());
    std::printf("smart split policy: cold miss -> staged {12,340}; all-hit -> single submission; forced split OK\n");
}

// Two positions, 96 different rows; even a 4 KiB scale granule cannot share these windows.
void scale_preload(const std::string& tables_path) {
    vj::HashTables tables;
    std::string err;
    CHECK(tables.load(tables_path, &err));
    if (!tables.loaded()) return;
    CHECK(tables.n_layers() == 2 && tables.n_hash_cols() == 24);
    if (tables.n_layers() != 2 || tables.n_hash_cols() != 24) return;
    constexpr uint32_t N = 32768;
    char tmp[] = "vj_scale_cache_XXXXXX";
    const int fd = ::mkstemp(tmp);
    CHECK(fd >= 0);
    if (fd < 0) return;
    std::vector<vj::TableSource> src(2);
    uint64_t end = 664;  // unaligned tensor starts, no final direct-I/O padding
    for (uint32_t k = 0; k < 2; ++k) {
        auto& s = src[k];
        s.path = tmp;
        s.layer_id = tables.layer_id(k);
        s.n_rows = tables.n_rows(k);
        s.two_region = true;
        s.weight_offset = end;
        s.scale_offset = end + N * 256;
        end = s.scale_offset + N * 8;
    }
    std::vector<uint8_t> file(end);
    for (size_t i = 0; i < file.size(); ++i) file[i] = pat(i);
    CHECK(::write(fd, file.data(), file.size()) == static_cast<ssize_t>(file.size()));
    CHECK(::close(fd) == 0);
    uint32_t ids[96];
    for (uint32_t i = 0; i < 96; ++i) ids[i] = N + (i / 48 * 24 + i % 24) * 641;
    enum Mode { baseline, resident, sector, sector_pread, low_budget, truncated };
    for (Mode mode : {baseline, resident, sector, sector_pread, low_budget, truncated}) {
        vj::T0Config cfg;
        cfg.io_fold_rows = {N, N};
        cfg.max_positions = 2;
        cfg.ring_entries = 256;
        cfg.preload_scales = mode != baseline;
        cfg.sector_weights = mode >= sector;
        cfg.force_pread = mode == sector_pread;
        cfg.lru_bytes = size_t(mode == low_budget ? 64 : 65) << 20;
        // Missing last scale byte must discard BOTH caches, even though we request earlier rows.
        if (mode == truncated) CHECK(::truncate(tmp, static_cast<off_t>(end - 1)) == 0);
        vj::T0Prefetcher pf;
        CHECK(pf.open(src, tables, cfg, &err));
        if (!pf.is_open()) break;
        for (int pass = 0; pass < 2; ++pass) {
            pf.reset_stats();
            pf.submit_t0_prefetch_ids(ids, 2);
            for (size_t k = 0; k < 2; ++k) {
                pf.await_layer_engram(src[k].layer_id);
                const uint8_t* rows = nullptr;
                CHECK(pf.layer_rows(src[k].layer_id, &rows, nullptr, nullptr));
                if (!rows) continue;
                for (size_t i = 0; i < 48; ++i) {
                    const size_t r = ids[(i / 24 * 2 + k) * 24 + i % 24] % N;
                    CHECK(!std::memcmp(rows + i * 264, &file[src[k].weight_offset + r * 256], 256));
                    CHECK(!std::memcmp(rows + i * 264 + 256, &file[src[k].scale_offset + r * 8], 8));
                }
            }
            const auto& st = pf.stats();
            CHECK(st.lru_hits == (pass ? 96u : 0u));
            const bool cached = mode >= resident && mode <= sector_pread;
            CHECK(st.reads_issued == (pass ? 0u : cached ? 96u : 192u));
            // Offset 664 and alternating row parity: exactly half the weights
            // cross a 512 B boundary. Devices rejecting the probe stay paged.
            if (!pass && (mode == sector || mode == sector_pread) && pf.align() == 4096) {
                for (size_t k = 0; k < 2; ++k)
                    CHECK(st.layer[k].bytes == 24u * (512 + 1024) || st.layer[k].bytes == 51u * 4096);
            }
            if (!pass) std::printf("scale preload mode=%d %s reads=%llu bytes=%llu\n", mode,
                pf.backend_name(), (unsigned long long)st.reads_issued, (unsigned long long)st.bytes_issued);
        }
        if (mode == sector || mode == sector_pread) {
            // Different real IDs alias four physical rows. At header offset
            // 664 adjacent rows start in the same sector but need 512 vs
            // 1024 bytes. Dedup identical windows, never just equal offsets.
            uint32_t aliased[96];
            for (size_t i = 0; i < 96; ++i) aliased[i] = (2 + i / 4) * N + i % 4;
            pf.reset_stats();
            pf.submit_t0_prefetch_ids(aliased, 2);
            for (size_t k = 0; k < 2; ++k) {
                pf.await_layer_engram(src[k].layer_id);
                const uint8_t* rows = nullptr;
                CHECK(pf.layer_rows(src[k].layer_id, &rows, nullptr, nullptr));
                if (rows) for (size_t i = 0; i < 48; ++i) {
                    CHECK(!std::memcmp(rows + i * 264, &file[src[k].weight_offset + (i % 4) * 256], 256));
                    CHECK(!std::memcmp(rows + i * 264 + 256, &file[src[k].scale_offset + (i % 4) * 8], 8));
                }
                const auto layer = pf.stats_snapshot().layer[k];
                if (pf.align() == 4096)
                    CHECK((layer.windows == 4 && layer.bytes == 3072) || (layer.windows == 1 && layer.bytes == 4096));
            }
        }
    }
    std::remove(tmp);
}

// Exercise the real host policy, including the early verify pre-arm, ticket reuse and all-hit replay.
void host_split_policy(const std::string& tables_path, const std::vector<vj::TableSource>& src, uint64_t fold) {
    using namespace vegajet::vmds41;
    std::vector<EngramSource> inputs;
    for (const auto& s : src) inputs.push_back({s.layer_id, s.path, s.weight_offset, s.scale_offset, s.n_rows});
    EngramHostConfig cfg;
    cfg.io_fold_rows = {fold, fold};
    cfg.max_batch = 12;
    ::setenv("VJ_DS41_VERIFY_ENGRAM_LRU_MB", "4", 1);
    ::unsetenv("VJ_DS41_ENGRAM_PRELOAD_SCALES");
    const uint32_t ids[] = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
    // Compare the full baseline with root -> rearm -> idempotent verify on
    // both layers. Rewind from a rejected suffix and overwrite its first ID.
    {
        EngramHost ref, early;
        std::string err;
        ::unsetenv("VJ_DS41_ENGRAM_SECTOR_WEIGHTS");
        cfg.prefer_t0 = true; // resolve the baseline geometry before changing the environment
        CHECK(ref.open(tables_path, inputs, &err, cfg));
        cfg.prefer_t0 = false;
        ::setenv("VJ_DS41_ENGRAM_SECTOR_WEIGHTS", "1", 1);
        ::setenv("VJ_DS41_ENGRAM_PRELOAD_SCALES", "1", 1);
        ::setenv("VJ_DS41_VERIFY_ENGRAM_LRU_MB", "65", 1);
        CHECK(early.open(tables_path, inputs, &err, cfg));
        for (uint32_t m : {12u, 2u, 1u}) {
            const uint32_t pos = m == 12 ? 0 : m == 2 ? 3 : 4;
            const auto* batch = ids + (m == 12 ? 0 : m == 2 ? 7 : 10);
            CHECK(ref.prefetch_batch(batch, m, pos, &err));
            early.reset_batch_stats();
            CHECK(early.prefetch_batch(batch, 1, pos, &err));
            CHECK(early.prefetch_batch(batch, m, pos, &err));
            CHECK(early.prefetch_batch(batch, m, pos, &err));
            for (size_t layer = 0; layer < 2; ++layer) {
                const auto* a = ref.batch_raw_view(layer, m, &err);
                const auto* b = early.batch_raw_view(layer, m, &err);
                CHECK(a && b && !std::memcmp(a, b, m * 24u * 264u));
            }
            const auto stats = early.batch_stats();
            CHECK(stats.steps == (m == 1 ? 1u : 2u));
            if (m > 1) CHECK(stats.lru_hits >= 48);
            CHECK(stats.reads_issued <= m * 48u); // includes early ticket
            ref.end();
            early.end();
        }
        // Predicted suffix is never history: compare both layers on a hit,
        // a wrong continuation (including a rewind) and k=0 after a hint.
        const int32_t prefix[] = {42, 123, 7, 501};
        CHECK(ref.seed_history(prefix, 4, &err));
        CHECK(early.seed_history(prefix, 4, &err));
        for (uint32_t m : {3u, 12u, 1u, 2u}) {
            const uint32_t pos = m == 3 ? 4u : m == 12 ? 6u : m == 1 ? 7u : 8u;
            const auto* batch = ids + (m == 1 ? 10 : m == 2 ? 8 : 0);
            const std::vector<int32_t> hint = m == 3 ? std::vector<int32_t>{12, 13} : std::vector<int32_t>{999, 811};
            CHECK(ref.prefetch_batch(batch, m, pos, &err));
            early.reset_batch_stats();
            CHECK(early.prefetch_root(batch[0], pos, hint, &err));
            CHECK(early.prefetch_batch(batch, m, pos, &err));
            CHECK(early.batch_stats().steps == (m == 3 || m == 1 ? 1u : 2u));
            CHECK(early.prefetch_batch(batch, m, pos, &err)); // verify-entry repeat is idempotent
            CHECK(early.batch_stats().steps == (m == 3 || m == 1 ? 1u : 2u));
            for (size_t layer = 0; layer < 2; ++layer) {
                const auto* a = ref.batch_raw_view(layer, m, &err);
                const auto* b = early.batch_raw_view(layer, m, &err);
                CHECK(a && b && !std::memcmp(a, b, m * 24u * 264u));
                CHECK(early.batch_layer_ready(layer));
            }
            CHECK(!early.batch_layer_ready(2));
            ref.end();
            early.end();
            CHECK(!early.batch_layer_ready(0));
        }
        // Adopt just the first two rows of a three-row hint. A wrong last
        // guess must not enter the history used by the following real batch.
        for (uint32_t pos : {10u, 12u}) {
            const auto* batch = ids + pos - 10;
            early.reset_batch_stats();
            CHECK(ref.prefetch_batch(batch, 2, pos, &err));
            if (pos == 10) CHECK(early.prefetch_root(batch[0], pos, {12, 999}, &err));
            CHECK(early.prefetch_batch(batch, 2, pos, &err));
            CHECK(early.batch_stats().steps == 1);
            for (size_t layer = 0; layer < 2; ++layer) {
                const auto* a = ref.batch_raw_view(layer, 2, &err);
                const auto* b = early.batch_raw_view(layer, 2, &err);
                CHECK(a && b && !std::memcmp(a, b, 2 * 24u * 264u));
            }
            CHECK(!early.batch_raw_view(0, 3, &err));
            ref.end();
            early.end();
        }
        // Wide hints: M=4..6 prefix, a late wrong token, then real M=12.
        bool tested_full_hit = false;
        for (unsigned m : {4u, 5u, 6u, 6u, 12u}) {
            const uint32_t pos = 14u;
            std::vector<int32_t> guesses{12, 13, 14, 15, 16};
            if (m == 6 && tested_full_hit) guesses.back() = 999;
            if (m == 6) tested_full_hit = true;
            CHECK(ref.prefetch_batch(ids, m, pos, &err));
            early.reset_batch_stats();
            CHECK(early.prefetch_root(ids[0], pos, guesses, &err));
            CHECK(early.prefetch_batch(ids, m, pos, &err));
            CHECK(early.batch_stats().steps == (m > 6 || guesses.back() == 999 ? 2u : 1u));
            for (size_t layer = 0; layer < 2; ++layer) {
                const auto* a = ref.batch_raw_view(layer, m, &err);
                const auto* b = early.batch_raw_view(layer, m, &err);
                CHECK(a && b && !std::memcmp(a, b, m * 24u * 264u));
            }
            ref.end();
            early.end();
        }
        // A cancelled hint does not poison a replacement request.
        CHECK(early.prefetch_root(888, 10, {111, 222}, &err));
        CHECK(early.seed_history(prefix, 4, &err));
        CHECK(!early.batch_ready());
        ::unsetenv("VJ_DS41_ENGRAM_PRELOAD_SCALES");
        ::unsetenv("VJ_DS41_ENGRAM_SECTOR_WEIGHTS");
        ::setenv("VJ_DS41_VERIFY_ENGRAM_LRU_MB", "4", 1);
    }
    struct Case { const char *zero, *fast, *split; uint32_t m, submits; };
    for (const Case c : {Case{"1", "0", nullptr, 12, 2}, Case{"1", "0", "0", 12, 1},
                         Case{"1", "1", nullptr, 12, 1}, Case{"0", "0", nullptr, 12, 1},
                         Case{"0", "0", "1", 2, 2}, Case{"1", "0", nullptr, 1, 1}}) {
        ::setenv("VJ_DS41_VERIFY_ZERO_HOST", c.zero, 1);
        ::setenv("VJ_DS41_VERIFY_ENGRAM_FAST", c.fast, 1);
        if (c.split) ::setenv("VJ_DS41_ENGRAM_SPLIT_SUBMIT", c.split, 1);
        else ::unsetenv("VJ_DS41_ENGRAM_SPLIT_SUBMIT");
        EngramHost host;
        std::string err;
        CHECK(host.open(tables_path, inputs, &err, cfg));
        for (int pass = 0; pass < 2; ++pass) {
            host.reset_batch_stats();
            CHECK(host.prefetch_batch(ids, c.m, 0, &err));
            CHECK(host.prefetch_batch(ids, c.m, 0, &err));
            if (pass) CHECK(host.batch_ready());
            CHECK(host.batch_raw_view(0, c.m, &err));
            CHECK(host.batch_raw_view(1, c.m, &err));
            const auto stats = host.batch_stats();
            CHECK(stats.steps == 1 && stats.submits == (pass ? 0u : c.submits));
            CHECK(pass ? stats.windows == 0 : stats.windows > 0);
            host.end();
        }
    }
}

void layer_split_and_raw_bytes(const std::string& tables_path, bool split, bool single = false) {
    vj::HashTables tables;
    std::string err;
    CHECK(tables.load(tables_path, &err));
    if (!tables.loaded()) return;

    const uint64_t N = 2048, HDR = 4096 + 40;
    const uint64_t wo[2] = {HDR, HDR + N * 256 + N * 8 + N * 256};
    const uint64_t so[2] = {wo[0] + N * 256, wo[1] + N * 256};
    const uint64_t total = so[1] + N * 8 + 4096; // allow any final aligned scale window in the reference arm
    const std::string tmp = "vj_async_split_" + std::to_string(long(::getpid())) + ".bin";
    std::vector<uint8_t> file(total);
    for (uint64_t i = 0; i < total; ++i) file[i] = pat(i);
    {
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        CHECK(f != nullptr);
        if (!f) return;
        CHECK(std::fwrite(file.data(), 1, file.size(), f) == file.size());
        std::fclose(f);
    }

    std::vector<vj::TableSource> src(2);
    for (uint32_t i = 0; i < 2; ++i) {
        src[i].path = tmp;
        src[i].layer_id = tables.layer_id(i);
        src[i].n_rows = tables.n_rows(i);
        src[i].two_region = true;
        src[i].weight_offset = wo[i];
        src[i].scale_offset = so[i];
        src[i].weight_row_bytes = 256;
        src[i].scale_row_bytes = 8;
        src[i].row_bytes = 264;
    }

    std::vector<int32_t> toks{11, 12, 13, 14, 15, 16};
    if (split) toks.resize(single ? 1 : 2);
    const size_t n_pos = toks.size();
    const size_t cols = tables.n_hash_cols();
    // Independent hash plan for the expected row ids at positions 0..n_pos-1.
    vj::HashPlanner hp;
    CHECK(hp.init(tables, 4096, &err));
    std::vector<uint32_t> planned(n_pos * tables.n_layers() * cols);
    hp.plan(reinterpret_cast<const uint32_t*>(toks.data()), n_pos, 0, nullptr, planned.data());

    HoldCtx hold;
    vj::T0Config cfg;
    cfg.max_positions = n_pos;
    cfg.lru_bytes = 0;
    cfg.use_lru = false;
    cfg.io_fold_rows = {N, N};
    cfg.test_hold_layer_fn = &hold_layer14;
    cfg.test_hold_layer_ctx = &hold;
    cfg.split_layer_submit = split && !single;
    cfg.split_single = single;
    if (split) cfg.test_before_second_submit = &block_second_enter;
    vj::T0Prefetcher pf;
    CHECK(pf.open(src, tables, cfg, &err));
    if (!pf.is_open()) {
        std::printf("SKIP layer split: T0 open failed (%s)\n", err.c_str());
        std::remove(tmp.c_str());
        return;
    }
    const bool io_uring_backend = std::string(pf.backend_name()).find("io_uring") != std::string::npos;
    const int layer0 = static_cast<int>(src[0].layer_id), layer1 = static_cast<int>(src[1].layer_id);

    // Submit both layers in one batch, with Layer 14 completions parked (in flight).
    pf.submit_t0_prefetch(toks);
    CHECK(pf.state() == vj::T0State::InFlight || pf.state() == vj::T0State::Ready);
    if (!io_uring_backend) {
        std::lock_guard<std::mutex> g(hold.mu);
        hold.hold = false;  // pread fallback has no CQ ring to park; verify row parity only
    } else if (split) {
        // Before the second enter and BEFORE any caller wait/reap, all prefix CQEs must be visible.
        std::unique_lock<std::mutex> lock(hold.mu);
        CHECK(hold.cv.wait_for(lock, std::chrono::seconds(3), [&] { return hold.second_enter; }));
        CHECK(pf.layer_complete_now(layer0));
        CHECK(!pf.layer_complete_now(layer1));
    }
    // (a) Layer 1 returns immediately while Layer 14 is still incomplete.
    pf.await_layer_engram(layer0);
    CHECK(pf.layer_complete_now(layer0));
    if (io_uring_backend) {
        CHECK(!pf.layer_complete_now(layer1));  // parked CQEs: still in flight from layer 1's view
        CHECK(!vegajet::vmds41::verify_engram_ready_unified(pf.layer_complete_now(layer0) &&
                                                            pf.layer_complete_now(layer1), true));
    }
    const uint8_t* rows0 = nullptr;
    size_t np0 = 0, nc0 = 0;
    CHECK(pf.layer_rows(layer0, &rows0, &np0, &nc0));
    CHECK(rows0 && np0 == n_pos && nc0 == cols);
    // (c) Layer 1 raw row bytes are bit-exact against the shard file.
    if (rows0)
        for (size_t p = 0; p < n_pos; ++p)
            for (size_t c = 0; c < cols; ++c) {
                const uint32_t real_row = planned[(p * 2u + 0u) * cols + c];
                const uint64_t io_row = real_row % N;
                const uint8_t* got = rows0 + (p * cols + c) * 264u;
                for (uint32_t b = 0; b < 256; ++b) CHECK(got[b] == file[wo[0] + io_row * 256 + b]);
                for (uint32_t b = 0; b < 8; ++b) CHECK(got[256 + b] == file[so[0] + io_row * 8 + b]);
            }

    // Release Layer 14 completions and join it; both layers now complete -> single-submit ready.
    {
        std::lock_guard<std::mutex> g(hold.mu);
        hold.hold = false;
    }
    hold.cv.notify_all();
    pf.await_layer_engram(layer1);
    if (split && io_uring_backend) {
        std::lock_guard<std::mutex> g(hold.mu);
        CHECK(hold.second_enter && !hold.timed_out);
        CHECK(pf.stats().submit_calls >= 2);
    }
    CHECK(pf.layer_complete_now(layer1));
    CHECK(vegajet::vmds41::verify_engram_ready_unified(pf.layer_complete_now(layer0) &&
                                                       pf.layer_complete_now(layer1), true));
    const uint8_t* rows14 = nullptr;
    size_t np14 = 0, nc14 = 0;
    CHECK(pf.layer_rows(layer1, &rows14, &np14, &nc14));
    CHECK(rows14 && np14 == n_pos && nc14 == cols);
    if (rows14)
        for (size_t p = 0; p < n_pos; ++p)
            for (size_t c = 0; c < cols; ++c) {
                const uint32_t real_row = planned[(p * 2u + 1u) * cols + c];
                const uint64_t io_row = real_row % N;
                const uint8_t* got = rows14 + (p * cols + c) * 264u;
                for (uint32_t b = 0; b < 256; ++b) CHECK(got[b] == file[wo[1] + io_row * 256 + b]);
                for (uint32_t b = 0; b < 8; ++b) CHECK(got[256 + b] == file[so[1] + io_row * 8 + b]);
            }
    const vj::T0Stats& st = pf.stats();
    CHECK(st.layer[0].windows > 0 && st.layer[1].windows > 0);
    CHECK(st.layer[0].io_errors == 0 && st.layer[1].io_errors == 0);
    std::printf("engram async split: backend=%s, layer %d waited alone while layer %d stayed in flight; "
                "both raw row sets bit-exact\n", pf.backend_name(), layer0, layer1);
    if (split && io_uring_backend) {
        if (!single) host_split_policy(tables_path, src, N);
        // Posted does not mean valid. Force short reads on both sources and join
        // tail first: neither layer may expose bytes from the previous ticket.
        CHECK(::truncate(tmp.c_str(), 0) == 0);
        pf.submit_t0_prefetch_ids(planned.data(), n_pos);
        pf.await_layer_engram(layer1);
        pf.await_layer_engram(layer0);
        CHECK(st.layer[0].io_errors && st.layer[1].io_errors);
        CHECK(!pf.layer_rows(layer0, nullptr, nullptr, nullptr));
        CHECK(!pf.layer_rows(layer1, nullptr, nullptr, nullptr));
    }
    std::remove(tmp.c_str());
}
}  // namespace

int main() {
    smart_split_policy();
    const std::string tables = find_tables();
    if (tables.empty()) {
        std::printf("SKIP engram async split: tests/data/engram_hash_tables.bin not found\n");
    } else {
        layer_split_and_raw_bytes(tables, false);
        layer_split_and_raw_bytes(tables, true);
        layer_split_and_raw_bytes(tables, true, true);  // one position (raw step)
        scale_preload(tables);
    }
    if (fails) {
        std::printf("test_ds41_engram_async_split: %d FAILED\n", fails);
        return 1;
    }
    std::puts("test_ds41_engram_async_split: PASS");
    return 0;
}
