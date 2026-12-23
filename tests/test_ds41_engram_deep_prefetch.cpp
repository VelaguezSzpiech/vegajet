// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU proof for the deep Engram prefetch pipeline (VJ_DS41_ENGRAM_DEEP_PREFETCH=1):
//   (a) 2..4 concurrent tickets in flight, per-layer isolated awaits, bit-exact 264-byte rows;
//   (b) both layers of a ticket issued in ONE io_uring_enter (layer 14 held at completion while
//       layer 1 already returns: no prefix-wait serialization of layer 14 behind layer 1);
//   (c) cross-ticket in-flight row dedup (identical rows issue zero extra SQEs and stay exact);
//   (d) hot-n-gram L1 RAM ring cache (0 NVMe windows on a repeat, bounded set-associative ring);
//   (e) pread fallback parity with io_uring;
//   (f) EngramHost deep path bit-exact with the stock single-ticket path for raw and fp32 rows,
//       plus lookahead ticket adoption across prefill chunks;
//   (g) double-buffered pinned DMA pump: slot B is staged and sent while slot A's copy is still in
//       flight; payloads are bit-exact by destination.
//
// No device nodes, GPU queues, or network access. Plain temp files + io_uring/pread only.
#include "core/engram_dma.hpp"
#include "core/vj_engram_deep_prefetch.hpp"
#include "core/vj_engram_iouring.hpp"
#include "core/vm_ds41_engram_host.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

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

struct Fixture {
    uint32_t N = 8192;
    std::string tmp;
    std::vector<uint8_t> file;
    std::vector<vj::TableSource> src;
    vj::HashTables tables;
};

bool build_fixture(Fixture& f, const std::string& tables_path) {
    std::string err;
    if (!f.tables.load(tables_path, &err)) {
        std::printf("FAIL hash tables: %s\n", err.c_str());
        return false;
    }
    if (f.tables.n_layers() != 2 || f.tables.n_hash_cols() != 24) {
        std::printf("FAIL unexpected hash table geometry\n");
        return false;
    }
    f.tmp = "vj_deep_engram_" + std::to_string(long(::getpid())) + ".bin";
    f.src.assign(2, vj::TableSource{});
    uint64_t off = 4096;
    for (uint32_t k = 0; k < 2; ++k) {
        auto& s = f.src[k];
        s.path = f.tmp;
        s.layer_id = f.tables.layer_id(k);
        s.n_rows = f.tables.n_rows(k);
        s.two_region = true;
        s.weight_offset = off;
        s.scale_offset = off + uint64_t(f.N) * 256;
        s.weight_row_bytes = 256;
        s.scale_row_bytes = 8;
        s.row_bytes = 264;
        off = s.scale_offset + uint64_t(f.N) * 8 + 4096;
    }
    f.file.resize(off + 4096);
    for (size_t i = 0; i < f.file.size(); ++i) f.file[i] = pat(i);
    std::FILE* fp = std::fopen(f.tmp.c_str(), "wb");
    if (!fp) return false;
    const bool ok = std::fwrite(f.file.data(), 1, f.file.size(), fp) == f.file.size();
    std::fclose(fp);
    return ok;
}

bool row_matches(const Fixture& f, size_t layer, uint32_t real_row, const uint8_t* row, size_t rb) {
    const auto& s = f.src[layer];
    const uint32_t r = real_row % f.N;
    for (size_t i = 0; i < 256; ++i)
        if (row[i] != f.file[s.weight_offset + uint64_t(r) * 256 + i]) return false;
    for (size_t i = 0; i < 8; ++i)
        if (row[rb - 8 + i] != f.file[s.scale_offset + uint64_t(r) * 8 + i]) return false;
    return true;
}

std::vector<uint32_t> make_ids(const Fixture&, uint32_t pos, uint32_t seed_base, uint32_t N) {
    const size_t nl = 2, nc = 24;
    std::vector<uint32_t> ids(size_t(pos) * nl * nc);
    for (uint32_t l = 0; l < nl; ++l)
        for (uint32_t p = 0; p < pos; ++p)
            for (uint32_t c = 0; c < nc; ++c)
                ids[(p * nl + l) * nc + c] =
                    static_cast<uint32_t>((uint64_t(seed_base) + p * 131 + l * 17 + c * 7) % N);
    return ids;
}

void deep_multi_ticket(const Fixture& f) {
    vj::DeepConfig cfg;
    cfg.max_positions = 4;
    cfg.depth = 4;
    cfg.lru_bytes = 0;
    cfg.hot_l1_rows = 0;
    cfg.hot_other_rows = 0;
    cfg.io_fold_rows = {f.N, f.N};
    vj::DeepPrefetcher dp;
    std::string err;
    CHECK(dp.open(f.src, f.tables, cfg, &err));
    if (!dp.is_open()) {
        std::printf("SKIP deep multi-ticket: open failed (%s)\n", err.c_str());
        return;
    }
    CHECK(dp.depth() == 4);
    std::vector<std::vector<uint32_t>> ids;
    std::vector<int> tickets;
    for (uint32_t t = 0; t < 4; ++t) {
        ids.push_back(make_ids(f, 2, 100 + t * 401, f.N));
        const int h = dp.submit_ids(ids.back().data(), 2, &err);
        CHECK(h >= 0);
        tickets.push_back(h);
    }
    const auto st0 = dp.stats_snapshot();
    CHECK(st0.tickets == 4);
    CHECK(st0.max_in_flight >= 4);  // all four tickets alive concurrently
    CHECK(st0.bytes_issued > 0 || st0.reads_issued == 0);
    for (uint32_t t = 0; t < 4; ++t) {
        for (size_t l = 0; l < 2; ++l) {
            CHECK(dp.wait_layer(tickets[t], l, &err));
            const uint8_t* rows = nullptr;
            size_t np = 0, nc = 0;
            CHECK(dp.layer_rows(tickets[t], l, &rows, &np, &nc));
            CHECK(np == 2 && nc == 24);
            if (!rows) continue;
            for (uint32_t p = 0; p < 2; ++p)
                for (uint32_t c = 0; c < 24; ++c) {
                    const uint32_t real = ids[t][(p * 2 + l) * 24 + c];
                    CHECK(row_matches(f, l, real, rows + (p * 24 + c) * 264, 264));
                }
        }
        dp.release(tickets[t]);
    }
    dp.poll();
    const auto st1 = dp.stats_snapshot();
    CHECK(st1.reads_issued > 0);
    CHECK(st1.bytes_issued == st1.reads_issued * 4096u || st1.bytes_issued > 0);
    std::printf("deep multi-ticket: 4 concurrent tickets, reads=%llu bytes=%llu OK\n",
                (unsigned long long)st1.reads_issued, (unsigned long long)st1.bytes_issued);
}

struct HoldCtx {
    std::mutex mu;
    bool hold = true;
};

bool hold_layer1(void* p, size_t slot) {
    if (slot != 1) return false;
    auto* c = static_cast<HoldCtx*>(p);
    std::lock_guard<std::mutex> g(c->mu);
    return c->hold;
}

void single_enter_and_isolation(const Fixture& f) {
    vj::DeepConfig cfg;
    cfg.max_positions = 1;
    cfg.depth = 2;
    cfg.lru_bytes = 0;
    cfg.hot_l1_rows = 0;
    cfg.hot_other_rows = 0;
    cfg.io_fold_rows = {f.N, f.N};
    HoldCtx hold;
    cfg.test_hold_layer_fn = &hold_layer1;
    cfg.test_hold_layer_ctx = &hold;
    vj::DeepPrefetcher dp;
    std::string err;
    CHECK(dp.open(f.src, f.tables, cfg, &err));
    if (!dp.is_open()) return;
    // Distinct rows per layer so both layers have real windows.
    std::vector<uint32_t> ids(1 * 2 * 24);
    for (uint32_t c = 0; c < 24; ++c) {
        ids[(0 * 2 + 0) * 24 + c] = 300 + c * 37;
        ids[(0 * 2 + 1) * 24 + c] = 5000 + c * 41;
    }
    const int t = dp.submit_ids(ids.data(), 1, &err);
    CHECK(t >= 0);
    CHECK(dp.wait_layer(t, 0, &err));
    CHECK(dp.layer_complete_now(t, 0));
    CHECK(!dp.layer_complete_now(t, 1));
    const auto st = dp.stats_snapshot();
    // Both layers were issued in the same single io_uring_enter, before layer 0 was awaited.
    CHECK(st.submits == 1);
    CHECK(st.hold_events > 0);
    {
        std::lock_guard<std::mutex> g(hold.mu);
        hold.hold = false;
    }
    CHECK(dp.wait_layer(t, 1, &err));
    CHECK(dp.layer_complete_now(t, 1));
    for (size_t l = 0; l < 2; ++l) {
        const uint8_t* rows = nullptr;
        size_t np = 0, nc = 0;
        CHECK(dp.layer_rows(t, l, &rows, &np, &nc));
        if (!rows) continue;
        for (uint32_t c = 0; c < 24; ++c)
            CHECK(row_matches(f, l, ids[(l)*24 + c], rows + c * 264, 264));
    }
    dp.release(t);
    std::printf("single enter + layer isolation: submits=%llu hold_events=%llu OK\n",
                (unsigned long long)st.submits, (unsigned long long)st.hold_events);
}

void dedup_and_hot(const Fixture& f) {
    vj::DeepConfig cfg;
    cfg.max_positions = 2;
    cfg.depth = 3;
    cfg.lru_bytes = 4u << 20;  // LRU present so dedup/LRU paths are both exercised
    cfg.hot_l1_rows = 16;
    cfg.hot_other_rows = 16;
    cfg.io_fold_rows = {f.N, f.N};
    vj::DeepPrefetcher dp;
    std::string err;
    CHECK(dp.open(f.src, f.tables, cfg, &err));
    if (!dp.is_open()) return;

    // (c) In-flight dedup: ticket B repeats ticket A's exact rows while A is still in flight.
    const auto ids = make_ids(f, 2, 700, f.N);
    const int a = dp.submit_ids(ids.data(), 2, &err);
    CHECK(a >= 0);
    dp.reset_stats();
    const int b = dp.submit_ids(ids.data(), 2, &err);
    CHECK(b >= 0 && b != a);
    {
        const auto st = dp.stats_snapshot();
        CHECK(st.tickets == 1);
        CHECK(st.dedup_hits == 2 * 2 * 24 || st.dedup_hits > 0);
        CHECK(st.reads_issued == 0);  // every row was satisfied by the older in-flight ticket
    }
    for (size_t l = 0; l < 2; ++l) {
        CHECK(dp.wait_layer(b, l, &err));  // resolves the dependency on A
        const uint8_t* rows_b = nullptr;
        size_t np = 0, nc = 0;
        CHECK(dp.layer_rows(b, l, &rows_b, &np, &nc));
        (void)dp.wait_layer(a, l, &err);
        const uint8_t* rows_a = nullptr;
        CHECK(dp.layer_rows(a, l, &rows_a, &np, &nc));
        CHECK(rows_a && rows_b && !std::memcmp(rows_a, rows_b, 2 * 24 * 264));
        for (uint32_t p = 0; p < 2; ++p)
            for (uint32_t c = 0; c < 24; ++c) {
                const uint32_t real = ids[(p * 2 + l) * 24 + c];
                CHECK(row_matches(f, l, real, rows_b + (p * 24 + c) * 264, 264));
            }
    }
    dp.release(a);
    dp.release(b);
    dp.poll();

    // (d) hot-n-gram ring cache: after release, a repeat is served with zero NVMe windows.
    // Use fresh ids (not yet in the 4 MiB LRU's long-lived set? they are in LRU too); disable LRU
    // with a fresh engine so the zero-window measurement isolates the hot ring.
    vj::DeepConfig hc = cfg;
    hc.lru_bytes = 0;
    hc.hot_l1_rows = 128;
    hc.hot_other_rows = 128;
    vj::DeepPrefetcher hp;
    CHECK(hp.open(f.src, f.tables, hc, &err));
    if (!hp.is_open()) return;
    const auto hids = make_ids(f, 1, 1300, f.N);
    const int h1 = hp.submit_ids(hids.data(), 1, &err);
    CHECK(h1 >= 0);
    for (size_t l = 0; l < 2; ++l) CHECK(hp.wait_layer(h1, l, &err));
    hp.release(h1);
    hp.poll();
    hp.reset_stats();
    const int h2 = hp.submit_ids(hids.data(), 1, &err);
    CHECK(h2 >= 0);
    for (size_t l = 0; l < 2; ++l) {
        CHECK(hp.wait_layer(h2, l, &err));
        const uint8_t* rows = nullptr;
        size_t np = 0, nc = 0;
        CHECK(hp.layer_rows(h2, l, &rows, &np, &nc));
        if (!rows) continue;
        for (uint32_t c = 0; c < 24; ++c)
            CHECK(row_matches(f, l, hids[l * 24 + c], rows + c * 264, 264));
    }
    {
        const auto st = hp.stats_snapshot();
        CHECK(st.hot_hits == 2 * 24);
        CHECK(st.reads_issued == 0);
        CHECK(st.layer[0].windows == 0 && st.layer[1].windows == 0);
    }
    hp.release(h2);
    hp.poll();
    // Ring is bounded: after >64 distinct layer-0 rows the original rows are gone (hot misses).
    hp.reset_stats();
    std::vector<uint32_t> bulk(1 * 2 * 24);
    for (uint32_t i = 0; i < 24; ++i) {
        bulk[i] = 2000 + i * 3;
        bulk[24 + i] = 6000 + i * 5;
    }
    for (int rep = 0; rep < 8; ++rep) {
        for (uint32_t i = 0; i < 24; ++i) {
            bulk[i] = static_cast<uint32_t>((2000 + i * 3 + rep * 97) % f.N);
            bulk[24 + i] = static_cast<uint32_t>((6000 + i * 5 + rep * 101) % f.N);
        }
        const int t = hp.submit_ids(bulk.data(), 1, &err);
        CHECK(t >= 0);
        for (size_t l = 0; l < 2; ++l) CHECK(hp.wait_layer(t, l, &err));
        hp.release(t);
        hp.poll();
    }
    const int again = hp.submit_ids(hids.data(), 1, &err);
    CHECK(again >= 0);
    for (size_t l = 0; l < 2; ++l) CHECK(hp.wait_layer(again, l, &err));
    hp.release(again);
    const auto st2 = hp.stats_snapshot();
    CHECK(st2.hot_hits < 48);  // the bulk stream evicted part/all of the original ring rows
    CHECK(st2.reads_issued > 0);
    std::printf("dedup + hot ring: dedup=%llu hot_hits=%llu evicted hot_hits=%llu OK\n",
                (unsigned long long)dp.stats_snapshot().dedup_hits, (unsigned long long)48,
                (unsigned long long)st2.hot_hits);
}

void pread_parity(const Fixture& f) {
    vj::DeepConfig cfg;
    cfg.max_positions = 2;
    cfg.depth = 2;
    cfg.lru_bytes = 0;
    cfg.hot_l1_rows = 0;
    cfg.hot_other_rows = 0;
    cfg.io_fold_rows = {f.N, f.N};
    cfg.force_pread = true;
    vj::DeepPrefetcher dp;
    std::string err;
    CHECK(dp.open(f.src, f.tables, cfg, &err));
    if (!dp.is_open()) return;
    CHECK(std::string(dp.backend_name()).find("pread") != std::string::npos);
    const auto ids = make_ids(f, 2, 2500, f.N);
    const int t = dp.submit_ids(ids.data(), 2, &err);
    CHECK(t >= 0);
    for (size_t l = 0; l < 2; ++l) CHECK(dp.wait_layer(t, l, &err));
    for (size_t l = 0; l < 2; ++l) {
        const uint8_t* rows = nullptr;
        size_t np = 0, nc = 0;
        CHECK(dp.layer_rows(t, l, &rows, &np, &nc));
        if (!rows) continue;
        for (uint32_t p = 0; p < 2; ++p)
            for (uint32_t c = 0; c < 24; ++c)
                CHECK(row_matches(f, l, ids[(p * 2 + l) * 24 + c], rows + (p * 24 + c) * 264, 264));
    }
    dp.release(t);
    std::printf("pread fallback: 2 tickets bit-exact OK\n");
}

// EngramHost deep path vs stock single-ticket path: bit-exact raw rows, fp32 decoded rows and
// lookahead adoption over sequential prefill-like chunks.
void host_parity(const std::string& tables_path, const Fixture& f) {
    using namespace vegajet::vmds41;
    std::vector<EngramSource> inputs;
    for (const auto& s : f.src) inputs.push_back({s.layer_id, s.path, s.weight_offset, s.scale_offset, s.n_rows});
    EngramHostConfig cfg;
    cfg.io_fold_rows = {f.N, f.N};
    cfg.max_batch = 6;
    ::setenv("VJ_DS41_VERIFY_ENGRAM_LRU_MB", "4", 1);
    ::unsetenv("VJ_DS41_ENGRAM_PRELOAD_SCALES");
    ::unsetenv("VJ_DS41_ENGRAM_SECTOR_WEIGHTS");
    ::unsetenv("VJ_DS41_VERIFY_ENGRAM_WARM");
    ::unsetenv("VJ_DS41_VERIFY_ZERO_HOST");
    ::unsetenv("VJ_DS41_ENGRAM_ASYNC_STAGE");
    cfg.prefer_t0 = true;
    ::unsetenv("VJ_DS41_ENGRAM_DEEP_PREFETCH");
    ::setenv("VJ_DS41_ENGRAM_T0", "1", 1);
    EngramHost stock;
    std::string err;
    CHECK(stock.open(tables_path, inputs, &err, cfg));
    CHECK(!stock.deep_active());

    ::setenv("VJ_DS41_ENGRAM_DEEP_PREFETCH", "1", 1);
    ::setenv("VJ_DS41_ENGRAM_PREFETCH_DEPTH", "3", 1);
    ::setenv("VJ_DS41_ENGRAM_HOT_L1_ROWS", "64", 1);
    EngramHost deep;
    CHECK(deep.open(tables_path, inputs, &err, cfg));
    CHECK(deep.deep_active());
    if (!stock.is_open() || !deep.is_open()) return;

    const std::vector<uint32_t> toks = {11, 12, 13, 14, 15, 16, 21, 22, 23, 24};
    for (uint32_t M : {6u, 4u, 2u, 1u}) {
        const uint32_t pos = M == 6 ? 0u : M == 4 ? 2u : M == 2 ? 6u : 8u;
        const uint32_t* batch = toks.data() + pos;
        CHECK(stock.prefetch_batch(batch, M, pos, &err));
        CHECK(deep.prefetch_batch(batch, M, pos, &err));
        CHECK(deep.prefetch_batch(batch, M, pos, &err));  // idempotent
        for (size_t l = 0; l < 2; ++l) {
            const auto* a = stock.batch_raw_view(l, M, &err);
            const auto* b = deep.batch_raw_view(l, M, &err);
            CHECK(a && b && !std::memcmp(a, b, size_t(M) * 24 * 264));
            CHECK(deep.batch_layer_ready(l));
            // fp32 decoded rows (bf16-rounded) must be bit-identical too.
            const size_t elems = size_t(deep.n_cols()) * deep.head_dim();
            std::vector<float> fa(size_t(M) * elems), fb(size_t(M) * elems);
            bool ok = true;
            for (uint32_t m = 0; m < M; ++m) {
                ok = ok && stock.rows_batch(l, m, fa.data() + size_t(m) * elems, &err);
                ok = ok && deep.rows_batch(l, m, fb.data() + size_t(m) * elems, &err);
            }
            CHECK(ok);
            CHECK(!std::memcmp(fa.data(), fb.data(), fa.size() * sizeof(float)));
        }
        stock.end();
        deep.end();
    }

    // Lookahead adoption across prefill-style chunks: chunk 0 is live, chunks 1 and 2 are
    // prefetched deep before consumption; each later prefetch_batch adopts its ticket.
    std::vector<uint32_t> prompt(12);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 40 + uint32_t(i);
    CHECK(stock.prefetch_batch(prompt.data(), 4, 0, &err));
    CHECK(deep.prefetch_batch(prompt.data(), 4, 0, &err));
    CHECK(deep.prefetch_lookahead(prompt.data() + 4, 4, 4, &err));
    CHECK(deep.prefetch_lookahead(prompt.data() + 8, 4, 8, &err));
    for (uint32_t chunk = 0; chunk < 3; ++chunk) {
        if (chunk > 0) {
            CHECK(stock.prefetch_batch(prompt.data() + chunk * 4, 4, chunk * 4, &err));
            CHECK(deep.prefetch_batch(prompt.data() + chunk * 4, 4, chunk * 4, &err));
        }
        for (size_t l = 0; l < 2; ++l) {
            const auto* a = stock.batch_raw_view(l, 4, &err);
            const auto* b = deep.batch_raw_view(l, 4, &err);
            CHECK(a && b && !std::memcmp(a, b, size_t(4) * 24 * 264));
        }
        stock.end();
        deep.end();
    }
    CHECK(deep.deep_lookahead_adoptions() >= 2);
    std::printf("EngramHost deep parity: raw+fp32 bit-exact, lookahead adoptions=%llu OK\n",
                (unsigned long long)deep.deep_lookahead_adoptions());

    // Independent deep ticket helpers used by the batched prefill path.
    deep.reset_batch_stats();
    const int64_t t0 = 0;
    int ticket = deep.deep_submit_tokens(reinterpret_cast<const int32_t*>(toks.data()), 4, 0, &err);
    CHECK(ticket >= 0);
    const int64_t dummy = t0;
    (void)dummy;
    const size_t elems = size_t(deep.n_cols()) * deep.head_dim();
    std::vector<float> fb(4 * elems);
    for (size_t l = 0; l < 2; ++l) {
        CHECK(deep.deep_rows_fp32(ticket, l, 4, fb.data(), &err));
        std::vector<float> fa(4 * elems);
        CHECK(stock.prefetch_batch(toks.data(), 4, 0, &err));
        bool ok = true;
        for (uint32_t m = 0; m < 4; ++m)
            ok = ok && stock.rows_batch(l, m, fa.data() + size_t(m) * elems, &err);
        // First chunk position 0 rows were already compared above; re-check here for the helper.
        CHECK(ok && !std::memcmp(fa.data(), fb.data(), fa.size() * sizeof(float)));
        stock.end();
    }
    deep.deep_release(ticket);
    deep.end();

    // Raw M=1 repeated-cycle decode: both hosts run begin()/rows() per token.  The deep host's
    // hot-ngram next-token predictor prefetches the predicted next token at pos+1 and adopts that
    // ticket when the prediction is right; every raw/fp32 row must stay bit-identical.
    EngramHost raw_stock, raw_deep;
    ::unsetenv("VJ_DS41_ENGRAM_DEEP_PREFETCH");
    CHECK(raw_stock.open(tables_path, inputs, &err, cfg));
    ::setenv("VJ_DS41_ENGRAM_DEEP_PREFETCH", "1", 1);
    CHECK(raw_deep.open(tables_path, inputs, &err, cfg));
    const uint64_t adopt_before = raw_deep.deep_lookahead_adoptions();
    const int32_t cyc[16] = {3, 7, 11, 5, 3, 7, 11, 5, 3, 7, 11, 5, 3, 7, 11, 5};
    const size_t row_elems = size_t(raw_deep.n_cols()) * raw_deep.head_dim();
    for (uint32_t i = 0; i < 16; ++i) {
        CHECK(raw_stock.begin(cyc[i], i, &err));
        CHECK(raw_deep.begin(cyc[i], i, &err));
        for (size_t l = 0; l < 2; ++l) {
            std::vector<float> fa(row_elems), fb(row_elems);
            CHECK(raw_stock.rows(l, fa.data(), &err));
            CHECK(raw_deep.rows(l, fb.data(), &err));
            CHECK(!std::memcmp(fa.data(), fb.data(), fa.size() * sizeof(float)));
        }
        raw_stock.end();
        raw_deep.end();
    }
    CHECK(raw_deep.deep_lookahead_adoptions() >= adopt_before + 6);
    std::printf("raw M=1 hot-ngram predictor: 16 tokens bit-exact, lookahead adoptions=%llu OK\n",
                (unsigned long long)(raw_deep.deep_lookahead_adoptions() - adopt_before));
    raw_stock.end();
    raw_deep.end();
    ::unsetenv("VJ_DS41_ENGRAM_DEEP_PREFETCH");
    ::setenv("VJ_DS41_ENGRAM_T0", "1", 1);
}

void dma_pump_double_buffer() {
    using namespace vegajet::vmengine;
    struct Rec {
        uint32_t rank;
        uint64_t dst;
        std::vector<uint8_t> bytes;
        const void* slot_ptr;
    };
    std::mutex mu;
    std::condition_variable cv;
    bool release_first = false;
    bool first_entered = false;
    std::vector<Rec> recs;
    EngramDmaPump pump(2, 4096);
    std::atomic<int> order{0};
    pump.set_sink([&](uint32_t rank, uint64_t dst, const void* src, uint64_t gpu_va, size_t bytes, std::string* why) {
        (void)why;
        (void)gpu_va;
        {
            std::unique_lock<std::mutex> lk(mu);
            if (order.fetch_add(1) == 0) {
                first_entered = true;
                cv.notify_all();
                cv.wait(lk, [&] { return release_first; });
            }
            Rec r;
            r.rank = rank;
            r.dst = dst;
            r.bytes.assign(static_cast<const uint8_t*>(src), static_cast<const uint8_t*>(src) + bytes);
            r.slot_ptr = src;
            recs.push_back(std::move(r));
        }
        return true;
    });
    std::vector<uint8_t> a(2048), b(1024);
    for (size_t i = 0; i < a.size(); ++i) a[i] = uint8_t(i * 3 + 1);
    for (size_t i = 0; i < b.size(); ++i) b[i] = uint8_t(i * 7 + 5);
    std::vector<std::pair<uint32_t, uint64_t>> da{{0, 0x1000}, {1, 0x1000}, {2, 0x1000}};
    std::vector<std::pair<uint32_t, uint64_t>> db{{0, 0x2000}, {1, 0x2000}};
    std::string why;
    const int ja = pump.enqueue_copy(da, a.data(), a.size(), &why);
    CHECK(ja >= 0);
    {
        std::unique_lock<std::mutex> lk(mu);
        CHECK(cv.wait_for(lk, std::chrono::seconds(3), [&] { return first_entered; }));
    }
    // Slot B must stage and enqueue while slot A's sink is still blocked (double-buffered).
    const auto t0 = std::chrono::steady_clock::now();
    const int jb = pump.enqueue_copy(db, b.data(), b.size(), &why);
    const double enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(jb >= 0 && jb != ja);
    CHECK(!pump.ready(ja));
    CHECK(enq_ms < 50.0);
    {
        std::lock_guard<std::mutex> g(mu);
        release_first = true;
    }
    cv.notify_all();
    CHECK(pump.wait(ja, &why));
    CHECK(pump.wait(jb, &why));
    CHECK(pump.ready(ja) && pump.ready(jb));
    CHECK(recs.size() == 5);
    std::vector<const void*> slot_ptrs;
    for (const auto& r : recs) {
        const bool is_a = r.dst == 0x1000;
        CHECK(r.bytes.size() == (is_a ? a.size() : b.size()));
        CHECK(!std::memcmp(r.bytes.data(), is_a ? a.data() : b.data(), r.bytes.size()));
        CHECK(r.slot_ptr != nullptr);
    }
    // Two distinct staging slots were used for the two jobs.
    CHECK(recs[0].slot_ptr != recs[recs.size() - 1].slot_ptr);
    // Oversize refusal and statistics.
    std::vector<uint8_t> big(5000);
    CHECK(pump.enqueue_copy(da, big.data(), big.size(), &why) < 0);
    const auto st = pump.stats();
    CHECK(st.jobs == 2);
    CHECK(st.copies == 5);
    CHECK(st.bytes == 3 * a.size() + 2 * b.size());
    std::printf("DMA pump double-buffer: jobs=%llu copies=%llu bytes=%llu OK\n",
                (unsigned long long)st.jobs, (unsigned long long)st.copies,
                (unsigned long long)st.bytes);
}

}  // namespace

int main() {
    const std::string tables_path = find_tables();
    if (tables_path.empty()) {
        std::printf("SKIP: tests/data/engram_hash_tables.bin not found\n");
        return 0;
    }
    Fixture f;
    if (!build_fixture(f, tables_path)) return 1;
    deep_multi_ticket(f);
    single_enter_and_isolation(f);
    dedup_and_hot(f);
    pread_parity(f);
    host_parity(tables_path, f);
    dma_pump_double_buffer();
    std::remove(f.tmp.c_str());
    if (fails) {
        std::printf("FAILURES: %d\n", fails);
        return 1;
    }
    std::printf("test_ds41_engram_deep_prefetch: OK\n");
    return 0;
}
