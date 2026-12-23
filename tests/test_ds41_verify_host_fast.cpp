// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only host fast-path parity: real scheduling and I/O planners, mock AQL publication.
#include "core/ds41_tag_mri.hpp"
#include "core/engram_io.hpp"
#include "core/vj_engram_iouring.hpp"
#include "core/vm_ds41_engram_host.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

int ds41_verify_template_replay_test();

namespace {
using namespace vegajet::vmds41;
using namespace vegajet::vmengine;
int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); ++failures; } } while (0)

struct TempFile {
    char path[32] = "verify-host-fast-XXXXXX";
    int fd = ::mkstemp(path);
    ~TempFile() { if (fd >= 0) { ::close(fd); ::unlink(path); } }
    bool write(const std::vector<uint8_t>& bytes) const {
        if (fd < 0) return false;
        size_t off = 0;
        while (off < bytes.size()) {
            const ssize_t n = ::write(fd, bytes.data() + off, bytes.size() - off);
            if (n <= 0) return false;
            off += static_cast<size_t>(n);
        }
        return true;
    }
};

template <class T>
void put(std::vector<uint8_t>& bytes, size_t offset, T value) {
    std::memcpy(bytes.data() + offset, &value, sizeof value);
}

uint32_t crc32(const uint8_t* bytes, size_t len) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= bytes[i];
        for (size_t b = 0; b < 8; ++b) crc = (crc >> 1u) ^ (crc & 1u ? 0xedb88320u : 0u);
    }
    return ~crc;
}

bool engram_parity() {
    // Small real hash-table format: two layers, distinct bigram/trigram buckets, no row folding.
    TempFile hash, shard;
    constexpr uint32_t header = 2048, vocab = 32, rows = 36;
    constexpr size_t cols = 112, offsets = cols + 4 * vj::kMaxLayers * vj::kMaxHashCols;
    constexpr size_t multipliers = offsets + 4 * vj::kMaxLayers * vj::kMaxHashCols;
    std::vector<uint8_t> blob(header + vocab * 4);
    std::memcpy(blob.data(), "VJENGTB\0", 8);
    const uint32_t fields[]{1, header, vocab, vocab, 3, 2, 1, 256, 2, rows, 0, 0, 264, 256};
    std::memcpy(blob.data() + 8, fields, sizeof fields);
    std::vector<EngramSource> src(2);
    std::vector<uint8_t> data(4096 * 9);
    for (size_t l = 0; l < 2; ++l) {
        const uint32_t layer = l == 0 ? 1u : 14u;
        put(blob, 80 + l * 4, layer);
        put(blob, 96 + l * 4, rows);
        put(blob, cols + 4 * l * vj::kMaxHashCols, 17u);
        put(blob, cols + 4 * (l * vj::kMaxHashCols + 1), 19u);
        put(blob, offsets + 4 * (l * vj::kMaxHashCols + 1), 17u);
        for (size_t k = 0; k < 3; ++k) put(blob, multipliers + 8 * (l * vj::kMaxNgram + k), uint64_t(3 + 2*k + 6*l));
        const size_t w = (1 + l * 4) * 4096, s = w + 3 * 4096;
        src[l] = {layer, shard.path, w, s, rows};
        for (size_t r = 0; r < rows; ++r) {
            for (size_t d = 0; d < 256; ++d)
                data[w + r * 256 + d] = uint8_t(16 + (r * 41 + d * 17 + l) % 103);
            for (size_t b = 0; b < 8; ++b) data[s + r * 8 + b] = uint8_t(126 + (r + b + l) % 4);
        }
    }
    for (uint32_t i = 0; i < vocab; ++i) put(blob, header + i * 4u, i);
    put(blob, header - 24, uint64_t(header));
    put(blob, header - 16, vocab * 4u);
    put(blob, header - 12, crc32(blob.data() + header, vocab * 4u));
    if (!hash.write(blob) || !shard.write(data)) return false;

    ::unsetenv("VJ_DS41_ENGRAM_T0");
    ::unsetenv("VJ_DS41_ENGRAM_ASYNC_STAGE");
    EngramHost mixed, serial;
    EngramHostConfig cfg;
    cfg.max_batch = 6;
    cfg.lru_bytes = 0;
    std::string err;
    const auto ok = [&](bool result) {
        if (!result) std::fprintf(stderr, "Engram fixture: %s\n", err.c_str());
        return result;
    };
    if (!ok(mixed.open(hash.path, src, &err, cfg)) || !ok(serial.open(hash.path, src, &err, cfg))) return false;
    CHECK(!mixed.t0_active() && !mixed.batch_path_active());
    constexpr size_t elems = 2 * 256;
    using Row = std::array<float, elems>;
    const auto one = [&](EngramHost& host, uint32_t tok, uint32_t pos, std::array<Row, 2>& out) {
        const bool got = host.begin(tok, pos, &err) && host.rows(0, out[0].data(), &err) && host.rows(1, out[1].data(), &err);
        host.end();
        return got;
    };
    const auto parity = [](const Row& a, const Row& b) { return std::memcmp(a.data(), b.data(), elems * sizeof(float)) == 0; };
    std::array<Row, 2> a{}, b{};
    for (uint32_t pos = 0; pos < 9; ++pos) {
        if (!ok(one(mixed, pos + 7, pos, a)) || !ok(one(serial, pos + 7, pos, b))) return false;
    }
    const uint32_t draft[]{2, 25, 4, 17, 6, 9};
    CHECK(!mixed.prefetch_batch(draft, 7, 9, &err)); // refuses before reading the shorter buffer
    for (uint32_t M = 2; M <= 6; ++M) {
        constexpr uint32_t pos = 9;
        std::vector<std::array<Row, 2>> want(M);
        for (uint32_t m = 0; m < M; ++m)
            if (!ok(one(serial, draft[m], pos + m, want[m]))) return false;
        mixed.reset_batch_stats();
        if (!ok(mixed.prefetch_batch(draft, M, pos, &err))) return false;
        for (size_t l = 0; l < 2; ++l)
            for (uint32_t m = 0; m < M; ++m) {
                Row got;
                if (!ok(mixed.rows_batch(l, m, got.data(), &err))) return false;
                CHECK(parity(got, want[m][l]));
                if (m == 0 && l == 0) {
                    got[33] += 1.0f;
                    CHECK(!parity(got, want[m][l])); // deliberate byte-parity negative control
                }
            }
        mixed.end();
        const auto stats = mixed.batch_stats();
        CHECK(stats.steps == 1 && stats.tokens == M && stats.submits == 1);
        // Retry at the first rejected row. The next serial begin() needs the accepted prefix of the batch.
        if (!ok(one(mixed, 31, pos + 1, a)) || !ok(one(serial, 31, pos + 1, b))) return false;
        CHECK(parity(a[0], b[0]) && parity(a[1], b[1]));
        CHECK(!parity(a[0], want[1][0]) || !parity(a[1], want[1][1]));
    }
    if (!ok(mixed.prefetch_batch(draft, 6, 9, &err))) return false;
    mixed.end(); // early return after prefetch, no rows consumed
    CHECK(!mixed.rows_batch(0, 0, a[0].data(), &err));
    return ok(one(mixed, draft[0], 9, a)) && ok(one(serial, draft[0], 9, b)) &&
           parity(a[0], b[0]) && parity(a[1], b[1]);
}

uint8_t warm_pat(uint64_t o) {
    uint64_t h = o * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return uint8_t(h);
}

// Synthetic two-layer Engram fixture with production geometry: layers 1/14, max_ngram=3,
// n_heads=12 -> 24 hash columns, head_dim=256, row_bytes=264 (256B payload + 8B E8M0 scales),
// ~25k rows per layer packed as split two-region shards (4096-aligned windows).
struct WarmFixture {
    TempFile hash, shard;
    std::vector<EngramSource> src;
    uint32_t rows[2] = {0, 0};
    uint32_t cols = 24, hdim = 256;
    bool build() {
        constexpr uint32_t header = 2048, vocab = 64, compressed = 64, max_ngram = 3, n_layers = 2;
        constexpr uint32_t n_heads = 12, ncols = 24, hdim_ = 256, rbytes = 264, ebytes = 256;
        constexpr size_t kCol = 112;
        constexpr size_t kOff = kCol + 4 * vj::kMaxLayers * vj::kMaxHashCols;
        constexpr size_t kMul = kOff + 4 * vj::kMaxLayers * vj::kMaxHashCols;
        const uint32_t prime0[ncols] = {1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069,
                                        1087, 1091, 1093, 1097, 1103, 1109, 1117, 1123, 1129, 1151, 1153, 1163};
        const uint32_t prime1[ncols] = {1213, 1217, 1223, 1229, 1231, 1237, 1249, 1259, 1277, 1279, 1283, 1289,
                                        1291, 1297, 1301, 1303, 1307, 1319, 1321, 1327, 1361, 1367, 1373, 1381};
        for (uint32_t c = 0; c < ncols; ++c) { rows[0] += prime0[c]; rows[1] += prime1[c]; }
        cols = ncols;
        hdim = hdim_;
        std::vector<uint8_t> blob(header + vocab * 4, 0);
        auto w32 = [&](size_t o, uint32_t v) { std::memcpy(blob.data() + o, &v, 4); };
        auto w64 = [&](size_t o, uint64_t v) { std::memcpy(blob.data() + o, &v, 8); };
        std::memcpy(blob.data(), "VJENGTB\0", 8);
        w32(8, 1); w32(12, header); w32(16, vocab); w32(20, compressed); w32(24, max_ngram);
        w32(28, n_layers); w32(32, n_heads); w32(36, hdim_); w32(40, ncols);
        w32(44, rows[0]); w32(52, 0); w32(56, rbytes); w32(60, ebytes);
        w32(80, 1u); w32(84, 14u);
        w32(96, rows[0]); w32(100, rows[1]);
        const uint32_t* primes[2] = {prime0, prime1};
        for (uint32_t l = 0; l < n_layers; ++l) {
            uint32_t expect = 0;
            for (uint32_t c = 0; c < ncols; ++c) {
                w32(kCol + 4 * (l * vj::kMaxHashCols + c), primes[l][c]);
                w32(kOff + 4 * (l * vj::kMaxHashCols + c), expect);
                expect += primes[l][c];
            }
            for (uint32_t k = 0; k < vj::kMaxNgram; ++k)
                w64(kMul + 8 * (l * vj::kMaxNgram + k), uint64_t(3 + 2 * k + 6 * l));
        }
        for (uint32_t i = 0; i < vocab; ++i) w32(header + i * 4u, i);  // token -> compressed id
        w64(header - 24, uint64_t(header));
        w32(header - 16, vocab * 4u);
        w32(header - 12, crc32(blob.data() + header, vocab * 4u));
        if (!hash.write(blob)) return false;

        size_t w_off[2], s_off[2];
        size_t off = 8192;
        for (uint32_t l = 0; l < n_layers; ++l) {
            w_off[l] = off;
            off += size_t(rows[l]) * 256;
            off = (off + 4095u) & ~size_t(4095u);
            s_off[l] = off;
            off += size_t(rows[l]) * 8;
            off = (off + 4095u) & ~size_t(4095u);
        }
        off += 8192;  // tail padding for aligned O_DIRECT windows
        std::vector<uint8_t> data(off);
        for (size_t i = 0; i < off; ++i) data[i] = warm_pat(i);
        if (!shard.write(data)) return false;
        src.resize(2);
        for (uint32_t l = 0; l < n_layers; ++l)
            src[l] = {l == 0 ? 1u : 14u, shard.path, w_off[l], s_off[l], rows[l]};
        return true;
    }
};

struct RefRows {
    std::vector<std::vector<float>> rows;  // [pos][layer][cols*dim]
};

// Time the warm gather gate: pass 1 = cold batched gather, pass 2 = identical repeated step.
bool gather_step(EngramHost& host, EngramWarmGather& warm, const uint32_t* toks, uint32_t M, uint32_t pos,
                 std::string* why, bool* hit_out) {
    const bool hit = warm.begin_step(&host, toks, M, pos, why);
    if (hit_out) *hit_out = hit;
    if (hit) return true;
    if (!host.prefetch_batch(toks, M, pos, why)) return false;
    const uint64_t elems = uint64_t(host.n_cols()) * host.head_dim();
    float* dst = warm.rows_mutable();
    for (size_t e = 0; e < host.layers(); ++e)
        for (uint32_t m = 0; m < M; ++m)
            if (!host.rows_batch(e, m, dst + (e * M + m) * elems, why)) { host.end(); return false; }
    host.end();
    warm.finish_step(&host);
    return true;
}

bool warm_gather_gate() {
    using namespace vegajet::vmengine;
    WarmFixture fx;
    if (!fx.build()) { std::fprintf(stderr, "warm fixture build failed\n"); return false; }
    ::setenv("VJ_DS41_VERIFY_ENGRAM_WARM", "1", 1);
    ::unsetenv("VJ_DS41_VERIFY_ENGRAM_LRU_MB");
    ::unsetenv("VJ_DS41_VERIFY_ENGRAM_PIN_MB");
    ::unsetenv("VJ_DS41_ENGRAM_T0");
    ::unsetenv("VJ_DS41_ENGRAM_ASYNC_STAGE");
    const size_t want_lru = size_t(8) << 30;
    const size_t pin_budget = ds41_verify_engram_pin_bytes();
    const size_t eff_lru = ds41_verify_engram_lru_bytes(want_lru);
    CHECK(pin_budget == (size_t(64) << 20));
    CHECK(eff_lru > 0 && eff_lru + pin_budget <= (size_t(8) << 30));

    EngramHostConfig wcfg;
    wcfg.max_batch = 12;
    wcfg.lru_bytes = want_lru;
    std::string err;
    EngramHost warm;
    if (!warm.open(fx.hash.path, fx.src, &err, wcfg)) {
        std::fprintf(stderr, "warm open: %s\n", err.c_str());
        return false;
    }
    CHECK(warm.max_batch() == 12u);
    CHECK(warm.n_cols() == 24u && warm.head_dim() == 256u && warm.layers() == 2u);

    EngramHostConfig pcfg;
    pcfg.max_batch = 12;
    pcfg.lru_bytes = 0;
    EngramHost plain;
    if (!plain.open(fx.hash.path, fx.src, &err, pcfg)) {
        std::fprintf(stderr, "plain open: %s\n", err.c_str());
        return false;
    }
    CHECK(!plain.t0_active());

    // Fixed 64-token stream: every position always plans the same n-gram ids, so chunking by M
    // cannot change the result and the serial reference is comparable position by position.
    constexpr uint32_t kStream = 64;
    std::vector<uint32_t> stream(kStream);
    for (uint32_t i = 0; i < kStream; ++i) stream[i] = (i * 37u + 11u) & 63u;
    const uint64_t elems = uint64_t(warm.n_cols()) * warm.head_dim();
    const uint64_t row_bytes = elems * sizeof(float);

    // ---- Root-cause repro: today's default zero-flag verify route (serial begin()/rows() on the
    // raw EngramStreamer, no host row LRU, blocking O_DIRECT per token) and byte-parity reference.
    std::vector<std::vector<float>> ref(size_t(kStream) * 2, std::vector<float>(elems));
    std::vector<double> serial_ms(kStream);
    for (uint32_t p = 0; p < kStream; ++p) {
        const auto t0 = std::chrono::steady_clock::now();
        EngramHost* h = &plain;
        const bool ok = h->begin(static_cast<int32_t>(stream[p]), p, &err) &&
                        h->rows(0, ref[size_t(p) * 2 + 0].data(), &err) &&
                        h->rows(1, ref[size_t(p) * 2 + 1].data(), &err);
        h->end();
        serial_ms[p] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) { std::fprintf(stderr, "serial ref p=%u: %s\n", p, err.c_str()); return false; }
    }
    double serial_total = 0, serial_max = 0;
    for (double v : serial_ms) { serial_total += v; serial_max = std::max(serial_max, v); }
    // A repeated identical stream on the serial route still burns NVMe reads: no LRU there.
    double serial_again = 0;
    std::vector<float> serial_tmp(2 * size_t(elems));
    for (uint32_t p = 0; p < 8; ++p) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!plain.begin(static_cast<int32_t>(stream[p]), p, &err) ||
            !plain.rows(0, serial_tmp.data(), &err) ||
            !plain.rows(1, serial_tmp.data() + elems, &err)) return false;
        plain.end();
        serial_again += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    std::printf("[warm-gather] legacy serial route (today zero-flag default): 64 tokens %.3f ms total, "
                "%.4f ms/token max=%.4f ms; repeat 8 tokens %.3f ms (no LRU on the streamer route)\n",
                serial_total, serial_total / 64.0, serial_max, serial_again);

    EngramWarmGather& wg = EngramWarmGather::for_host(&warm);
    wg.clear();
    wg.reset_stats();

    for (uint32_t M : {3u, 4u, 5u, 6u, 12u}) {
        const uint32_t steps = (M == 12u) ? 3u : 4u;
        std::vector<std::vector<float>> pass1(static_cast<size_t>(steps));
        std::vector<const float*> p1_ptrs(size_t(steps), nullptr);
        wg.reset_stats();
        // --- pass 1: cold batched gather (T0 single submission + host row LRU), decode into the
        // pinned step buffer; uploaded bytes compared bit-exact with the serial reference.
        double p1_cpu = 0;
        for (uint32_t k = 0; k < steps; ++k) {
            const uint32_t pos = k * M;
            bool hit = false;
            std::string why;
            if (!gather_step(warm, wg, stream.data() + pos, M, pos, &why, &hit)) {
                std::fprintf(stderr, "warm pass1 M=%u pos=%u: %s\n", M, pos, why.c_str());
                return false;
            }
            CHECK(!hit);
            p1_ptrs[k] = wg.rows();
            pass1[k].assign(wg.rows(), wg.rows() + wg.rows_floats());
            // Uploaded bytes (pinned layout [layer][m][elems]) == serial reference for pos..pos+M-1.
            for (size_t e = 0; e < 2; ++e)
                for (uint32_t m = 0; m < M; ++m)
                    CHECK(std::memcmp(pass1[k].data() + (e * M + m) * elems,
                                      ref[size_t(pos + m) * 2 + e].data(), row_bytes) == 0);
            p1_cpu += wg.step_mri().gather_cpu_ms;
        }
        const EngramWarmCounters c1 = wg.counters();
        CHECK(c1.batch_steps == steps && c1.async_steps == steps && c1.sync_steps == 0);
        CHECK(c1.pinned_hits == 0 && c1.row_memcpy_bytes == size_t(steps) * 2 * M * row_bytes);
        CHECK(wg.step_mri().path != nullptr);

        // --- pass 2: identical step sequence, second pass -> 0 NVMe reads, 0 row memcpy, 0 alloc.
        wg.reset_stats();
        std::vector<const float*> ptrs(size_t(steps), nullptr);
        double p2_max_ms = 0, p2_total_ms = 0;
        const auto wall0 = std::chrono::steady_clock::now();
        for (uint32_t k = 0; k < steps; ++k) {
            const uint32_t pos = k * M;
            bool hit = false;
            std::string why;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = wg.begin_step(&warm, stream.data() + pos, M, pos, &why);
            const double wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            CHECK(ok);
            hit = ok;
            CHECK(hit);
            CHECK(wg.step_mri().pinned_hit == 1 && std::strcmp(wg.step_mri().path, "pinned-hit") == 0);
            CHECK(wg.step_mri().lru_hits == 0 && wg.step_mri().lru_misses == 0 &&
                  wg.step_mri().reads == 0 && wg.step_mri().bytes_read == 0 &&
                  wg.step_mri().memcpy_bytes == 0);
            const double cpu_ms = wg.step_mri().gather_cpu_ms;
            p2_max_ms = std::max(p2_max_ms, std::max(cpu_ms, wall_ms));
            p2_total_ms += wall_ms;
            CHECK(cpu_ms <= 0.15);
            CHECK(wall_ms <= 0.15);
            // The upload source is the same pinned buffer and the bytes are byte-identical.
            ptrs[k] = wg.rows();
            CHECK(ptrs[k] == p1_ptrs[k]);  // same pinned buffer, zero copy
            CHECK(wg.rows_bytes() == pass1[k].size() * sizeof(float));
            CHECK(std::memcmp(wg.rows(), pass1[k].data(), wg.rows_bytes()) == 0);
            for (size_t e = 0; e < 2; ++e)
                for (uint32_t m = 0; m < M; ++m)
                    CHECK(std::memcmp(wg.rows() + (e * M + m) * elems, ref[size_t(pos + m) * 2 + e].data(),
                                      row_bytes) == 0);
        }
        const double pass2_wall = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wall0).count();
        const EngramWarmCounters c2 = wg.counters();
        CHECK(c2.pinned_hits == steps);
        CHECK(c2.nvme_reads == 0 && c2.nvme_bytes == 0 && c2.row_memcpy_bytes == 0);
        CHECK(c2.batch_steps == 0 && c2.lru_hits == 0 && c2.lru_misses == 0);
        CHECK(c2.upload_bytes == 0);  // upload is counted by the engine's upload_engram_layer
        CHECK(wg.pinned_bytes() <= pin_budget);
        std::printf("[warm-gather] M=%2u pass1: steps=%u lru_hits=%llu misses=%llu reads=%llu bytes=%llu "
                    "memcpy=%llu cpu=%.4f ms | pass2: pinned_hits=%llu reads=0 memcpy=0 lru_hits=0 "
                    "max_step=%.4f ms total=%.4f ms path=%s async=%d\n",
                    M, steps, (unsigned long long)c1.lru_hits, (unsigned long long)c1.lru_misses,
                    (unsigned long long)c1.nvme_reads, (unsigned long long)c1.nvme_bytes,
                    (unsigned long long)c1.row_memcpy_bytes, p1_cpu, (unsigned long long)c2.pinned_hits,
                    p2_max_ms, pass2_wall, wg.step_mri().path, int(wg.step_mri().async));
    }

    // ---- Draft-token prefetch hook (callable from the DSpark window).
    {
        wg.reset_stats();
        // Already-pinned step: the hook is a no-op (no I/O, no batch submit).
        const uint64_t steps_before = warm.batch_stats().steps;
        std::string why;
        const uint32_t M = 3, pos = 0;
        CHECK(ds41_engram_prefetch_draft(&warm, stream.data() + pos, M, pos, &why));
        CHECK(warm.batch_stats().steps == steps_before);
        CHECK(wg.counters().draft_pinned_skips == 1 && wg.counters().draft_prefetches == 0);
        // Cold step: the hook arms ONE batched submission and the verify step adopts it.
        const uint32_t dm = 6, dpos = 36;
        const uint64_t steps0 = warm.batch_stats().steps;
        CHECK(ds41_engram_prefetch_draft(&warm, stream.data() + dpos, dm, dpos, &why));
        const uint64_t steps1 = warm.batch_stats().steps;
        CHECK(steps1 == steps0 + 1);
        CHECK(wg.counters().draft_prefetches == 1);
        const bool hit = wg.begin_step(&warm, stream.data() + dpos, dm, dpos, &why);
        CHECK(!hit);
        CHECK(warm.prefetch_batch(stream.data() + dpos, dm, dpos, &why));  // adopts the in-flight batch
        CHECK(warm.batch_stats().steps == steps1);                         // no second submission
        float* dst = wg.rows_mutable();
        for (size_t e = 0; e < warm.layers(); ++e)
            for (uint32_t m = 0; m < dm; ++m)
                CHECK(warm.rows_batch(e, m, dst + (e * dm + m) * elems, &why));
        warm.end();
        wg.finish_step(&warm);
        for (size_t e = 0; e < 2; ++e)
            for (uint32_t m = 0; m < dm; ++m)
                CHECK(std::memcmp(wg.rows() + (e * dm + m) * elems, ref[size_t(dpos + m) * 2 + e].data(),
                                  row_bytes) == 0);
        CHECK(wg.counters().draft_prefetches == 1);
        CHECK(!ds41_engram_prefetch_draft(nullptr, stream.data(), dm, dpos, &why));
        std::printf("[warm-gather] draft hook: pinned-skip=1 cold-armed=%llu adopt-no-resubmit=1 M=6 bytes-exact\n",
                    (unsigned long long)wg.counters().draft_prefetches);
    }
    ::unsetenv("VJ_DS41_VERIFY_ENGRAM_WARM");
    return true;
}

bool mri_and_packets() {
    TempFile log;
    if (log.fd < 0) return false;
    std::fflush(stderr);
    const int old_stderr = ::dup(STDERR_FILENO);
    if (old_stderr < 0) return false;
    if (::dup2(log.fd, STDERR_FILENO) < 0) { ::close(old_stderr); return false; }
    const int replay_failures = ds41_verify_template_replay_test();
    std::fflush(stderr);
    const bool restored = ::dup2(old_stderr, STDERR_FILENO) >= 0;
    ::close(old_stderr);
    std::string output;
    if (::lseek(log.fd, 0, SEEK_SET) < 0) return false;
    char buf[4096];
    for (ssize_t n; (n = ::read(log.fd, buf, sizeof buf)) > 0;) output.append(buf, static_cast<size_t>(n));
    std::fputs(output.c_str(), stderr);
    for (const char* marker : {"rank0 GPU (incl. stamp overhead) M=4", "rank0 GPU (incl. stamp overhead) M=6",
                               "rank0 emitted", "gather_ms=", "expansion_ms=", "preflight_ms=", "upload_ms=",
                               "submit_ms=", "gpu_wait_ms=", "readback+undo_ms=",
                               "template_hits=123 template_builds=0", "engram_path=", "engram_async=",
                               "engram_lru_hits=", "engram_lru_misses=", "engram_nvme_reads=",
                               "engram_bytes_read=", "engram_memcpy_bytes=", "engram_pinned_hit="})
        CHECK(output.find(marker) != std::string::npos);
    return restored && replay_failures == 0;
}
} // namespace

int main() {
    CHECK(engram_parity());
    std::vector<uint64_t> elapsed;
    CHECK(vegajet::ds41tagmri::join_verify_slices({10, 20, 35, 1000, 1020}, 3, 2, elapsed));
    CHECK((elapsed == std::vector<uint64_t>{0, 10, 25, 45}));
    CHECK(!vegajet::ds41tagmri::join_verify_slices({10, 20, 35, 1000, 0}, 3, 2, elapsed));
    CHECK(mri_and_packets());
    CHECK(warm_gather_gate());
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
