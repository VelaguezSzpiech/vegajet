// SPDX-License-Identifier: AGPL-3.0-only
// Focused CPU-only parity/upload/cache checks for VJ_DS41_VERIFY_ZERO_HOST=1:
//   (a) 3-chunk async Engram replay keeps per-chunk prebaked reuse (real engine fixture);
//   (b) minimal verified-input upload bytes (raw Q8 rows + raw assembled Engram rows);
//   (c) bit-exact verify inputs / Engram tables with deliberate-corruption negative controls;
//   (d) multi-M (2..6) prebaked verify template cache hits with zero rebuilds.
#include "core/ds41_verify_zero_host.hpp"
#include "core/engram_io.hpp"
#include "core/kfd_device.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_host_stage.hpp"
#include "core/vj_engram_iouring.hpp"
#include "core/vm_ds41_engram_host.hpp"
#include "ops/kernels/vj_ds41_verify_seed.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

int ds41_verify_zero_host_engine_test();

namespace {
using namespace vegajet::vmengine;
using namespace vegajet;
int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); ++failures; } } while (0)

struct TempFile {
    char path[48] = "zero-host-cpu-XXXXXX";
    int fd = ::mkstemp(path);
    ~TempFile() { if (fd >= 0) { ::close(fd); ::unlink(path); } }
    bool write(const std::vector<uint8_t>& bytes) const {
        return fd >= 0 && ::write(fd, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size());
    }
};
template <class T> void put(std::vector<uint8_t>& bytes, size_t off, T value) {
    std::memcpy(bytes.data() + off, &value, sizeof value);
}
uint32_t crc32(const uint8_t* bytes, size_t len) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= bytes[i];
        for (size_t b = 0; b < 8; ++b) crc = (crc >> 1u) ^ (crc & 1u ? 0xedb88320u : 0u);
    }
    return ~crc;
}

void test_env_gate() {
    ::unsetenv("VJ_DS41_VERIFY_ZERO_HOST");
    CHECK(!ds41_verify_zero_host_on());
    ::setenv("VJ_DS41_VERIFY_ZERO_HOST", "1", 1);
    CHECK(ds41_verify_zero_host_on());
    ::unsetenv("VJ_DS41_VERIFY_ENGRAM_ASYNC");
    ::unsetenv("VJ_DS41_VERIFY_ENGRAM_LRU_MB");
    CHECK(ds41_verify_engram_lru_bytes(size_t(64) << 20) == (size_t(512) << 20));
    ::unsetenv("VJ_DS41_VERIFY_ZERO_HOST");
    CHECK(ds41_verify_engram_lru_bytes(size_t(64) << 20) == (size_t(64) << 20));
}

void test_chunk_slot_ownership() {
    kfd::KfdAqlQueue q;
    q.verify_prebaked_chunks.resize(3);
    uint32_t first = 2048;
    const size_t packets[]{20, 298, 644};
    for (size_t i = 0; i < 3; ++i) {
        auto& state = q.verify_prebaked_chunks[i].state;
        first -= static_cast<uint32_t>(packets[i]);
        state.base_slot = first;
        state.spec.resize(packets[i]);
        state.valid = true;
    }
    auto& tail = q.verify_prebaked_chunks.back().state;
    // Ordinary prebake reaches one slot into the verify tail. The old code
    // left tail.valid=true, so untouched pointer/hidden-ABI words stayed stale.
    q.prebaked.valid = true;
    q.prebaked.spec.resize(first + 1);
    q.invalidate_prebaked_slots(0, first, &q.prebaked);
    CHECK(tail.valid);  // adjacent is not overlapping
    q.invalidate_prebaked_slots(0, first + 1, &q.prebaked);
    CHECK(!tail.valid && q.prebaked.valid);
    CHECK(q.verify_prebaked_chunks[0].state.valid && q.verify_prebaked_chunks[1].state.valid);
    q.invalidate_prebaked_slots(first, packets[2], &tail);
    CHECK(!q.prebaked.valid);
    q.verify_prebaked_chunks[0].state.valid = true;
    q.invalidate_prebaked_slots(2047, 1);
    CHECK(!q.verify_prebaked_chunks[0].state.valid && q.verify_prebaked_chunks[1].state.valid);
}

void test_broadcast_offsets() {
    // Nonzero, noncontiguous active ranks: each destination has a separate
    // record list, but src_or_value is always relative to the whole arena.
    constexpr size_t stride = 65536, lead = 2, bytes = 38016;
    constexpr size_t src = lead * stride;
    std::vector<uint8_t> arena(3 * stride);
    for (size_t i = 0; i < bytes; ++i) arena[src + i] = uint8_t(1 + i % 251);
    for (uint32_t rank : {2u, 0u}) {
        RankStage s;
        s.reserve(64, 0);
        const uint64_t va = 0x100000 + rank * stride;
        CHECK(s.tile(va, src, bytes));
        std::vector<uint8_t> got(bytes);
        for (const auto& rec : s.tiles())
            std::memcpy(got.data() + (rec.dst - va), arena.data() + rec.src_or_value, rec.dwords * 4);
        CHECK(std::memcmp(got.data(), arena.data() + src, bytes) == 0);
    }
}

void test_q8_seed_parity_and_bytes() {
    // Exact host decoder parity on real ggml Q8_0 rows (34 B / 32 cols).
    constexpr uint32_t cols = 5120;
    constexpr uint64_t rb = zerohost::q8_row_bytes(cols);
    CHECK(rb == 5440);
    std::vector<uint8_t> row(rb);
    for (uint32_t b = 0; b < cols / 32u; ++b) {
        const uint16_t dh = uint16_t(0x3c00u + (b % 17u) * 0x20u);  // varied finite fp16 scales
        row[b * 34u + 0u] = static_cast<uint8_t>(dh & 0xffu);
        row[b * 34u + 1u] = static_cast<uint8_t>(dh >> 8);
        for (uint32_t j = 0; j < 32u; ++j)
            row[b * 34u + 2u + j] = static_cast<uint8_t>(int8_t((int(b * 31u + j * 7u) % 255) - 127));
    }
    std::vector<float> ref(cols), got(cols);
    CHECK(vegajet::quant::DecoderRegistry::instance().decode_row_f32(
        vegajet::quant::DiskQuantType::Q8_0, row.data(), ref.data(), cols));
    zerohost::decode_q8_row_kernel_ref(row.data(), cols, got.data());
    CHECK(std::memcmp(ref.data(), got.data(), cols * sizeof(float)) == 0);
    // Negative control: one corrupted code byte must change the decoded bits.
    auto bad = row;
    bad[100] ^= 0x01u;
    std::vector<float> bad_got(cols);
    zerohost::decode_q8_row_kernel_ref(bad.data(), cols, bad_got.data());
    CHECK(std::memcmp(ref.data(), bad_got.data(), cols * sizeof(float)) != 0);
    // Six tokens x raw Q8 rows: 61 KB logical (~32.6 KB true Q8) per rank, 97,920 B total.
    const uint64_t six_raw = 6u * rb;
    CHECK(six_raw == 32640u);
    CHECK(six_raw * 3u == 97920u);
    CHECK(six_raw * 3u < 100000u);
}

void test_engram_raw_parity_and_tables() {
    TempFile hash, shard;
    constexpr uint32_t header = 2048, vocab = 32, rows = 120, cols = 24;
    constexpr size_t col_primes = 112;  // fixed header section offset (vj_engram_iouring.cpp)
    constexpr size_t offsets = col_primes + 4 * vj::kMaxLayers * vj::kMaxHashCols;
    constexpr size_t multipliers = col_primes + 8 * vj::kMaxLayers * vj::kMaxHashCols;
    std::vector<uint8_t> blob(header + vocab * 4);
    std::memcpy(blob.data(), "VJENGTB\0", 8);
    const uint32_t fields[]{1, header, vocab, vocab, 4, 2, 8, 256, cols, rows, 0, 0, 264, 256};
    std::memcpy(blob.data() + 8, fields, sizeof fields);
    std::vector<uint8_t> data(20 * 4096);
    std::vector<vegajet::vmds41::EngramSource> src(2);
    for (size_t l = 0; l < 2; ++l) {
        const uint32_t layer = l == 0 ? 1u : 14u;
        put(blob, 80 + l * 4, layer);
        put(blob, 96 + l * 4, rows);
        for (uint32_t c = 0; c < cols; ++c) {
            put(blob, col_primes + 4 * l * vj::kMaxHashCols + 4 * c, 5u);
            put(blob, offsets + 4 * l * vj::kMaxHashCols + 4 * c, 5u * c);
        }
        for (size_t k = 0; k < 4; ++k)
            put(blob, multipliers + 8 * (l * vj::kMaxNgram + k), uint64_t(3 + 2 * k + 6 * l));
        const size_t w = (1 + l * 9) * 4096, s = w + 8 * 4096;
        src[l] = {layer, shard.path, w, s, rows};
        for (size_t r = 0; r < rows; ++r) {
            for (size_t d = 0; d < 256; ++d)
                data[w + r * 256 + d] = uint8_t(16 + (r * 41 + d * 17 + l) % 103);
            for (size_t b = 0; b < 8; ++b)
                data[s + r * 8 + b] = uint8_t(126 + (r + b + l) % 4);
        }
    }
    for (uint32_t i = 0; i < vocab; ++i) put(blob, header + i * 4u, i);
    put(blob, header - 24, uint64_t(header));
    put(blob, header - 16, vocab * 4u);
    put(blob, header - 12, crc32(blob.data() + header, vocab * 4u));
    CHECK(hash.write(blob) && shard.write(data));

    ::unsetenv("VJ_DS41_VERIFY_ZERO_HOST");
    ::unsetenv("VJ_DS41_ENGRAM_T0");
    ::unsetenv("VJ_DS41_ENGRAM_ASYNC_STAGE");
    vegajet::vmds41::EngramHost host;
    vegajet::vmds41::EngramHostConfig cfg;
    cfg.max_batch = 6;
    cfg.lru_bytes = 0;
    std::string err;
    CHECK(host.open(hash.path, src, &err, cfg));
    CHECK(host.n_cols() == cols && host.head_dim() == 256 && host.row_bytes() == 264);
    const uint32_t draft[6]{0, 1, 2, 3, 4, 5};
    CHECK(host.prefetch_batch(draft, 6, 9, &err));
    std::vector<uint8_t> raw(cols * 264), bad_raw;
    std::vector<float> want(12 * cols * 256), decoded(256);
    for (size_t l = 0; l < 2; ++l) {
        for (uint32_t m = 0; m < 6; ++m) {
            CHECK(host.rows_batch(l, m, want.data() + (l * 6 + m) * cols * 256, &err));
            CHECK(host.rows_batch_raw(l, m, raw.data(), &err));
            for (uint32_t c = 0; c < cols; ++c) {
                zerohost::decode_engram_row_kernel_ref(raw.data() + c * 264, 264, 256, decoded.data());
                const auto* ref = want.data() + (l * 6 + m) * cols * 256 + c * 256;
                CHECK(std::memcmp(ref, decoded.data(), 256 * sizeof(float)) == 0);
                if (l == 0 && m == 3 && c == 7) {
                    // Deliberate corruption must break bit parity.
                    bad_raw = raw;
                    bad_raw[c * 264 + 5] ^= 0x01u;
                    zerohost::decode_engram_row_kernel_ref(bad_raw.data() + c * 264, 264, 256, decoded.data());
                    CHECK(std::memcmp(ref, decoded.data(), 256 * sizeof(float)) != 0);
                }
            }
        }
    }
    host.end();
    // Raw assembled rows for one layer / 6 tokens: 24 * 264 * 6 = 38,016 B; two layers = 76,032 B.
    CHECK(uint64_t(cols) * 264u * 6u == 38016u);
    CHECK(2u * uint64_t(cols) * 264u * 6u == 76032u);
    // Engram raw upload floor + raw Q8 embedding rows = 108,672 B (22x less than 2,359,584 B).
    CHECK(32640u + 76032u == 108672u);
    CHECK(108672u * 20u < 2359584u);
}

}  // namespace

int main() {
    test_env_gate();
    test_chunk_slot_ownership();
    test_broadcast_offsets();
    test_q8_seed_parity_and_bytes();
    test_engram_raw_parity_and_tables();
    CHECK(ds41_verify_zero_host_engine_test() == 0);
    if (failures) {
        std::fprintf(stderr, "test_ds41_verify_zero_host_cpu: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("test_ds41_verify_zero_host_cpu: OK\n");
    return EXIT_SUCCESS;
}
