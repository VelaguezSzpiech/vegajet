// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only byte parity. --benchmark measures nine full-sized TP=3 banks (gate/up/down on three ranks).
#include "core/fast_load.hpp"
#include "core/quant_repacker.hpp"
#include "core/vjpack_manifest.hpp"
#include "core/vm_weight_upload.hpp"
#include "tests/test_common.hpp"

#include <atomic>
#include <chrono>
#include <fstream>
#include <stdexcept>

namespace {
namespace q = vegajet::quant;
namespace vm = vegajet::vmengine;
namespace mf = vegajet::vjpack::manifest;
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
constexpr auto kQ3 = q::NativeFormat::VJ_Q3_DOT8;
constexpr auto kQ2 = q::NativeFormat::VJ_Q2_DOT8;

struct Bank {
    uint32_t experts, rows, cols, group;
    size_t qs_slab, dm_slab;
    Bytes codes, meta;

    Bank(uint32_t e, uint32_t r, uint32_t c, uint32_t g, bool guard)
        : experts(e), rows(r), cols(c), group(g), qs_slab(size_t(r) * c / 32 * 12 + (guard ? 16 : 0)),
          dm_slab(size_t(r) * c / g * 4), codes(e * qs_slab), meta(e * dm_slab) {}
};

void put_word(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
uint32_t word(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

void fill(Bank& b, bool adversarial) {
    uint64_t rng = 0x3c7d80ab8f4e05ull;
    const auto next = [&] {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return uint32_t((rng * 2685821657736338717ull) >> 32);
    };
    for (uint32_t e = 0; e < b.experts; ++e) {
        const size_t groups = b.dm_slab / 4;
        for (size_t g = 0; g < groups; ++g) {
            uint16_t d = 0x1800u + (next() % 0x1400u);  // normal positive scales
            uint16_t z = q::f32_to_fp16(2.f + float(next() % 1537) / 512.f);
            uint8_t* codes = b.codes.data() + e * b.qs_slab + g * (b.group / 32 * 12);
            for (unsigned j = 0; j < b.group / 32 * 3; ++j) put_word(codes + 4 * j, next());
            if (adversarial) {
                // Signed zeros, subnormals, negative slope, absent extrema, singleton ranges,
                // epsilon-scale values, and all four packed high-bit stripes across the group.
                switch (g % 11) {
                    case 0: d = 0; break;
                    case 1: d = 0x8000; z = 0x8000; break;
                    case 2: d = 1; break;
                    case 3: d = 0x8101; break;
                    case 4: d |= 0x8000; break;
                    case 5: z = 0x8001; break;
                    case 6: z = 0xbc00; break;
                    case 7: z = 0x7400; break;
                    case 8:
                        for (unsigned j = 2; j < b.group / 32 * 3; j += 3) put_word(codes + 4 * j, 0);
                        break;
                    case 9:
                        for (unsigned j = 2; j < b.group / 32 * 3; j += 3) put_word(codes + 4 * j, ~0u);
                        break;
                    case 10: std::memset(codes, (e & 1) ? 0xff : 0, b.group / 32 * 12); break;
                }
            }
            put_word(b.meta.data() + e * b.dm_slab + 4 * g, uint32_t(d) | (uint32_t(z) << 16));
        }
        // A nonzero source guard must never leak to the Q2 image.
        const size_t live = size_t(b.rows) * b.cols / 32 * 12;
        std::memset(b.codes.data() + e * b.qs_slab + live, 0xa5, b.qs_slab - live);
    }
}

// Pre-change serial planar decode (group64) and the original scalar packer. For the group128 test
// use its actual metadata stride: the old planar decoder hardcoded group64 and overran the plane.
void scalar(const Bank& b, Bytes& codes, Bytes& meta) {
    const size_t dst_slab = size_t(b.rows) * b.cols / 32 * 8 + 16;
    codes.assign(dst_slab * b.experts, 0);
    meta.assign(b.meta.size(), 0);
    std::vector<float> f(size_t(b.rows) * b.cols);
    for (uint32_t e = 0; e < b.experts; ++e) {
        for (uint32_t r = 0; r < b.rows; ++r) {
            const uint8_t* src = b.codes.data() + e * b.qs_slab + size_t(r) * (b.cols / 32 * 12);
            const uint8_t* m = b.meta.data() + e * b.dm_slab + size_t(r) * (b.cols / b.group * 4);
            for (uint32_t block = 0; block < b.cols / 32; ++block) {
                const uint32_t words[2] = {word(src + block * 12), word(src + block * 12 + 4)};
                const uint32_t w2 = word(src + block * 12 + 8);
                const uint32_t dm = word(m + (b.group == 64 ? block >> 1 : block >> 2) * 4);
                const float d = q::fp16_to_f32(uint16_t(dm)), z = q::fp16_to_f32(uint16_t(dm >> 16));
                for (uint32_t k = 0; k < 32; ++k) {
                    const uint32_t p = 4 * ((k & 15u) >> 1) + 2 * (k & 1u);
                    const uint32_t lo = (words[k >> 4] >> p) & 3;
                    const uint32_t hi = (w2 >> (4 * ((k & 15u) >> 1) + 2 * (k >> 4) + (k & 1u))) & 1;
                    f[size_t(r) * b.cols + block * 32 + k] = d * (float(lo | (hi << 2)) - z);
                }
            }
        }
        const auto p = q::pack_f32_to_vj_sub4(f.data(), b.rows, b.cols, kQ2, b.group);
        std::memcpy(codes.data() + e * dst_slab, p.qs.data(), dst_slab);
        std::memcpy(meta.data() + e * b.dm_slab, p.dm.data(), b.dm_slab);
    }
}

bool fast(const Bank& b, Bytes& codes, Bytes& meta, std::string* why) {
    return q::transcode_planar_bank_q3_to_q2(b.codes.data(), b.codes.size(), b.meta.data(), b.meta.size(),
                                             b.experts, b.rows, b.cols, b.group, &codes, &meta, why);
}

void parity(const Bank& b) {
    Bytes expected_c, expected_m, actual_c, actual_m;
    scalar(b, expected_c, expected_m);
    for (const char* threads : {"off", "4", "12"}) {
        VJ_CHECK(::setenv("VJ_FAST_LOAD_THREADS", threads, 1) == 0);
        VJ_CHECK(fast(b, actual_c, actual_m, nullptr));
        VJ_CHECK(actual_c == expected_c && actual_m == expected_m);
    }
    VJ_CHECK(::unsetenv("VJ_FAST_LOAD_THREADS") == 0);
    VJ_CHECK(fast(b, actual_c, actual_m, nullptr));
    VJ_CHECK(actual_c == expected_c && actual_m == expected_m);
    // Deliberate-corruption negative control (including guard comparison).
    actual_c.back() ^= 1u;
    VJ_CHECK(actual_c != expected_c);
    const size_t q2_slab = expected_c.size() / b.experts;
    for (uint32_t e = 0; e < b.experts; ++e) {
        uint64_t off = b.qs_slab;
        Bytes slab(b.qs_slab + b.dm_slab);
        std::memcpy(slab.data(), b.codes.data() + e * b.qs_slab, b.qs_slab);
        std::memcpy(slab.data() + off, b.meta.data() + e * b.dm_slab, b.dm_slab);
        VJ_CHECK(q::transcode_planar_expert_q3_to_q2(slab, off, b.rows, b.cols, b.group, nullptr));
        VJ_CHECK(off == q2_slab && slab.size() == q2_slab + b.dm_slab);
        VJ_CHECK(std::memcmp(slab.data(), expected_c.data() + e * q2_slab, q2_slab) == 0);
        VJ_CHECK(std::memcmp(slab.data() + off, expected_m.data() + e * b.dm_slab, b.dm_slab) == 0);
    }
}

void test_fp16_sweep() {
    // Sweep representable Q3 scales (both signs) up to the Q2 overflow neighborhood, with
    // exact full-span groups and zero points inside and outside the drop-bit shortcut.
    Bank b(1, 237, 8192, 64, true);  // 30336 groups
    constexpr uint16_t zeros[] = {0, 0x4800, 0xc800, 1, 0x8001, 0x53ff, 0xd3ff, 0x7bff};
    for (size_t g = 0; g < b.meta.size() / 4; ++g) {
        const uint32_t d = uint32_t(g) | ((g & 1u) ? 0x8000u : 0u);
        put_word(b.meta.data() + g * 4, d | (uint32_t(zeros[g % (sizeof zeros / sizeof *zeros)]) << 16));
        for (size_t block = 2 * g; block < 2 * g + 2; ++block) {
            put_word(b.codes.data() + block * 12, 0xe4e4e4e4u);
            put_word(b.codes.data() + block * 12 + 4, 0xe4e4e4e4u);
            put_word(b.codes.data() + block * 12 + 8, 0xff00ff00u);
        }
    }
    parity(b);
}

void test_errors() {
    Bytes c{42}, m{99};
    Bank b(2, 65, 64, 64, false);
    fill(b, false);
    std::string why;
    VJ_CHECK(!q::transcode_planar_bank_q3_to_q2(b.codes.data(), b.codes.size(), b.meta.data(), b.meta.size() - 1,
                                               b.experts, b.rows, b.cols, b.group, &c, &m, &why));
    VJ_CHECK(why.find("metadata plane size mismatch") != std::string::npos);
    for (const uint32_t dm : {0x40007c00u, 0x7e003c00u, 0x7bff7bffu}) {
        put_word(b.meta.data() + b.meta.size() - 4, dm);
        const bool nonfinite = dm != 0x7bff7bffu;
        const char* error = nonfinite ? "nonfinite sub4 weight" : "metadata exceeds fp16 range";
        VJ_CHECK(!fast(b, c, m, &why));
        VJ_CHECK(why.find(error) != std::string::npos);
        VJ_CHECK(c == Bytes{42} && m == Bytes{99});
        bool threw = false;
        try {
            Bytes x, y;
            scalar(b, x, y);
        } catch (const std::invalid_argument& ex) {
            threw = std::string(ex.what()).find(error) != std::string::npos;
        }
        VJ_CHECK(threw);
    }
}

void test_streamer() {
    const auto dir = std::filesystem::current_path() / ("test_q2_pack_" + std::to_string(::getpid()));
    VJ_CHECK(std::filesystem::create_directory(dir));
    const Bank b = [] { Bank b(13, 16, 512, 64, true); fill(b, false); return b; }();
    constexpr const char* shard = "pack-0000.vjdata";
    mf::Index idx;
    {
        std::ofstream out(dir / shard, std::ios::binary);
        for (uint32_t e = 0; e < b.experts; ++e) {
            mf::IndexEntry entry;
            entry.name = "layers.0.ffn.experts." + std::to_string(e) + ".w1.weight";
            entry.offset = idx.data_bytes;
            entry.bytes = b.qs_slab + b.dm_slab;
            entry.rows = b.rows;
            entry.cols = b.cols;
            entry.group = b.group;
            entry.format = static_cast<uint32_t>(kQ3);
            entry.disk_type = static_cast<uint32_t>(q::DiskQuantType::BF16);
            entry.converted = true;
            out.write(reinterpret_cast<const char*>(b.codes.data() + e * b.qs_slab), b.qs_slab);
            out.write(reinterpret_cast<const char*>(b.meta.data() + e * b.dm_slab), b.dm_slab);
            idx.data_bytes += entry.bytes;
            idx.entries.push_back(std::move(entry));
        }
        VJ_CHECK(out.good());
    }
    std::string why;
    VJ_CHECK(idx.save(dir.string(), &why));
    mf::Manifest manifest;
    manifest.arch = "ds41";
    manifest.n_layer = 1;
    manifest.n_embd = b.cols;
    manifest.data_shards = {shard};
    manifest.data_bytes = idx.data_bytes;
    mf::Pattern p;
    p.pattern = "layers.0.ffn.experts.E.w1.weight";
    p.role = "expert";
    p.src_dtype = "BF16";
    p.format = "VJ_Q3_DOT8";
    p.group = b.group;
    p.rows = b.rows;
    p.cols = b.cols;
    p.count = b.experts;
    p.bytes_each = b.qs_slab + b.dm_slab;
    manifest.patterns.push_back(p);
    VJ_CHECK(manifest.save(dir.string(), &why));
    vm::WeightStreamer ws;
    VJ_CHECK(ws.open_pack(dir.string(), &why));
    constexpr const char* name = "blk.0.ffn_gate_exps.weight";
    for (const bool sliced : {false, true}) {
        const uint32_t r0 = sliced ? 2 : 0, r1 = sliced ? b.rows - 3 : b.rows;
        const uint32_t c0 = sliced ? 64 : 0, c1 = sliced ? b.cols - 128 : b.cols;
        vm::TensorImage src, dst;
        VJ_CHECK(ws.image_experts(name, kQ3, b.experts, b.rows, r0, r1, &src, &why, 0, c0, c1));
        Bank reference(b.experts, r1 - r0, c1 - c0, 64, !sliced);
        VJ_CHECK(src.plane_off.size() == 2 && src.plane_off[1] == reference.codes.size());
        VJ_CHECK(src.bytes.size() == reference.codes.size() + reference.meta.size());
        std::memcpy(reference.codes.data(), src.bytes.data(), reference.codes.size());
        std::memcpy(reference.meta.data(), src.bytes.data() + src.plane_off[1], reference.meta.size());
        Bytes c, m;
        scalar(reference, c, m);
        VJ_CHECK(ws.image_experts(name, kQ3, b.experts, b.rows, r0, r1, &dst, &why, 0, c0, c1, nullptr, 0, true));
        VJ_CHECK((dst.plane_off == std::vector<uint64_t>{0, c.size()}));
        VJ_CHECK(dst.bytes.size() == c.size() + m.size());
        VJ_CHECK(std::memcmp(dst.bytes.data(), c.data(), c.size()) == 0);
        VJ_CHECK(std::memcmp(dst.bytes.data() + c.size(), m.data(), m.size()) == 0);
    }
    std::filesystem::remove_all(dir);
}

// Like the loader, transcode expert slabs in place as workers consume them. Include the copy
// into each worker's scratch slab and the oracle comparison, not disk I/O or final bank assembly.
void stream_bench(const Bank& b, const Bytes& codes, const Bytes& meta) {
    std::atomic<uint32_t> next{0};
    const size_t q2_slab = codes.size() / b.experts;
    const auto worker = [&] {
        Bytes part;
        for (uint32_t e; (e = next.fetch_add(1, std::memory_order_relaxed)) < b.experts;) {
            uint64_t off = b.qs_slab;
            part.resize(b.qs_slab + b.dm_slab);
            std::memcpy(part.data(), b.codes.data() + e * b.qs_slab, b.qs_slab);
            std::memcpy(part.data() + off, b.meta.data() + e * b.dm_slab, b.dm_slab);
            VJ_CHECK(q::transcode_planar_expert_q3_to_q2(part, off, b.rows, b.cols, b.group, nullptr));
            VJ_CHECK(off == q2_slab && part.size() == q2_slab + b.dm_slab);
            VJ_CHECK(std::memcmp(part.data(), codes.data() + e * q2_slab, q2_slab) == 0);
            VJ_CHECK(std::memcmp(part.data() + off, meta.data() + e * b.dm_slab, b.dm_slab) == 0);
        }
    };
    std::vector<std::thread> pool;
    for (unsigned i = 1; i < vegajet::fastload::q2_threads(); ++i) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
}

void benchmark() {
    using Ms = std::chrono::duration<double, std::milli>;
    double legacy_ms = 0, fast_ms = 0, stream_ms = 0;
    for (unsigned role = 0; role < 2; ++role) {
        Bank b(136, role ? 5120 : 768, role ? 768 : 5120, 64, false);
        fill(b, false);
        for (unsigned i = 0; i < (role ? 3u : 6u); ++i) {
            Bytes sc, sm, fc, fm;
            const auto t0 = Clock::now();
            scalar(b, sc, sm);
            const auto t1 = Clock::now();
            VJ_CHECK(fast(b, fc, fm, nullptr));
            const auto t2 = Clock::now();
            VJ_CHECK(sc == fc && sm == fm);
            const auto t3 = Clock::now();
            stream_bench(b, sc, sm);
            const double before = Ms(t1 - t0).count(), after = Ms(t2 - t1).count();
            const double stream = Ms(Clock::now() - t3).count();
            legacy_ms += before;
            fast_ms += after;
            stream_ms += stream;
            std::printf("%s shard %u: legacy %.3f ms, fast planar %.3f ms, loader-style %.3f ms, %zu bytes exact\n",
                        role ? "down" : "gate/up", i, before, after, stream, fc.size() + fm.size());
            std::fflush(stdout);
        }
    }
    std::printf("TP3 layer (9 banks), %u threads: legacy %.3f ms, fast planar %.3f ms (%.2fx), loader-style "
                "%.3f ms (%.2fx); loader-style 12 / 16 layers: %.3f / %.3f ms\n",
                vegajet::fastload::q2_threads(), legacy_ms, fast_ms, legacy_ms / fast_ms, stream_ms,
                legacy_ms / stream_ms, 12 * stream_ms, 16 * stream_ms);
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--benchmark") {
        benchmark();
        return 0;
    }
    VJ_CHECK(argc == 1);
    using vegajet::fastload::q2_threads;
    VJ_CHECK(q2_threads(nullptr, 24) == 8 && q2_threads(nullptr, 2) == 2 && q2_threads(nullptr, 0) == 1);
    VJ_CHECK(q2_threads("off", 24) == 1 && q2_threads("3", 24) == 8 && q2_threads("4", 24) == 4);
    VJ_CHECK(q2_threads("12", 8) == 8 && q2_threads("12", 24) == 12);
    for (bool guarded : {false, true}) {
        Bank b(136, 9, 5120, 64, guarded);
        fill(b, true);
        parity(b);
    }
    Bank down(3, 137, 768, 128, false);
    fill(down, true);
    parity(down);
    Bank small(1, 1, 64, 64, false);
    fill(small, true);
    parity(small);
    test_fp16_sweep();
    test_errors();
    test_streamer();
    std::puts("test_ds41_q2_fastload_parity: PASS");
}
