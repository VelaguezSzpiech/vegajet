// SPDX-License-Identifier: AGPL-3.0-only
// VJ-304 CPU quality gate for VJQ3_DOT8 / VJQ2_DOT8: byte geometry, round-trip error bounds on random,
// heavy-tailed and offset weights, encoder-from-disk (Q8_0 / Q4_K) exactness, decoder/encoder consistency,
// the FP32 reference dot product against the integer GEMV, the XOR layout, and the refusal cases.
#include "core/quant_repacker.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace vegajet;
using namespace vegajet::quant;

namespace {
// Fixed-seed weights so the bounds below are reproducible, not luck.
struct Gen {
    std::mt19937 g{20261201u};
    float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(g); }
    float normal(float sigma) { return std::normal_distribution<float>(0.f, sigma)(g); }
    // Student-t (df = 2.5) scaled: finite variance dominated by rare large values, the shape that breaks
    // a scale-only quantizer if the group min/max is mishandled.
    float heavy(float scale) {
        const float z = normal(1.f), c = normal(1.f);
        const float chi = std::sqrt(0.4f / (z * z + c * c / 2.5f + 1e-6f));
        return scale * normal(1.f) * chi;
    }
};

struct Metrics {
    double rmse = 0, max_abs = 0, signal_rms = 0;
    double rel_rmse() const { return signal_rms > 0 ? rmse / signal_rms : 0; }
};

Metrics measure(const std::vector<float>& w, const std::vector<float>& dq) {
    Metrics m;
    double se = 0, sig = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        const double e = double(w[i]) - double(dq[i]);
        se += e * e;
        sig += double(w[i]) * double(w[i]);
        m.max_abs = std::max(m.max_abs, std::abs(e));
    }
    m.rmse = std::sqrt(se / double(w.size()));
    m.signal_rms = std::sqrt(sig / double(w.size()));
    return m;
}

// Bound implied by the packed metadata of each group: the nearest representable level is at most d/2
// away, and the FP16 zero point contributes |z| * 2^-11 of a step.
struct Bounds {
    double max_abs = 0, rmse = 0;
};
Bounds declared_bounds(const PackedVjSub4& p) {
    Bounds b;
    const uint32_t n = p.rows * p.cols;
    for (uint32_t gidx = 0; gidx < n / p.group; ++gidx) {
        const uint32_t dm = p.dm[gidx];
        const double d = double(fp16_to_f32(uint16_t(dm & 65535)));
        const double z = std::abs(double(fp16_to_f32(uint16_t(dm >> 16))));
        b.max_abs = std::max(b.max_abs, d * (0.5 + z / 2048.0 + 1e-3));
        b.rmse = std::max(b.rmse, d * (0.3 + z / 1024.0));
    }
    return b;
}

void check_quality(const char* what, const std::vector<float>& w, const PackedVjSub4& p,
                   const std::vector<float>& dq, double rel_cap) {
    const Metrics m = measure(w, dq);
    const Bounds b = declared_bounds(p);
    std::printf("%-28s rmse %.6g (rel %.4f) max %.6g bound %.6g\n", what, m.rmse, m.rel_rmse(), m.max_abs,
                b.max_abs);
    VJ_CHECK(m.max_abs <= b.max_abs);
    VJ_CHECK(m.rmse <= b.rmse);
    // Distribution-specific ceiling: a broken packer loses the signal, not two decimal digits.
    VJ_CHECK(m.rel_rmse() <= rel_cap);
    // Decode is exactly reproducible from the encoder: re-encoding the decode is a fixed point.
    const auto again = pack_f32_to_vj_sub4(dq.data(), p.rows, p.cols, p.format, p.group);
    VJ_CHECK(again.qs == p.qs && again.dm == p.dm);
}

// Q8_0 row encoder: FP16 scale + 32 signed codes per block.
std::vector<uint8_t> encode_q8_0(const std::vector<float>& w) {
    std::vector<uint8_t> out;
    for (size_t b = 0; b < w.size(); b += 32) {
        float amax = 0;
        for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::abs(w[b + j]));
        const float d = amax / 127.0f;
        const uint16_t dh = f32_to_fp16(d);
        for (size_t j = 0; j < 2; ++j) out.push_back(uint8_t((dh >> (8 * j)) & 0xFF));
        for (size_t j = 0; j < 32; ++j) {
            int q = int(std::lround(w[b + j] / d));
            q = std::clamp(q, -127, 127);
            out.push_back(uint8_t(int8_t(q)));
        }
    }
    return out;
}

// Q4_K block encoder (144 B / 256 weights) with one 6-bit scale and one 6-bit min for the whole block:
// value = d*sc*q - dmin*m, so dmin*m reproduces the block minimum and d*sc covers [lo, hi] in 16 levels.
std::vector<uint8_t> encode_q4_k(const std::vector<float>& w) {
    VJ_CHECK(w.size() % 256 == 0);
    std::vector<uint8_t> out;
    for (size_t blk = 0; blk < w.size(); blk += 256) {
        float lo = w[blk], hi = lo;
        for (size_t j = 0; j < 256; ++j) {
            lo = std::min(lo, w[blk + j]);
            hi = std::max(hi, w[blk + j]);
        }
        const float range = hi > lo ? hi - lo : 1.0f;
        const uint8_t sc = 63, m = 63;
        const uint16_t d = f32_to_fp16(range / (float(sc) * 15.0f));
        const uint16_t dmin = f32_to_fp16(-lo / float(m));
        for (size_t j = 0; j < 2; ++j) out.push_back(uint8_t((d >> (8 * j)) & 0xFF));
        for (size_t j = 0; j < 2; ++j) out.push_back(uint8_t((dmin >> (8 * j)) & 0xFF));
        // get_scale_min_k4 packing: low 6 bits of each d_j in scales[0..3], m_j in scales[4..7],
        // the high 2 bits of d_j and m_j in scales[8..11].
        uint8_t scales[12] = {};
        for (int j = 0; j < 4; ++j) {
            scales[j] = uint8_t(sc | ((sc >> 4) << 6));
            scales[4 + j] = uint8_t(m | ((m >> 4) << 6));
            scales[8 + j] = uint8_t((sc & 0xF) | ((m & 0xF) << 4));
        }
        out.insert(out.end(), scales, scales + 12);
        const float step = std::max(range / 15.0f, 1e-12f);
        for (size_t j = 0; j < 256; ++j) {
            int q = int(std::lround((w[blk + j] - lo) / step));
            q = std::clamp(q, 0, 15);
            if (j % 2 == 0) out.push_back(uint8_t(q));
            else out.back() = uint8_t(out.back() | (q << 4));
        }
        VJ_CHECK(out.size() % 144 == 0);
    }
    return out;
}

std::vector<float> decode_with_registry(DiskQuantType t, const std::vector<uint8_t>& src, uint32_t rows,
                                        uint32_t cols) {
    const auto& reg = DecoderRegistry::instance();
    const uint64_t row_bytes = reg.row_bytes(t, cols);
    VJ_CHECK(row_bytes != 0);
    std::vector<float> out(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r)
        VJ_CHECK(reg.decode_row_f32(t, src.data() + size_t(r) * row_bytes, out.data() + size_t(r) * cols, cols));
    return out;
}

template <class Fn>
bool throws_invalid(Fn&& fn) {
    try { fn(); } catch (const std::invalid_argument&) { return true; }
    return false;
}
}  // namespace

int main() {
    // --- 1. Format plumbing: bits-per-weight, row/tensor byte counts, and the geometry gate ------------
    for (auto fmt : {NativeFormat::VJ_Q2_DOT8, NativeFormat::VJ_Q3_DOT8}) {
        const uint32_t bits = sub4_bits(fmt);
        const bool q2 = fmt == NativeFormat::VJ_Q2_DOT8;
        VJ_CHECK(bits == (q2 ? 2u : 3u));
        VJ_CHECK(std::abs(sub4_bpw(fmt) - (q2 ? 2.5 : 3.5)) < 1e-12);
        VJ_CHECK(std::abs(sub4_bpw(fmt, true) - (q2 ? 3.0 : 4.0)) < 1e-12);
        for (uint32_t group : {64u, 128u})
            for (uint32_t rows : {1u, 3u, 17u})
                for (uint32_t cols : {128u, 256u, 512u}) {
                    if (cols % group) continue;
                    std::vector<float> w(size_t(rows) * cols);
                    for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin(0.31f * float(i)) * 0.02f;
                    const auto p = pack_f32_to_vj_sub4(w.data(), rows, cols, fmt, group);
                    VJ_CHECK(p.total_bytes() == sub4_tensor_bytes(fmt, rows, cols, group));
                    VJ_CHECK(sub4_row_bytes(fmt, cols, group) * rows + 16 == sub4_tensor_bytes(fmt, rows, cols, group));
                    VJ_CHECK(sub4_group_for(rows, cols) == 64u);
                }
        VJ_CHECK(sub4_group_for(0, 256) == 0u);
        VJ_CHECK(sub4_group_for(4, 96) == 0u);
        VJ_CHECK(sub4_row_bytes(fmt, 96) == 0u);
        VJ_CHECK(sub4_tensor_bytes(fmt, 4, 0) == 0u);
        bool threw = false;
        try { sub4_bits(NativeFormat::VJ_Q8_DP4A); } catch (const std::invalid_argument&) { threw = true; }
        VJ_CHECK(threw);
    }
    // The planner's inline type list must equal the decoder registry (no drift, both directions).
    for (uint32_t t = 0; t < uint32_t(GgmlType::COUNT); ++t) {
        const auto type = GgmlType(t);
        const bool decoded = DecoderRegistry::instance().row_bytes(type, 256) != 0;
        if (sub4_source_supported(type) != decoded)
            std::printf("type %u (%s): supported %d decoded %d\n", t, ggml_type_name(t),
                        int(sub4_source_supported(type)), int(decoded));
        VJ_CHECK(sub4_source_supported(type) == decoded);
    }

    // --- 2. Round-trip error bounds vs F32, including heavy tails and a large DC offset -----------------
    {
        Gen gen;
        const uint32_t rows = 24, cols = 256;
        struct Case { const char* name; std::vector<float> w; double rel_cap; };
        std::vector<Case> cases;
        auto fill = [&](const char* name, double rel_cap, auto&& f) {
            std::vector<float> w(size_t(rows) * cols);
            for (auto& v : w) v = f();
            cases.push_back({name, std::move(w), rel_cap});
        };
        fill("uniform", 0.40, [&] { return gen.uniform(-1.f, 1.f); });
        fill("gaussian 0.02", 0.55, [&] { return gen.normal(0.02f); });
        fill("heavy-tailed t2.5", 1.0, [&] { return gen.heavy(0.02f); });
        fill("heavy + 1% x20 spikes", 1.0, [&] {
            float v = gen.heavy(0.02f);
            return gen.uniform(0.f, 1.f) < 0.01f ? v * 20.f : v;
        });
        fill("offset 1.0 + 0.01", 1.0, [&] { return 1.f + gen.uniform(0.f, 0.01f); });
        for (const auto& c : cases)
            for (auto fmt : {NativeFormat::VJ_Q2_DOT8, NativeFormat::VJ_Q3_DOT8}) {
                const auto p = pack_f32_to_vj_sub4(c.w.data(), rows, cols, fmt, 64);
                std::vector<float> dq(c.w.size());
                dequantize_vj_sub4(p, dq.data());
                char label[96];
                std::snprintf(label, sizeof(label), "%s %s", c.name, fmt == NativeFormat::VJ_Q2_DOT8 ? "Q2" : "Q3");
                check_quality(label, c.w, p, dq, c.rel_cap);
            }
        // The third code plane must buy accuracy: Q3 beats Q2 on the same weights.
        {
            std::vector<float> w(size_t(rows) * cols);
            for (auto& v : w) v = gen.normal(0.02f);
            auto q2p = pack_f32_to_vj_sub4(w.data(), rows, cols, NativeFormat::VJ_Q2_DOT8);
            auto q3p = pack_f32_to_vj_sub4(w.data(), rows, cols, NativeFormat::VJ_Q3_DOT8);
            std::vector<float> d2(w.size()), d3(w.size());
            dequantize_vj_sub4(q2p, d2.data());
            dequantize_vj_sub4(q3p, d3.data());
            VJ_CHECK(measure(w, d3).rmse < measure(w, d2).rmse);
            VJ_CHECK(sub4_bpw(NativeFormat::VJ_Q3_DOT8) > sub4_bpw(NativeFormat::VJ_Q2_DOT8));
        }
        // A group whose DC offset makes the FP16 zero point unrepresentable is refused, not silently wrong.
        std::vector<float> huge(size_t(rows) * cols);
        for (size_t i = 0; i < huge.size(); ++i) huge[i] = 1e7f + float(i % 7) * 1e-3f;
        bool refused = false;
        try { pack_f32_to_vj_sub4(huge.data(), rows, cols, NativeFormat::VJ_Q3_DOT8); }
        catch (const std::invalid_argument&) { refused = true; }
        VJ_CHECK(refused);
    }

    // --- 3. Encoder from Q8_0 / Q4_K (via the bit-exact decoder) --------------------------------------
    {
        Gen gen;
        const uint32_t rows = 3, cols = 256;
        std::vector<float> w(size_t(rows) * cols);
        for (auto& v : w) v = gen.heavy(0.02f);
        for (auto src : {DiskQuantType::Q8_0, DiskQuantType::Q4_K})
            for (auto fmt : {NativeFormat::VJ_Q2_DOT8, NativeFormat::VJ_Q3_DOT8}) {
                const std::vector<uint8_t> disk =
                    src == DiskQuantType::Q8_0 ? encode_q8_0(w) : encode_q4_k(w);
                const auto p = repack_to_vj_sub4(src, disk.data(), rows, cols, fmt);
                // Byte-identical to decode-then-pack: the encoder adds nothing on top of the disk format.
                const auto f32 = decode_with_registry(src, disk, rows, cols);
                const auto expect = pack_f32_to_vj_sub4(f32.data(), rows, cols, fmt);
                VJ_CHECK(p.qs == expect.qs && p.dm == expect.dm && p.total_bytes() == expect.total_bytes());
                std::vector<float> dq(w.size());
                dequantize_vj_sub4(p, dq.data());
                const Metrics m = measure(f32, dq);
                std::printf("from %-5s %s: rmse %.6g max %.6g\n", ggml_type_name(uint32_t(src)),
                            fmt == NativeFormat::VJ_Q2_DOT8 ? "Q2" : "Q3", m.rmse, m.max_abs);
                VJ_CHECK(m.max_abs <= declared_bounds(p).max_abs);
            }
        // Refusals: unaligned columns, unknown geometry, unsupported/undecodable source, bad arguments.
        std::vector<uint8_t> junk(4096);
        VJ_CHECK(throws_invalid([&] { repack_to_vj_sub4(DiskQuantType::Q8_0, junk.data(), 1, 96, NativeFormat::VJ_Q3_DOT8); }));
        VJ_CHECK(throws_invalid([&] { repack_to_vj_sub4(DiskQuantType::COUNT, junk.data(), 1, 256, NativeFormat::VJ_Q3_DOT8); }));
        VJ_CHECK(throws_invalid([&] { repack_to_vj_sub4(DiskQuantType::Q4_K, junk.data(), 1, 128, NativeFormat::VJ_Q3_DOT8); }));
        VJ_CHECK(throws_invalid([&] { repack_to_vj_sub4(DiskQuantType::Q8_0, nullptr, 1, 256, NativeFormat::VJ_Q3_DOT8); }));
        VJ_CHECK(throws_invalid([&] { repack_to_vj_sub4(DiskQuantType::Q8_0, junk.data(), 1, 256, NativeFormat::VJ_Q3_DOT8, 96); }));
    }

    // --- 4. CPU reference dot vs dequant+dot, and vs the integer GEMV path ------------------------------
    {
        Gen gen;
        const uint32_t rows = 6, cols = 256;
        std::vector<float> w(size_t(rows) * cols);
        for (auto& v : w) v = gen.normal(0.02f);
        for (auto fmt : {NativeFormat::VJ_Q2_DOT8, NativeFormat::VJ_Q3_DOT8}) {
            const auto p = pack_f32_to_vj_sub4(w.data(), rows, cols, fmt);
            std::vector<float> dq(w.size());
            dequantize_vj_sub4(p, dq.data());
            std::vector<float> x(cols);
            for (uint32_t c = 0; c < cols; ++c) x[c] = gen.normal(1.f);
            for (uint32_t r = 0; r < rows; ++r) {
                double ref = 0;
                for (uint32_t c = 0; c < cols; ++c) ref += double(dq[size_t(r) * cols + c]) * double(x[c]);
                const double got = dot_row_vj_sub4(p, r, x.data());
                VJ_CHECK(std::abs(got - ref) <= 1e-9 * (1.0 + std::abs(ref)));
            }
            // Integer GEMV with int4 activations and per-block scales must agree with the FP32 reference.
            std::vector<int8_t> xi(size_t(2) * cols);
            std::vector<float> scales(2 * cols / 32), y(2 * rows);
            for (auto& v : xi) v = int8_t(int(gen.uniform(0.f, 16.f)) - 8);
            for (auto& s : scales) s = 0.01f * gen.uniform(0.5f, 1.5f);
            gemv_vj_sub4(p, xi.data(), scales.data(), y.data(), 2);
            for (uint32_t m = 0; m < 2; ++m)
                for (uint32_t r = 0; r < rows; ++r) {
                    double ref = 0;
                    for (uint32_t c = 0; c < cols; ++c)
                        ref += double(dq[size_t(r) * cols + c]) * double(xi[size_t(m) * cols + c]) *
                               double(scales[m * (cols / 32) + c / 32]);
                    VJ_CHECK(std::abs(y[size_t(m) * rows + r] - ref) <= 2e-5 * (1.0 + std::abs(ref)));
                }
            VJ_CHECK(throws_invalid([&] { dot_row_vj_sub4(p, rows, x.data()); }));
        }
        bool threw = false;
        std::vector<float> x(256, 1.f);
        try { dot_row_vj_sub4(pack_f32_to_vj_sub4(w.data(), rows, cols, NativeFormat::VJ_Q3_DOT8), 0, nullptr); }
        catch (const std::invalid_argument&) { threw = true; }
        VJ_CHECK(threw);
    }

    // --- 5. XOR tile swizzle: same values, permuted blocks --------------------------------------------
    {
        Gen gen;
        const uint32_t rows = 20, cols = 512;  // 16 blocks per row: the minimum complete tile group
        std::vector<float> w(size_t(rows) * cols);
        for (auto& v : w) v = gen.heavy(0.02f);
        for (auto fmt : {NativeFormat::VJ_Q2_DOT8, NativeFormat::VJ_Q3_DOT8}) {
            const auto plain = pack_f32_to_vj_sub4(w.data(), rows, cols, fmt);
            const auto xored = repack_tcc_xor(plain);
            VJ_CHECK(xored.tcc_xor && xored.total_bytes() == sub4_tensor_bytes(fmt, rows, cols, 64, true));
            std::vector<float> a(w.size()), b(w.size());
            dequantize_vj_sub4(plain, a.data());
            dequantize_vj_sub4(xored, b.data());
            VJ_CHECK(a == b);
            std::vector<float> x(cols);
            for (auto& v : x) v = gen.normal(1.f);
            for (uint32_t r = 0; r < rows; ++r)
                VJ_CHECK(dot_row_vj_sub4(plain, r, x.data()) == dot_row_vj_sub4(xored, r, x.data()));
            VJ_CHECK(xored.qs.size() == plain.qs.size());
            VJ_CHECK(xored.dm.size() == size_t(rows) * cols / 32);
            // The swizzle must move blocks: at least one row differs from the plain layout.
            VJ_CHECK(std::memcmp(xored.qs.data(), plain.qs.data(), plain.qs.size() * 4) != 0);
            bool threw = false;
            try { repack_tcc_xor(xored); } catch (const std::invalid_argument&) { threw = true; }
            VJ_CHECK(threw);
        }
    }
    std::puts("sub4 quality: PASS");
    return 0;
}
