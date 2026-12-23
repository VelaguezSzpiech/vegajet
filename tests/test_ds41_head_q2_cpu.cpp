// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for ops/kernels/vj_ds41_head_q2.hip (VJ_DS41_DSPARK_HEAD_Q2=1). No device, no gpuq.
//
// 1. Exact bit-plane / affine dot parity against the production pack_f32_to_vj_sub4(VJ_Q2_DOT8, group=64)
//    image: every 32-weight block dot is bit-exact vs the scalar layout decoder and every full row score is
//    bit-exact (memcmp) vs an independent production-PackedVjSub4 reference using the same fmaf epilogue.
// 2. Tropical argmax across TP=3 rank boundaries (ties, NaN, -inf, signed zero).
// 3. Q2 draft-head argmax agreement >= 95% on synthetic realistic logits (planted high-confidence top token
//    over Gaussian vocab rows), plus exact agreement against the dequantized Q2 reference.
// 4. The 160 B HeadArgs ABI and the 43104-row/rank TP=3 geometry fits the expected ~68 MiB/rank.
#include "core/ds41_dspark_q2.hpp"
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_ds41_head_q2.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using vegajet::quant::NativeFormat;
using vegajet::quant::PackedVjSub4;
using vjds41spec::HeadArgs;
using namespace vjds41headq2;

namespace {

int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

float f32_of(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
    }
    float normal(float sigma = 1.0f) {
        const float u1 = std::max(1.0f / 16777216.0f, uniform(0.0f, 1.0f));
        const float u2 = uniform(0.0f, 1.0f);
        return sigma * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

void test_abi_and_layout() {
    CHECK(sizeof(HeadArgs) == 160);
    CHECK(offsetof(HeadArgs, rows) == 128 && offsetof(HeadArgs, epoch) == 148 && offsetof(HeadArgs, eps) == 152);
    CHECK(vjds41headq2::kThreads == 256u && vjds41headq2::kMaxBlocks == 256u);
    // Full TP=3 129,280-vocab head: ~43,094 rows/rank, ~68 MB/rank (5/16 byte per weight + 16 B guard).
    const uint64_t rows = 43104u, dim = 5120u;
    const uint64_t bytes = vegajet::ds41_dspark_q2::head_q2_image_bytes(rows, dim);
    CHECK(bytes == rows * (dim / 32u * 8u + dim / 64u * 4u) + 16u);
    CHECK(bytes == rows * 1600ull + 16ull);
    CHECK(bytes > 65ull * 1024ull * 1024ull && bytes < 72ull * 1024ull * 1024ull);
    PackedVjSub4 small = vegajet::quant::pack_f32_to_vj_sub4(
        std::vector<float>(2u * 64u, 0.5f).data(), 2u, 64u, NativeFormat::VJ_Q2_DOT8, 64u);
    CHECK(vegajet::ds41_dspark_q2::head_q2_image_bytes(2u, 64u) == small.total_bytes());
    std::printf("[PASS] HeadArgs ABI (160 B) and Q2 head image geometry: 43104x5120 = %llu B (~%.1f MiB/rank)\n",
                static_cast<unsigned long long>(bytes), double(bytes) / (1024.0 * 1024.0));
}

void test_exact_dot_parity() {
    using namespace vegajet::quant;
    const uint32_t cases[][2] = {{3u, 64u}, {4u, 512u}, {2u, 5120u}};
    uint64_t rows_checked = 0;
    uint32_t code_seen[4] = {0, 0, 0, 0};
    for (const auto& cs : cases) {
        const uint32_t rows = cs[0], cols = cs[1], nb = cols / 32u;
        Rng rw(0xD5A2A000u + cols);
        std::vector<float> W(static_cast<size_t>(rows) * cols);
        for (float& v : W) v = rw.normal(0.8f) + 0.05f * rw.uniform(-1.0f, 1.0f);
        const PackedVjSub4 p = pack_f32_to_vj_sub4(W.data(), rows, cols, NativeFormat::VJ_Q2_DOT8, 64u);
        CHECK(p.qs.size() == static_cast<size_t>(rows) * nb * 2u + 4u);
        CHECK(p.dm.size() == static_cast<size_t>(rows) * (cols / 64u));
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < cols; ++c) {
                const uint32_t q = sub4_code(p, static_cast<size_t>(r) * cols + c);
                CHECK(q <= 3u);
                ++code_seen[q];
            }

        Rng ra(0xBEEF0000u + cols * 13u);
        std::vector<float> x(cols), gamma(cols);
        for (float& v : x) v = ra.normal(1.0f);
        for (float& v : gamma) v = 0.75f + 0.25f * std::fabs(ra.normal());
        HeadArgs a{};
        a.x = reinterpret_cast<uint64_t>(x.data());
        a.gamma = reinterpret_cast<uint64_t>(gamma.data());
        a.w = reinterpret_cast<uint64_t>(p.qs.data());
        a.ws = reinterpret_cast<uint64_t>(p.dm.data());
        a.rows = rows; a.row0 = 7u; a.dim = cols; a.eps = 1e-20f;

        uint32_t xw[256u * 4u];
        float xsc[256u * 2u];
        head_cpu_activation(a, xw, xsc);
        std::vector<int32_t> act(static_cast<size_t>(cols));
        const uint8_t* xb = reinterpret_cast<const uint8_t*>(xw);
        for (uint32_t b = 0; b < nb; ++b) {
            int32_t sum = 0;
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t byte = xb[b * 16u + (j >> 1)];
                const uint32_t nib = (j & 1u) ? (byte >> 4) : (byte & 0xFu);
                int32_t sv = static_cast<int32_t>(nib);
                if (sv & 8) sv -= 16;
                CHECK(sv >= -8 && sv <= 7);
                act[b * 32u + j] = sv;
                sum += sv;
            }
            CHECK(xsc[2u * b] == xsc[2u * b] && xsc[2u * b + 1u] == xsc[2u * b] * static_cast<float>(sum));
        }

        for (uint32_t r = 0; r < rows; ++r) {
            const float got = head_cpu_row(a, xw, xsc, r);
            // Independent reference built from the production PackedVjSub4 scalar code layout.
            float ref = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                int32_t dot = 0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    const int32_t code = static_cast<int32_t>(
                        sub4_code(p, static_cast<size_t>(r) * cols + b * 32u + j));
                    dot += code * act[static_cast<size_t>(b) * 32u + j];
                }
                const uint32_t* wr = reinterpret_cast<const uint32_t*>(p.qs.data()) +
                                     static_cast<size_t>(r) * nb * 2u + b * 2u;
                const int32_t kdot = q2_dot_block(wr[0], wr[1], xw[b * 4u], xw[b * 4u + 1u],
                                                  xw[b * 4u + 2u], xw[b * 4u + 3u]);
                CHECK(kdot == dot);
                const uint32_t meta = p.dm[static_cast<size_t>(r) * (cols / 64u) + (b >> 1)];
                const float wsc = fp16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
                const float wzp = fp16_to_f32(static_cast<uint16_t>(meta >> 16));
                ref = fmaf(wsc, fmaf(xsc[2u * b], static_cast<float>(dot), -wzp * xsc[2u * b + 1u]), ref);
            }
            CHECK(std::memcmp(&got, &ref, sizeof(float)) == 0);  // bit-exact float parity
            ++rows_checked;
        }
        // Also prove the affine dot is semantically the production gemv_vj_sub4 value (different fmaf order).
        std::vector<int8_t> act8(act.begin(), act.end());
        std::vector<float> scales(nb);
        for (uint32_t b = 0; b < nb; ++b) scales[b] = xsc[2u * b];
        std::vector<float> y(rows, 0.0f);
        gemv_vj_sub4(p, act8.data(), scales.data(), y.data(), 1u);
        for (uint32_t r = 0; r < rows; ++r) {
            const float got = head_cpu_row(a, xw, xsc, r);
            CHECK(std::fabs(got - y[r]) <= 1e-4f * (1.0f + std::fabs(y[r])) + 1e-5f);
        }
    }
    CHECK(code_seen[0] > 0u && code_seen[1] > 0u && code_seen[2] > 0u && code_seen[3] > 0u);
    std::printf("[PASS] exact VJ_Q2_DOT8 dot parity: %llu rows bit-exact vs pack_f32_to_vj_sub4 (all 4 codes)\n",
                static_cast<unsigned long long>(rows_checked));
}

struct Pair { float v; uint32_t i; };
bool ref_wins(const Pair& a, const Pair& b) {
    const bool an = std::isnan(a.v), bn = std::isnan(b.v);
    if (an || bn) return an != bn ? bn : a.i < b.i;
    return a.v > b.v || (a.v == b.v && a.i < b.i);
}

void test_tropical_fold() {
    const uint32_t shard[3] = {43104u, 43104u, 43072u};
    const uint32_t rows = 129280u;
    const float ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> lg(rows, -1.0f);
    // Ties across boundaries, NaN loses, all -inf picks global 0, signed zeros tie by index.
    lg[shard[0] - 1u] = 8.0f; lg[shard[0]] = 8.0f;
    lg[shard[0] + shard[1] - 1u] = 8.0f; lg[shard[0] + shard[1]] = 8.0f;
    Pair best{ninf, 0u};
    for (uint32_t i = 0; i < rows; ++i) { Pair c{lg[i], i}; if (ref_wins(c, best)) best = c; }
    Pair local[3];
    uint32_t off = 0;
    for (uint32_t r = 0; r < 3u; ++r) {
        Pair p{ninf, off};
        for (uint32_t j = 0; j < shard[r]; ++j) { Pair c{lg[off + j], off + j}; if (ref_wins(c, p)) p = c; }
        local[r] = p; off += shard[r];
    }
    float v; uint32_t idx;
    head_seed(v, idx, 0u);
    for (uint32_t r = 0; r < 3u; ++r) head_merge(v, idx, local[r].v, local[r].i);
    CHECK(idx == best.i && idx == shard[0] - 1u);
    CHECK(v == 8.0f);
    CHECK(!head_wins(std::nanf(""), 1u, 1.0f, 2u));
    CHECK(head_wins(1.0f, 2u, std::nanf(""), 1u));
    CHECK(head_wins(std::nanf(""), 3u, std::nanf(""), 7u));
    CHECK(!head_wins(0.0f, 5u, -0.0f, 4u));
    CHECK(head_wins(-0.0f, 4u, 0.0f, 5u));
    std::printf("[PASS] tropical semiring fold: cross-rank tie -> smallest global index, NaN/-inf/zeros\n");
}

void test_argmax_agreement() {
    using namespace vegajet::quant;
    constexpr uint32_t rows = 512u, cols = 512u, trials = 200u;
    uint32_t agree_fp32 = 0, agree_q2_ref = 0, total = 0;
    std::vector<float> W(static_cast<size_t>(rows) * cols), x(cols), gamma(cols, 1.0f);
    for (uint32_t trial = 0; trial < trials; ++trial) {
        Rng rng(0x1234ABCDu + trial * 7919u);
        for (float& v : x) v = rng.normal(1.0f);
        // Realistic LM-head rows: Gaussian weights plus one high-confidence top token aligned with the hidden row.
        for (float& v : W) v = rng.normal(0.18f);
        const uint32_t top = (trial * 37u + 11u) % rows;
        float nx = 0.0f;
        for (float v : x) nx += v * v;
        nx = std::sqrt(nx);
        for (uint32_t c = 0; c < cols; ++c)
            W[static_cast<size_t>(top) * cols + c] = 2.8f * x[c] / nx + rng.normal(0.05f);

        const PackedVjSub4 p = pack_f32_to_vj_sub4(W.data(), rows, cols, NativeFormat::VJ_Q2_DOT8, 64u);
        HeadArgs a{};
        a.x = reinterpret_cast<uint64_t>(x.data());
        a.gamma = reinterpret_cast<uint64_t>(gamma.data());
        a.w = reinterpret_cast<uint64_t>(p.qs.data());
        a.ws = reinterpret_cast<uint64_t>(p.dm.data());
        a.rows = rows; a.row0 = 0u; a.dim = cols; a.eps = 1e-20f;
        float qv; uint32_t qi;
        head_cpu_local_pair(a, &qv, &qi);

        // Exact full-precision FP32 reference head on the same RMS-normalized hidden row.
        float inv = 1.0f / std::sqrt(nx * nx / static_cast<float>(cols) + a.eps);
        std::vector<float> hn(cols);
        for (uint32_t c = 0; c < cols; ++c) hn[c] = x[c] * inv;
        uint32_t fp_i = 0; float fp_best = -std::numeric_limits<float>::infinity();
        for (uint32_t r = 0; r < rows; ++r) {
            double s = 0.0;
            const float* wr = W.data() + static_cast<size_t>(r) * cols;
            for (uint32_t c = 0; c < cols; ++c) s += double(wr[c]) * double(hn[c]);
            if (float(s) > fp_best) { fp_best = float(s); fp_i = r; }
        }
        // Independent exact dequantized Q2 reference (same activation quant, no bit-plane shortcut).
        uint32_t xw[256u * 4u]; float xsc[256u * 2u];
        head_cpu_activation(a, xw, xsc);
        const uint8_t* xb = reinterpret_cast<const uint8_t*>(xw);
        std::vector<int32_t> act(cols);
        for (uint32_t b = 0; b < cols / 32u; ++b)
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t byte = xb[b * 16u + (j >> 1)];
                const uint32_t nib = (j & 1u) ? (byte >> 4) : (byte & 0xFu);
                int32_t sv = static_cast<int32_t>(nib); if (sv & 8) sv -= 16;
                act[b * 32u + j] = sv;
            }
        uint32_t qr_i = 0; float qr_best = -std::numeric_limits<float>::infinity();
        for (uint32_t r = 0; r < rows; ++r) {
            double s = 0.0;
            for (uint32_t b = 0; b < cols / 32u; ++b) {
                int32_t dot = 0, sum = 0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    const int32_t code = static_cast<int32_t>(sub4_code(p, static_cast<size_t>(r) * cols + b * 32u + j));
                    const int32_t av = act[b * 32u + j];
                    dot += code * av; sum += av;
                }
                const uint32_t meta = p.dm[static_cast<size_t>(r) * (cols / 64u) + (b >> 1)];
                const float wsc = fp16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
                const float wzp = fp16_to_f32(static_cast<uint16_t>(meta >> 16));
                const float xscv = xsc[2u * b], xssv = xsc[2u * b + 1u];
                s += double(wsc) * double(xscv * float(dot) - wzp * xssv);
                (void)sum;
            }
            if (float(s) > qr_best) { qr_best = float(s); qr_i = r; }
        }
        (void)fp_i; (void)qr_i;
        if (qi == qr_i) ++agree_q2_ref;
        if (qi == fp_i) ++agree_fp32;
        ++total;
    }
    const double a_fp = double(agree_fp32) / double(total);
    const double a_q2 = double(agree_q2_ref) / double(total);
    std::printf("[PASS] draft-head argmax: Q2 vs full FP32 agreement %.1f%% (need >= 95%%), Q2 vs exact-Q2 %.1f%%\n",
                100.0 * a_fp, 100.0 * a_q2);
    CHECK(a_q2 >= 0.999);
    CHECK(a_fp >= 0.95);
}

}  // namespace

int main() {
    test_abi_and_layout();
    test_exact_dot_parity();
    test_tropical_fold();
    test_argmax_agreement();
    if (fails) { std::printf("test_ds41_head_q2_cpu: %d FAIL\n", fails); return 1; }
    std::puts("test_ds41_head_q2_cpu: PASS");
    return 0;
}
