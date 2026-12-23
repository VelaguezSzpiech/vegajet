// SPDX-License-Identifier: AGPL-3.0-only
// CPU replay of the mega boundary's changed schedules. No checkpoint, device or timing.
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_ds41_hc_mega.hpp"
#define VJ_DS41_RMS_QUANT_CPU_EMU
#include "ops/kernels/vj_ds41_rms_quant.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {
namespace mg = vjhcmega;
constexpr uint32_t d = mg::kDim, hc = mg::kHc, cols = hc * d;
constexpr float heps = 1e-6f, reps = 1e-20f;
using F = std::vector<float>;
using Mix = std::array<float, 24>;
using Comb = std::array<float, 16>;

struct Rng {
    uint32_t state;
    float next() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8u) * 0x1p-23f - 1.0f;
    }
};

// Model the native half widening used in Mega, independently of the baseline bit decoder.
float native_half(uint16_t h) {
    const int e = (h >> 10u) & 31u;
    const int m = h & 1023u;
    if (e == 31) {
        const uint32_t bits = h;
        if (m) return vjf::as_f32(((bits & 0x8000u) << 16u) | 0x7f800000u | ((bits & 0x3ffu) << 13u));
        return std::copysign(std::numeric_limits<float>::infinity(), (h & 0x8000u) ? -1.0f : 1.0f);
    }
    return std::copysign(std::ldexp(float(e == 0 ? m : 1024 + m), std::max(e, 1) - 25),
                         (h & 0x8000u) ? -1.0f : 1.0f);
}

template <class Rows>
float max_abs(const Rows& a, const Rows& b) {
    VJ_CHECK(a.size() == b.size());
    float err = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        VJ_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        err = std::max(err, std::fabs(a[i] - b[i]));
    }
    return err;
}

F post_image(const F& h, const std::array<uint16_t, 3 * d>& wire, const Mix& attn, bool mega) {
    F out(cols);
    for (uint32_t c = 0; c < d; ++c) {
        float ar = 0;
        for (uint32_t r = 0; r < 3; ++r) ar += mega ? native_half(wire[r * d + c]) : vjf::h2f(wire[r * d + c]);
        for (uint32_t k = 0; k < hc; ++k) {
            float v = 0;
            for (uint32_t j = 0; j < hc; ++j) v += attn[8 + 4 * j + k] * h[j * d + c];
            out[k * d + c] = attn[4 + k] * ar + v;
        }
    }
    return out;
}

float tid_dot(const float* x, const float* w, uint32_t n, uint32_t tid) {
    float a[4] = {};
    for (uint32_t c = tid * 4; c < n; c += 4 * 256)
        for (uint32_t j = 0; j < 4; ++j) a[j] = std::fma(x[c + j], w[c + j], a[j]);
    return (a[0] + a[1]) + (a[2] + a[3]);
}

float reduce_baseline(const float* x, const float* w, uint32_t n) {
    float p[256];
    for (uint32_t tid = 0; tid < 256; ++tid) p[tid] = tid_dot(x, w, n, tid);
    float s = vjf::hc_dot_tree_host(p) + vjf::hc_dot_tree_host(p + 32);
    for (uint32_t i = 64; i < 256; i += 32) s += vjf::hc_dot_tree_host(p + i);
    return s;
}

Mix mixes(const F& h, const F& w, bool mega) {
    Mix result{};
    if (!mega) {
        const float inv = 1.0f / std::sqrt(reduce_baseline(h.data(), h.data(), cols) / float(cols) + reps);
        for (uint32_t row = 0; row < 24; ++row)
            result[row] = reduce_baseline(h.data(), w.data() + row * cols, cols) * inv;
        return result;
    }
    std::array<float, mg::kScratchBytes / sizeof(float)> scratch;
    scratch.fill(std::numeric_limits<float>::quiet_NaN());  // partial slots must all be overwritten
    // Replay in reverse WG arrival order. Only row 0 contributes squares; no split reduction may sum a half first.
    for (uint32_t rev = mg::kMixWgs; rev > 0; --rev) {
        const uint32_t wg = rev - 1, row = wg / 2, half = wg % 2;
        for (uint32_t tid = 0; tid < mg::kHalfThreads; tid += 32) {
            float dots[32], squares[32];
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t lt = mg::logical_tid(half, tid + lane);
                dots[lane] = tid_dot(h.data(), w.data() + row * cols, cols, lt);
                if (row == 0) squares[lane] = tid_dot(h.data(), h.data(), cols, lt);
            }
            const uint32_t warp = mg::logical_tid(half, tid) / 32;
            scratch[mg::dot_word(row, warp)] = vjf::hc_dot_tree_host(dots);
            if (row == 0) scratch[mg::kX2Word + warp] = vjf::hc_dot_tree_host(squares);
        }
    }
    const auto get = [&](uint32_t word) {
        const float* p = scratch.data() + word;
        return mg::ordered8(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
    };
    const float inv = 1.0f / std::sqrt(get(mg::kX2Word) / float(cols) + reps);
    for (uint32_t row = 0; row < 24; ++row) result[row] = get(mg::dot_word(row, 0)) * inv;
    return result;
}

template <bool Row, uint32_t J>
float gather(const Comb& c, uint32_t l) {
    constexpr uint32_t mask = mg::kGather<Row, J>;
    return c[(l & (mask & 31u)) | ((mask >> 5u) & 31u)];
}

template <bool Row>
float sum_axis(const Comb& c, uint32_t l) {
    return ((gather<Row, 0>(c, l) + gather<Row, 1>(c, l)) + gather<Row, 2>(c, l)) + gather<Row, 3>(c, l);
}

Mix coefficients(const Mix& m, const std::array<float, 3>& scale, const Mix& base, bool mega) {
    Mix out{};
    if (!mega) {
        vj_ds41::hc_split_sinkhorn(m.data(), scale.data(), base.data(), out.data(), out.data() + 4,
                                   out.data() + 8, 20, heps);
        return out;
    }
    for (uint32_t j = 0; j < 4; ++j) {
        out[j] = vj_ds41::sigmoidf(m[j] * scale[0] + base[j]) + heps;
        out[j + 4] = 2.0f * vj_ds41::sigmoidf(m[j + 4] * scale[1] + base[j + 4]);
    }
    Comb c, e;
    for (uint32_t l = 0; l < 16; ++l) c[l] = m[8 + l] * scale[2] + base[8 + l];
    for (uint32_t l = 0; l < 16; ++l) {
        const float max = std::max({gather<true, 0>(c, l), gather<true, 1>(c, l),
                                    gather<true, 2>(c, l), gather<true, 3>(c, l)});
        e[l] = std::exp(c[l] - max);
    }
    for (uint32_t l = 0; l < 16; ++l) c[l] = e[l] / sum_axis<true>(e, l) + heps;
    for (uint32_t i = 0; i < mg::kIters; ++i) {
        if (i != 0) {
            for (uint32_t l = 0; l < 16; ++l) e[l] = c[l] / (sum_axis<true>(c, l) + heps);
            c = e;
        }
        for (uint32_t l = 0; l < 16; ++l) e[l] = c[l] / (sum_axis<false>(c, l) + heps);
        c = e;
    }
    std::copy(c.begin(), c.end(), out.begin() + 8);
    return out;
}

struct Image {
    F fp = F(d), scales = F(d / 32);
    std::array<int8_t, d> q{};
    struct Block { int8_t qs[32]; uint16_t scale, sum; };
    static_assert(sizeof(Block) == 36);
    std::array<Block, d / 32> q8_1{};
};

// The device branch deliberately shares the original collapse, RMS and epilogue for both schedules.
Image image(const F& h, const Mix& pre_in, const F* gamma) {
    Image out;
    F raw(d);
    for (uint32_t c = 0; c < d; ++c) raw[c] = vjf::hc_pre_elem<true>(h.data(), d, c, pre_in.data());
    const float inv = 1.0f / std::sqrt(reduce_baseline(raw.data(), raw.data(), d) / float(d) + reps);
    for (uint32_t c = 0; c < d; ++c) {
        out.fp[c] = gamma ? (raw[c] * inv) * (*gamma)[c] : raw[c] * inv;
        if (gamma) raw[c] = out.fp[c];
    }
    for (uint32_t b = 0; b < d / 32; ++b) {
        float amax = 0;
        for (uint32_t l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(raw[b * 32 + l]));
        const float scale = vjf::q8_scale(amax);
        out.scales[b] = gamma ? scale : scale * inv;
        int sum = 0;
        for (uint32_t l = 0; l < 32; ++l) {
            out.q[b * 32 + l] = out.q8_1[b].qs[l] = vjf::q8_code(raw[b * 32 + l], amax);
            sum += out.q8_1[b].qs[l];
        }
        out.q8_1[b].scale = vjf::f2h(out.scales[b]);
        out.q8_1[b].sum = vjf::f2h(out.scales[b] * static_cast<float>(sum));
    }
    return out;
}

// Exercise both quant layouts of the unchanged RMS pair on synthetic projection rows, not a bypass of wq_a/wkv.
// This compares the consumer image when the same mock downstream projection sees boundary output A vs B.
void check_rms_consumer(const F& a, const F& b, const F& gamma) {
    constexpr uint32_t qcols = 1280, kvcols = 512;
    using vjds41spec::RmsQuantPairArgs;
    struct Out { F q = F(qcols), kv = F(kvcols), sc = F(qcols / 16); std::array<int8_t, qcols> bytes{}; };
    const auto run = [&](const F& src, uint32_t mode) {
        const auto va = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
        std::array<float, qcols> qr{};
        std::array<float, kvcols> kv{};
        for (uint32_t i = 0; i < qcols; ++i)
            qr[i] = std::fma(src[i], 0.125f, src[i + qcols] - src[i + 2 * qcols]);
        for (uint32_t i = 0; i < kvcols; ++i) kv[i] = src[3 * qcols + i] + src[i];
        Out o;
        RmsQuantPairArgs args{};
        args.q.x = va(qr.data()); args.q.w = va(gamma.data()); args.q.out = va(o.q.data());
        args.q.q = va(o.bytes.data()); args.q.sc = va(o.sc.data()); args.q.cols = qcols; args.q.mode = mode; args.q.eps = reps;
        args.kv.x = va(kv.data()); args.kv.w = va(gamma.data()); args.kv.out = va(o.kv.data());
        args.kv.cols = kvcols; args.kv.mode = 2; args.kv.eps = reps;
        vjrmsq::vj_ds41_rms_quant_pair_cpu(args);
        return o;
    };
    for (uint32_t mode : {0u, 1u}) {
        const auto r = run(a, mode);
        auto x = run(b, mode);
        VJ_CHECK(max_abs(r.q, x.q) <= 1e-5f && max_abs(r.kv, x.kv) <= 1e-5f);
        VJ_CHECK(r.bytes == x.bytes && r.sc == x.sc);
        x.bytes[7] ^= 0x10;
        VJ_CHECK(r.bytes != x.bytes);
    }
}
}  // namespace

int main() {
    for (uint32_t h = 0; h < 65536; ++h)
        VJ_CHECK(vjf::as_u32(native_half(h)) == vjf::as_u32(vjf::h2f(h)));
    float err = 0.0f;
    for (uint32_t seed : {0x3e59u, 0x91aa52u, 0u}) {
        Rng gen{seed};
        Mix a{}, base{}, orig{};
        constexpr std::array<float, 3> scale{0.7f, 0.9f, 1.3f};
        for (float& x : orig) x = 2.0f * gen.next();
        for (float& x : base) x = gen.next();
        a = coefficients(orig, scale, base, false);
        F h(cols), w(24 * cols), gamma(d);
        for (float& x : h) x = seed ? gen.next() : 0.0f;
        for (float& x : w) x = 0.03f * gen.next();
        for (float& x : gamma) x = 0.8f + gen.next() * 0.4f;
        std::array<uint16_t, 3 * d> wire{};
        for (auto& x : wire) x = seed ? vjf::f2h(0.01f * gen.next()) : 0u;
        const auto ra = post_image(h, wire, a, false), rb = post_image(h, wire, a, true);
        const auto ma = mixes(ra, w, false), mb = mixes(rb, w, true);
        err = std::max({err, max_abs(ra, rb), max_abs(ma, mb)});
        VJ_CHECK(ma == mb);  // stricter than the output tolerance: exact legacy reduction order
        const auto ca = coefficients(ma, scale, base, false), cb = coefficients(mb, scale, base, true);
        err = std::max(err, max_abs(ca, cb));
        for (const F* norm : {static_cast<const F*>(&gamma), static_cast<const F*>(nullptr)}) {
            const Image r = image(ra, a, norm), v = image(rb, a, norm);
            err = std::max(err, max_abs(r.fp, v.fp));
            VJ_CHECK(r.q == v.q && r.scales == v.scales);
            VJ_CHECK(std::memcmp(r.q8_1.data(), v.q8_1.data(), sizeof(r.q8_1)) == 0);
            check_rms_consumer(r.fp, v.fp, gamma);
        }
    }
    // Prove the oracle detects the split-K mistake (merging already-summed halves).
    const float correct = mg::ordered8(1e8f, 1.0f, 0.0f, 0.0f, -1e8f, 1.0f, 0.0f, 0.0f);
    VJ_CHECK(correct == 1.0f && correct != ((1e8f + 1.0f) + (-1e8f + 1.0f)));
    VJ_CHECK(err <= 1e-5f);
    std::printf("HC Mega CPU replay: max_abs %.3g; exact Q8/Q8_1 and downstream RMS int4/int8 bytes\n", err);
}
