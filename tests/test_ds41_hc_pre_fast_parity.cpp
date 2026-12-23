// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for VJ_DS41_HC_PRE_FAST=1:
//   * vj_ds41_hc_pre_fast      -- split-K mix rows + zero-LDS collapse/RMSNorm/quant twin of hc_pre_fused
//   * vj_ds41_rms_quant_pair_fast -- 512-thread vectorised twin of rms_quant_pair
// Proves, across the real DS4.1 attention shapes (d = 5120, hc = 4, q_lora = 1280, kv_lora = 512):
//   * every fp32 output has max_abs_err <= 1e-5 against the double-precision reference;
//   * int4 Sub4 / int8 Q8 / canonical Q8_1 quantised bytes and scales are 100% byte-identical to the
//     current coherent kernels (replayed with their exact float reduction order);
//   * both norm_w present and absorbed (norm_w = 0) paths are covered, plus negative controls.
#define VJ_DS41_HC_PRE_FAST_CPU_EMU 1
#define VJ_DS41_RMS_QUANT_FAST_CPU_EMU 1
#define VJ_DS41_RMS_QUANT_CPU_EMU 1
#include "ops/kernels/vj_ds41_hc_pre_fast.hip"
#include "ops/kernels/vj_ds41_rms_quant_fast.hip"
#include "ops/kernels/vj_ds41_rms_quant.hip"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using vjhcf::VjDs41HcPreFastArgs;

namespace {

int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    float next(float lo = -1.0f, float hi = 1.0f) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const double u = static_cast<double>((s >> 11) & ((1ull << 53) - 1ull)) / static_cast<double>(1ull << 53);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

float block8_sum(const float* part) {
    float s_red[8];
    for (uint32_t w = 0; w < 8u; ++w) {
        float p[32];
        for (uint32_t l = 0; l < 32u; ++l) p[l] = part[w * 32u + l];
        for (uint32_t stride = 16u; stride >= 1u; stride >>= 1u)
            for (uint32_t l = 0; l < stride; ++l) p[l] += p[l + stride];
        s_red[w] = p[0];
    }
    float tot = s_red[0] + s_red[1];
    for (uint32_t w = 2u; w < 8u; ++w) tot += s_red[w];
    return tot;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

// ---------------------------------------------------------------------------------------------------------------
// Reference: current coherent hc_pre_fused decode path (25-WG kernel) replayed with its exact global order.
// ---------------------------------------------------------------------------------------------------------------
struct HcOutputs {
    std::vector<float> pre, post, comb;
    std::vector<float> y;
    std::vector<uint16_t> ybf16;
    std::vector<int8_t> yq8;
    std::vector<float> yq8s;
    std::vector<uint8_t> yq1;
};

void old_hc_pre_reference(const std::vector<float>& x, const std::vector<float>& hc_fn,
                          const float scale[3], const std::vector<float>& base,
                          const std::vector<float>& pre_in, const std::vector<float>* norm_w,
                          uint32_t dim, uint32_t iters, float hc_eps, float norm_eps,
                          uint32_t flags, HcOutputs* o) {
    const uint32_t hcdim = 4u * dim, nf4 = dim, dim4 = dim >> 2, nb = dim >> 5;
    std::vector<float> per(256);
    std::vector<float> x2per(256);
    float dots[24];
    float x2 = 0.0f;
    for (uint32_t r = 0; r < 24u; ++r) {
        const float* row = &hc_fn[static_cast<size_t>(r) * hcdim];
        for (uint32_t tid = 0; tid < 256u; ++tid) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            for (uint32_t idx = tid; idx < nf4; idx += 256u) {
                const size_t off = static_cast<size_t>(idx) * 4u;
                const float4 xf = *reinterpret_cast<const float4*>(&x[off]);
                const float4 wf = *reinterpret_cast<const float4*>(row + off);
                a0 = fmaf(xf.x, wf.x, a0); a1 = fmaf(xf.y, wf.y, a1);
                a2 = fmaf(xf.z, wf.z, a2); a3 = fmaf(xf.w, wf.w, a3);
                q0 = fmaf(xf.x, xf.x, q0); q1 = fmaf(xf.y, xf.y, q1);
                q2 = fmaf(xf.z, xf.z, q2); q3 = fmaf(xf.w, xf.w, q3);
            }
            per[tid] = (a0 + a1) + (a2 + a3);
            x2per[tid] = (q0 + q1) + (q2 + q3);
        }
        dots[r] = block8_sum(per.data());
        if (r == 0u) x2 = block8_sum(x2per.data());
    }
    const float rsqrt = 1.0f / std::sqrt(x2 / static_cast<float>(hcdim) + norm_eps);
    float mixes[24];
    for (uint32_t r = 0; r < 24u; ++r) mixes[r] = dots[r] * rsqrt;
    o->pre.assign(4, 0.0f); o->post.assign(4, 0.0f); o->comb.assign(16, 0.0f);
    vj_ds41::hc_split_sinkhorn(mixes, scale, base.data(), o->pre.data(), o->post.data(), o->comb.data(), iters, hc_eps);

    // Collapse + RMSNorm + exact output writers (legacy decode path order).
    std::vector<float> yraw(dim);
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        for (uint32_t idx = tid; idx < dim4; idx += 256u) {
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float4 x0 = *reinterpret_cast<const float4*>(&x[off]);
            const float4 x1 = *reinterpret_cast<const float4*>(&x[off + dim]);
            const float4 x2v = *reinterpret_cast<const float4*>(&x[off + 2u * dim]);
            const float4 x3 = *reinterpret_cast<const float4*>(&x[off + 3u * dim]);
            float4 yv;
            yv.x = (pre_in[0] * x0.x + pre_in[1] * x1.x) + (pre_in[2] * x2v.x + pre_in[3] * x3.x);
            yv.y = (pre_in[0] * x0.y + pre_in[1] * x1.y) + (pre_in[2] * x2v.y + pre_in[3] * x3.y);
            yv.z = (pre_in[0] * x0.z + pre_in[1] * x1.z) + (pre_in[2] * x2v.z + pre_in[3] * x3.z);
            yv.w = (pre_in[0] * x0.w + pre_in[1] * x1.w) + (pre_in[2] * x2v.w + pre_in[3] * x3.w);
            yraw[off + 0u] = yv.x; yraw[off + 1u] = yv.y;
            yraw[off + 2u] = yv.z; yraw[off + 3u] = yv.w;
            y0 = fmaf(yv.x, yv.x, y0); y1 = fmaf(yv.y, yv.y, y1);
            y2 = fmaf(yv.z, yv.z, y2); y3 = fmaf(yv.w, yv.w, y3);
        }
        per[tid] = (y0 + y1) + (y2 + y3);
    }
    const float rsqrt2 = 1.0f / std::sqrt(block8_sum(per.data()) / static_cast<float>(dim) + norm_eps);
    const bool has_gamma = norm_w != nullptr;
    const uint32_t qflags = flags & (vjhcf::kOutF32 | vjhcf::kOutBf16 | vjhcf::kOutQ8 | vjhcf::kOutQ8_1);
    if (!qflags) return;
    if (flags & vjhcf::kOutF32) o->y.assign(dim, 0.0f);
    if (flags & vjhcf::kOutBf16) o->ybf16.assign(dim, 0);
    if (flags & vjhcf::kOutQ8) { o->yq8.assign(dim, 0); o->yq8s.assign(nb, 0.0f); }
    if (flags & vjhcf::kOutQ8_1) o->yq1.assign(static_cast<size_t>(nb) * 36u, 0);
    for (uint32_t b = 0; b < nb; ++b) {
        float raw[32], v[32];
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t c = (b << 5) + s;
            const float oy = yraw[c];
            if (has_gamma) { raw[s] = (oy * rsqrt2) * (*norm_w)[c]; v[s] = raw[s]; }
            else { raw[s] = oy; v[s] = oy * rsqrt2; }
            if (flags & vjhcf::kOutF32) o->y[c] = v[s];
            if (flags & vjhcf::kOutBf16) o->ybf16[c] = vjf::f2bf(v[s]);
        }
        if (!(flags & (vjhcf::kOutQ8 | vjhcf::kOutQ8_1))) continue;
        float amax = 0.0f;
        for (uint32_t s = 0; s < 32u; ++s) amax = std::fmax(amax, std::fabs(raw[s]));
        const float d0 = vjf::q8_scale(amax);
        const float d = has_gamma ? d0 : d0 * rsqrt2;
        int32_t codes[32];
        for (uint32_t s = 0; s < 32u; ++s) codes[s] = static_cast<int32_t>(vjf::q8_code(raw[s], amax));
        if (flags & vjhcf::kOutQ8) {
            for (uint32_t s = 0; s < 32u; ++s) o->yq8[(b << 5) + s] = static_cast<int8_t>(codes[s]);
            o->yq8s[b] = d;
        }
        if (flags & vjhcf::kOutQ8_1) {
            for (uint32_t s = 0; s < 32u; ++s) o->yq1[b * 36u + s] = static_cast<uint8_t>(codes[s]);
            int32_t sum = 0;
            for (uint32_t s = 0; s < 32u; ++s) sum += codes[s];
            const uint16_t dh = vjf::f2h(d);
            const uint16_t sh = vjf::f2h(d * static_cast<float>(sum));
            o->yq1[b * 36u + 32u] = static_cast<uint8_t>(dh & 0xffu);
            o->yq1[b * 36u + 33u] = static_cast<uint8_t>(dh >> 8);
            o->yq1[b * 36u + 34u] = static_cast<uint8_t>(sh & 0xffu);
            o->yq1[b * 36u + 35u] = static_cast<uint8_t>(sh >> 8);
        }
    }
}

void run_hc_case(uint32_t dim, uint32_t seed, uint32_t flags, bool gamma_absorbed) {
    const uint32_t hcdim = 4u * dim, iters = 20;
    const float hc_eps = 1e-6f, norm_eps = 1e-20f;
    Rng rng(0x9e3779b97f4a7c15ull ^ (uint64_t(seed) << 32) ^ (uint64_t(flags) << 8) ^ uint64_t(dim));
    std::vector<float> x(hcdim), hc_fn(static_cast<size_t>(24) * hcdim), base(24), pre_in(4), norm_w(dim);
    const float scale[3] = {0.7f, 0.9f, 1.3f};
    for (auto& v : x) v = rng.next();
    for (auto& v : hc_fn) v = rng.next(-0.08f, 0.08f);
    for (auto& v : base) v = rng.next(-0.5f, 0.5f);
    for (auto& v : pre_in) v = rng.next(0.1f, 1.0f);
    for (auto& v : norm_w) v = rng.next(0.5f, 1.5f);

    // Reference current coherent kernel output.
    HcOutputs ref;
    old_hc_pre_reference(x, hc_fn, scale, base, pre_in, gamma_absorbed ? nullptr : &norm_w,
                         dim, iters, hc_eps, norm_eps, flags, &ref);

    // Fast kernel CPU replay.
    const uint32_t nb = dim >> 5;
    std::vector<float> fpre(4), fpost(4), fcomb(16), fy;
    std::vector<uint16_t> fybf16;
    std::vector<int8_t> fyq8;
    std::vector<float> fyq8s;
    std::vector<uint8_t> fyq1;
    if (flags & vjhcf::kOutF32) fy.assign(dim, -7.0f);
    if (flags & vjhcf::kOutBf16) fybf16.assign(dim, 0);
    if (flags & vjhcf::kOutQ8) { fyq8.assign(dim, 0xA5); fyq8s.assign(nb, -3.0f); }
    if (flags & vjhcf::kOutQ8_1) fyq1.assign(static_cast<size_t>(nb) * 36u, 0xA5);
    VjDs41HcPreFastArgs a{};
    a.x = reinterpret_cast<uint64_t>(x.data());
    a.hc_fn = reinterpret_cast<uint64_t>(hc_fn.data());
    a.hc_scale = reinterpret_cast<uint64_t>(scale);
    a.hc_base = reinterpret_cast<uint64_t>(base.data());
    a.pre_in = reinterpret_cast<uint64_t>(pre_in.data());
    a.norm_w = gamma_absorbed ? 0ull : reinterpret_cast<uint64_t>(norm_w.data());
    a.pre = reinterpret_cast<uint64_t>(fpre.data());
    a.post = reinterpret_cast<uint64_t>(fpost.data());
    a.comb = reinterpret_cast<uint64_t>(fcomb.data());
    a.y = fy.empty() ? 0ull : reinterpret_cast<uint64_t>(fy.data());
    a.ybf16 = fybf16.empty() ? 0ull : reinterpret_cast<uint64_t>(fybf16.data());
    a.yq8 = fyq8.empty() ? 0ull : reinterpret_cast<uint64_t>(fyq8.data());
    a.yq8s = fyq8s.empty() ? 0ull : reinterpret_cast<uint64_t>(fyq8s.data());
    a.yq1 = fyq1.empty() ? 0ull : reinterpret_cast<uint64_t>(fyq1.data());
    a.n = 1; a.dim = dim; a.iters = iters; a.flags = flags;
    a.hc_eps = hc_eps; a.norm_eps = norm_eps;
    vjhcf::cpu::run(a);

    // fp32 pre/post/comb vs independent double-precision reference (max_abs <= 1e-5).
    double ss = 0.0;
    for (float v : x) ss += static_cast<double>(v) * static_cast<double>(v);
    const double rsqrt_d = 1.0 / std::sqrt(ss / static_cast<double>(hcdim) + static_cast<double>(norm_eps));
    float mixes_ref[24];
    for (uint32_t r = 0; r < 24u; ++r) {
        const float* row = &hc_fn[static_cast<size_t>(r) * hcdim];
        double acc = 0.0;
        for (uint32_t i = 0; i < hcdim; ++i) acc += static_cast<double>(x[i]) * static_cast<double>(row[i]);
        mixes_ref[r] = static_cast<float>(acc * rsqrt_d);
    }
    std::vector<float> rpre(4), rpost(4), rcomb(16);
    vj_ds41::hc_split_sinkhorn(mixes_ref, scale, base.data(), rpre.data(), rpost.data(), rcomb.data(), iters, hc_eps);
    const double epre = max_abs_diff(fpre, rpre);
    const double epost = max_abs_diff(fpost, rpost);
    const double ecomb = max_abs_diff(fcomb, rcomb);
    CHECK(epre <= 1e-5 && epost <= 1e-5 && ecomb <= 1e-5);
    // Splitting by legacy half-wave must not change the recurrent coefficients.
    CHECK(fpre == ref.pre);
    CHECK(fpost == ref.post);
    CHECK(fcomb == ref.comb);

    // fp32 y vs double reference + byte-equal to current kernel.
    if (flags & vjhcf::kOutF32) {
        std::vector<float> ry(dim);
        std::vector<double> yd(dim);
        double sy = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            double v = 0.0;
            for (uint32_t k = 0; k < 4u; ++k) v += static_cast<double>(pre_in[k]) * static_cast<double>(x[k * dim + d]);
            yd[d] = v;
            sy += v * v;
        }
        const double rsqrt_yd = 1.0 / std::sqrt(sy / static_cast<double>(dim) + static_cast<double>(norm_eps));
        for (uint32_t d = 0; d < dim; ++d) {
            const double g = gamma_absorbed ? 1.0 : static_cast<double>(norm_w[d]);
            ry[d] = static_cast<float>(yd[d] * rsqrt_yd * g);
        }
        const double ey = max_abs_diff(fy, ry);
        CHECK(ey <= 1e-5);
        CHECK(fy == ref.y);
        std::printf("hc_pre_fast d=%u flags=0x%x %s: pre/post/comb max_abs=%.2e, y max_abs=%.2e, exact=%d\n",
                    dim, flags, gamma_absorbed ? "absorbed" : "gamma", std::max({epre, epost, ecomb}), ey,
                    int(fy == ref.y));
    }
    if (flags & vjhcf::kOutBf16) {
        CHECK(fybf16 == ref.ybf16);
        std::printf("hc_pre_fast d=%u bf16: exact=%d\n", dim, int(fybf16 == ref.ybf16));
    }
    if (flags & vjhcf::kOutQ8) {
        CHECK(fyq8 == ref.yq8);
        CHECK(std::memcmp(fyq8s.data(), ref.yq8s.data(), nb * sizeof(float)) == 0);
        std::printf("hc_pre_fast d=%u flags=0x%x %s: q8_exact=%d q8s_exact=%d\n", dim, flags,
                    gamma_absorbed ? "absorbed" : "gamma", int(fyq8 == ref.yq8),
                    int(std::memcmp(fyq8s.data(), ref.yq8s.data(), nb * sizeof(float)) == 0));
        if (!fyq8.empty()) {
            // Negative control: one code flip must be detected by the byte comparator.
            std::vector<int8_t> bad = fyq8;
            bad[dim / 2] ^= 1;
            CHECK(bad != ref.yq8);
        }
    }
    if (flags & vjhcf::kOutQ8_1) {
        CHECK(fyq1 == ref.yq1);
        std::printf("hc_pre_fast d=%u q8_1: exact=%d\n", dim, int(fyq1 == ref.yq1));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Reference: current coherent 2-WG rms_quant_pair (vjrmsq::vj_ds41_rms_quant_pair_cpu) vs fast CPU replay.
// ---------------------------------------------------------------------------------------------------------------
void run_rms_pair_case(uint32_t q_cols, uint32_t q_mode, uint32_t kv_cols, uint32_t seed) {
    Rng rng(0x123456789abcdef0ull ^ (uint64_t(seed) << 1) ^ uint64_t(q_mode));
    std::vector<float> xq(q_cols), wq(q_cols), xkv(kv_cols), wkv(kv_cols);
    for (auto& v : xq) v = rng.next(-2.0f, 2.0f);
    for (auto& v : wq) v = rng.next(0.25f, 1.5f);
    for (auto& v : xkv) v = rng.next(-2.0f, 2.0f);
    for (auto& v : wkv) v = rng.next(0.25f, 1.5f);
    const float eps = 1e-20f;
    const uint32_t nbq = q_cols >> 5;

    std::vector<float> outq(q_cols, -7.0f), outkv(kv_cols, -7.0f);
    std::vector<float> scq(nbq * 2u + 2u, -3.0f);
    std::vector<uint8_t> qq(q_cols, 0xA5);
    vjds41spec::RmsQuantPairArgs ref{};
    ref.q.x = reinterpret_cast<uint64_t>(xq.data()); ref.q.w = reinterpret_cast<uint64_t>(wq.data());
    ref.q.out = reinterpret_cast<uint64_t>(outq.data()); ref.q.q = reinterpret_cast<uint64_t>(qq.data());
    ref.q.sc = reinterpret_cast<uint64_t>(scq.data());
    ref.q.cols = q_cols; ref.q.mode = q_mode; ref.q.eps = eps;
    ref.kv.x = reinterpret_cast<uint64_t>(xkv.data()); ref.kv.w = reinterpret_cast<uint64_t>(wkv.data());
    ref.kv.out = reinterpret_cast<uint64_t>(outkv.data());
    ref.kv.cols = kv_cols; ref.kv.mode = 2u; ref.kv.eps = eps;
    vjrmsq::vj_ds41_rms_quant_pair_cpu(ref);

    std::vector<float> foutq(q_cols, -9.0f), foutkv(kv_cols, -9.0f);
    std::vector<float> fscq(nbq * 2u + 2u, -5.0f);
    std::vector<uint8_t> fqq(q_cols, 0x5A);
    vjds41spec::RmsQuantPairArgs fast = ref;
    fast.q.out = reinterpret_cast<uint64_t>(foutq.data()); fast.q.q = reinterpret_cast<uint64_t>(fqq.data());
    fast.q.sc = reinterpret_cast<uint64_t>(fscq.data());
    fast.kv.out = reinterpret_cast<uint64_t>(foutkv.data());
    vjrmqfast::pair_cpu(fast);

    const double eq = max_abs_diff(foutq, outq);
    const double ekv = max_abs_diff(foutkv, outkv);
    CHECK(eq <= 1e-5 && ekv <= 1e-5);
    CHECK(foutq == outq && foutkv == outkv);
    if (q_mode == 0u) {
        CHECK(std::memcmp(fqq.data(), qq.data(), q_cols / 2u) == 0);
        CHECK(std::memcmp(fscq.data(), scq.data(), nbq * 2u * sizeof(float)) == 0);
        std::printf("rms_quant_pair_fast q=%u mode=sub4 kv=%u: q_out max_abs=%.2e kv_out max_abs=%.2e int4_exact=%d\n",
                    q_cols, kv_cols, eq, ekv, int(std::memcmp(fqq.data(), qq.data(), q_cols / 2u) == 0));
        std::vector<uint8_t> bad = fqq;
        bad[q_cols / 4u] ^= 0x10;
        CHECK(std::memcmp(bad.data(), qq.data(), q_cols / 2u) != 0);
    } else {
        CHECK(std::memcmp(fqq.data(), qq.data(), q_cols) == 0);
        CHECK(std::memcmp(fscq.data(), scq.data(), nbq * sizeof(float)) == 0);
        std::printf("rms_quant_pair_fast q=%u mode=q8 kv=%u: q_out max_abs=%.2e kv_out max_abs=%.2e int8_exact=%d\n",
                    q_cols, kv_cols, eq, ekv, int(std::memcmp(fqq.data(), qq.data(), q_cols) == 0));
        std::vector<uint8_t> bad = fqq;
        bad[q_cols / 3u] ^= 0x01;
        CHECK(std::memcmp(bad.data(), qq.data(), q_cols) != 0);
    }
}

// Non-null pointers whose output flag bit is clear must never be written (the kernel gates every image writer
// on its flag bit, so an unflagged pointer cannot reach an unchecked capacity).
void run_hc_flag_gate_case(uint32_t dim) {
    const uint32_t hcdim = 4u * dim, iters = 20;
    const float hc_eps = 1e-6f, norm_eps = 1e-20f;
    Rng rng(0xfeedface12345678ull ^ uint64_t(dim));
    std::vector<float> x(hcdim), hc_fn(static_cast<size_t>(24) * hcdim), base(24), pre_in(4), norm_w(dim);
    const float scale[3] = {0.7f, 0.9f, 1.3f};
    for (auto& v : x) v = rng.next();
    for (auto& v : hc_fn) v = rng.next(-0.08f, 0.08f);
    for (auto& v : base) v = rng.next(-0.5f, 0.5f);
    for (auto& v : pre_in) v = rng.next(0.1f, 1.0f);
    for (auto& v : norm_w) v = rng.next(0.5f, 1.5f);
    const uint32_t nb = dim >> 5;
    const float f32_sentinel = -7.0f;
    const uint16_t bf16_sentinel = 0xBEEFu;
    const int8_t q8_sentinel = static_cast<int8_t>(0xA5);
    const float q8s_sentinel = -3.0f;
    const uint8_t q1_sentinel = 0xA5u;

    const uint32_t cases[] = {vjhcf::kOutF32, vjhcf::kOutQ8, vjhcf::kOutQ8_1,
                              vjhcf::kOutF32 | vjhcf::kOutQ8};
    for (uint32_t flags : cases) {
        std::vector<float> fpre(4), fpost(4), fcomb(16);
        std::vector<float> fy(dim, f32_sentinel);
        std::vector<uint16_t> fybf16(dim, bf16_sentinel);
        std::vector<int8_t> fyq8(dim, q8_sentinel);
        std::vector<float> fyq8s(nb, q8s_sentinel);
        std::vector<uint8_t> fyq1(static_cast<size_t>(nb) * 36u, q1_sentinel);
        VjDs41HcPreFastArgs a{};
        a.x = reinterpret_cast<uint64_t>(x.data());
        a.hc_fn = reinterpret_cast<uint64_t>(hc_fn.data());
        a.hc_scale = reinterpret_cast<uint64_t>(scale);
        a.hc_base = reinterpret_cast<uint64_t>(base.data());
        a.pre_in = reinterpret_cast<uint64_t>(pre_in.data());
        a.norm_w = reinterpret_cast<uint64_t>(norm_w.data());
        a.pre = reinterpret_cast<uint64_t>(fpre.data());
        a.post = reinterpret_cast<uint64_t>(fpost.data());
        a.comb = reinterpret_cast<uint64_t>(fcomb.data());
        a.y = reinterpret_cast<uint64_t>(fy.data());
        a.ybf16 = reinterpret_cast<uint64_t>(fybf16.data());
        a.yq8 = reinterpret_cast<uint64_t>(fyq8.data());
        a.yq8s = reinterpret_cast<uint64_t>(fyq8s.data());
        a.yq1 = reinterpret_cast<uint64_t>(fyq1.data());
        a.n = 1; a.dim = dim; a.iters = iters; a.flags = flags;
        a.hc_eps = hc_eps; a.norm_eps = norm_eps;
        vjhcf::cpu::run(a);

        const bool w_f32 = (flags & vjhcf::kOutF32) != 0u;
        const bool w_bf16 = (flags & vjhcf::kOutBf16) != 0u;
        const bool w_q8 = (flags & vjhcf::kOutQ8) != 0u;
        const bool w_q1 = (flags & vjhcf::kOutQ8_1) != 0u;
        auto unchanged_f32 = [&](const std::vector<float>& v) {
            return std::all_of(v.begin(), v.end(), [&](float xv) { return xv == f32_sentinel; });
        };
        auto unchanged_bf16 = [&](const std::vector<uint16_t>& v) {
            return std::all_of(v.begin(), v.end(), [&](uint16_t xv) { return xv == bf16_sentinel; });
        };
        auto unchanged_q8 = [&](const std::vector<int8_t>& v) {
            return std::all_of(v.begin(), v.end(), [&](int8_t xv) { return xv == q8_sentinel; });
        };
        auto unchanged_q8s = [&](const std::vector<float>& v) {
            return std::all_of(v.begin(), v.end(), [&](float xv) { return xv == q8s_sentinel; });
        };
        auto unchanged_q1 = [&](const std::vector<uint8_t>& v) {
            return std::all_of(v.begin(), v.end(), [&](uint8_t xv) { return xv == q1_sentinel; });
        };
        CHECK(w_f32 ? !unchanged_f32(fy) : unchanged_f32(fy));
        CHECK(w_bf16 ? !unchanged_bf16(fybf16) : unchanged_bf16(fybf16));
        CHECK(w_q8 ? !unchanged_q8(fyq8) : unchanged_q8(fyq8));
        CHECK(w_q8 ? !unchanged_q8s(fyq8s) : unchanged_q8s(fyq8s));
        CHECK(w_q1 ? !unchanged_q1(fyq1) : unchanged_q1(fyq1));
        // pre/post/comb are mandatory outputs independent of the image flags.
        CHECK(fpre[0] != 0.0f || fpre[1] != 0.0f || fpre[2] != 0.0f || fpre[3] != 0.0f);
        std::printf("hc_pre_fast d=%u flag_gate flags=0x%x: unflagged_writes=0\n", dim, flags);
    }
}

}  // namespace

int main() {
    // Real DS4.1 shapes: d = 5120, hc = 4, q_lora = 1280, kv_lora = 512.
    const uint32_t dim = 5120u, q_lora = 1280u, kv_lora = 512u;
    for (uint32_t seed = 1; seed <= 3u; ++seed) {
        run_hc_case(dim, seed, vjhcf::kOutF32, false);
        run_hc_case(dim, seed, vjhcf::kOutF32, true);
        run_hc_case(dim, seed, vjhcf::kOutQ8, false);
        run_hc_case(dim, seed, vjhcf::kOutQ8, true);
        run_hc_case(dim, seed, vjhcf::kOutQ8_1, false);
        run_hc_case(dim, seed, vjhcf::kOutF32 | vjhcf::kOutBf16 | vjhcf::kOutQ8 | vjhcf::kOutQ8_1, false);
        run_rms_pair_case(q_lora, 0u, kv_lora, seed);
        run_rms_pair_case(q_lora, 1u, kv_lora, seed);
    }
    run_hc_flag_gate_case(1280u);
    // Also cover the 5120-col RMS width used by attn_norm on the same toggle family.
    run_rms_pair_case(dim, 0u, kv_lora, 77u);
    run_rms_pair_case(dim, 1u, kv_lora, 78u);

    if (fails) { std::printf("test_ds41_hc_pre_fast_parity: %d FAILED\n", fails); return 1; }
    std::puts("test_ds41_hc_pre_fast_parity: PASS");
    return 0;
}
