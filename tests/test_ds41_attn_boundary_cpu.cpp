// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity test for the fused FFN->Attn boundary
//   vj_ds41_hc_attn_boundary_fused (VJ_DS41_FUSE_ATTN_BOUNDARY=1)
// which chains: k7_down FP16-wire BAR0 AllReduce -> FFN hc_post over H[4][dim] in place -> next-layer Attn hc_pre
// (HcNorm + 24-mix GEMV + Sinkhorn-20 + collapse with the carried ffn_pre) -> fp32 RMSNorm (eps 1e-20) -> Q8 image.
//
// Replays the kernel's exact reduction tree and wire layout element for element and checks:
//   * bit-exact agreement with the separate FFN hc_post + next-layer Attn hc_pre + RMSNorm + Q8 quant stages;
//   * relL2 <= 1e-6 against a double-precision transcription (pre-wire path);
//   * FP16-wire end-to-end relL2 <= 1.0e-3 (4x the existing FP16 wire bound) with negative controls;
//   * rmsnorm_absorb (norm_w = 0) parity and the Q8 dequant bound;
//   * the shared k7_hc_post_elem epilogue math vs the canonical hc_post formula.
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_ds41_k7_moe.hip"
#define VJ_DS41_HC_PRE_V2_CPU_EMU
#include "ops/kernels/vj_ds41_hc_pre_v2.hip"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    float next(float lo = -1.0f, float hi = 1.0f) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const double u = static_cast<double>((s >> 11) & ((1ull << 53) - 1ull)) / static_cast<double>(1ull << 53);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

template <class A, class B>
double rel_l2(const std::vector<A>& got, const std::vector<B>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double diff = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        const double r = static_cast<double>(ref[i]);
        num += diff * diff;
        den += r * r;
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

float block_reduce_host(const float parts[256]) {
    float s_red[8];
    for (uint32_t w = 0; w < 8u; ++w) {
        float p[32];
        for (uint32_t l = 0; l < 32u; ++l) p[l] = parts[w * 32u + l];
        s_red[w] = vjf::hc_dot_tree_host(p);
    }
    float tot = s_red[0] + s_red[1];
    for (uint32_t w = 2u; w < 8u; ++w) tot += s_red[w];
    return tot;
}

// Kernel phase 2a row: 256 threads over flattened H [4][dim] float4 chunks with the two-deep schedule; returns
// the canonical block reduction of the row dot and of the HcNorm sum of squares.
void attn_mix_row(const std::vector<float>& H, const float* row, uint32_t hcdim, float& dot, float& x2) {
    const uint32_t nf4 = hcdim >> 2;
    float pd[256], px[256];
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        uint32_t idx = tid;
        for (; idx + 256u < nf4; idx += 512u) {
            const size_t o0 = static_cast<size_t>(idx) * 4u;
            const size_t o1 = static_cast<size_t>(idx + 256u) * 4u;
            a0 = fmaf(H[o0], row[o0], a0); a1 = fmaf(H[o0 + 1u], row[o0 + 1u], a1);
            a2 = fmaf(H[o0 + 2u], row[o0 + 2u], a2); a3 = fmaf(H[o0 + 3u], row[o0 + 3u], a3);
            q0 = fmaf(H[o0], H[o0], q0); q1 = fmaf(H[o0 + 1u], H[o0 + 1u], q1);
            q2 = fmaf(H[o0 + 2u], H[o0 + 2u], q2); q3 = fmaf(H[o0 + 3u], H[o0 + 3u], q3);
            a0 = fmaf(H[o1], row[o1], a0); a1 = fmaf(H[o1 + 1u], row[o1 + 1u], a1);
            a2 = fmaf(H[o1 + 2u], row[o1 + 2u], a2); a3 = fmaf(H[o1 + 3u], row[o1 + 3u], a3);
            q0 = fmaf(H[o1], H[o1], q0); q1 = fmaf(H[o1 + 1u], H[o1 + 1u], q1);
            q2 = fmaf(H[o1 + 2u], H[o1 + 2u], q2); q3 = fmaf(H[o1 + 3u], H[o1 + 3u], q3);
        }
        for (; idx < nf4; idx += 256u) {
            const size_t o = static_cast<size_t>(idx) * 4u;
            a0 = fmaf(H[o], row[o], a0); a1 = fmaf(H[o + 1u], row[o + 1u], a1);
            a2 = fmaf(H[o + 2u], row[o + 2u], a2); a3 = fmaf(H[o + 3u], row[o + 3u], a3);
            q0 = fmaf(H[o], H[o], q0); q1 = fmaf(H[o + 1u], H[o + 1u], q1);
            q2 = fmaf(H[o + 2u], H[o + 2u], q2); q3 = fmaf(H[o + 3u], H[o + 3u], q3);
        }
        pd[tid] = (a0 + a1) + (a2 + a3);
        px[tid] = (q0 + q1) + (q2 + q3);
    }
    dot = block_reduce_host(pd);
    x2 = block_reduce_host(px);
}

// Separate FFN hc_post stage: y[k] = post[k] * f + sum_j comb[j][k] * H[j], left-assoc as k7_hc_post_elem.
std::vector<float> stage_ffn_hc_post(const std::vector<float>& H, const std::vector<float>& f,
                                     const float post[4], const float comb[16]) {
    const uint32_t dim = static_cast<uint32_t>(f.size());
    std::vector<float> out(4u * dim);
    for (uint32_t d = 0; d < dim; ++d) {
        const float r0 = H[d], r1 = H[dim + d], r2 = H[2u * dim + d], r3 = H[3u * dim + d];
        for (uint32_t k = 0; k < 4u; ++k)
            out[k * dim + d] = vegajet::ds41k7::k7_hc_post_elem(
                f[d], r0, r1, r2, r3, post[k], comb[k], comb[4u + k], comb[8u + k], comb[12u + k]);
    }
    return out;
}

struct AttnStageOut {
    std::vector<float> pre, post, comb;
    std::vector<float> normed;
    std::vector<int8_t> q8;
    std::vector<float> q8s;
    std::vector<float> deq;
};

// Separate next-layer Attn hc_pre + RMSNorm + Q8 stage (kernel phase 2a/2b arithmetic).
AttnStageOut stage_attn_hc_pre(const std::vector<float>& H, uint32_t dim, const std::vector<float>& hc_fn,
                               const float scale[3], const std::vector<float>& base, const std::vector<float>& pre_in,
                               const std::vector<float>* norm_w, uint32_t iters, float hc_eps, float norm_eps) {
    const uint32_t hcdim = 4u * dim, dim4 = dim >> 2, nb = dim >> 5;
    AttnStageOut o;
    o.pre.assign(4, 0.0f); o.post.assign(4, 0.0f); o.comb.assign(16, 0.0f);
    float mixes[24];
    for (uint32_t r = 0; r < 24u; ++r) {
        float dot, x2;
        attn_mix_row(H, &hc_fn[static_cast<size_t>(r) * hcdim], hcdim, dot, x2);
        const float rsqrt = 1.0f / std::sqrt(x2 / static_cast<float>(hcdim) + norm_eps);
        mixes[r] = dot * rsqrt;
    }
    vj_ds41::hc_split_sinkhorn(mixes, scale, base.data(), o.pre.data(), o.post.data(), o.comb.data(), iters, hc_eps);

    std::vector<float> y(dim);
    float parts[256];
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        for (uint32_t idx = tid; idx < dim4; idx += 256u) {
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float v0 = (pre_in[0] * H[off] + pre_in[1] * H[dim + off]) +
                             (pre_in[2] * H[2u * dim + off] + pre_in[3] * H[3u * dim + off]);
            const float v1 = (pre_in[0] * H[off + 1u] + pre_in[1] * H[dim + off + 1u]) +
                             (pre_in[2] * H[2u * dim + off + 1u] + pre_in[3] * H[3u * dim + off + 1u]);
            const float v2 = (pre_in[0] * H[off + 2u] + pre_in[1] * H[dim + off + 2u]) +
                             (pre_in[2] * H[2u * dim + off + 2u] + pre_in[3] * H[3u * dim + off + 2u]);
            const float v3 = (pre_in[0] * H[off + 3u] + pre_in[1] * H[dim + off + 3u]) +
                             (pre_in[2] * H[2u * dim + off + 3u] + pre_in[3] * H[3u * dim + off + 3u]);
            y[off] = v0; y[off + 1u] = v1; y[off + 2u] = v2; y[off + 3u] = v3;
            y0 = fmaf(v0, v0, y0); y1 = fmaf(v1, v1, y1);
            y2 = fmaf(v2, v2, y2); y3 = fmaf(v3, v3, y3);
        }
        parts[tid] = (y0 + y1) + (y2 + y3);
    }
    const float rsqrt2 = 1.0f / std::sqrt(block_reduce_host(parts) / static_cast<float>(dim) + norm_eps);
    const bool has_gamma = norm_w != nullptr;
    std::vector<float> sy(dim);
    if (has_gamma) {
        for (uint32_t d = 0; d < dim; ++d) sy[d] = (y[d] * rsqrt2) * (*norm_w)[d];
    } else {
        sy = y;
    }
    o.normed.assign(dim, 0.0f);
    for (uint32_t d = 0; d < dim; ++d) o.normed[d] = has_gamma ? sy[d] : sy[d] * rsqrt2;
    o.q8.assign(dim, 0); o.q8s.assign(nb, 0.0f); o.deq.assign(dim, 0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (uint32_t s = 0; s < 32u; ++s) {
            const float a = std::fabs(sy[b * 32u + s]);
            amax = a > amax ? a : amax;
        }
        const float d0 = vjf::q8_scale(amax);
        const float d = has_gamma ? d0 : d0 * rsqrt2;
        o.q8s[b] = d;
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t c = b * 32u + s;
            const int8_t code = vjf::q8_code(sy[c], amax);
            o.q8[c] = code;
            o.deq[c] = static_cast<float>(code) * d;
        }
    }
    return o;
}

void test_attn_boundary() {
    constexpr uint32_t nranks = 3u, dim = 5120u, hcdim = 4u * dim;
    constexpr float hc_eps = 1e-6f, norm_eps = 1e-20f;
    constexpr float kFp16WireLimit = 2.5e-4f;
    Rng rng(0xa77b0d123456789ull);

    // FFN hc_post coefficients from the reference Sinkhorn, and the residual H before the FFN update.
    float f_mix[24], f_scale[3] = {0.7f, 0.9f, 1.3f}, f_base[24];
    for (auto& v : f_mix) v = rng.next(-1.5f, 1.5f);
    for (auto& v : f_base) v = rng.next(-0.5f, 0.5f);
    float f_pre[4], f_post[4], f_comb[16];
    vj_ds41::hc_split_sinkhorn(f_mix, f_scale, f_base, f_pre, f_post, f_comb, 20, hc_eps);
    (void)f_pre;

    std::vector<float> H0(hcdim);
    for (auto& v : H0) v = rng.next(-1.0f, 1.0f);
    std::vector<std::vector<float>> partial(nranks, std::vector<float>(dim));
    for (auto& p : partial) for (auto& v : p) v = rng.next(-1.0f, 1.0f);

    // FP16 BAR0 wire reduction in fixed card order 0,1,2 (k7_wire_reduce3) and the pre-wire float sum.
    std::vector<float> f_wire(dim), f_prewire(dim);
    std::vector<double> f_ref(dim);
    for (uint32_t d = 0; d < dim; ++d) {
        const uint16_t h0 = vegajet::ds41k7::k7_f32_to_f16(partial[0][d]);
        const uint16_t h1 = vegajet::ds41k7::k7_f32_to_f16(partial[1][d]);
        const uint16_t h2 = vegajet::ds41k7::k7_f32_to_f16(partial[2][d]);
        const uint32_t w0 = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h0) << 16);
        const uint32_t w1 = static_cast<uint32_t>(h1) | (static_cast<uint32_t>(h1) << 16);
        const uint32_t w2 = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h2) << 16);
        f_wire[d] = vegajet::ds41k7::k7_wire_reduce3(w0, w1, w2, 0u);
        f_prewire[d] = (partial[0][d] + partial[1][d]) + partial[2][d];
        f_ref[d] = static_cast<double>(partial[0][d]) + static_cast<double>(partial[1][d]) + static_cast<double>(partial[2][d]);
    }

    // Next-layer Attn hc_pre inputs.
    std::vector<float> hc_fn(static_cast<size_t>(24u) * hcdim);
    for (auto& v : hc_fn) v = rng.next(-0.08f, 0.08f);
    float a_scale[3] = {0.7f, 0.9f, 1.3f};
    std::vector<float> a_base(24);
    for (auto& v : a_base) v = rng.next(-0.5f, 0.5f);
    std::vector<float> pre_in(4);
    for (auto& v : pre_in) v = rng.next(0.1f, 1.0f);
    std::vector<float> norm_w(dim), norm_ones(dim, 1.0f);
    for (auto& v : norm_w) v = rng.next(0.5f, 1.5f);

    auto double_attn_ref = [&](const std::vector<double>& H, const std::vector<float>* nw) {
        AttnStageOut ref;
        ref.pre.assign(4, 0); ref.post.assign(4, 0); ref.comb.assign(16, 0);
        double ss = 0.0;
        for (double v : H) ss += v * v;
        const double rsqrt = 1.0 / std::sqrt(ss / static_cast<double>(hcdim) + static_cast<double>(norm_eps));
        float mixes[24];
        for (uint32_t r = 0; r < 24u; ++r) {
            const float* row = &hc_fn[static_cast<size_t>(r) * hcdim];
            double acc = 0.0;
            for (uint32_t i = 0; i < hcdim; ++i) acc += H[i] * static_cast<double>(row[i]);
            mixes[r] = static_cast<float>(acc * rsqrt);
        }
        vj_ds41::hc_split_sinkhorn(mixes, a_scale, a_base.data(), ref.pre.data(), ref.post.data(), ref.comb.data(), 20, hc_eps);
        std::vector<double> yd(dim);
        double sy = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            const double v = (static_cast<double>(pre_in[0]) * H[d] + static_cast<double>(pre_in[1]) * H[dim + d]) +
                             (static_cast<double>(pre_in[2]) * H[2u * dim + d] + static_cast<double>(pre_in[3]) * H[3u * dim + d]);
            yd[d] = v;
            sy += v * v;
        }
        const double rsqrt_y = 1.0 / std::sqrt(sy / static_cast<double>(dim) + static_cast<double>(norm_eps));
        ref.normed.assign(dim, 0.0f);
        for (uint32_t d = 0; d < dim; ++d)
            ref.normed[d] = static_cast<float>(yd[d] * rsqrt_y * (nw ? static_cast<double>((*nw)[d]) : 1.0));
        return ref;
    };

    // 1) FFN hc_post epilogue math: k7_hc_post_elem vs the canonical hc_post formula (relL2 < 1e-6).
    {
        const std::vector<float> H1 = stage_ffn_hc_post(H0, f_prewire, f_post, f_comb);
        std::vector<float> alt(hcdim);
        for (uint32_t d = 0; d < dim; ++d) {
            const float r0 = H0[d], r1 = H0[dim + d], r2 = H0[2u * dim + d], r3 = H0[3u * dim + d];
            for (uint32_t k = 0; k < 4u; ++k) {
                const float a = (f_comb[k] * r0 + f_comb[4u + k] * r1) +
                                (f_comb[8u + k] * r2 + f_comb[12u + k] * r3);
                alt[k * dim + d] = f_post[k] * f_prewire[d] + a;
            }
        }
        const double err = rel_l2(H1, alt);
        std::printf("attn_boundary: FFN hc_post epilogue relL2 = %.3e (limit 1.0e-06)\n", err);
        check(err <= 1e-6, "attn_boundary FFN hc_post epilogue relL2 > 1e-6");
        check(std::isfinite(err), "attn_boundary FFN hc_post epilogue non-finite");
        std::vector<float> bad = H1;
        bad[0] += 1e-3f;
        check(rel_l2(bad, alt) > 1e-6, "attn_boundary hc_post negative control did not trip");
    }

    // 2) Replay the fused boundary against the independent standalone HC Pre V2 CPU path,
    // using the canonical K7 FP16-wire output and FFN epilogue as its inputs.
    const auto H1_wire = stage_ffn_hc_post(H0, f_wire, f_post, f_comb);
    const auto va = [](auto* p) { return reinterpret_cast<uint64_t>(p); };
    for (const auto* gamma : {&norm_w, static_cast<std::vector<float>*>(nullptr)}) {
        const AttnStageOut fused = stage_attn_hc_pre(H1_wire, dim, hc_fn, a_scale, a_base, pre_in,
                                                     gamma, 20, hc_eps, norm_eps);
        float pre[4], post[4], comb[16], scales[dim / 32];
        int8_t q8[dim];
        vjhcv2::VjDs41HcPreV2Args a{};
        a.x = va(H1_wire.data()); a.hc_fn = va(hc_fn.data()); a.hc_scale = va(a_scale); a.hc_base = va(a_base.data());
        a.pre_in = va(pre_in.data()); a.norm_w = gamma ? va(gamma->data()) : 0;
        a.pre = va(pre); a.post = va(post); a.comb = va(comb); a.yq8 = va(q8); a.yq8s = va(scales);
        a.n = 1; a.dim = dim; a.iters = 20; a.flags = vjhcv2::kOutQ8; a.hc_eps = hc_eps; a.norm_eps = norm_eps;
        const auto same = [&] {
            return std::memcmp(pre, fused.pre.data(), sizeof pre) == 0 &&
                   std::memcmp(post, fused.post.data(), sizeof post) == 0 &&
                   std::memcmp(comb, fused.comb.data(), sizeof comb) == 0 &&
                   std::memcmp(q8, fused.q8.data(), sizeof q8) == 0 &&
                   std::memcmp(scales, fused.q8s.data(), sizeof scales) == 0;
        };
        vjhcv2::cpu::run(a);
        check(same(), "attn_boundary FP16-wire replay differs from separate HC Pre V2 output bits");
        auto corrupted = H1_wire;
        corrupted[17] += 1.0f;
        a.x = va(corrupted.data());
        vjhcv2::cpu::run(a);
        check(!same(), "attn_boundary bit-exact oracle missed a corrupted residual");
    }

    const std::vector<float> H1_pre = stage_ffn_hc_post(H0, f_prewire, f_post, f_comb);
    {
        const AttnStageOut fused = stage_attn_hc_pre(H1_pre, dim, hc_fn, a_scale, a_base, pre_in,
                                                     &norm_w, 20, hc_eps, norm_eps);

        std::vector<double> H1_ref(hcdim);
        for (uint32_t d = 0; d < dim; ++d) {
            const double fd = static_cast<double>(f_prewire[d]);
            const double r0 = H0[d], r1 = H0[dim + d], r2 = H0[2u * dim + d], r3 = H0[3u * dim + d];
            for (uint32_t k = 0; k < 4u; ++k) {
                double s = static_cast<double>(f_comb[k]) * r0;
                s += static_cast<double>(f_comb[4u + k]) * r1;
                s += static_cast<double>(f_comb[8u + k]) * r2;
                s += static_cast<double>(f_comb[12u + k]) * r3;
                H1_ref[k * dim + d] = static_cast<double>(f_post[k]) * fd + s;
            }
        }
        const AttnStageOut ref = double_attn_ref(H1_ref, &norm_w);
        const double pre_err = rel_l2(fused.pre, ref.pre);
        const double post_err = rel_l2(fused.post, ref.post);
        const double comb_err = rel_l2(fused.comb, ref.comb);
        const double fr_err = rel_l2(fused.normed, ref.normed);
        std::printf("attn_boundary: pre-wire relL2 pre %.2e post %.2e comb %.2e normed %.2e (limit 1.0e-06)\n",
                    pre_err, post_err, comb_err, fr_err);
        check(pre_err <= 1e-6 && post_err <= 1e-6 && comb_err <= 1e-6 && fr_err <= 1e-6,
              "attn_boundary pre-wire relL2 > 1e-6");
        check(std::isfinite(pre_err) && std::isfinite(post_err) && std::isfinite(comb_err) && std::isfinite(fr_err),
              "attn_boundary pre-wire non-finite");
    }

    // 2b) FP16-wire end-to-end against the double transcription (wire rounding is the legitimate error source).
    {
        const std::vector<float> H1_wire = stage_ffn_hc_post(H0, f_wire, f_post, f_comb);
        const AttnStageOut got_wire = stage_attn_hc_pre(H1_wire, dim, hc_fn, a_scale, a_base, pre_in, &norm_w, 20, hc_eps, norm_eps);
        std::vector<double> H1_ref(hcdim);
        for (uint32_t d = 0; d < dim; ++d) {
            const double fd = f_ref[d];
            const double r0 = H0[d], r1 = H0[dim + d], r2 = H0[2u * dim + d], r3 = H0[3u * dim + d];
            for (uint32_t k = 0; k < 4u; ++k) {
                double s = static_cast<double>(f_comb[k]) * r0;
                s += static_cast<double>(f_comb[4u + k]) * r1;
                s += static_cast<double>(f_comb[8u + k]) * r2;
                s += static_cast<double>(f_comb[12u + k]) * r3;
                H1_ref[k * dim + d] = static_cast<double>(f_post[k]) * fd + s;
            }
        }
        const AttnStageOut ref = double_attn_ref(H1_ref, &norm_w);
        const double lim = kFp16WireLimit * 4.0;
        const double pre_err = rel_l2(got_wire.pre, ref.pre);
        const double post_err = rel_l2(got_wire.post, ref.post);
        const double comb_err = rel_l2(got_wire.comb, ref.comb);
        const double fr_err = rel_l2(got_wire.normed, ref.normed);
        std::printf("attn_boundary: FP16-wire end-to-end relL2 pre %.2e post %.2e comb %.2e normed %.2e (limit %.1e)\n",
                    pre_err, post_err, comb_err, fr_err, lim);
        check(pre_err <= lim && post_err <= lim && comb_err <= lim && fr_err <= lim,
              "attn_boundary FP16-wire end-to-end relL2 too large");
        check(std::isfinite(fr_err), "attn_boundary FP16-wire non-finite");
        std::vector<float> bad = got_wire.normed;
        for (auto& v : bad) v += 1e-2f;
        check(rel_l2(bad, ref.normed) > lim, "attn_boundary wire negative control did not trip");
    }

    // 3) rmsnorm_absorb parity (norm_w = 0 folds rsqrt2 into the Q8 scales) + Q8 dequant bound.
    {
        const AttnStageOut ones = stage_attn_hc_pre(H1_pre, dim, hc_fn, a_scale, a_base, pre_in, &norm_ones, 20, hc_eps, norm_eps);
        const AttnStageOut absorbed = stage_attn_hc_pre(H1_pre, dim, hc_fn, a_scale, a_base, pre_in, nullptr, 20, hc_eps, norm_eps);
        const double fr_err = rel_l2(ones.normed, absorbed.normed);
        std::printf("attn_boundary: rmsnorm_absorb parity F32 relL2 = %.3e (limit 1.0e-06)\n", fr_err);
        check(fr_err <= 1e-6, "attn_boundary rmsnorm_absorb F32 parity failed");
        int max_code_diff = 0, n_bad_code = 0;
        for (uint32_t i = 0; i < dim; ++i) {
            const int d = std::abs(int(ones.q8[i]) - int(absorbed.q8[i]));
            if (d > max_code_diff) max_code_diff = d;
            if (d > 1) ++n_bad_code;
        }
        std::vector<double> s_one(ones.q8s.begin(), ones.q8s.end());
        std::vector<double> s_abs(absorbed.q8s.begin(), absorbed.q8s.end());
        const double sc_err = rel_l2(s_abs, s_one);
        std::printf("attn_boundary: Q8 absorb scales relL2 %.3e, max code delta %d (bad>1: %d)\n",
                    sc_err, max_code_diff, n_bad_code);
        check(sc_err <= 1e-6, "attn_boundary Q8 absorbed scale mismatch");
        check(n_bad_code == 0 && max_code_diff <= 1, "attn_boundary Q8 absorbed codes mismatch");
        std::vector<double> got_d(ones.deq.begin(), ones.deq.end());
        std::vector<double> ref_d(ones.normed.begin(), ones.normed.end());
        const double deq_err = rel_l2(got_d, ref_d);
        std::printf("attn_boundary: Q8 dequant relL2 vs normalized F32 = %.3e (limit 2.0e-02)\n", deq_err);
        check(deq_err <= 2e-2, "attn_boundary Q8 dequant error too large");
        std::vector<double> bad = got_d;
        for (auto& v : bad) v += 0.05;
        check(rel_l2(bad, ref_d) > 2e-2, "attn_boundary Q8 negative control did not trip");
    }
}

}  // namespace

int main() {
    test_attn_boundary();
    if (failures) {
        std::printf("test_ds41_attn_boundary_cpu: %d FAILED\n", failures);
        return 1;
    }
    std::printf("test_ds41_attn_boundary_cpu: PASS\n");
    return 0;
}
