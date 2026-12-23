// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity test for the two DS41 mHC fused kernels:
//   * vj_ds41_hc_pre_fused  -- HcNorm + mixes GEMV + Sinkhorn-20 + hc_pre + RMSNorm
//   * vj_ds41_hc_post_ar_fused -- 3-rank BAR0 direct-push AllReduce (epoch 1 and 2, double bank) + hc_post
// It compiles the shared host/device math (vj_ds41_fused_math.hpp, vj_ds41_hc_math.hpp) and the host helpers of
// vj_bar0_direct_push.hiph, replays each kernel's reduction tree / wire layout element-for-element, and checks
// against vj_ds41_hc_math.hpp:
//   * hc_pre_fused: relL2 <= 1e-6 (fp32 pre-wire path)
//   * hc_post_ar_fused: relL2 <= 2.5e-4 with the mandatory FP16 BAR0 wire, and <= 1e-6 for the pre-wire
//     fp32 card-order reduce (fixed order 0,1,2).
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"

#include <cmath>
#include <cstdint>
#include <cstdio>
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

// Mirror the 256-thread block reduction in vj_ds41_hc_pre_fused: 8 waves x 32-lane tree, then lane 0 adds
// s_red[0]+s_red[1] and s_red[2..7] in order.
float block_reduce_like_kernel(const std::vector<float>& parts) {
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

// ---------------------------------------------------------------------------------------------------------------
// vj_ds41_hc_pre_fused
// ---------------------------------------------------------------------------------------------------------------
void test_hc_pre_fused() {
    constexpr uint32_t n = 2, dim = 5120, hc = 4, mix = 24;
    const uint32_t hcdim = hc * dim;
    constexpr uint32_t iters = 20;
    constexpr float hc_eps = 1e-6f, norm_eps = 1e-20f;

    Rng rng(0x41c0ffee12345678ull);
    std::vector<float> x(static_cast<size_t>(n) * hcdim);
    std::vector<float> hc_fn(static_cast<size_t>(mix) * hcdim);
    std::vector<float> base(mix), pre_in(static_cast<size_t>(n) * hc), norm_w(dim);
    float scale[3] = {0.7f, 0.9f, 1.3f};
    for (auto& v : x) v = rng.next();
    for (auto& v : hc_fn) v = rng.next(-0.08f, 0.08f);
    for (auto& v : base) v = rng.next(-0.5f, 0.5f);
    for (auto& v : pre_in) v = rng.next(0.1f, 1.0f);
    for (auto& v : norm_w) v = rng.next(0.5f, 1.5f);

    std::vector<double> got, ref;
    for (uint32_t t = 0; t < n; ++t) {
        const float* xp = &x[static_cast<size_t>(t) * hcdim];
        const float* pin = &pre_in[static_cast<size_t>(t) * hc];

        // Kernel-equivalent HcNorm sum of squares and 24 mixes (canonical reduction order).
        std::vector<float> parts(256);
        for (uint32_t tid = 0; tid < 256u; ++tid)
            parts[tid] = vjf::ss_lane<true>(xp, hcdim, tid, 256u);
        const float rsqrt = 1.0f / std::sqrt(block_reduce_like_kernel(parts) / static_cast<float>(hcdim) + norm_eps);
        float mixes[mix];
        for (uint32_t r = 0; r < mix; ++r) {
            const float* row = &hc_fn[static_cast<size_t>(r) * hcdim];
            float lp[32];
            for (uint32_t lane = 0; lane < 32u; ++lane)
                lp[lane] = vjf::hc_dot_lane<true>(xp, row, hcdim, lane);
            mixes[r] = vjf::hc_dot_tree_host(lp) * rsqrt;
        }
        float pre[4], post[4], comb[16];
        vj_ds41::hc_split_sinkhorn(mixes, scale, base.data(), pre, post, comb, iters, hc_eps);
        for (int i = 0; i < 4; ++i) { got.push_back(pre[i]); got.push_back(post[i]); }
        for (int i = 0; i < 16; ++i) got.push_back(comb[i]);

        std::vector<float> y(dim);
        for (uint32_t d = 0; d < dim; ++d) y[d] = vjf::hc_pre_elem<true>(xp, dim, d, pin);
        for (uint32_t tid = 0; tid < 256u; ++tid)
            parts[tid] = vjf::ss_lane_shared(y.data(), dim, tid, 256u);
        const float rsqrt_y = 1.0f / std::sqrt(block_reduce_like_kernel(parts) / static_cast<float>(dim) + norm_eps);
        for (uint32_t d = 0; d < dim; ++d)
            got.push_back(y[d] * rsqrt_y * norm_w[d]);

        // Reference: double accumulation + vj_ds41_hc_math.hpp split/sinkhorn.
        double ss = 0.0;
        for (uint32_t i = 0; i < hcdim; ++i) ss += static_cast<double>(xp[i]) * static_cast<double>(xp[i]);
        const double rsqrt_d = 1.0 / std::sqrt(ss / static_cast<double>(hcdim) + static_cast<double>(norm_eps));
        float mixes_ref[mix];
        for (uint32_t r = 0; r < mix; ++r) {
            const float* row = &hc_fn[static_cast<size_t>(r) * hcdim];
            double acc = 0.0;
            for (uint32_t i = 0; i < hcdim; ++i)
                acc += static_cast<double>(xp[i]) * static_cast<double>(row[i]);
            mixes_ref[r] = static_cast<float>(acc * rsqrt_d);
        }
        float rpre[4], rpost[4], rcomb[16];
        vj_ds41::hc_split_sinkhorn(mixes_ref, scale, base.data(), rpre, rpost, rcomb, iters, hc_eps);
        for (int i = 0; i < 4; ++i) { ref.push_back(rpre[i]); ref.push_back(rpost[i]); }
        for (int i = 0; i < 16; ++i) ref.push_back(rcomb[i]);

        std::vector<double> yd(dim);
        double sy = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            double v = 0.0;
            for (uint32_t k = 0; k < hc; ++k)
                v += static_cast<double>(pin[k]) * static_cast<double>(xp[k * dim + d]);
            yd[d] = v;
            sy += v * v;
        }
        const double rsqrt_yd = 1.0 / std::sqrt(sy / static_cast<double>(dim) + static_cast<double>(norm_eps));
        for (uint32_t d = 0; d < dim; ++d)
            ref.push_back(yd[d] * rsqrt_yd * static_cast<double>(norm_w[d]));
    }

    const double err = rel_l2(got, ref);
    std::printf("hc_pre_fused: relL2 = %.3e (limit 1.0e-06)\n", err);
    check(err <= 1e-6, "hc_pre_fused relL2 > 1e-6");
    check(std::isfinite(err), "hc_pre_fused non-finite");

    // Deliberate-corruption negative control: the oracle must reject a 1e-3 perturbation.
    std::vector<double> bad = got;
    bad[0] += 1e-3;
    const double bad_err = rel_l2(bad, ref);
    check(bad_err > 1e-6, "hc_pre_fused negative control did not trip the tolerance");
    std::printf("  negative control (+1e-3): relL2 = %.3e (> 1e-6)\n", bad_err);
}

// ---------------------------------------------------------------------------------------------------------------
// vj_ds41_hc_post_ar_fused (3 ranks, epochs 1 and 2, banked FP16 wire + fixed card order 0,1,2)
// ---------------------------------------------------------------------------------------------------------------
void test_hc_post_ar_fused() {
    constexpr uint32_t nranks = 3, dim = 5120, hc = 4, tile_rows = 256;
    constexpr uint32_t n = 1;
    constexpr uint32_t tiles = (dim + tile_rows - 1u) / tile_rows;
    constexpr float kFp16WireLimit = 2.5e-4f;
    constexpr float kPreWireLimit = 1e-6f;
    const uint32_t row_stride = n * dim;              // flattened per-card rows (n tokens * dim)
    const uint32_t pairs_row = row_stride >> 1;       // u32 FP16-pair words per card slot
    constexpr uint64_t kStride = vegajet::vmar::kPeerFlagU32Stride;

    Rng rng(0x9e3779b97f4a7c15ull);
    // hc_post coefficients come from the reference vj_ds41_hc_math.hpp Sinkhorn path.
    float mixes[24], base[24], scale[3] = {0.7f, 0.9f, 1.3f};
    for (auto& v : mixes) v = rng.next(-1.5f, 1.5f);
    for (auto& v : base) v = rng.next(-0.5f, 0.5f);
    float pre[4], post[4], comb[16];
    vj_ds41::hc_split_sinkhorn(mixes, scale, base, pre, post, comb, 20, 1e-6f);
    (void)pre;

    std::vector<float> res(static_cast<size_t>(n) * hc * dim);
    for (auto& v : res) v = rng.next(-1.0f, 1.0f);
    std::vector<std::vector<float>> partial(nranks, std::vector<float>(row_stride));
    // Receive buffers [2 banks][nranks][pairs_row] words, per card; a sentinel catches wrong-bank reads.
    std::vector<uint32_t> rx[nranks];
    std::vector<uint32_t> flag[nranks];
    for (uint32_t c = 0; c < nranks; ++c) {
        rx[c].assign(static_cast<size_t>(2u) * nranks * pairs_row, 0xdeadbeefu);
        flag[c].assign(static_cast<size_t>(nranks) * kStride, 0u);
    }
    std::vector<double> prev_out;
    uint32_t saved_bank1_word = 0;

    for (uint32_t epoch = 1u; epoch <= 2u; ++epoch) {
        for (uint32_t me = 0; me < nranks; ++me)
            for (auto& v : partial[me]) v = rng.next(-1.0f, 1.0f);
        if (epoch == 2u) saved_bank1_word = rx[0][static_cast<uint64_t>(nranks) * pairs_row];

        // Push: every rank writes its own slot `me` in bank (epoch&1) on every card (header layout).
        const uint64_t bank_words = static_cast<uint64_t>(epoch & 1u) * nranks * pairs_row;
        for (uint32_t me = 0; me < nranks; ++me) {
            for (uint32_t card = 0; card < nranks; ++card) {
                for (uint32_t p = 0; p < pairs_row; ++p) {
                    const uint16_t h0 = vjf::f2h(partial[me][2u * p]);
                    const uint16_t h1 = vjf::f2h(partial[me][2u * p + 1u]);
                    rx[card][bank_words + static_cast<uint64_t>(me) * pairs_row + p] =
                        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                }
            }
        }
        // Publish flag [me][tile] = epoch on every card, then checks use the header's wrap-safe predicate.
        for (uint32_t card = 0; card < nranks; ++card) {
            for (uint32_t me = 0; me < nranks; ++me)
                for (uint32_t t = 0; t < tiles; ++t)
                    flag[card][me * kStride + (t & 63u) * 16u] = epoch;
        }
        for (uint32_t card = 0; card < nranks; ++card)
            for (uint32_t me = 0; me < nranks; ++me)
                for (uint32_t t = 0; t < tiles; ++t)
                    check(vegajet::bar0::epoch_reached(flag[card][me * kStride + (t & 63u) * 16u], epoch),
                          "epoch_reached rejected a published flag");

        // Reduce in fixed card order 0,1,2 and apply hc_post (sequential j accumulation as the kernel).
        std::vector<double> got_wire(static_cast<size_t>(n) * hc * dim);
        std::vector<double> got_prewire(static_cast<size_t>(n) * dim);
        std::vector<double> ref_post(static_cast<size_t>(n) * hc * dim);
        std::vector<double> ref_f(static_cast<size_t>(n) * dim);
        for (uint32_t m = 0; m < n; ++m) {
            for (uint32_t d = 0; d < dim; ++d) {
                const size_t elem = static_cast<size_t>(m) * dim + d;
                const uint64_t p = elem >> 1;
                const uint32_t shift = static_cast<uint32_t>(d & 1u) * 16u;
                float f = 0.0f;
                float f_pre = 0.0f;
                double f_ref = 0.0;
                for (uint32_t c = 0; c < nranks; ++c) {
                    const uint32_t w = rx[c][bank_words + static_cast<uint64_t>(c) * pairs_row + p];
                    f += vjf::h2f(static_cast<uint16_t>((w >> shift) & 0xffffu));
                    f_pre += partial[c][elem];
                    f_ref += static_cast<double>(partial[c][elem]);
                }
                got_prewire[elem] = f_pre;
                ref_f[elem] = f_ref;
                for (uint32_t k = 0; k < hc; ++k) {
                    float acc = 0.0f;
                    double acc_d = 0.0;
                    for (uint32_t j = 0; j < hc; ++j) {
                        const float rv = res[(static_cast<size_t>(m) * hc + j) * dim + d];
                        acc += comb[j * hc + k] * rv;
                        acc_d += static_cast<double>(comb[j * hc + k]) * static_cast<double>(rv);
                    }
                    const size_t out_idx = (static_cast<size_t>(m) * hc + k) * dim + d;
                    got_wire[out_idx] = static_cast<double>(post[k] * f + acc);
                    ref_post[out_idx] = static_cast<double>(post[k]) * f_ref + acc_d;
                }
            }
        }
        const double wire_err = rel_l2(got_wire, ref_post);
        const double pre_err = rel_l2(got_prewire, ref_f);
        std::printf("hc_post_ar_fused: epoch=%u 3-rank FP16-wire relL2 = %.3e (limit %.1e), "
                    "pre-wire relL2 = %.3e (limit %.1e)\n",
                    epoch, wire_err, kFp16WireLimit, pre_err, kPreWireLimit);
        check(wire_err <= kFp16WireLimit, "hc_post_ar_fused FP16-wire relL2 > 2.5e-4");
        check(pre_err <= kPreWireLimit, "hc_post_ar_fused pre-wire relL2 > 1e-6");
        check(std::isfinite(wire_err) && std::isfinite(pre_err), "hc_post_ar_fused non-finite");

        if (epoch == 1u) {
            prev_out = got_wire;
        } else {
            // Epoch 2 must not reuse epoch 1's bank, and epoch 2 output must actually change.
            check(rx[0][static_cast<uint64_t>(nranks) * pairs_row] == saved_bank1_word,
                  "epoch 2 overwrote epoch 1's receive bank");
            check(rx[0][0] != 0xdeadbeefu, "epoch 2 did not write its own receive bank");
            check(rel_l2(got_wire, prev_out) > 1e-3, "epoch 2 output did not change from epoch 1");
        }
        if (epoch == 1u) {
            // Deliberate-corruption negative control on the FP16-wire oracle.
            std::vector<double> bad = got_wire;
            bad[0] += 1.0;
            const double bad_err = rel_l2(bad, ref_post);
            check(bad_err > kFp16WireLimit, "hc_post_ar_fused negative control did not trip the tolerance");
            std::printf("  negative control (+1.0): relL2 = %.3e (> %.1e)\n", bad_err, kFp16WireLimit);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// vj_ds41_hc_boundary_fused: Attn wo_b BAR0 AR + Attn hc_post + FFN hc_pre/Sinkhorn/RMSNorm/quant in one launch.
// ---------------------------------------------------------------------------------------------------------------
float boundary_block_reduce_host(const float parts[256]) {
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

// Kernel phase-2 mix row: 256 threads over flattened H [4][dim] float4 chunks, two-deep scheduling is the same
// per-thread sequence idx, idx+256, ...; returns the canonical block reduction for the dot and H sum-of-squares.
void boundary_mix_row(const std::vector<float>& H, const float* row, uint32_t hcdim, float& dot, float& x2) {
    const uint32_t nf4 = hcdim >> 2;
    float pd[256], px[256];
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        for (uint32_t idx = tid; idx < nf4; idx += 256u) {
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float h0 = H[off], h1 = H[off + 1u], h2 = H[off + 2u], h3 = H[off + 3u];
            const float w0 = row[off], w1 = row[off + 1u], w2 = row[off + 2u], w3 = row[off + 3u];
            a0 = fmaf(h0, w0, a0); a1 = fmaf(h1, w1, a1);
            a2 = fmaf(h2, w2, a2); a3 = fmaf(h3, w3, a3);
            q0 = fmaf(h0, h0, q0); q1 = fmaf(h1, h1, q1);
            q2 = fmaf(h2, h2, q2); q3 = fmaf(h3, h3, q3);
        }
        pd[tid] = (a0 + a1) + (a2 + a3);
        px[tid] = (q0 + q1) + (q2 + q3);
    }
    dot = boundary_block_reduce_host(pd);
    x2 = boundary_block_reduce_host(px);
}

struct BoundaryCpuOut {
    std::vector<float> pre, post, comb;
    std::vector<float> fr;
    std::vector<int8_t> q8;
    std::vector<float> q8s;
    std::vector<float> deq;
};

BoundaryCpuOut boundary_ffn_cpu(const std::vector<float>& H, uint32_t dim, const std::vector<float>& hc_fn,
                               const float scale[3], const std::vector<float>& base, const std::vector<float>& pre_in,
                               const std::vector<float>* norm_w, bool quant, uint32_t iters, float hc_eps,
                               float norm_eps) {
    const uint32_t hcdim = 4u * dim, dim4 = dim >> 2, nb = dim >> 5;
    BoundaryCpuOut o;
    o.pre.assign(4, 0.0f); o.post.assign(4, 0.0f); o.comb.assign(16, 0.0f);
    float dot0 = 0.0f, x2 = 0.0f;
    float mixes[24];
    for (uint32_t r = 0; r < 24u; ++r) {
        float dot, x2r;
        boundary_mix_row(H, &hc_fn[static_cast<size_t>(r) * hcdim], hcdim, dot, x2r);
        if (r == 0u) { dot0 = dot; x2 = x2r; }
        const float rsqrt = 1.0f / std::sqrt(x2r / static_cast<float>(hcdim) + norm_eps);
        mixes[r] = dot * rsqrt;
    }
    (void)dot0;
    vj_ds41::hc_split_sinkhorn(mixes, scale, base.data(), o.pre.data(), o.post.data(), o.comb.data(), iters, hc_eps);

    std::vector<float> y(dim);
    for (uint32_t d = 0; d < dim; ++d)
        y[d] = (pre_in[0] * H[d] + pre_in[1] * H[dim + d]) +
               (pre_in[2] * H[2u * dim + d] + pre_in[3] * H[3u * dim + d]);
    float parts[256];
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        for (uint32_t idx = tid; idx < dim4; idx += 256u) {
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float v0 = y[off], v1 = y[off + 1u], v2 = y[off + 2u], v3 = y[off + 3u];
            y0 = fmaf(v0, v0, y0); y1 = fmaf(v1, v1, y1);
            y2 = fmaf(v2, v2, y2); y3 = fmaf(v3, v3, y3);
        }
        parts[tid] = (y0 + y1) + (y2 + y3);
    }
    const float rsqrt2 = 1.0f / std::sqrt(boundary_block_reduce_host(parts) / static_cast<float>(dim) + norm_eps);
    const bool has_gamma = norm_w != nullptr;
    std::vector<float> sy(dim);
    if (has_gamma) {
        for (uint32_t d = 0; d < dim; ++d) sy[d] = (y[d] * rsqrt2) * (*norm_w)[d];
    } else {
        sy = y;
    }
    o.fr.assign(dim, 0.0f);
    for (uint32_t d = 0; d < dim; ++d) o.fr[d] = has_gamma ? sy[d] : sy[d] * rsqrt2;
    if (quant) {
        o.q8.assign(dim, 0);
        o.q8s.assign(nb, 0.0f);
        o.deq.assign(dim, 0.0f);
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
    }
    return o;
}

void test_hc_boundary_fused() {
    constexpr uint32_t nranks = 3u, dim = 5120u, hc = 4u, hcdim = hc * dim, mix = 24u;
    constexpr uint32_t tiles = (dim + 255u) / 256u;
    constexpr float hc_eps = 1e-6f, norm_eps = 1e-20f;
    constexpr float kFp16WireLimit = 2.5e-4f;
    (void)tiles;
    Rng rng(0x51a7c0de11223344ull);

    // Attn site coefficients from the reference Sinkhorn.
    float a_mix[24], a_scale[3] = {0.7f, 0.9f, 1.3f}, a_base[24];
    for (auto& v : a_mix) v = rng.next(-1.5f, 1.5f);
    for (auto& v : a_base) v = rng.next(-0.5f, 0.5f);
    float a_pre[4], a_post[4], a_comb[16];
    vj_ds41::hc_split_sinkhorn(a_mix, a_scale, a_base, a_pre, a_post, a_comb, 20, hc_eps);

    // Residual H before Attn hc_post and the three wo_b partial images.
    std::vector<float> res0(static_cast<size_t>(hcdim));
    for (auto& v : res0) v = rng.next(-1.0f, 1.0f);
    std::vector<std::vector<float>> partial(nranks, std::vector<float>(dim));
    for (auto& p : partial) for (auto& v : p) v = rng.next(-1.0f, 1.0f);

    // BAR0 FP16 wire push + fixed card-order 0,1,2 reduce, then Attn hc_post in place (float kernel arithmetic).
    std::vector<float> H_wire(static_cast<size_t>(hcdim));
    std::vector<double> H_ref(static_cast<size_t>(hcdim));
    for (uint32_t d = 0; d < dim; ++d) {
        float fw = 0.0f;
        double fr = 0.0;
        for (uint32_t c = 0; c < nranks; ++c) {
            fw += vjf::h2f(vjf::f2h(partial[c][d]));
            fr += static_cast<double>(partial[c][d]);
        }
        float q[4];
        for (uint32_t j = 0; j < 4u; ++j) q[j] = res0[j * dim + d];
        for (uint32_t k = 0; k < 4u; ++k) {
            float a = 0.0f;
            double ad = 0.0;
            for (uint32_t j = 0; j < 4u; ++j) {
                a += a_comb[j * 4u + k] * q[j];
                ad += static_cast<double>(a_comb[j * 4u + k]) * static_cast<double>(q[j]);
            }
            H_wire[k * dim + d] = a_post[k] * fw + a;
            H_ref[k * dim + d] = static_cast<double>(a_post[k]) * fr + ad;
        }
    }
    std::vector<float> H_ref_f(H_ref.begin(), H_ref.end());

    // FFN site inputs.
    std::vector<float> hc_fn(static_cast<size_t>(mix) * hcdim);
    for (auto& v : hc_fn) v = rng.next(-0.08f, 0.08f);
    float f_scale[3] = {0.7f, 0.9f, 1.3f};
    std::vector<float> f_base(mix);
    for (auto& v : f_base) v = rng.next(-0.5f, 0.5f);
    std::vector<float> pre_in(4);
    for (auto& v : pre_in) v = rng.next(0.1f, 1.0f);
    std::vector<float> norm_w(dim), norm_ones(dim, 1.0f);
    for (auto& v : norm_w) v = rng.next(0.5f, 1.5f);

    // Reference: double dot / sumsq over the float residual + reference Sinkhorn / collapse.
    auto reference = [&](const std::vector<float>& H, const std::vector<float>* nw) {
        BoundaryCpuOut ref;
        ref.pre.assign(4, 0); ref.post.assign(4, 0); ref.comb.assign(16, 0);
        double ss = 0.0;
        for (float v : H) ss += static_cast<double>(v) * static_cast<double>(v);
        const double rsqrt = 1.0 / std::sqrt(ss / static_cast<double>(hcdim) + static_cast<double>(norm_eps));
        float mixes[mix];
        for (uint32_t r = 0; r < mix; ++r) {
            const float* row = &hc_fn[static_cast<size_t>(r) * hcdim];
            double acc = 0.0;
            for (uint32_t i = 0; i < hcdim; ++i)
                acc += static_cast<double>(H[i]) * static_cast<double>(row[i]);
            mixes[r] = static_cast<float>(acc * rsqrt);
        }
        vj_ds41::hc_split_sinkhorn(mixes, f_scale, f_base.data(), ref.pre.data(), ref.post.data(), ref.comb.data(), 20, hc_eps);
        std::vector<double> yd(dim);
        double sy = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            double v = 0.0;
            for (uint32_t k = 0; k < 4u; ++k)
                v += static_cast<double>(pre_in[k]) * static_cast<double>(H[k * dim + d]);
            yd[d] = v;
            sy += v * v;
        }
        const double rsqrt_y = 1.0 / std::sqrt(sy / static_cast<double>(dim) + static_cast<double>(norm_eps));
        ref.fr.assign(dim, 0.0);
        for (uint32_t d = 0; d < dim; ++d)
            ref.fr[d] = static_cast<float>(yd[d] * rsqrt_y * (nw ? static_cast<double>((*nw)[d]) : 1.0));
        return ref;
    };

    // 1) FFN math parity on the reference residual (no wire error).
    {
        const BoundaryCpuOut got = boundary_ffn_cpu(H_ref_f, dim, hc_fn, f_scale, f_base, pre_in, &norm_w, false, 20, hc_eps, norm_eps);
        const BoundaryCpuOut ref = reference(H_ref_f, &norm_w);
        const double pre_err = rel_l2(got.pre, ref.pre);
        const double post_err = rel_l2(got.post, ref.post);
        const double comb_err = rel_l2(got.comb, ref.comb);
        const double fr_err = rel_l2(got.fr, ref.fr);
        std::printf("hc_boundary_fused: FFN math relL2 pre %.2e post %.2e comb %.2e fr %.2e (limit 1.0e-06)\n",
                    pre_err, post_err, comb_err, fr_err);
        check(pre_err <= 1e-6 && post_err <= 1e-6 && comb_err <= 1e-6 && fr_err <= 1e-6,
              "hc_boundary_fused FFN math relL2 > 1e-6");
        check(std::isfinite(pre_err) && std::isfinite(post_err) && std::isfinite(comb_err) && std::isfinite(fr_err),
              "hc_boundary_fused FFN math non-finite");
        std::vector<float> bad = got.fr;
        bad[0] += 1e-3f;
        check(rel_l2(bad, ref.fr) > 1e-6, "hc_boundary_fused FFN negative control did not trip the tolerance");
    }

    // 2) End-to-end Attn AR + hc_post + FFN hc_pre through the FP16 BAR0 wire.
    {
        const BoundaryCpuOut got = boundary_ffn_cpu(H_wire, dim, hc_fn, f_scale, f_base, pre_in, &norm_w, false, 20, hc_eps, norm_eps);
        BoundaryCpuOut ref = reference(H_ref_f, &norm_w);
        // Reference on the double residual, with float Sinkhorn inputs like the kernel path.
        const double pre_err = rel_l2(got.pre, ref.pre);
        const double post_err = rel_l2(got.post, ref.post);
        const double comb_err = rel_l2(got.comb, ref.comb);
        const double fr_err = rel_l2(got.fr, ref.fr);
        std::printf("hc_boundary_fused: wire end-to-end relL2 pre %.2e post %.2e comb %.2e fr %.2e (limit %.1e)\n",
                    pre_err, post_err, comb_err, fr_err, double(kFp16WireLimit) * 4.0);
        check(pre_err <= kFp16WireLimit * 4.0 && post_err <= kFp16WireLimit * 4.0 &&
              comb_err <= kFp16WireLimit * 4.0 && fr_err <= kFp16WireLimit * 4.0,
              "hc_boundary_fused wire end-to-end relL2 too large");
        check(std::isfinite(fr_err), "hc_boundary_fused wire non-finite");
        std::vector<float> bad = got.fr;
        for (auto& v : bad) v += 1e-2f;
        check(rel_l2(bad, ref.fr) > kFp16WireLimit * 4.0,
              "hc_boundary_fused wire negative control did not trip the tolerance");
    }

    // 3) RMSNorm gamma absorption parity + Q8 quant image: norm_w = 0 (absorbed gamma) matches norm_w = ones.
    {
        const BoundaryCpuOut ones = boundary_ffn_cpu(H_ref_f, dim, hc_fn, f_scale, f_base, pre_in, &norm_ones, true, 20, hc_eps, norm_eps);
        const BoundaryCpuOut absorbed = boundary_ffn_cpu(H_ref_f, dim, hc_fn, f_scale, f_base, pre_in, nullptr, true, 20, hc_eps, norm_eps);
        const double fr_err = rel_l2(ones.fr, absorbed.fr);
        std::printf("hc_boundary_fused: rmsnorm_absorb parity F32 relL2 = %.3e (limit 1.0e-06)\n", fr_err);
        check(fr_err <= 1e-6, "hc_boundary_fused rmsnorm_absorb F32 parity failed");
        int max_code_diff = 0;
        int n_bad_code = 0;
        for (uint32_t i = 0; i < dim; ++i) {
            const int d = std::abs(int(ones.q8[i]) - int(absorbed.q8[i]));
            if (d > max_code_diff) max_code_diff = d;
            if (d > 1) ++n_bad_code;
        }
        std::vector<double> s_one(ones.q8s.begin(), ones.q8s.end());
        std::vector<double> s_abs(absorbed.q8s.begin(), absorbed.q8s.end());
        const double sc_err = rel_l2(s_abs, s_one);
        std::printf("hc_boundary_fused: Q8 absorb scales relL2 %.3e, max code delta %d (bad>1: %d)\n",
                    sc_err, max_code_diff, n_bad_code);
        check(sc_err <= 1e-6, "hc_boundary_fused Q8 absorbed scale mismatch");
        check(n_bad_code == 0 && max_code_diff <= 1, "hc_boundary_fused Q8 absorbed codes mismatch");
        std::vector<double> got_d(ones.deq.begin(), ones.deq.end());
        std::vector<double> ref_d(ones.fr.begin(), ones.fr.end());
        const double deq_err = rel_l2(got_d, ref_d);
        std::printf("hc_boundary_fused: Q8 dequant relL2 vs normalized F32 = %.3e (limit 2.0e-02)\n", deq_err);
        check(deq_err <= 2e-2, "hc_boundary_fused Q8 dequant error too large");
        std::vector<double> bad = got_d;
        for (auto& v : bad) v += 0.05;
        check(rel_l2(bad, ref_d) > 2e-2, "hc_boundary_fused Q8 negative control did not trip the tolerance");
    }
}

}  // namespace

int main() {
    test_hc_pre_fused();
    test_hc_post_ar_fused();
    test_hc_boundary_fused();
    if (failures) {
        std::printf("test_ds41_hc_fused_parity: %d FAILED\n", failures);
        return 1;
    }
    std::printf("test_ds41_hc_fused_parity: PASS\n");
    return 0;
}
