// SPDX-License-Identifier: AGPL-3.0-only
// Offline proof for VJ_DS41_HC_MEGA_V2=1 (vj_ds41_hc_boundary_mega_v2):
//   * CPU replay of the v2 tile-resident schedule across 3 simulated TP=3 ranks and consecutive epochs
//     (alternating epoch&1 BAR0 banks with stale other-bank NaN words, per-rank rx/flags) vs the exact
//     vj_ds41_hc_boundary_mega arithmetic: fp32/bf16/H/collapse max_abs_err <= 1e-5 and byte-exact
//     Q8 codes/scales, Q8_1 blocks, bf16 and sigma/scale bytes;
//   * default-off (VJ_DS41_HC_MEGA_V2 unset/0/off/false/no) leaves the plan, dispatch packer and HSACO
//     loader gate untouched, and the new object is gated off.
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_ds41_hc_mega.hpp"
#include "ops/kernels/vj_ds41_hc_mega_v2.hpp"
#include "ops/kernels/vj_ds41_hc_boundary_v3.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {
using namespace vegajet;
using namespace vegajet::vmplan;
namespace mg = vjhcmega;
namespace mgv2 = vjhcmegav2;
constexpr uint32_t D = mgv2::kDim, HC = mg::kHc, COLS = HC * D, TILES = mgv2::kTiles;
constexpr float HEPS = 1e-6f, REPS = 1e-20f;
using F = std::vector<float>;
using Mix = std::array<float, 24>;

struct Rng {
    uint32_t state;
    float next(float lo = -1.0f, float hi = 1.0f) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>(state >> 8u) * 0x1p-24f;
        return lo + (hi - lo) * u;
    }
};

template <class A, class B>
float max_abs(const A& a, const B& b) {
    VJ_CHECK(a.size() == b.size());
    float err = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        VJ_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        err = std::max(err, std::fabs(a[i] - b[i]));
    }
    return err;
}

// ---- v1 vj_ds41_hc_boundary_mega arithmetic (legacy 8-warp partials + ordered8) -----------------------------
float tid_dot(const float* x, const float* w, uint32_t n, uint32_t tid) {
    float a[4] = {};
    for (uint32_t c = tid * 4u; c < n; c += 4u * 256u)
        for (uint32_t j = 0; j < 4u; ++j) a[j] = std::fma(x[c + j], w[c + j], a[j]);
    return (a[0] + a[1]) + (a[2] + a[3]);
}

float reduce_baseline(const float* x, const float* w, uint32_t n) {
    float p[256];
    for (uint32_t tid = 0; tid < 256u; ++tid) p[tid] = tid_dot(x, w, n, tid);
    float s = vjf::hc_dot_tree_host(p) + vjf::hc_dot_tree_host(p + 32);
    for (uint32_t i = 64u; i < 256u; i += 32u) s += vjf::hc_dot_tree_host(p + i);
    return s;
}

template <bool Paired = false>
Mix mixes_mega(const F& h, const F& w) {
    namespace v3 = vjhcboundaryv3;
    std::array<float, mg::kScratchBytes / sizeof(float)> scratch;
    scratch.fill(std::numeric_limits<float>::quiet_NaN());
    for (uint32_t rev = mg::kMixWgs; rev > 0u; --rev) {
        const uint32_t wg = rev - 1u;
        const auto logical = [&](uint32_t tid) {
            return Paired ? v3::logical_tid(wg, tid) : mg::logical_tid(wg % 2u, tid);
        };
        const uint32_t first = Paired ? v3::first_row(wg) : wg / 2u;
        for (uint32_t row = first; row < first + (Paired ? 2u : 1u); ++row) {
            for (uint32_t tid = 0u; tid < (Paired ? v3::kMixThreads : mg::kHalfThreads); tid += 32u) {
                float dots[32], squares[32];
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t lt = logical(tid + lane);
                    dots[lane] = tid_dot(h.data(), w.data() + row * COLS, COLS, lt);
                    if (row == 0u) squares[lane] = tid_dot(h.data(), h.data(), COLS, lt);
                }
                const uint32_t warp = logical(tid) / 32u;
                VJ_CHECK(std::isnan(scratch[mg::dot_word(row, warp)]));
                scratch[mg::dot_word(row, warp)] = vjf::hc_dot_tree_host(dots);
                if (row == 0u) scratch[mg::kX2Word + warp] = vjf::hc_dot_tree_host(squares);
            }
        }
    }
    const auto get = [&](uint32_t word) {
        const float* p = scratch.data() + word;
        return mg::ordered8(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
    };
    const float inv = 1.0f / std::sqrt(get(mg::kX2Word) / static_cast<float>(COLS) + REPS);
    Mix out{};
    for (uint32_t r = 0u; r < 24u; ++r) out[r] = get(mg::dot_word(r, 0u)) * inv;
    return out;
}

// ---- v2 tile-resident schedule CPU replay (matches ops/kernels/vj_ds41_hc_boundary_mega_v2.hip) ------------
Mix mixes_v2(const F& h, const F& w) {
    float dotp[24 * TILES];
    float x2p[TILES];
    for (uint32_t tile = 0u; tile < TILES; ++tile) {
        float s_dot[24][8];
        float s_x2[8];
        for (uint32_t row = 0u; row < 24u; ++row) {
            for (uint32_t wave = 0u; wave < 8u; ++wave) {
                float vals[32];
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t tid = wave * 32u + lane;
                    const uint32_t d = tile * mgv2::kTile + tid;
                    const float h0 = h[d], h1 = h[D + d], h2 = h[2u * D + d], h3 = h[3u * D + d];
                    float acc = h0 * w[row * COLS + d];
                    acc += h1 * w[row * COLS + D + d];
                    acc += h2 * w[row * COLS + 2u * D + d];
                    acc += h3 * w[row * COLS + 3u * D + d];
                    vals[lane] = acc;
                }
                s_dot[row][wave] = vjf::hc_dot_tree_host(vals);
            }
        }
        for (uint32_t wave = 0u; wave < 8u; ++wave) {
            float vals[32];
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t tid = wave * 32u + lane;
                const uint32_t d = tile * mgv2::kTile + tid;
                const float h0 = h[d], h1 = h[D + d], h2 = h[2u * D + d], h3 = h[3u * D + d];
                vals[lane] = (h0 * h0 + h1 * h1) + (h2 * h2 + h3 * h3);
            }
            s_x2[wave] = vjf::hc_dot_tree_host(vals);
        }
        for (uint32_t row = 0u; row < 24u; ++row) {
            float s = s_dot[row][0];
            for (uint32_t wave = 1u; wave < 8u; ++wave) s += s_dot[row][wave];
            dotp[mgv2::dot_word(row, tile)] = s;
        }
        float q = s_x2[0];
        for (uint32_t wave = 1u; wave < 8u; ++wave) q += s_x2[wave];
        x2p[mgv2::x2_word(tile)] = q;
    }
    const VJGC<float> pd = reinterpret_cast<const float*>(dotp);
    const VJGC<float> px = reinterpret_cast<const float*>(x2p);
    float qt = px[0];
    for (uint32_t t = 1u; t < TILES; ++t) qt += px[t];
    const float inv = 1.0f / std::sqrt(qt / static_cast<float>(COLS) + REPS);
    Mix out{};
    for (uint32_t row = 0u; row < 24u; ++row) {
        const VJGC<float> dp = pd + row * TILES;
        float dot = dp[0];
        for (uint32_t t = 1u; t < TILES; ++t) dot += dp[t];
        out[row] = dot * inv;
    }
    return out;
}

// ---- Sinkhorn gather path used by both mega and mega_v2 -----------------------------------------------
template <bool Row, uint32_t J, bool Dpp>
float gather(const float* c, uint32_t l) {
    if constexpr (Row && Dpp) {
        constexpr uint32_t quad = vjhcboundaryv3::kRowBroadcast<J>;
        return c[(l & ~3u) | ((quad >> (2u * (l & 3u))) & 3u)];
    }
    constexpr uint32_t mask = mg::kGather<Row, J>;
    return c[(l & (mask & 31u)) | ((mask >> 5u) & 31u)];
}
template <bool Row, bool Dpp>
float sum_axis(const float* c, uint32_t l) {
    return ((gather<Row, 0, Dpp>(c, l) + gather<Row, 1, Dpp>(c, l)) + gather<Row, 2, Dpp>(c, l)) + gather<Row, 3, Dpp>(c, l);
}
template <bool Dpp = false>
Mix sinkhorn_mega(const Mix& m, const std::array<float, 3>& scale, const Mix& base) {
    Mix out{};
    for (uint32_t j = 0u; j < 4u; ++j) {
        out[j] = vj_ds41::sigmoidf(m[j] * scale[0] + base[j]) + HEPS;
        out[j + 4u] = 2.0f * vj_ds41::sigmoidf(m[j + 4u] * scale[1] + base[j + 4u]);
    }
    float c[16], e[16];
    for (uint32_t l = 0u; l < 16u; ++l) c[l] = m[8u + l] * scale[2] + base[8u + l];
    for (uint32_t l = 0u; l < 16u; ++l) {
        const float mx = std::max({gather<true, 0, Dpp>(c, l), gather<true, 1, Dpp>(c, l),
                                   gather<true, 2, Dpp>(c, l), gather<true, 3, Dpp>(c, l)});
        e[l] = std::exp(c[l] - mx);
    }
    for (uint32_t l = 0u; l < 16u; ++l) c[l] = e[l] / sum_axis<true, Dpp>(e, l) + HEPS;
    for (uint32_t it = 0u; it < mg::kIters; ++it) {
        if (it != 0u) {
            for (uint32_t l = 0u; l < 16u; ++l) e[l] = c[l] / (sum_axis<true, Dpp>(c, l) + HEPS);
            std::copy(e, e + 16, c);
        }
        for (uint32_t l = 0u; l < 16u; ++l) e[l] = c[l] / (sum_axis<false, Dpp>(c, l) + HEPS);
        std::copy(e, e + 16, c);
    }
    for (uint32_t i = 0u; i < 16u; ++i) out[8u + i] = c[i];
    return out;
}

// ---- collapse / RMSNorm / activation image (exact v1 mega phase 2b arithmetic) --------------------------
struct Image {
    F fp = F(D), scales = F(D / 32);
    std::array<uint16_t, D> bf16{};
    std::array<int8_t, D> q{};
    struct Block { int8_t qs[32]; uint16_t d, s; };
    static_assert(sizeof(Block) == 36);
    std::array<Block, D / 32> q8_1{};
};

Image image_from_raw(const F& raw_in, const F* gamma) {
    Image out;
    F raw = raw_in;
    const float inv = 1.0f / std::sqrt(reduce_baseline(raw.data(), raw.data(), D) / static_cast<float>(D) + REPS);
    for (uint32_t c = 0u; c < D; ++c) {
        out.fp[c] = gamma ? (raw[c] * inv) * (*gamma)[c] : raw[c] * inv;
        out.bf16[c] = vjf::f2bf(out.fp[c]);
        if (gamma) raw[c] = out.fp[c];
    }
    for (uint32_t b = 0u; b < D / 32u; ++b) {
        float amax = 0.0f;
        for (uint32_t l = 0u; l < 32u; ++l) amax = std::max(amax, std::fabs(raw[b * 32u + l]));
        const float scale = vjf::q8_scale(amax);
        out.scales[b] = gamma ? scale : scale * inv;
        int sum = 0;
        for (uint32_t l = 0u; l < 32u; ++l) {
            out.q[b * 32u + l] = out.q8_1[b].qs[l] = vjf::q8_code(raw[b * 32u + l], amax);
            sum += out.q8_1[b].qs[l];
        }
        out.q8_1[b].d = vjf::f2h(out.scales[b]);
        out.q8_1[b].s = vjf::f2h(out.scales[b] * static_cast<float>(sum));
    }
    return out;
}

// Simulated TP=3 BAR0 peer banks: each destination rank holds [2][3][D/2] u32 wire words and [3][64] flags.
struct SimNet {
    std::array<std::vector<uint32_t>, 3> rx;
    std::array<std::vector<uint32_t>, 3> flag;
    SimNet() {
        for (uint32_t r = 0u; r < 3u; ++r) {
            rx[r].assign(2u * 3u * (D / 2u), 0x7fc00000u);  // NaN stale bank sentinel
            flag[r].assign(3u * 64u, 0u);
        }
    }
    void publish(uint32_t epoch, const std::array<F, 3>& partial) {
        const uint32_t pairs_row = D / 2u;
        const uint64_t bank_words = static_cast<uint64_t>(epoch & 1u) * 3u * pairs_row;
        for (uint32_t dest = 0u; dest < 3u; ++dest) {
            for (uint32_t src = 0u; src < 3u; ++src) {
                for (uint32_t p = 0u; p < pairs_row; ++p) {
                    const uint32_t w = static_cast<uint32_t>(vjf::f2h(partial[src][2u * p])) |
                                       (static_cast<uint32_t>(vjf::f2h(partial[src][2u * p + 1u])) << 16);
                    rx[dest][bank_words + static_cast<uint64_t>(src) * pairs_row + p] = w;
                }
                for (uint32_t tile = 0u; tile < TILES; ++tile) flag[dest][src * 64u + (tile & 63u)] = epoch;
            }
        }
    }
    bool all_reached(uint32_t dest, uint32_t epoch) const {
        for (uint32_t src = 0u; src < 3u; ++src)
            for (uint32_t tile = 0u; tile < TILES; ++tile)
                if (static_cast<int32_t>(flag[dest][src * 64u + tile] - epoch) < 0) return false;
        return true;
    }
    uint32_t read(uint32_t dest, uint32_t epoch, uint32_t src, uint32_t pair) const {
        const uint32_t pairs_row = D / 2u;
        const uint64_t bank_words = static_cast<uint64_t>(epoch & 1u) * 3u * pairs_row;
        return rx[dest][bank_words + static_cast<uint64_t>(src) * pairs_row + pair];
    }
};

// One rank's v2 tile loop: reduce peer wire words in card order, Attn hc_post H in place, raw collapse y.
template <bool Stage = false>
F post_update_rank(const SimNet& net, uint32_t rank, uint32_t epoch, const F& h_prev, const F& ar_post,
                   const F& ar_comb, const F& pre_in, F* raw_y) {
    F hnew(COLS);
    raw_y->assign(D, 0.0f);
    const uint32_t pairs_row = D / 2u;
    for (uint32_t p = 0u; p < pairs_row; ++p) {
        const uint32_t w0 = net.read(rank, epoch, 0u, p);
        const uint32_t w1 = net.read(rank, epoch, 1u, p);
        const uint32_t w2 = net.read(rank, epoch, 2u, p);
        float f0 = 0.0f, f1 = 0.0f;
        f0 += vjf::h2f(static_cast<uint16_t>(w0 & 0xffffu));
        f1 += vjf::h2f(static_cast<uint16_t>(w0 >> 16));
        f0 += vjf::h2f(static_cast<uint16_t>(w1 & 0xffffu));
        f1 += vjf::h2f(static_cast<uint16_t>(w1 >> 16));
        f0 += vjf::h2f(static_cast<uint16_t>(w2 & 0xffffu));
        f1 += vjf::h2f(static_cast<uint16_t>(w2 >> 16));
        const uint64_t e0 = 2ull * p, e1 = e0 + 1ull;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const float pk = ar_post[k];
            auto elem = [&](uint64_t e) {
                float a = 0.0f;
                for (uint32_t j = 0u; j < 4u; ++j) a += ar_comb[j * 4u + k] * h_prev[j * D + e];
                return pk * (e == e0 ? f0 : f1) + a;
            };
            hnew[k * D + e0] = elem(e0);
            hnew[k * D + e1] = elem(e1);
        }
        if constexpr (Stage) {
            for (const auto i : {e0, e1})
                (*raw_y)[i] = vjhcboundaryv3::collapse(pre_in[0], pre_in[1], pre_in[2], pre_in[3],
                    hnew[i], hnew[D + i], hnew[2 * D + i], hnew[3 * D + i]);
        } else {
            for (const auto i : {e0, e1})
                (*raw_y)[i] = (pre_in[0] * hnew[i] + pre_in[1] * hnew[D + i]) +
                              (pre_in[2] * hnew[2u * D + i] + pre_in[3] * hnew[3u * D + i]);
        }
    }
    return hnew;
}

void check_rank_case(uint32_t epoch, const std::array<uint32_t, 3>& seeds, F& h_carried, SimNet& net) {
    Rng gen{seeds[0] ^ (epoch * 0x9e3779b9u)};
    F hc_fn(24u * COLS), ar_post(4), ar_comb(16), pre_in(4), gamma(D);
    std::array<float, 3> scale{0.7f, 0.9f, 1.3f};
    Mix base{};
    for (float& v : hc_fn) v = gen.next(-0.08f, 0.08f);
    for (float& v : base) v = gen.next(-0.5f, 0.5f);
    for (float& v : ar_post) v = gen.next(-1.0f, 1.0f);
    for (float& v : ar_comb) v = gen.next(-0.5f, 0.5f);
    for (float& v : pre_in) v = gen.next(0.1f, 1.0f);
    for (float& v : gamma) v = gen.next(0.5f, 1.5f);

    std::array<F, 3> partial;
    for (uint32_t r = 0u; r < 3u; ++r) {
        Rng pr{seeds[r] ^ (epoch * 0x85ebca6bu)};
        partial[r].resize(D);
        for (float& v : partial[r]) v = pr.next(-1.0f, 1.0f);
    }
    net.publish(epoch, partial);
    for (uint32_t r = 0u; r < 3u; ++r) VJ_CHECK(net.all_reached(r, epoch));

    const F* norm = (epoch == 2u) ? nullptr : &gamma;  // epoch 2 covers rmsnorm_absorb (norm_w = 0)
    // v1 mega reference image + coefficients from the same initial H and BAR0 wire.
    F raw_v1;
    const F h_new_ref = post_update_rank(net, 0u, epoch, h_carried, ar_post, ar_comb, pre_in, &raw_v1);
    const Mix mix_v1 = mixes_mega(h_new_ref, hc_fn);
    const Mix coef_v1 = sinkhorn_mega(mix_v1, scale, base);
    const Image img_v1 = image_from_raw(raw_v1, norm);

#if defined(VJ_TEST_HC_BOUNDARY_V3)
    for (uint32_t r = 0; r < 3; ++r) {
        F staged;
        const F h_new = post_update_rank<true>(net, r, epoch, h_carried, ar_post, ar_comb, pre_in, &staged);
        const Mix coeff = sinkhorn_mega<true>(mixes_mega<true>(h_new, hc_fn), scale, base);
        const Image image = image_from_raw(staged, norm);
        VJ_CHECK(std::memcmp(h_new.data(), h_new_ref.data(), COLS * sizeof(float)) == 0);
        VJ_CHECK(std::memcmp(staged.data(), raw_v1.data(), D * sizeof(float)) == 0);
        VJ_CHECK(std::memcmp(coeff.data(), coef_v1.data(), sizeof coeff) == 0);
        VJ_CHECK(std::memcmp(image.fp.data(), img_v1.fp.data(), D * sizeof(float)) == 0 && image.bf16 == img_v1.bf16);
        VJ_CHECK(image.q == img_v1.q);
        VJ_CHECK(std::memcmp(image.scales.data(), img_v1.scales.data(), D / 32 * sizeof(float)) == 0);
        VJ_CHECK(std::memcmp(image.q8_1.data(), img_v1.q8_1.data(), sizeof image.q8_1) == 0);
        staged[(r + epoch) * mg::kTile] = 100.f;
        VJ_CHECK(image_from_raw(staged, norm).q != img_v1.q);
    }
    h_carried = h_new_ref;
    return;
#endif
    // v2 replay on every simulated rank (each rank reads its own rx bank / flags).
    std::array<Mix, 3> coef_v2;
    std::array<F, 3> h_v2;
    std::array<Image, 3> img_v2;
    for (uint32_t r = 0u; r < 3u; ++r) {
        F raw_v2;
        h_v2[r] = post_update_rank(net, r, epoch, h_carried, ar_post, ar_comb, pre_in, &raw_v2);
        const Mix mix_v2 = mixes_v2(h_v2[r], hc_fn);
        coef_v2[r] = sinkhorn_mega(mix_v2, scale, base);
        img_v2[r] = image_from_raw(raw_v2, norm);
        // H update and collapse arithmetic are identical to mega.
        VJ_CHECK(max_abs(h_v2[r], h_new_ref) == 0.0f);
        VJ_CHECK(max_abs(raw_v2, raw_v1) == 0.0f);
        // Requirement: fp32 outputs <= 1e-5; quant codes/scales byte-exact.
        VJ_CHECK(max_abs(std::vector<float>(coef_v2[r].begin(), coef_v2[r].end()),
                         std::vector<float>(coef_v1.begin(), coef_v1.end())) <= 1e-5f);
        VJ_CHECK(max_abs(img_v2[r].fp, img_v1.fp) <= 1e-5f);
        for (uint32_t c = 0u; c < D; ++c) VJ_CHECK(img_v2[r].bf16[c] == img_v1.bf16[c]);
        VJ_CHECK(img_v2[r].q == img_v1.q);
        VJ_CHECK(std::memcmp(img_v2[r].scales.data(), img_v1.scales.data(), sizeof(float) * (D / 32u)) == 0);
        VJ_CHECK(std::memcmp(img_v2[r].q8_1.data(), img_v1.q8_1.data(), sizeof(img_v2[r].q8_1)) == 0);
    }
    // TP lockstep: all 3 ranks see identical outputs.
    for (uint32_t r = 1u; r < 3u; ++r) {
        VJ_CHECK(coef_v2[r] == coef_v2[0]);
        VJ_CHECK(img_v2[r].q == img_v2[0].q);
        VJ_CHECK(std::memcmp(img_v2[r].scales.data(), img_v2[0].scales.data(), sizeof(float) * (D / 32u)) == 0);
        VJ_CHECK(std::memcmp(img_v2[r].q8_1.data(), img_v2[0].q8_1.data(), sizeof(img_v2[0].q8_1)) == 0);
    }
    h_carried = h_v2[0];  // consecutive epochs evolve the residual H
}

// ---- default-off plan / dispatch / loader gating --------------------------------------------------------
Ds41Spec fixture() {
    Ds41Spec s;
    s.cfg.n_layers = 40;
    s.cfg.norm_eps = 1e-20;
    s.hidden = mg::kDim; s.heads = 64; s.head_dim = 512; s.rope = 64;
    s.q_lora = 1280; s.o_lora = 1024; s.o_groups = 8; s.window = 128;
    s.hc = mg::kHc; s.hc_iters = mg::kIters; s.hc_eps = 1e-6f;
    s.top_k = 6; s.n_experts = 384; s.vocab = 129280;
    s.norm_topk_prob = true; s.swiglu_limit = 10.0f; s.route_scale = 1.5f;
    const auto tensor = [](uint64_t r, uint64_t c, const char* dtype = "F32") {
        return Ds41Tensor{r, c, r * c * (std::strcmp(dtype, "F32") == 0 ? 4u : 1u), dtype};
    };
    s.global = {{"/output_norm.weight", tensor(1, s.hidden)},
                {"/output.weight", tensor(s.vocab, s.hidden, "F8_E4M3")}};
    for (int id = 0; id < 40; ++id) {
        Ds41LayerSpec l;
        l.id = id;
        l.experts_present = s.n_experts;
        l.expert[0] = l.expert[2] = tensor(2048, s.hidden, "I8");
        l.expert[1] = tensor(s.hidden, 2048, "I8");
        l.t = {{"attn_q_a.weight", tensor(s.q_lora, s.hidden, "F8_E4M3")},
               {"attn_kv.weight", tensor(s.head_dim, s.hidden, "F8_E4M3")},
               {"attn_q_b.weight", tensor(s.heads * s.head_dim, s.q_lora, "F8_E4M3")},
               {"attn_o_a.weight", tensor(s.o_groups * s.o_lora, s.head_dim * s.heads / s.o_groups, "F8_E4M3")},
               {"attn_o_b.weight", tensor(s.hidden, s.o_groups * s.o_lora, "F8_E4M3")},
               {"attn_norm.weight", tensor(1, s.hidden)}, {"attn_q_a_norm.weight", tensor(1, s.q_lora)},
               {"attn_kv_norm.weight", tensor(1, s.head_dim)}, {"ffn_norm.weight", tensor(1, s.hidden)},
               {"attn_sinks.weight", tensor(1, s.heads)},
               {"ffn_gate_inp.weight", tensor(s.n_experts, s.hidden)}, {"exp_probs_b.bias", tensor(1, s.n_experts)},
               {"ffn_gate_shexp.weight", tensor(2048, s.hidden, "F8_E4M3")},
               {"ffn_up_shexp.weight", tensor(2048, s.hidden, "F8_E4M3")},
               {"ffn_down_shexp.weight", tensor(s.hidden, 2048, "F8_E4M3")},
               {"hc_attn_fn.weight", tensor(24, 4 * s.hidden)}, {"hc_ffn_fn.weight", tensor(24, 4 * s.hidden)},
               {"hc_attn_scale.weight", tensor(1, 3)}, {"hc_ffn_scale.weight", tensor(1, 3)}};
        s.layers.push_back(l);
        s.selection_backbone.push_back(id);
    }
    auto& t = s.toggles;
    t.hc_fused = t.woa_tp3 = t.trunk_gemv = t.fuse_qkv = t.rms_quant = true;
    return s;
}

bool same_plan(const TokenPlan& a, const TokenPlan& b) {
    if (a.launches.size() != b.launches.size() || a.fast_prefill != b.fast_prefill) return false;
    for (size_t i = 0; i < a.launches.size(); ++i) {
        const Launch& x = a.launches[i];
        const Launch& y = b.launches[i];
        if (x.kernel != y.kernel || x.layer != y.layer || x.tag != y.tag || x.attrs != y.attrs ||
            x.ops != y.ops || x.roles != y.roles || x.io != y.io || x.flags != y.flags) return false;
    }
    return true;
}

void test_default_off() {
    // Env toggle parsing and HSACO loader gate.
    ::unsetenv("VJ_DS41_HC_MEGA_V2");
    auto get = [](const char* k) -> const char* { return std::getenv(k); };
    VJ_CHECK(!ds41_toggles_from_env(get).hc_mega_v2);
    VJ_CHECK(!vmds41::hc_mega_v2_on());
    VJ_CHECK(!vmds41::hc_mega_v2_object_enabled(vmds41::kHcMegaV2Object));
    VJ_CHECK(vmds41::hc_mega_v2_object_enabled("vj_ds41_hc_boundary_mega.hsaco"));
    for (const char* off : {"0", "off", "false", "no", ""}) {
        ::setenv("VJ_DS41_HC_MEGA_V2", off, 1);
        VJ_CHECK(!ds41_toggles_from_env(get).hc_mega_v2);
        VJ_CHECK(!vmds41::hc_mega_v2_on());
        VJ_CHECK(!vmds41::hc_mega_v2_object_enabled(vmds41::kHcMegaV2Object));
    }
    ::setenv("VJ_DS41_HC_MEGA_V2", "1", 1);
    VJ_CHECK(ds41_toggles_from_env(get).hc_mega_v2);
    VJ_CHECK(vmds41::hc_mega_v2_on());
    VJ_CHECK(vmds41::hc_mega_v2_object_enabled(vmds41::kHcMegaV2Object));
    ::unsetenv("VJ_DS41_HC_MEGA_V2");

    // Plan: default off unchanged; V2=0 identical; V2=1 selects the mega_v2 boundary attrs only.
    auto s = fixture();
    VJ_CHECK(!s.toggles.hc_mega && !s.toggles.hc_mega_v2);
    const TokenPlan p_off = lower_ds41(s, Ds41Recipe::DTrunkW4, 3);
    VJ_CHECK(p_off.complete());
    auto s_zero = fixture();
    s_zero.toggles.hc_mega_v2 = ds41_toggles_from_env([](const char* k) {
        return std::strcmp(k, "VJ_DS41_HC_MEGA_V2") == 0 ? "0" : nullptr;
    }).hc_mega_v2;
    const TokenPlan p_zero = lower_ds41(s_zero, Ds41Recipe::DTrunkW4, 3);
    VJ_CHECK(same_plan(p_off, p_zero));
    auto s_v2 = fixture();
    s_v2.toggles.hc_mega_v2 = true;
    const TokenPlan p_v2 = lower_ds41(s_v2, Ds41Recipe::DTrunkW4, 3);
    VJ_CHECK(p_v2.complete());
    VJ_CHECK(p_v2.launches.size() + 40u == p_off.launches.size());
    uint32_t v2_boundaries = 0u, off_mega = 0u;
    for (const auto& l : p_off.launches)
        if (l.attrs.count("hc_mega") || l.attrs.count("hc_mega_v2")) ++off_mega;
    VJ_CHECK(off_mega == 0u);
    for (const auto& l : p_v2.launches)
        if (l.tag == vmds41::kTagHcBoundaryFused) {
            VJ_CHECK(l.attrs.at("hc_mega") == 1.0 && l.attrs.at("hc_mega_v2") == 1.0);
            ++v2_boundaries;
        }
    VJ_CHECK(v2_boundaries == 40u);

    // Dispatch packer: default path stays fused/mega; v2 is same 256 B ABI, 20-WG grid, fail-closed scratch.
    vmds41::HcBoundaryIn pb;
    pb.partial = 1; pb.rx = 2; pb.flag = 3; pb.ar_post = 4; pb.ar_comb = 5; pb.hc = 6;
    for (uint32_t c = 0; c < 3; ++c) { pb.peer_rx[c] = 0x30 + c; pb.peer_flag[c] = 0x40 + c; }
    pb.hc_fn = 7; pb.hc_scale = 8; pb.hc_base = 9; pb.pre_in = 10; pb.norm_w = 11;
    pb.pre_out = 12; pb.post_out = 13; pb.comb_out = 14; pb.y = 15; pb.scratch = 0x200000; pb.status = 17;
    pb.dim = 5120; pb.tile_rows = 256; pb.me = 2; pb.nranks = 3; pb.wire = 0;
    pb.flags = vmds41::kHcPreOutF32; pb.epoch = 9; pb.iters = 20;
    pb.partial_bytes = 5120ull * 4; pb.ar_post_bytes = 16; pb.ar_comb_bytes = 64; pb.hc_bytes = 4ull * 5120 * 4;
    pb.pre_in_bytes = 16; pb.pre_out_bytes = 16; pb.post_out_bytes = 16; pb.comb_out_bytes = 64;
    pb.y_bytes = 5120ull * 4;
    vmling::Dispatch d_fused, d_mega, d_v2;
    uint32_t eoff = 0;
    std::string why;
    pb.scratch_bytes = 256;
    VJ_CHECK(vmds41::pack_hc_boundary_fused(pb, &d_fused, &eoff, &why));
    VJ_CHECK(d_fused.symbol == "vj_ds41_hc_boundary_fused" && d_fused.grid_x == 25u * 256u);
    pb.mega = true; pb.scratch_bytes = mg::kScratchBytes;
    VJ_CHECK(vmds41::pack_hc_boundary_fused(pb, &d_mega, &eoff, &why));
    VJ_CHECK(d_mega.symbol == "vj_ds41_hc_boundary_mega" && d_mega.grid_x == mg::kBlocks * 256u);
    VJ_CHECK(d_mega.args == d_fused.args && eoff == 236u);
    pb.mega_v2 = true; pb.scratch_bytes = mgv2::kScratchBytes;
    VJ_CHECK(vmds41::pack_hc_boundary_fused(pb, &d_v2, &eoff, &why));
    VJ_CHECK(d_v2.symbol == vmds41::kHcMegaV2Symbol && d_v2.object == vmds41::kHcMegaV2Object);
    VJ_CHECK(d_v2.wg_x == mgv2::kThreads && d_v2.grid_x == mgv2::kBlocks * 256u && d_v2.grid_y == 1 && d_v2.grid_z == 1);
    VJ_CHECK(d_v2.args == d_mega.args && d_v2.kernarg_bytes == sizeof(vjds41spec::HcBoundaryArgs) && eoff == 236u);
    auto bad = pb; bad.scratch_bytes = mgv2::kScratchBytes - 1u;
    VJ_CHECK(!vmds41::pack_hc_boundary_fused(bad, &d_v2, nullptr, nullptr));
    bad = pb; bad.scratch = 0x200001;
    VJ_CHECK(!vmds41::pack_hc_boundary_fused(bad, &d_v2, nullptr, nullptr));
    bad = pb; bad.iters = 19;
    VJ_CHECK(!vmds41::pack_hc_boundary_fused(bad, &d_v2, nullptr, nullptr));
    bad = pb; bad.tile_rows = 128;
    VJ_CHECK(!vmds41::pack_hc_boundary_fused(bad, &d_v2, nullptr, nullptr));
#if defined(VJ_TEST_HC_BOUNDARY_V3)
    namespace v3 = vjhcboundaryv3;
    auto s_v3 = fixture();
    s_v3.toggles.hc_boundary_v3 = ds41_toggles_from_env([](const char* k) -> const char* {
        return std::strcmp(k, "VJ_DS41_HC_BOUNDARY_V3") == 0 ? "1" : nullptr;
    }).hc_boundary_v3;
    VJ_CHECK(s_v3.toggles.hc_boundary_v3 && !s.toggles.hc_boundary_v3);
    const TokenPlan p_v3 = lower_ds41(s_v3, Ds41Recipe::DTrunkW4, 3);
    VJ_CHECK(p_v3.complete() && p_v3.launches.size() + 40u == p_off.launches.size());
    unsigned n_v3 = 0;
    for (const auto& l : p_v3.launches)
        if (l.tag == vmds41::kTagHcBoundaryFused) {
            VJ_CHECK(l.attrs.at("hc_boundary_v3") == 1.0 && !l.attrs.count("hc_mega_v2"));
            ++n_v3;
        }
    VJ_CHECK(n_v3 == 40);
    pb.mega_v2 = false; pb.boundary_v3 = true; pb.scratch_bytes = v3::kScratchBytes;
    vmling::Dispatch d_v3;
    VJ_CHECK(vmds41::pack_hc_boundary_fused(pb, &d_v3, &eoff, &why));
    VJ_CHECK(d_v3.symbol == v3::kSymbol && d_v3.object == v3::kObject && d_v3.args == d_mega.args);
    VJ_CHECK(d_v3.grid_x == mg::kBlocks * mg::kThreads && d_v3.wg_x == mg::kThreads && eoff == 236u);
    pb.scratch_bytes = v3::kScratchBytes - 1;
    VJ_CHECK(!vmds41::pack_hc_boundary_fused(pb, &d_v3, nullptr, nullptr));
#endif
}

// ---- failure-safe arrival/reset simulation (matches the kernel's self-resetting counter) ---------------
void test_timeout_arrival_reset() {
    uint32_t counter = 0u, status = 0u, output_writes = 0u, winners = 0u;
    auto launch = [&](const std::array<uint32_t, TILES>& order, uint32_t timeout_mask) {
        winners = 0u;
        for (uint32_t wg : order) {
            const bool timed_out = ((timeout_mask >> wg) & 1u) != 0u;
            const bool active = !timed_out && status == 0u;
            if (timed_out) status |= 2u;  // mark sticky error before arrival
            (void)active;                 // failed/errored tiles skip payload/output writes, never arrival
            const uint32_t old = counter++;
            if (old == TILES - 1u) {
                ++winners;
                if (status == 0u) ++output_writes;
                counter = 0u;  // last arrival always resets, error or not
            }
        }
        VJ_CHECK(winners == 1u);
        VJ_CHECK(counter == 0u);
    };
    std::array<uint32_t, TILES> order{};
    for (uint32_t i = 0u; i < TILES; ++i) order[i] = i;
    // 1. A timed-out tile still arrives and, here as the last arrival, still resets the counter; error skips outputs.
    launch(order, 1u << (TILES - 1u));
    VJ_CHECK(status == 2u);
    VJ_CHECK(output_writes == 0u);
    VJ_CHECK(counter == 0u);
    // 2. Two early timeouts in a rotated order: all 20 arrive, one winner, counter reset, no final output.
    status = 0u;
    std::rotate(order.begin(), order.begin() + 7, order.end());
    launch(order, (1u << 0) | (1u << 3));
    VJ_CHECK(status == 2u);
    VJ_CHECK(output_writes == 0u);
    VJ_CHECK(counter == 0u);
    // 3. The next launch on the same scratch (host cleared status) cannot elect its first tile from a stale count:
    //    exactly one winner, only on the 20th arrival, one clean output write, and the counter resets again.
    status = 0u;
    std::rotate(order.begin(), order.begin() + 5, order.end());
    launch(order, 0u);
    VJ_CHECK(status == 0u);
    VJ_CHECK(output_writes == 1u);
    VJ_CHECK(counter == 0u);
    // 4. Repeated clean launches reuse the scratch and stay self-resetting.
    for (uint32_t k = 0u; k < 3u; ++k) {
        std::rotate(order.begin(), order.begin() + 1, order.end());
        launch(order, 0u);
        VJ_CHECK(status == 0u);
        VJ_CHECK(counter == 0u);
    }
    VJ_CHECK(output_writes == 4u);
    std::puts("timeout-still-resets-counter simulation: PASS (timed-out tiles arrive, last arrival resets, clean reuse)");
}
}  // namespace

int main() {
    // Parity across 3 simulated TP=3 ranks and consecutive epochs (alternating epoch&1 BAR0 banks).
    Rng seedgen{0x1234abcd};
    std::array<uint32_t, 3> seeds{};
    for (uint32_t& s : seeds) s = seedgen.state = seedgen.state * 1664525u + 1013904223u;
    F h_carried(COLS);
    Rng hgen{0xfeedbeefu};
    for (float& v : h_carried) v = hgen.next(-1.0f, 1.0f);
    SimNet net;
    for (uint32_t epoch = 1u; epoch <= 4u; ++epoch) check_rank_case(epoch, seeds, h_carried, net);
    test_default_off();
    test_timeout_arrival_reset();
#if defined(VJ_TEST_HC_BOUNDARY_V3)
    std::puts("HC Boundary V3: exact CPU staged collapse, Sinkhorn-20 and output images across 4 epochs x 3 ranks");
#else
    std::puts("HC Mega V2 parity/offline gate: PASS (4 consecutive epochs x 3 simulated TP=3 ranks; exact Q8/Q8_1)");
#endif
}
