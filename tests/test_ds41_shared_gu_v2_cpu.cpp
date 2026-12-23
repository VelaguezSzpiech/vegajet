// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU bit-identity oracle + negative-control test for vj_ds41_fitq_shared_gu_v2 vs vj_ds41_fitq_shared_gu.
#define VJ_DS41_K7_NO_ENTRIES
#include "ops/kernels/vj_ds41_k7_moe.hip"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace vegajet::ds41k7;

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = std::ldexp(float(m), -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline int32_t dot4_i8(uint32_t a, uint32_t b, int32_t c) {
    for (int i = 0; i < 4; ++i) {
        int8_t xa = int8_t((a >> (8 * i)) & 0xffu);
        int8_t xb = int8_t((b >> (8 * i)) & 0xffu);
        c += int32_t(xa) * int32_t(xb);
    }
    return c;
}

inline float sum32_butterfly(const float in[32]) {
    float a[32];
    for (int i = 0; i < 32; ++i) a[i] = in[i];
    for (int m : {16, 8, 4, 2, 1}) {
        float b[32];
        for (int i = 0; i < 32; ++i) b[i] = a[i] + a[i ^ m];
        for (int i = 0; i < 32; ++i) a[i] = b[i];
    }
    return a[0];
}

struct SharedCase {
    static constexpr uint32_t kDim = 5120, kInter = 768, kNblk = 160, kStride = 2880;
    float swiglu_limit = 7.0f;
    std::vector<float> x;
    std::vector<uint8_t> sh_gate;
    std::vector<uint8_t> sh_up;
};

struct SharedOut {
    std::vector<int8_t> eaq;
    std::vector<float> eas;
    std::vector<int32_t> easum;
    uint32_t status = 0;
};

inline int32_t eval_w4_block_dot(const uint8_t* w16, const uint8_t x32_perm[32]) {
    uint32_t w[4];
    std::memcpy(w, w16, 16);
    uint32_t lo[4], hi[4];
    std::memcpy(lo, x32_perm, 16);
    std::memcpy(hi, x32_perm + 16, 16);
    int32_t dot = 0;
    for (int i = 0; i < 4; ++i) dot = dot4_i8(w[i] & 0x0f0f0f0fu, lo[i], dot);
    for (int i = 0; i < 4; ++i) dot = dot4_i8((w[i] >> 4) & 0x0f0f0f0fu, hi[i], dot);
    return dot;
}

void quantize_x_lds(const std::vector<float>& x, std::vector<uint8_t>& x_perm,
                    std::vector<float>& xs, std::vector<int32_t>& xsum) {
    x_perm.assign(SharedCase::kNblk * 32u, 0);
    xs.assign(SharedCase::kNblk, 0.f);
    xsum.assign(SharedCase::kNblk, 0);
    for (uint32_t blk = 0; blk < SharedCase::kNblk; ++blk) {
        float mx = 0.f;
        for (uint32_t l = 0; l < 32; ++l) mx = std::fmax(mx, std::fabs(x[blk * 32u + l]));
        const float inv = k7_q8_inv(mx);
        int32_t isum = 0;
        for (uint32_t l = 0; l < 32; ++l) {
            const int32_t c = k7_q8_round(x[blk * 32u + l], inv);
            x_perm[blk * 32u + k7_perm_nibble(l)] = uint8_t(c);
            isum += c;
        }
        xs[blk] = k7_q8_scale(mx);
        xsum[blk] = isum;
    }
}

void run_stock_shared_gu(const SharedCase& tc, SharedOut& out) {
    out.eaq.assign(7u * SharedCase::kInter, 0);
    out.eas.assign(7u * 24u, 0.f);
    out.easum.assign(7u * 24u, 0);
    out.status = 0;
    std::vector<uint8_t> xp;
    std::vector<float> xs;
    std::vector<int32_t> xsum;
    quantize_x_lds(tc.x, xp, xs, xsum);

    for (uint32_t oblk = 0; oblk < 24; ++oblk) {
        float s_act[32]{};
        for (uint32_t ridx = 0; ridx < 32; ++ridx) {
            const uint32_t row = oblk * 32u + ridx;
            auto eval_proj = [&](const std::vector<uint8_t>& img) {
                float lane_acc[32]{};
                for (uint32_t l = 0; l < 32; ++l) {
                    float acc = 0.f;
                    for (uint32_t b = l; b < SharedCase::kNblk; b += 32u) {
                        const uint8_t* rp = img.data() + row * SharedCase::kStride;
                        int32_t dg = eval_w4_block_dot(rp + b * 16u, xp.data() + b * 32u);
                        uint16_t mh = 0;
                        std::memcpy(&mh, rp + 2560u + b * 2u, 2);
                        dg -= 8 * xsum[b];
                        acc = std::fmaf(f16_to_f32(mh) * xs[b], float(dg), acc);
                    }
                    lane_acc[l] = acc;
                }
                return sum32_butterfly(lane_acc);
            };
            const float gv = eval_proj(tc.sh_gate);
            const float uv = eval_proj(tc.sh_up);
            s_act[ridx] = k7_swiglu(gv, uv, tc.swiglu_limit);
        }
        float mx = 0.f;
        for (int i = 0; i < 32; ++i) mx = std::fmax(mx, std::fabs(s_act[i]));
        const float sc = k7_q8_scale(mx), inv = k7_q8_inv(mx);
        int32_t isum = 0;
        for (uint32_t l = 0; l < 32; ++l) {
            const int32_t c = k7_q8_round(s_act[l], inv);
            out.eaq[6u * SharedCase::kInter + oblk * 32u + k7_perm_nibble(l)] = int8_t(c);
            isum += c;
        }
        out.eas[6u * 24u + oblk] = sc;
        out.easum[6u * 24u + oblk] = isum;
    }
}

void run_v2_shared_gu(const SharedCase& tc, uint32_t grid_x, uint64_t scratch_ok, uint64_t reserved, SharedOut& out) {
    out.eaq.assign(7u * SharedCase::kInter, 0);
    out.eas.assign(7u * 24u, 0.f);
    out.easum.assign(7u * 24u, 0);
    out.status = 0;
    if (!scratch_ok || reserved != 0ull || grid_x != 192u || !(tc.swiglu_limit > 0.f)) {
        out.status = 1;
        return;
    }
    std::vector<float> scratch_act(SharedCase::kInter, 0.f);
    std::vector<uint32_t> counters(24u, 0u);

    for (uint32_t wg = 0; wg < 192u; ++wg) {
        std::vector<uint8_t> xp;
        std::vector<float> xs;
        std::vector<int32_t> xsum;
        quantize_x_lds(tc.x, xp, xs, xsum);

        const uint32_t oblk = wg >> 3;
        const uint32_t sub = wg & 7u;
        const uint32_t row_base = oblk * 32u + sub * 4u;
        float gu[8]{};
        for (uint32_t hw = 0; hw < 8; ++hw) {
            const uint32_t row = row_base + (hw >> 1);
            const auto& img = (hw & 1u) ? tc.sh_up : tc.sh_gate;
            const uint8_t* rp = img.data() + row * SharedCase::kStride;
            float lane_acc[32]{};
            for (uint32_t l = 0; l < 32; ++l) {
                float acc = 0.f;
                for (uint32_t k = 0; k < 5; ++k) {
                    const uint32_t b = l + k * 32u;
                    int32_t dg = eval_w4_block_dot(rp + b * 16u, xp.data() + b * 32u);
                    uint16_t mh = 0;
                    std::memcpy(&mh, rp + 2560u + b * 2u, 2);
                    dg -= 8 * xsum[b];
                    acc = std::fmaf(f16_to_f32(mh) * xs[b], float(dg), acc);
                }
                lane_acc[l] = acc;
            }
            gu[hw] = sum32_butterfly(lane_acc);
        }
        for (uint32_t r = 0; r < 4; ++r)
            scratch_act[row_base + r] = k7_swiglu(gu[2u * r], gu[2u * r + 1u], tc.swiglu_limit);
        if (++counters[oblk] == 8u) {
            float mx = 0.f;
            for (uint32_t l = 0; l < 32; ++l) mx = std::fmax(mx, std::fabs(scratch_act[oblk * 32u + l]));
            const float sc = k7_q8_scale(mx), inv = k7_q8_inv(mx);
            int32_t isum = 0;
            for (uint32_t l = 0; l < 32; ++l) {
                const int32_t c = k7_q8_round(scratch_act[oblk * 32u + l], inv);
                out.eaq[6u * SharedCase::kInter + oblk * 32u + k7_perm_nibble(l)] = int8_t(c);
                isum += c;
            }
            out.eas[6u * 24u + oblk] = sc;
            out.easum[6u * 24u + oblk] = isum;
            counters[oblk] = 0u;
        }
    }
}

SharedCase make_case(uint32_t seed, bool zero_x = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    SharedCase tc;
    tc.x.resize(SharedCase::kDim);
    for (auto& v : tc.x) v = zero_x ? 0.f : dist(rng);
    tc.sh_gate.resize(SharedCase::kInter * SharedCase::kStride);
    tc.sh_up.resize(SharedCase::kInter * SharedCase::kStride);
    auto fill = [&](std::vector<uint8_t>& img) {
        for (uint32_t r = 0; r < SharedCase::kInter; ++r) {
            uint8_t* p = img.data() + r * SharedCase::kStride;
            for (uint32_t i = 0; i < 2560; ++i) p[i] = uint8_t(rng() & 0xffu);
            for (uint32_t b = 0; b < 160; ++b) {
                // realistic FP16 scales around 0.01..0.1 (exponent 8..11)
                uint16_t h = uint16_t(((rng() & 1u) << 15) | ((8u + (rng() % 4u)) << 10) | (rng() & 0x3ffu));
                std::memcpy(p + 2560 + b * 2u, &h, 2);
            }
        }
    };
    fill(tc.sh_gate);
    fill(tc.sh_up);
    return tc;
}

}  // namespace

int main() {
    for (uint32_t seed : {11u, 22u}) {
        auto tc = make_case(seed, false);
        SharedOut ref, got;
        run_stock_shared_gu(tc, ref);
        run_v2_shared_gu(tc, 192u, 1ull, 0ull, got);
        if (got.status != 0 || ref.eaq != got.eaq || ref.eas != got.eas || ref.easum != got.easum) {
            std::fprintf(stderr, "FAIL seed=%u\n", seed);
            return 1;
        }
        std::printf("PASS bit-exact: shared_gu_v2 seed=%u\n", seed);
    }
    // Edge case: all-zero x
    {
        auto tc = make_case(33u, true);
        SharedOut ref, got;
        run_stock_shared_gu(tc, ref);
        run_v2_shared_gu(tc, 192u, 1ull, 0ull, got);
        if (got.status != 0 || ref.eaq != got.eaq || ref.eas != got.eas || ref.easum != got.easum) {
            std::fprintf(stderr, "FAIL zero_x\n");
            return 1;
        }
        std::printf("PASS bit-exact: shared_gu_v2 zero_x\n");
    }
    // Negative controls
    {
        auto tc = make_case(44u, false);
        SharedOut got;
        run_v2_shared_gu(tc, 24u, 1ull, 0ull, got);  // wrong grid
        if (got.status != 1) { std::fprintf(stderr, "FAIL neg wrong_grid\n"); return 1; }
        run_v2_shared_gu(tc, 192u, 0ull, 0ull, got);  // null scratch
        if (got.status != 1) { std::fprintf(stderr, "FAIL neg null_scratch\n"); return 1; }
        run_v2_shared_gu(tc, 192u, 1ull, 1ull, got);  // non-zero reserved
        if (got.status != 1) { std::fprintf(stderr, "FAIL neg nonzero_reserved\n"); return 1; }
        // 1-bit perturbation must break bit-identity
        SharedOut ref, got2;
        run_stock_shared_gu(tc, ref);
        tc.x[0] += 0.5f;
        run_v2_shared_gu(tc, 192u, 1ull, 0ull, got2);
        if (ref.eaq == got2.eaq && ref.eas == got2.eas && ref.easum == got2.easum) {
            std::fprintf(stderr, "FAIL neg perturbation_undetected\n");
            return 1;
        }
        std::printf("PASS all 4 negative controls\n");
    }
    return 0;
}
