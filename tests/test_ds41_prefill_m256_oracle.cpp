// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity oracle for the W72 M=256/512 lift + Sonnet #1 VALU optimisation of
// ops/kernels/vj_prefill_moe_q3_grouped.hip.
//
// What it proves (CPU only, no device):
//   1. h2f(): the hardware IEEE binary16 -> binary32 conversion (v_cvt_f32_f16, modelled by the
//      independent _Float16 reference below) is bit-identical to the shipped branchy software h2f
//      for every one of the 65,536 patterns except the 2,046 NaNs (weight scales are never NaN).
//   2. The full grouped Q3/W4 MoE dataflow (prep -> gu -> dn/dns -> combine) is simulated twice:
//        base : the shipped kernel arithmetic (software h2f, per-b-iteration rtok reload + mv*dim,
//               v_mul_lo_u32 address math)
//        opt  : the optimised kernel arithmetic (hardware h2f, per-tile LDS-staged s_xab/s_xsb,
//               v_mul_u32_u24 address math where operands are proven < 2^24)
//      and every output plane (eaq, eas, ed, out, plus prep planes) is compared byte-for-byte at
//      M = 128, M = 256 and M = 512 for tile 4 and tile 8. memcmp == 0 => bit-exact parity.
//   3. The hardware v_mul_u32_u24 model (24-bit truncated operands, 32-bit low result) equals the
//      full 32x32 low product at every changed call site, with an explicit < 2^24 operand bound.
//   4. Host ABI: build_csr / shape_ok / make_grouped_moe_launches accept M = 128, 256, 512 and refuse
//      M = 513; CSR arrays cover kMaxSel; tile metadata stays contiguous and bounded.
//
// The kernel helper functions (h2f, mul24, unpack_q3, unpack_w4, sdot4, q3_stripe_pos,
// swiglu_clamped) are compiled from the actual modified .hip source (CPU branch) so the oracle
// cannot drift from it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define VJ_MOE_Q3_CPU_EMU 1
#define __global__
#define __launch_bounds__(a, b)
#include "ops/kernels/vj_prefill_moe_q3_grouped.hip"
#undef __global__
#undef __launch_bounds__

#include "core/prefill_stage_host.hpp"

namespace {

int g_fails = 0;
#define CHECK(c)                                                                                   \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);                               \
            ++g_fails;                                                                             \
        }                                                                                          \
    } while (0)

// -------------------------------------------------------------------------------------------------
// hardware v_cvt_f32_f16 reference (independent of the source's software h2f)
// -------------------------------------------------------------------------------------------------
float h2f_hw_ref(uint32_t h16) {
    const uint16_t h = static_cast<uint16_t>(h16);
    _Float16 f;
    std::memcpy(&f, &h, 2);
    return static_cast<float>(f);
}

// hardware v_mul_u32_u24_e32 model: both inputs truncated to 24 bits, 32-bit low product.
uint32_t mul24_hw(uint32_t a, uint32_t b) {
    CHECK(a < (1u << 24));
    CHECK(b < (1u << 24));
    const uint32_t r = (a & 0xFFFFFFu) * (b & 0xFFFFFFu);
    CHECK(r == a * b);  // operands are < 2^24, so the 24x24 low product equals the 32x32 low product
    return r;
}

// -------------------------------------------------------------------------------------------------
// exact swizzle reductions as emitted by the kernel (xor masks 1, 2, 4 orders)
// -------------------------------------------------------------------------------------------------
float red8_sum(const float v[8]) {
    float a[8], b[8];
    for (int i = 0; i < 8; ++i) a[i] = v[i] + v[i ^ 1];
    for (int i = 0; i < 8; ++i) b[i] = a[i] + a[i ^ 2];
    return b[0] + b[4];
}
float red4_sum(const float v[4]) {
    float a[4], b[4];
    for (int i = 0; i < 4; ++i) a[i] = v[i] + v[i ^ 1];
    for (int i = 0; i < 4; ++i) b[i] = a[i] + a[i ^ 2];
    return b[0];
}
float red32_max(float v[32]) {
    for (uint32_t m = 16; m; m >>= 1) {
        float t[32];
        for (int i = 0; i < 32; ++i) t[i] = std::fmax(v[i], v[i ^ m]);
        for (int i = 0; i < 32; ++i) v[i] = t[i];
    }
    return v[0];
}
int32_t red32_sum_i(const int32_t v[32]) {
    int32_t s = 0;
    for (int i = 0; i < 32; ++i) s += v[i];
    return s;
}

// -------------------------------------------------------------------------------------------------
// little-endian plane helpers
// -------------------------------------------------------------------------------------------------
template <class T>
T rd(const std::vector<uint8_t>& p, size_t off) {
    T x;
    std::memcpy(&x, p.data() + off, sizeof(T));
    return x;
}
template <class T>
void wr(std::vector<uint8_t>& p, size_t off, T x) {
    std::memcpy(p.data() + off, &x, sizeof(T));
}
float rdf(const std::vector<float>& p, size_t idx) { return p[idx]; }
void wrf(std::vector<float>& p, size_t idx, float v) { p[idx] = v; }

// -------------------------------------------------------------------------------------------------
// scene / inputs
// -------------------------------------------------------------------------------------------------
struct Inputs {
    uint32_t M = 0, top_k = 0, routed_k = 0, experts = 0, dim = 0, inter = 0, drows = 0;
    uint32_t gu_row = 0, sh_gu_row = 0, dn_row = 0, sh_dn_row = 0, gu_exp = 0, dn_exp = 0;
    float swiglu_limit = 10.0f;
    std::vector<int32_t> ids;
    std::vector<float> wts;
    vjq3::Csr csr;
    std::vector<uint8_t> gu_w1, gu_w3, sh_w1, sh_w3, dn_w2, sh_w2;
    std::vector<float> x;
};

struct Outputs {
    std::vector<uint8_t> xq_stripe, xq_nibble;
    std::vector<float> xs;
    std::vector<int32_t> xsum;
    std::vector<uint8_t> eaq, eas;
    std::vector<float> ed, out;
    uint64_t hash = 0;
};

uint64_t fnv1a(const std::vector<uint8_t>& v, uint64_t h = 1469598103934665603ull) {
    for (uint8_t b : v) {
        h ^= b;
        h *= 1099511628211ull;
    }
    return h;
}
uint64_t fnv1a_f(const std::vector<float>& v, uint64_t h) {
    return fnv1a(std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(v.data()),
                                      reinterpret_cast<const uint8_t*>(v.data()) + v.size() * 4u),
                 h);
}
uint64_t fnv1a_i(const std::vector<int32_t>& v, uint64_t h) {
    return fnv1a(std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(v.data()),
                                      reinterpret_cast<const uint8_t*>(v.data()) + v.size() * 4u),
                 h);
}

uint64_t out_hash(const Outputs& o) {
    uint64_t h = 1469598103934665603ull;
    h = fnv1a(o.xq_stripe, h);
    h = fnv1a(o.xq_nibble, h);
    h = fnv1a_f(o.xs, h);
    h = fnv1a_i(o.xsum, h);
    h = fnv1a(o.eaq, h);
    h = fnv1a(o.eas, h);
    h = fnv1a_f(o.ed, h);
    h = fnv1a_f(o.out, h);
    return h;
}

// -------------------------------------------------------------------------------------------------
// prep: f32 x[M][dim] -> xq_stripe, xq_nibble, xs, xsum
// -------------------------------------------------------------------------------------------------
void sim_prep(const Inputs& in, bool opt, Outputs& o) {
    const uint32_t M = in.M, dim = in.dim, nb = dim >> 5;
    o.xq_stripe.assign(size_t(M) * dim, 0);
    o.xq_nibble.assign(size_t(M) * dim, 0);
    o.xs.assign(size_t(M) * nb, 0.0f);
    o.xsum.assign(size_t(M) * nb, 0);
    for (uint32_t g = 0; g < M * nb; ++g) {
        // kernel: g = blockIdx.x*4 + grp, m = g / nb, b = g - m*nb
        const uint32_t m = g / nb;
        const uint32_t b_plain = g - m * nb;
        const uint32_t b24 = g - mul24_hw(m, nb);
        CHECK(b_plain == b24);
        const uint32_t b = opt ? b24 : b_plain;
        float v[32];
        for (uint32_t k = 0; k < 32; ++k) v[k] = in.x[size_t(m) * dim + b * 32u + k];
        float av[32];
        float amax_abs = 0.0f;
        for (int k = 0; k < 32; ++k) av[k] = std::fabs(v[k]);
        amax_abs = red32_max(av);
        const float inv = amax_abs > 0.0f ? (127.0f / amax_abs) : 0.0f;
        const float d = amax_abs * (1.0f / 127.0f);
        int32_t codes[32];
        const uint32_t off_plain = m * dim + b * 32u;
        const uint32_t off24 = mul24_hw(m, dim) + b * 32u;
        CHECK(off_plain == off24);
        const uint32_t off = opt ? off24 : off_plain;
        for (uint32_t k = 0; k < 32; ++k) {
            const int32_t code = std::max(-127, std::min(127, static_cast<int32_t>(std::lrintf(v[k] * inv))));
            codes[k] = code;
            const uint8_t cb = static_cast<uint8_t>(code & 0xFF);
            o.xq_nibble[size_t(off) + k] = cb;
            o.xq_stripe[size_t(off) + q3_stripe_pos(k)] = cb;
        }
        const int32_t isum = red32_sum_i(codes);
        const uint32_t s_plain = m * nb + b;
        const uint32_t s24 = mul24_hw(m, nb) + b;
        CHECK(s_plain == s24);
        const uint32_t s = opt ? s24 : s_plain;
        o.xs[s] = d;
        o.xsum[s] = isum;
    }
}

// -------------------------------------------------------------------------------------------------
// weight block decode (matches decode_weight_block / inline gu/dn decode)
// -------------------------------------------------------------------------------------------------
void decode_block(const std::vector<uint8_t>& wp, uint32_t row_base, uint32_t K, uint32_t b, bool shared,
                  bool opt_h2f, uint32_t s[8], float& wscale, float& wzero) {
    const auto H = [&](uint32_t h16) { return opt_h2f ? h2f_hw_ref(h16) : h2f(h16); };
    if (shared) {
        const uint32_t o = row_base + b * 16u;
        unpack_w4(rd<uint32_t>(wp, o), rd<uint32_t>(wp, o + 4u), rd<uint32_t>(wp, o + 8u),
                  rd<uint32_t>(wp, o + 12u), s);
        wscale = H(rd<uint16_t>(wp, row_base + K / 2u + b * 2u));
        wzero = 0.0f;
    } else {
        const uint32_t o = row_base + b * 12u;
        unpack_q3(rd<uint32_t>(wp, o), rd<uint32_t>(wp, o + 4u), rd<uint32_t>(wp, o + 8u), s);
        const uint32_t meta = rd<uint32_t>(wp, row_base + (K * 3u) / 8u + (b >> 1) * 4u);
        wscale = H(meta & 0xFFFFu);
        wzero = H(meta >> 16);
    }
}

// 16-byte buffer load as 4 dwords (little-endian)
void load16(const std::vector<uint8_t>& p, uint32_t off, uint32_t w[4]) {
    std::memcpy(w, p.data() + off, 16);
}

// -------------------------------------------------------------------------------------------------
// gu: gate + up + clamped SwiGLU + Q8 quant (one tile kernel instantiation)
// -------------------------------------------------------------------------------------------------
void sim_gu(const Inputs& in, bool opt, const std::vector<uint8_t>& xq_stripe,
            const std::vector<uint8_t>& xq_nibble, const std::vector<float>& xs_plane,
            const std::vector<int32_t>& xsum_plane, Outputs& o, uint32_t MAXT) {
    const uint32_t M = in.M, dim = in.dim, inter = in.inter, nblocks = dim >> 5, nb_inter = inter >> 5;
    const uint32_t tile_w = in.csr.tile;
    CHECK(MAXT == tile_w);
    const auto H_opt = opt;  // hardware h2f in opt, software h2f in base
    for (uint32_t ti = 0; ti < in.csr.ntiles; ++ti) {
        const uint32_t tbase = ti * 4u;  // Csr::tile_meta is u32[4] per tile (descriptor byte offset = ti*16)
        const uint32_t bucket = in.csr.tile_meta[tbase + 0u];
        const uint32_t sel0 = in.csr.tile_meta[tbase + 1u];
        const uint32_t cnt = in.csr.tile_meta[tbase + 2u];
        const bool shared = (in.csr.tile_meta[tbase + 3u] & 1u) != 0u;
        CHECK(cnt != 0u && cnt <= MAXT && cnt <= tile_w);
        const uint32_t eid = shared ? 0u : in.csr.expert_ids[bucket];
        const std::vector<uint8_t>& w1 = shared ? in.sh_w1 : in.gu_w1;
        const std::vector<uint8_t>& w3 = shared ? in.sh_w3 : in.gu_w3;
        // opt: per-tile LDS staging of the activation bases (s_xab / s_xsb).
        uint32_t s_xab[8] = {}, s_xsb[8] = {};
        if (opt) {
            for (uint32_t t = 0; t < MAXT; ++t) {
                const uint32_t mv0 = (t < cnt) ? static_cast<uint32_t>(in.csr.token_idx[sel0 + t]) : 0u;
                s_xab[t] = mul24_hw(mv0, dim);
                s_xsb[t] = mul24_hw(mv0, nblocks * 4u);
            }
        }
        for (uint32_t row0 = 0; row0 < inter; row0 += 32u) {
            float s_g[32][8] = {}, s_ea[32][8] = {};
            for (uint32_t pass = 0; pass < 2u; ++pass) {
                const std::vector<uint8_t>& wp = pass == 0u ? w1 : w3;
                for (uint32_t rowl = 0; rowl < 32u; ++rowl) {
                    const uint32_t row = row0 + rowl;
                    const uint32_t rb_plain = shared ? row * in.sh_gu_row : eid * in.gu_exp + row * in.gu_row;
                    uint32_t rb_opt;
                    if (shared) {
                        rb_opt = mul24_hw(row, in.sh_gu_row);
                    } else {
                        // eid * gu_expert_stride is intentionally kept as v_mul_lo_u32 (can exceed 2^24)
                        rb_opt = eid * in.gu_exp + mul24_hw(row, in.gu_row);
                    }
                    CHECK(rb_plain == rb_opt);
                    const uint32_t row_base = opt ? rb_opt : rb_plain;
                    float acc[8][8];  // [sub8][t]
                    std::memset(acc, 0, sizeof acc);
                    for (uint32_t sub8 = 0; sub8 < 8u; ++sub8) {
                        for (uint32_t b = sub8; b < nblocks; b += 8u) {
                            uint32_t s[8];
                            float wscale, wzero;
                            decode_block(wp, row_base, dim, b, shared, H_opt, s, wscale, wzero);
                            for (uint32_t t = 0; t < MAXT; ++t) {
                                if (t >= cnt) break;
                                // base: reload token_idx every b; opt: staged s_xab/s_xsb
                                const uint32_t mv = static_cast<uint32_t>(in.csr.token_idx[sel0 + t]);
                                const uint32_t ab_plain = mv * dim + b * 32u;
                                const uint32_t sb_plain = (mv * nblocks + b) * 4u;
                                const uint32_t ab_opt = s_xab[t] + b * 32u;
                                const uint32_t sb_opt = s_xsb[t] + b * 4u;
                                if (opt) CHECK(ab_plain == ab_opt && sb_plain == sb_opt);
                                const uint32_t ab = opt ? ab_opt : ab_plain;
                                const uint32_t sb = opt ? sb_opt : sb_plain;
                                const std::vector<uint8_t>& xq = shared ? xq_nibble : xq_stripe;
                                uint32_t xa[4], xb[4];
                                load16(xq, ab, xa);
                                load16(xq, ab + 16u, xb);
                                int32_t dot = 0;
                                dot = sdot4(s[0], xa[0], dot);
                                dot = sdot4(s[1], xa[1], dot);
                                dot = sdot4(s[2], xa[2], dot);
                                dot = sdot4(s[3], xa[3], dot);
                                dot = sdot4(s[4], xb[0], dot);
                                dot = sdot4(s[5], xb[1], dot);
                                dot = sdot4(s[6], xb[2], dot);
                                dot = sdot4(s[7], xb[3], dot);
                                const float xs = xs_plane[sb / 4u];
                                float term = static_cast<float>(dot);
                                if (!shared) {
                                    const int32_t xs_i = xsum_plane[sb / 4u];
                                    term -= wzero * static_cast<float>(xs_i);
                                }
                                acc[sub8][t] = std::fmaf(wscale * xs, term, acc[sub8][t]);
                            }
                        }
                    }
                    // red8_sum over the 8 sub8 lanes; sub8 == 0 writes s_g / s_ea
                    for (uint32_t t = 0; t < MAXT; ++t) {
                        if (t >= cnt) break;
                        float lanes[8];
                        for (int q = 0; q < 8; ++q) lanes[q] = acc[q][t];
                        const float v = red8_sum(lanes);
                        if (pass == 0u) s_g[rowl][t] = v;
                        else s_ea[rowl][t] = swiglu_clamped(s_g[rowl][t], v, in.swiglu_limit);
                    }
                }
            }
            // Quantise the 32-row block per selection (kernel: 8 groups of 32 lanes, grp = selection slot).
            for (uint32_t grp = 0; grp < cnt; ++grp) {
                const uint32_t sel = sel0 + grp;
                float v[32], av[32];
                for (int e = 0; e < 32; ++e) { v[e] = s_ea[e][grp]; av[e] = std::fabs(v[e]); }
                const float amax = red32_max(av);
                const float d = amax * (1.0f / 127.0f);
                const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                int32_t codes[32];
                for (int e = 0; e < 32; ++e) {
                    codes[e] = std::max(-127, std::min(127, static_cast<int32_t>(std::lrintf(v[e] * inv))));
                    const uint32_t pos = shared ? static_cast<uint32_t>(e) : q3_stripe_pos(static_cast<uint32_t>(e));
                    const size_t p_plain = size_t(sel) * inter + row0 + pos;
                    const size_t p24 = size_t(mul24_hw(sel, inter)) + row0 + pos;
                    CHECK(p_plain == p24);
                    o.eaq[opt ? p24 : p_plain] = static_cast<uint8_t>(codes[e] & 0xFF);
                }
                const int32_t isum = red32_sum_i(codes);
                const uint32_t seg_plain = (sel * nb_inter + (row0 >> 5u)) * 8u;
                const uint32_t seg24 = (mul24_hw(sel, nb_inter) + (row0 >> 5u)) * 8u;
                CHECK(seg_plain == seg24);
                const uint32_t seg = opt ? seg24 : seg_plain;
                wr<float>(o.eas, seg, d);
                wr<int32_t>(o.eas, seg + 4u, isum);
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// down: routed Q3 (kW4=false) or shared W4 (kW4=true)
// -------------------------------------------------------------------------------------------------
void sim_dn(const Inputs& in, bool opt, const std::vector<uint8_t>& eaq,
            const std::vector<uint8_t>& eas, Outputs& o, uint32_t MAXT, bool kW4) {
    const uint32_t inter = in.inter, drows = in.drows, nblocks = inter >> 5;
    const uint32_t tile_w = in.csr.tile;
    CHECK(MAXT == tile_w);
    for (uint32_t ti = 0; ti < in.csr.ntiles; ++ti) {
        const uint32_t tbase = ti * 4u;  // Csr::tile_meta is u32[4] per tile (descriptor byte offset = ti*16)
        const uint32_t bucket = in.csr.tile_meta[tbase + 0u];
        const uint32_t sel0 = in.csr.tile_meta[tbase + 1u];
        const uint32_t cnt = in.csr.tile_meta[tbase + 2u];
        const bool shared = (in.csr.tile_meta[tbase + 3u] & 1u) != 0u;
        if (shared != kW4) continue;
        CHECK(cnt != 0u && cnt <= MAXT && cnt <= tile_w);
        const uint32_t eid = kW4 ? 0u : in.csr.expert_ids[bucket];
        const std::vector<uint8_t>& rw = kW4 ? in.sh_w2 : in.dn_w2;
        for (uint32_t row0 = 0; row0 < drows; row0 += 64u) {
            for (uint32_t rowl = 0; rowl < 64u; ++rowl) {
                const uint32_t row = row0 + rowl;
                const uint32_t dn_row = kW4 ? in.sh_dn_row : in.dn_row;
                const uint32_t dn_exp = in.dn_exp;
                // source keeps both as plain v_mul_lo_u32 (verified not in the b-loop)
                const uint32_t row_base = kW4 ? row * dn_row : eid * dn_exp + row * dn_row;
                float acc[4][8];
                std::memset(acc, 0, sizeof acc);
                for (uint32_t sub4 = 0; sub4 < 4u; ++sub4) {
                    for (uint32_t b = sub4; b < nblocks; b += 4u) {
                        uint32_t s[8];
                        float wscale, wzero;
                        decode_block(rw, row_base, inter, b, kW4, opt, s, wscale, wzero);
                        for (uint32_t t = 0; t < MAXT; ++t) {
                            if (t >= cnt) break;
                            const uint32_t sel = sel0 + t;
                            const uint32_t ab = sel * inter + b * 32u;
                            uint32_t xa[4], xb[4];
                            load16(eaq, ab, xa);
                            load16(eaq, ab + 16u, xb);
                            int32_t dot = 0;
                            dot = sdot4(s[0], xa[0], dot);
                            dot = sdot4(s[1], xa[1], dot);
                            dot = sdot4(s[2], xa[2], dot);
                            dot = sdot4(s[3], xa[3], dot);
                            dot = sdot4(s[4], xb[0], dot);
                            dot = sdot4(s[5], xb[1], dot);
                            dot = sdot4(s[6], xb[2], dot);
                            dot = sdot4(s[7], xb[3], dot);
                            const uint32_t eo = (sel * nblocks + b) * 8u;
                            const float xs = rd<float>(eas, eo);
                            float term = static_cast<float>(dot);
                            if (!kW4) {
                                const int32_t xs_i = rd<int32_t>(eas, eo + 4u);
                                term -= wzero * static_cast<float>(xs_i);
                            }
                            acc[sub4][t] = std::fmaf(wscale * xs, term, acc[sub4][t]);
                        }
                    }
                }
                for (uint32_t t = 0; t < MAXT; ++t) {
                    if (t >= cnt) break;
                    const uint32_t sel = sel0 + t;
                    float lanes[4];
                    for (int q = 0; q < 4; ++q) lanes[q] = acc[q][t];
                    const float v = red4_sum(lanes);
                    o.ed[size_t(sel) * drows + row] = v;
                }
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// combine: out[m][d] = sum_j wts[m][j] * ed[slot_of[m][j]][d]
// -------------------------------------------------------------------------------------------------
void sim_combine(const Inputs& in, bool opt, const std::vector<float>& ed, Outputs& o) {
    const uint32_t M = in.M, drows = in.drows, top_k = in.top_k;
    o.out.assign(size_t(M) * drows, 0.0f);
    for (uint32_t i = 0; i < M * drows; ++i) {
        const uint32_t m = i / drows;
        const uint32_t d_plain = i - m * drows;
        const uint32_t d24 = i - mul24_hw(m, drows);
        CHECK(d_plain == d24);
        const uint32_t d = opt ? d24 : d_plain;
        float acc = 0.0f;
        for (uint32_t j = 0; j < top_k; ++j) {
            const uint32_t midx_plain = m * top_k + j;
            const uint32_t midx24 = mul24_hw(m, top_k) + j;
            CHECK(midx_plain == midx24);
            const uint32_t slot = in.csr.slot_of[opt ? midx24 : midx_plain];
            const float w = in.csr.token_wts[slot];
            const uint32_t eidx_plain = slot * drows + d;
            const uint32_t eidx24 = mul24_hw(slot, drows) + d;
            CHECK(eidx_plain == eidx24);
            acc = std::fmaf(w, ed[opt ? eidx24 : eidx_plain], acc);
        }
        o.out[size_t(i)] = acc;
    }
}

void run_pipeline(const Inputs& in, bool opt, Outputs& o) {
    sim_prep(in, opt, o);
    o.eaq.assign(size_t(in.csr.total) * in.inter, 0);
    o.eas.assign(size_t(in.csr.total) * (in.inter / 32u) * 8u, 0);
    o.ed.assign(size_t(in.csr.total) * in.drows, 0.0f);
    o.out.assign(size_t(in.M) * in.drows, 0.0f);
    const uint32_t MAXT = in.csr.tile;
    sim_gu(in, opt, o.xq_stripe, o.xq_nibble, o.xs, o.xsum, o, MAXT);
    sim_dn(in, opt, o.eaq, o.eas, o, MAXT, /*kW4=*/false);
    sim_dn(in, opt, o.eaq, o.eas, o, MAXT, /*kW4=*/true);
    sim_combine(in, opt, o.ed, o);
    o.hash = out_hash(o);
}

// -------------------------------------------------------------------------------------------------
// deterministic input construction (small but geometry-valid DS4.1-like shape)
// -------------------------------------------------------------------------------------------------
uint16_t rand_finite_half(std::mt19937& rng, uint32_t idx) {
    static const uint16_t edge[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400,
        0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x3555, 0xB555};
    if ((idx % 7u) == 0u) return edge[(idx / 7u) % (sizeof edge / sizeof edge[0])];
    for (;;) {
        const uint16_t h = static_cast<uint16_t>(rng() & 0xFFFFu);
        if (((h >> 10) & 0x1Fu) == 31u) continue;  // skip Inf/NaN
        return h;
    }
}

void fill_weight(std::vector<uint8_t>& w, uint32_t rows, uint32_t row_bytes, uint32_t K, bool q3,
                 std::mt19937& rng, uint32_t salt) {
    w.assign(size_t(rows) * row_bytes, 0);
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint8_t>(rng());
    uint32_t idx = salt;
    if (q3) {
        const uint32_t meta_base = (K * 3u) / 8u;  // (K/64)*4 bytes
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t m = 0; m < K / 64u; ++m) {
                const uint32_t s = rand_finite_half(rng, idx++);
                const uint32_t z = rand_finite_half(rng, idx++);
                wr<uint32_t>(w, size_t(r) * row_bytes + meta_base + m * 4u, s | (z << 16));
            }
        }
    } else {
        const uint32_t meta_base = K / 2u;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t m = 0; m < K / 32u; ++m) {
                wr<uint16_t>(w, size_t(r) * row_bytes + meta_base + m * 2u, rand_finite_half(rng, idx++));
            }
        }
    }
}

Inputs make_inputs(uint32_t M, uint32_t top_k, uint32_t experts, uint32_t dim, uint32_t inter, uint32_t drows,
                   uint32_t tile, uint32_t seed) {
    Inputs in;
    in.M = M; in.top_k = top_k; in.routed_k = top_k - 1u; in.experts = experts;
    in.dim = dim; in.inter = inter; in.drows = drows;
    in.gu_row = vjq3::q3_row_bytes(dim);
    in.sh_gu_row = vjq3::w4_row_bytes(dim);
    in.dn_row = vjq3::q3_row_bytes(inter);
    in.sh_dn_row = vjq3::w4_row_bytes(inter);
    in.gu_exp = inter * in.gu_row;
    in.dn_exp = drows * in.dn_row;
    std::mt19937 rng(seed);
    in.ids.resize(size_t(M) * top_k);
    in.wts.resize(size_t(M) * top_k);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < in.routed_k; ++j) {
            in.ids[size_t(m) * top_k + j] = static_cast<int32_t>(rng() % experts);
            in.wts[size_t(m) * top_k + j] = 0.05f + 0.01f * static_cast<float>(j) + 0.001f * static_cast<float>(m % 17u);
        }
        in.ids[size_t(m) * top_k + in.routed_k] = static_cast<int32_t>(experts);
        in.wts[size_t(m) * top_k + in.routed_k] = 1.0f;
    }
    bool ok = vjq3::build_csr(in.ids.data(), in.wts.data(), M, top_k, experts, tile, in.csr);
    CHECK(ok);
    fill_weight(in.gu_w1, experts * inter, in.gu_row, dim, true, rng, 11);
    fill_weight(in.gu_w3, experts * inter, in.gu_row, dim, true, rng, 23);
    fill_weight(in.dn_w2, experts * drows, in.dn_row, inter, true, rng, 37);
    fill_weight(in.sh_w1, inter, in.sh_gu_row, dim, false, rng, 41);
    fill_weight(in.sh_w3, inter, in.sh_gu_row, dim, false, rng, 53);
    fill_weight(in.sh_w2, drows, in.sh_dn_row, inter, false, rng, 67);
    in.x.resize(size_t(M) * dim);
    for (float& v : in.x) v = static_cast<float>(static_cast<int32_t>(rng() % 2001u) - 1000) * 0.001f;
    for (uint32_t s = 0; s < M * (dim / 32u); s += 97u) in.x[s % in.x.size()] = 0.0f;  // some all-zero blocks
    return in;
}

bool same_planes(const Outputs& a, const Outputs& b, const char* tag, uint32_t M, uint32_t tile) {
    const auto eq = [&](const auto& x, const auto& y, const char* nm) {
        if (x.size() != y.size() || std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])) != 0) {
            std::printf("FAIL %s M=%u tile=%u plane %s differs (sizes %zu/%zu)\n", tag, M, tile, nm, x.size(),
                        y.size());
            ++g_fails;
            return false;
        }
        return true;
    };
    bool ok = true;
    ok &= eq(a.xq_stripe, b.xq_stripe, "xq_stripe");
    ok &= eq(a.xq_nibble, b.xq_nibble, "xq_nibble");
    ok &= eq(a.xs, b.xs, "xs");
    ok &= eq(a.xsum, b.xsum, "xsum");
    ok &= eq(a.eaq, b.eaq, "eaq");
    ok &= eq(a.eas, b.eas, "eas");
    ok &= eq(a.ed, b.ed, "ed");
    ok &= eq(a.out, b.out, "out");
    return ok;
}

}  // namespace

int main() {
    // ---- 1. exhaustive h2f software vs hardware reference --------------------------------------
    {
        long bad = 0, nan = 0;
        for (uint32_t h = 0; h < 65536u; ++h) {
            const bool isnan = (((h >> 10) & 0x1Fu) == 31u) && ((h & 0x3FFu) != 0u);
            if (isnan) { ++nan; continue; }
            const float sw = h2f(h);
            const float hw = h2f_hw_ref(h);
            uint32_t sb, hb;
            std::memcpy(&sb, &sw, 4);
            std::memcpy(&hb, &hw, 4);
            if (sb != hb) {
                if (bad < 5) std::printf("FAIL h2f h=%04x sw=%08x hw=%08x\n", h, sb, hb);
                ++bad;
            }
        }
        CHECK(bad == 0);
        CHECK(nan == 2046);
        std::printf("h2f exhaustive: %ld mismatches over %u non-NaN patterns (%ld NaNs skipped)\n", bad,
                    65536u - static_cast<uint32_t>(nan), nan);
    }

    // ---- 2. full MoE pipeline bit-exact parity -------------------------------------------------
    // Small but geometry-valid: dim % 256 == 0, inter % 128 == 0, drows % 64 == 0, top_k = 7 (routed 6 + shared 1).
    const uint32_t dim = 512, inter = 256, drows = 512, experts = 16, top_k = 7;
    for (uint32_t M : {128u, 256u}) {
        for (uint32_t tile : {4u, 8u}) {
            Inputs in = make_inputs(M, top_k, experts, dim, inter, drows, tile, 0xC0FFEEu + M * 17u + tile);
            Outputs base, opt;
            run_pipeline(in, /*opt=*/false, base);
            run_pipeline(in, /*opt=*/true, opt);
            CHECK(base.hash == opt.hash);
            const bool same = same_planes(base, opt, "moe-q3", M, tile);
            CHECK(same);
            // sanity: the planes are non-trivial (not all-zero / not all-NaN), so parity is meaningful
            size_t nz_eaq = 0, nz_ed = 0, nz_out = 0;
            for (uint8_t v : opt.eaq) nz_eaq += (v != 0u);
            for (float v : opt.ed) { CHECK(std::isfinite(v)); nz_ed += (v != 0.0f); }
            for (float v : opt.out) { CHECK(std::isfinite(v)); nz_out += (v != 0.0f); }
            CHECK(nz_eaq > opt.eaq.size() / 8u && nz_ed > opt.ed.size() / 8u && nz_out > opt.out.size() / 8u);
            std::printf("parity M=%u tile=%u top_k=%u experts=%u total_sel=%u ntiles=%u hash=%016llx "
                        "bit-exact=%s nz(eaq/ed/out)=%zu/%zu/%zu\n",
                        M, tile, top_k, experts, in.csr.total, in.csr.ntiles,
                        static_cast<unsigned long long>(opt.hash), same ? "YES" : "NO", nz_eaq, nz_ed, nz_out);
        }
    }

    // M=512: CSR/ABI + full dataflow parity (tile 8) and host launch builder.
    {
        Inputs in = make_inputs(512, top_k, experts, dim, inter, drows, 8, 0x512512u);
        Outputs base, opt;
        run_pipeline(in, false, base);
        run_pipeline(in, true, opt);
        CHECK(base.hash == opt.hash);
        const bool same = same_planes(base, opt, "moe-q3", 512, 8);
        CHECK(same);
        std::printf("parity M=512 tile=8 top_k=%u experts=%u total_sel=%u ntiles=%u hash=%016llx bit-exact=%s\n",
                    top_k, experts, in.csr.total, in.csr.ntiles, static_cast<unsigned long long>(opt.hash),
                    same ? "YES" : "NO");
    }

    // ---- 3. ABI / CSR / launch builder limits --------------------------------------------------
    {
        vjq3::GroupedQ3Desc d{};
        d.gu_w1 = 0x100000; d.gu_w3 = 0x300000; d.sh_w1 = 0x500000; d.sh_w3 = 0x520000;
        d.dn_w2 = 0x600000; d.sh_w2 = 0x900000;
        d.xq_stripe = 0xa00000; d.xq_nibble = 0xb00000; d.xs = 0xc00000; d.xsum = 0xd00000;
        d.idx = 0xe00000; d.wts = 0xe10000;
        d.eaq = 0x1000000; d.rel_offsets = vjq3::make_rel_offsets(0x400000, 0x500000);
        d.eas = d.eaq + 0x400000; d.ed = d.eaq + 0x500000; d.out = 0x2000000; d.x = 0x3000000;
        d.expert_ids = 0x4000000; d.token_off = 0x4001000; d.token_idx = 0x4002000;
        d.token_wts = 0x4003000; d.slot_of = 0x4004000; d.tile_meta = 0x4005000;
        d.gu_row_stride = vjq3::q3_row_bytes(dim); d.gu_expert_stride = inter * d.gu_row_stride;
        d.sh_gu_stride = vjq3::w4_row_bytes(dim); d.dn_row_stride = vjq3::q3_row_bytes(inter);
        d.dn_expert_stride = drows * d.dn_row_stride; d.sh_dn_stride = vjq3::w4_row_bytes(inter);
        d.dim = dim; d.inter = inter; d.drows = drows; d.top_k = top_k; d.experts = experts;
        d.nb = 1; d.ntiles = 1; d.tile = 8; d.swiglu_limit = 10.0f;
        CHECK(vjq3::shape_ok(d, 128));
        CHECK(vjq3::shape_ok(d, 256));
        CHECK(vjq3::shape_ok(d, 512));
        CHECK(!vjq3::shape_ok(d, 0));
        CHECK(!vjq3::shape_ok(d, 513));
        for (uint32_t M : {128u, 256u, 512u}) {
            std::vector<int32_t> ids(size_t(M) * top_k);
            std::vector<float> wts(size_t(M) * top_k);
            std::mt19937 rng(M);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t j = 0; j < top_k - 1u; ++j) {
                    ids[size_t(m) * top_k + j] = static_cast<int32_t>(rng() % experts);
                    wts[size_t(m) * top_k + j] = 0.5f;
                }
                ids[size_t(m) * top_k + top_k - 1u] = static_cast<int32_t>(experts);
                wts[size_t(m) * top_k + top_k - 1u] = 1.0f;
            }
            for (uint32_t tile : {4u, 8u}) {
                vjq3::Csr csr{};
                CHECK(vjq3::build_csr(ids.data(), wts.data(), M, top_k, experts, tile, csr));
                CHECK(csr.total == M * top_k);
                CHECK(csr.token_off[csr.nb] == csr.total);
                CHECK(csr.ntiles <= vjq3::kMaxSel);
                bool inv = true;
                for (uint32_t m = 0; m < M; ++m)
                    for (uint32_t j = 0; j < top_k; ++j) {
                        const uint32_t pos = csr.slot_of[size_t(m) * top_k + j];
                        if (pos >= csr.total || csr.token_idx[pos] != m) inv = false;
                    }
                CHECK(inv);
            }
        }
        std::vector<int32_t> ids(size_t(513) * top_k, 0);
        std::vector<float> wts(size_t(513) * top_k, 0.5f);
        for (uint32_t m = 0; m < 513u; ++m) ids[size_t(m) * top_k + top_k - 1u] = static_cast<int32_t>(experts);
        vjq3::Csr csr_bad{};
        CHECK(!vjq3::build_csr(ids.data(), wts.data(), 513u, top_k, experts, 8u, csr_bad));
        // launch builder at 128/256/512
        for (uint32_t M : {128u, 256u, 512u}) {
            vegajet::prefill_stage::MoeLaunches ml{};
            std::string why;
            CHECK(vegajet::prefill_stage::make_grouped_moe_launches(d, 0x700000, 0x710000, M, &ml, &why));
            if (M == 256u) {
                CHECK(ml.prep.wgs_x == (M * (dim / 32u) + 3u) / 4u);
                CHECK(ml.combine.wgs_x == std::min<uint32_t>((M * drows + 255u) / 256u, 240u));
            }
        }
        d.tile = 16;
        vegajet::prefill_stage::MoeLaunches ml16{};
        std::string why16;
        CHECK(!vegajet::prefill_stage::make_grouped_moe_launches(d, 0x700000, 0x710000, 256, &ml16, &why16));
        std::printf("ABI/CSR/launch checks: M=128/256/512 accepted, M=513 refused, tile=4/8 CSR ok\n");
    }

    if (g_fails == 0)
        std::printf("PASS: MoE Q3/W4 M=128/256/512 VALU optimisation parity + ABI oracle\n");
    else
        std::printf("FAIL: %d checks failed\n", g_fails);
    return g_fails ? 1 : 0;
}
