// SPDX-License-Identifier: AGPL-3.0-only
// CPU oracle for the opt-in VJ_DS41_SHARED_COMBINE_FUSED=1 path.
//
// 1) Bit-exact math oracle (full dim=5120 x inter=768 geometry, M=1..12):
//    * baseline pack + project<true> + activate (vj_ds41_fitq_w4_pack + w4_gu_act)
//      versus the fused shared GU (LDS 48 B/block quantisation, weight reuse across
//      the token group, hoisted XOR-8 unpack, gate/up passes, SwiGLU + Q8).
//    * baseline vj_ds41_fitq_w4_combine versus the fused shared combine (padded LDS
//      activation staging, 3-block weight hoist across tokens, sum8 butterfly,
//      k7_combine7 order, FP16 finite check and sticky status bits).
//    Every output byte, float bit and status word is compared with memcmp.
// 2) Negative controls: weight/code corruption, invalid / inactive expert slots and
//    FP16 overflow must be observed and the sticky status semantics preserved.
// 3) AQL scheduling: interleave/relax/can_interleave for the 8-step fused sequence
//    (router, plain, folded) with fail-closed controls, plus the real
//    ds41_k7_batch_steps emitter for M=3 and M=12 (flag OFF stock vs flag ON).
#pragma STDC FP_CONTRACT OFF
#include "core/ds41_aql_moe.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/ds41_verify_pass.hpp"
#include "core/kfd_aql.hpp"
#include "core/vjpack_manifest.hpp"
#include "core/vm_engine.hpp"
#include "ops/kernels/vj_ds41_fitq_shared_fused_abi.hpp"
#include "ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
// The device source declares its own vjds41spec twins; keep them out of the host ABI.
#define vjds41spec test_device_spec
#include "ops/kernels/vj_ds41_k7_moe.hip"
#undef vjds41spec
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vegajet::ds41k7;
namespace fs = vjfitqshared;

static int g_checks = 0;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        ++g_checks;                                                                                                    \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);                                                  \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

template <class T> std::vector<uint8_t> arg_bytes(const T& a) {
    const auto* p = reinterpret_cast<const uint8_t*>(&a);
    return {p, p + sizeof a};
}
template <class T> T arg_get(const std::vector<uint8_t>& b) {
    T a{};
    CHECK(b.size() == sizeof a);
    std::memcpy(&a, b.data(), sizeof a);
    return a;
}

namespace oracle {

using U = uint32_t;
struct u4 { U x = 0, y = 0, z = 0, w = 0; };
constexpr U kDim = 5120, kInter = 768, kSlots = 7, kGroups = 24, kKBlocks = 160;
constexpr U kRowStride = 2880, kDownRowStride = 432;

inline float h2f(U h) { return k7_f16_to_f32(static_cast<uint16_t>(h & 0xFFFFu)); }
inline U f2h(float f) { return k7_f32_to_f16(f); }
inline U fbits(float v) { U u; std::memcpy(&u, &v, 4); return u; }
inline int sdot4(U a, U b, int acc) {
    for (U j = 0; j < 4u; ++j)
        acc += int(static_cast<int8_t>((a >> (8u * j)) & 0xFFu)) * int(static_cast<int8_t>((b >> (8u * j)) & 0xFFu));
    return acc;
}
inline float fmaf_exact(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
inline float u2f(U u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline u4 rd16(const std::vector<uint8_t>& b, uint64_t off) {
    u4 v;
    std::memcpy(&v, b.data() + off, 16);
    return v;
}
inline U rd16u(const std::vector<uint8_t>& b, uint64_t off) {
    uint16_t v;
    std::memcpy(&v, b.data() + off, 2);
    return v;
}
inline u4 rd16w(const U* p, U word) {
    u4 v;
    std::memcpy(&v, p + word, 16);
    return v;
}

inline float max32_seq(const std::array<float, 32>& in) {
    std::array<float, 32> v = in, n{};
    for (U off = 16u; off; off >>= 1) {
        for (U i = 0; i < 32u; ++i) n[i] = std::fmax(v[i], v[i ^ off]);
        v = n;
    }
    return v[0];
}
inline float sum8_seq(const std::array<float, 8>& in) {
    std::array<float, 8> v = in, n{};
    for (U off = 4u; off; off >>= 1) {
        for (U i = 0; i < 8u; ++i) n[i] = v[i] + v[i ^ off];
        v = n;
    }
    return v[0];
}
inline float sum32_seq(const std::array<float, 32>& in) {
    std::array<float, 32> v = in, n{};
    for (U off = 16u; off; off >>= 1) {
        for (U i = 0; i < 32u; ++i) n[i] = v[i] + v[i ^ off];
        v = n;
    }
    return v[0];
}
inline int sum32i_seq(const std::array<int, 32>& in) {
    std::array<int, 32> v = in, n{};
    for (U off = 16u; off; off >>= 1) {
        for (U i = 0; i < 32u; ++i) n[i] = v[i] + v[i ^ off];
        v = n;
    }
    return v[0];
}
// Baseline dot_q4_bias (vj_ds41_k7_moe.hip), exact 8-sdot4 order.
inline int dot_q4_bias_ref(const u4 w, const u4 xa, const u4 xb) {
    const U x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    const U x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
    int d = sdot4(x0 & 0x0F0F0F0Fu, xa.x, 0);
    d = sdot4((x0 >> 4) & 0x0F0F0F0Fu, xa.y, d);
    d = sdot4(x1 & 0x0F0F0F0Fu, xa.z, d);
    d = sdot4((x1 >> 4) & 0x0F0F0F0Fu, xa.w, d);
    d = sdot4(x2 & 0x0F0F0F0Fu, xb.x, d);
    d = sdot4((x2 >> 4) & 0x0F0F0F0Fu, xb.y, d);
    d = sdot4(x3 & 0x0F0F0F0Fu, xb.z, d);
    d = sdot4((x3 >> 4) & 0x0F0F0F0Fu, xb.w, d);
    return d;
}
struct Unpacked { U m0, m1, m2, m3, m4, m5, m6, m7; };
inline Unpacked unpack_w4(const u4 w) {
    const U x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    const U x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
    return {x0 & 0x0F0F0F0Fu, (x0 >> 4) & 0x0F0F0F0Fu, x1 & 0x0F0F0F0Fu, (x1 >> 4) & 0x0F0F0F0Fu,
            x2 & 0x0F0F0F0Fu, (x2 >> 4) & 0x0F0F0F0Fu, x3 & 0x0F0F0F0Fu, (x3 >> 4) & 0x0F0F0F0Fu};
}
inline int dot_q4_bias_hoist(const Unpacked& u, const u4 xa, const u4 xb) {
    int d = sdot4(u.m0, xa.x, 0);
    d = sdot4(u.m1, xa.y, d);
    d = sdot4(u.m2, xa.z, d);
    d = sdot4(u.m3, xa.w, d);
    d = sdot4(u.m4, xb.x, d);
    d = sdot4(u.m5, xb.y, d);
    d = sdot4(u.m6, xb.z, d);
    d = sdot4(u.m7, xb.w, d);
    return d;
}
inline bool finite_half(float v) { return vegajet::vmar::ar_finite_half(v); }
inline u4 load_weight(const std::vector<uint8_t>& img, uint64_t row_off, U i) {
    return rd16(img, row_off + 16u * i);
}
inline float load_scale(const std::vector<uint8_t>& img, uint64_t row_off, U scale_base, U i) {
    return h2f(rd16u(img, row_off + scale_base + 2u * i));
}

struct Buffers {
    std::vector<uint8_t> eaq, eas, easum;
};
inline Buffers alloc_out(U M, uint8_t fill = 0xA5) {
    Buffers b;
    b.eaq.assign(size_t(M) * kSlots * kInter, fill);
    b.eas.assign(size_t(M) * kSlots * kGroups * 4, fill);
    b.easum.assign(size_t(M) * kSlots * kGroups * 4, fill);
    return b;
}
inline void write_q8_block(Buffers& o, U dst, const std::array<float, 32>& x) {
    std::array<float, 32> av{};
    for (U l = 0; l < 32u; ++l) av[l] = std::fabs(x[l]);
    const float mx = max32_seq(av);
    const float inv = k7_q8_inv(mx);
    std::array<int, 32> q{};
    for (U l = 0; l < 32u; ++l) q[l] = k7_q8_round(x[l], inv);
    const int sum = sum32i_seq(q);
    for (U l = 0; l < 32u; ++l)
        o.eaq[size_t(dst) * 32 + k7_perm_nibble(l)] = static_cast<uint8_t>(static_cast<int8_t>(q[l]));
    const U sc = fbits(k7_q8_scale(mx)), sm = static_cast<U>(sum);
    std::memcpy(o.eas.data() + size_t(dst) * 4, &sc, 4);
    std::memcpy(o.easum.data() + size_t(dst) * 4, &sm, 4);
}

// ------------------------------------------------------------------------------------------------
// Baseline shared-expert chain: w4_pack -> project<true> (per token weight re-read) -> activate
// ------------------------------------------------------------------------------------------------
struct Packed {
    std::vector<uint8_t> codes;
    std::vector<U> meta;
};
inline Packed ref_pack(const std::vector<float>& x, U M) {
    Packed p;
    p.codes.assign(size_t(M) * kKBlocks * 32, 0);
    p.meta.assign(size_t(M) * kKBlocks * 2, 0);
    for (U m = 0; m < M; ++m)
        for (U i = 0; i < kKBlocks; ++i) {
            std::array<float, 32> v{}, av{};
            for (U l = 0; l < 32u; ++l) {
                v[l] = x[size_t(m) * kDim + i * 32 + l];
                av[l] = std::fabs(v[l]);
            }
            const float mx = max32_seq(av);
            const float inv = k7_q8_inv(mx);
            std::array<int, 32> q{};
            for (U l = 0; l < 32u; ++l) q[l] = k7_q8_round(v[l], inv);
            const int sum = sum32i_seq(q);
            const U blk = m * kKBlocks + i;
            for (U l = 0; l < 32u; ++l)
                p.codes[size_t(blk) * 32 + k7_perm_nibble(l)] = static_cast<uint8_t>(static_cast<int8_t>(q[l]));
            p.meta[size_t(blk) * 2] = fbits(k7_q8_scale(mx));
            p.meta[size_t(blk) * 2 + 1] = static_cast<U>(sum);
        }
    return p;
}
inline void ref_gu_act(const std::vector<uint8_t>& gate, const std::vector<uint8_t>& up, const Packed& pk,
                       U M, float limit, Buffers& o) {
    std::vector<float> G(size_t(M) * kInter), Uv(size_t(M) * kInter);
    for (U row = 0; row < kInter; ++row) {
        const uint64_t ro = uint64_t(row) * kRowStride;
        for (U m = 0; m < M; ++m) {
            std::array<float, 32> gl{}, ul{};
            for (U l = 0; l < 32u; ++l) {
                float g = 0.f, u = 0.f;
                for (U base = 0; base < kKBlocks; base += 32u) {
                    const U i = base + l, p = m * kKBlocks + i;
                    const u4 xa = rd16(pk.codes, size_t(p) * 32);
                    const u4 xb = rd16(pk.codes, size_t(p) * 32 + 16);
                    const float xs = u2f(pk.meta[size_t(p) * 2]);
                    const int sum = static_cast<int>(pk.meta[size_t(p) * 2 + 1]);
                    const int dg = dot_q4_bias_ref(load_weight(gate, ro, i), xa, xb);
                    const float gs = load_scale(gate, ro, 2560u, i);
                    const int du = dot_q4_bias_ref(load_weight(up, ro, i), xa, xb);
                    const float us = load_scale(up, ro, 2560u, i);
                    g = fmaf_exact(gs * xs, float(dg - 8 * sum), g);
                    u = fmaf_exact(us * xs, float(du - 8 * sum), u);
                }
                gl[l] = g;
                ul[l] = u;
            }
            G[size_t(m) * kInter + row] = sum32_seq(gl);
            Uv[size_t(m) * kInter + row] = sum32_seq(ul);
        }
    }
    for (U m = 0; m < M; ++m)
        for (U b = 0; b < kGroups; ++b) {
            std::array<float, 32> xs{};
            for (U l = 0; l < 32u; ++l)
                xs[l] = k7_swiglu(G[size_t(m) * kInter + b * 32 + l], Uv[size_t(m) * kInter + b * 32 + l], limit);
            write_q8_block(o, (kSlots * m + 6u) * kGroups + b, xs);
        }
}

// ------------------------------------------------------------------------------------------------
// Fused shared GU simulation: LDS 48 B/block pack, weight reuse across T tokens, gate/up passes
// ------------------------------------------------------------------------------------------------
template <U T>
inline void new_gu_fused(const std::vector<uint8_t>& gate, const std::vector<uint8_t>& up,
                         const std::vector<float>& x, U M, float limit, Buffers& o) {
    unsigned gy = 0;
    const U tpg = fs::gu_group(M, &gy);
    CHECK(tpg == T && gy >= 1u && gy <= 2u);
    for (U bW = 0; bW < kGroups; ++bW) {
        for (U gi = 0; gi < gy; ++gi) {
            const U first = gi * T;
            if (first >= M) continue;
            const U nt = (M - first < T) ? (M - first) : T;
            std::vector<U> act(static_cast<size_t>(T) * kKBlocks * 12, 0u);
            for (U blk = 0; blk < T * kKBlocks; ++blk) {
                const U t = blk / kKBlocks, b = blk - t * kKBlocks;
                const U tclamp = t < nt ? t : nt - 1u;
                const U tok = first + tclamp;
                std::array<float, 32> v{}, av{};
                for (U l = 0; l < 32u; ++l) {
                    v[l] = x[size_t(tok) * kDim + b * 32 + l];
                    av[l] = std::fabs(v[l]);
                }
                const float mx = max32_seq(av);
                const float inv = k7_q8_inv(mx);
                std::array<int, 32> q{};
                for (U l = 0; l < 32u; ++l) q[l] = k7_q8_round(v[l], inv);
                const int sum = sum32i_seq(q);
                U* dst = act.data() + size_t(blk) * 12;
                for (U l = 0; l < 32u; ++l)
                    reinterpret_cast<uint8_t*>(dst)[k7_perm_nibble(l)] =
                        static_cast<uint8_t>(static_cast<int8_t>(q[l]));
                dst[8] = fbits(k7_q8_scale(mx));
                dst[9] = static_cast<U>(sum);
            }
            std::vector<float> gtot(static_cast<size_t>(T) * 32, 0.f), utot(static_cast<size_t>(T) * 32, 0.f);
            const std::vector<uint8_t>* imgs[2] = {&gate, &up};
            for (U pass = 0; pass < 2u; ++pass) {
                const auto& img = *imgs[pass];
                for (U rl = 0; rl < 32u; ++rl) {
                    const U row = bW * 32u + rl;
                    const uint64_t ro = uint64_t(row) * kRowStride;
                    std::array<std::array<float, 32>, T> lane_acc{};
                    for (U l = 0; l < 32u; ++l) {
                        float acc[T];
                        for (U t = 0; t < T; ++t) acc[t] = 0.f;
                        for (U base = 0; base < kKBlocks; base += 32u) {
                            const U i = base + l;
                            const Unpacked uw = unpack_w4(load_weight(img, ro, i));
                            const float sc = load_scale(img, ro, 2560u, i);
                            for (U t = 0; t < T; ++t) {
                                const U* blk = act.data() + size_t(t * kKBlocks + i) * 12;
                                const u4 xa = rd16w(blk, 0);
                                const u4 xb = rd16w(blk, 4);
                                const float xs = u2f(blk[8]);
                                const int sum = static_cast<int>(blk[9]);
                                const int d = dot_q4_bias_hoist(uw, xa, xb);
                                acc[t] = fmaf_exact(sc * xs, float(d - 8 * sum), acc[t]);
                            }
                        }
                        for (U t = 0; t < T; ++t) lane_acc[t][l] = acc[t];
                    }
                    for (U t = 0; t < T; ++t) {
                        const float tot = sum32_seq(lane_acc[t]);
                        if (pass == 0) gtot[size_t(t) * 32 + rl] = tot;
                        else utot[size_t(t) * 32 + rl] = tot;
                    }
                }
            }
            for (U t = 0; t < nt; ++t) {
                const U m = first + t;
                std::array<float, 32> xs{};
                for (U l = 0; l < 32u; ++l)
                    xs[l] = k7_swiglu(gtot[size_t(t) * 32 + l], utot[size_t(t) * 32 + l], limit);
                write_q8_block(o, (kSlots * m + 6u) * kGroups + bW, xs);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Baseline combine: vj_ds41_fitq_w4_combine (128-thread WGs, 16 rows per WG, per-token weights)
// ------------------------------------------------------------------------------------------------
struct CombineIO {
    std::vector<uint8_t> sh_down;   // 5120 x 432 B W4
    std::vector<float> down_img;    // [M*6][5120]
    std::vector<int32_t> idx;       // [M*6]
    std::vector<float> w;           // [M*6]
    U experts = 224;
    U status = 0;
};
inline float shared_down_ref_row(const CombineIO& c, const Buffers& act, U m, U row) {
    const uint64_t ro = uint64_t(row) * kDownRowStride;
    std::array<float, 8> lane_acc{};
    for (U l = 0; l < 8u; ++l) {
        float acc = 0.f;
        for (U k = 0; k < 3u; ++k) {
            const U i = k * 8u + l;
            const U b = (kSlots * m + 6u) * kGroups + i;
            const u4 wv = rd16(c.sh_down, ro + 16u * i);
            const float sc = h2f(rd16u(c.sh_down, ro + 384u + 2u * i));
            const u4 xa = rd16(act.eaq, size_t(b) * 32);
            const u4 xb = rd16(act.eaq, size_t(b) * 32 + 16);
            float s;
            int sum;
            std::memcpy(&s, act.eas.data() + size_t(b) * 4, 4);
            std::memcpy(&sum, act.easum.data() + size_t(b) * 4, 4);
            acc = fmaf_exact(sc * s, float(dot_q4_bias_ref(wv, xa, xb) - 8 * sum), acc);
        }
        lane_acc[l] = acc;
    }
    return sum8_seq(lane_acc);
}
inline void ref_combine(CombineIO& c, const Buffers& act, U M, std::vector<float>& out) {
    const U npairs = 6u * M;
    std::vector<float> weights(npairs);
    for (U t = 0; t < npairs; ++t) {
        const int id = c.idx[t];
        const float r = c.w[t];
        const bool live = k7_slot_active(id, r);
        if (live && unsigned(id) >= c.experts) c.status |= 1u;
        weights[t] = live && unsigned(id) < c.experts ? r : 0.f;
    }
    out.assign(size_t(M) * kDim, 0.f);
    for (U m = 0; m < M; ++m) {
        for (U row = 0; row < kDim; ++row) {
            const float sh = shared_down_ref_row(c, act, m, row);
            float p[6];
            for (U j = 0; j < 6u; ++j) {
                const float rw = weights[m * 6u + j];
                const float y = c.down_img[(size_t(m) * 6u + j) * kDim + row];
                p[j] = rw ? y * rw : 0.f;
            }
            const float sum = k7_combine7(p[0], p[1], p[2], p[3], p[4], p[5], sh);
            if (!finite_half(sum)) c.status |= 2u;
            out[size_t(m) * kDim + row] = sum;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Fused shared combine simulation: 256-thread WGs, 32 rows, LDS activation + 3-block weight hoist
// ------------------------------------------------------------------------------------------------
template <U MAXM>
inline void new_shared_combine(CombineIO& c, const Buffers& act_in, U M, std::vector<float>& out) {
    CHECK(M >= 1u && M <= MAXM);
    out.assign(size_t(M) * kDim, 0.f);
    std::vector<float> weights(72, 0.f);
    for (U t = 0; t < 6u * M; ++t) {
        const int id = c.idx[t];
        const float r = c.w[t];
        const bool live = k7_slot_active(id, r);
        if (live && unsigned(id) >= c.experts) c.status |= 1u;
        weights[t] = live && unsigned(id) < c.experts ? r : 0.f;
    }
    for (U wg = 0; wg < kDim / 32u; ++wg) {
        std::vector<U> act(size_t(M) * kGroups * 12, 0u);
        for (U m = 0; m < M; ++m)
            for (U i = 0; i < kGroups; ++i) {
                U* dst = act.data() + size_t(m * kGroups + i) * 12;
                const U b = (kSlots * m + 6u) * kGroups + i;
                for (U j = 0; j < 8u; ++j)
                    std::memcpy(dst + j, act_in.eaq.data() + size_t(b) * 32 + j * 4, 4);
                std::memcpy(dst + 8, act_in.eas.data() + size_t(b) * 4, 4);
                std::memcpy(dst + 9, act_in.easum.data() + size_t(b) * 4, 4);
            }
        std::vector<float> shared_out(size_t(M) * 32, 0.f);
        for (U rl = 0; rl < 32u; ++rl) {
            const U row = wg * 32u + rl;
            const uint64_t ro = uint64_t(row) * kDownRowStride;
            std::array<std::array<float, 8>, MAXM> acc{};
            for (U l = 0; l < 8u; ++l) {
                for (U k = 0; k < 3u; ++k) {
                    const U i = l + 8u * k;
                    const Unpacked uw = unpack_w4(rd16(c.sh_down, ro + 16u * i));
                    const float sc = h2f(rd16u(c.sh_down, ro + 384u + 2u * i));
                    for (U t = 0; t < MAXM; ++t) {
                        if (t >= M) break;
                        const U* blk = act.data() + size_t(t * kGroups + i) * 12;
                        const u4 xa = rd16w(blk, 0), xb = rd16w(blk, 4);
                        const float xs = u2f(blk[8]);
                        const int sum = static_cast<int>(blk[9]);
                        acc[t][l] = fmaf_exact(sc * xs, float(dot_q4_bias_hoist(uw, xa, xb) - 8 * sum), acc[t][l]);
                    }
                }
            }
            for (U t = 0; t < M; ++t) shared_out[size_t(t) * 32 + rl] = sum8_seq(acc[t]);
        }
        // Combine phase: all (m, row-in-block) indices (tid strided by 256 in the kernel).
        for (U blk = 0; blk < M * 32u; ++blk) {
            const U m = blk >> 5, rl = blk & 31u, gr = wg * 32u + rl;
            float p[6];
            for (U j = 0; j < 6u; ++j) {
                const float y = c.down_img[(size_t(m) * 6u + j) * kDim + gr];
                const float rw = weights[m * 6u + j];
                p[j] = rw ? y * rw : 0.f;
            }
            const float sum = k7_combine7(p[0], p[1], p[2], p[3], p[4], p[5], shared_out[size_t(m) * 32 + rl]);
            if (!finite_half(sum)) c.status |= 2u;
            out[size_t(m) * kDim + gr] = sum;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Random fixtures
// ------------------------------------------------------------------------------------------------
inline std::vector<float> make_x(std::mt19937& rng, U M) {
    std::uniform_real_distribution<float> d(-2.5f, 2.5f);
    std::vector<float> x(size_t(M) * kDim);
    for (size_t i = 0; i < x.size(); ++i) x[i] = d(rng);
    // Deliberate all-zero blocks (k7_q8_inv(0) == 0, scale 0) and near-zero blocks.
    for (U m = 0; m < M; ++m) {
        const U blk = (m * 37u + 11u) % kKBlocks;
        for (U l = 0; l < 32u; ++l) x[size_t(m) * kDim + blk * 32 + l] = 0.f;
    }
    return x;
}
inline std::vector<uint8_t> make_w4_image(std::mt19937& rng, U rows, U code_bytes, U scale_bytes, U stride) {
    std::vector<uint8_t> img(size_t(rows) * stride);
    for (U r = 0; r < rows; ++r) {
        uint8_t* row = img.data() + size_t(r) * stride;
        for (U i = 0; i < code_bytes; ++i) row[i] = static_cast<uint8_t>(rng());
        for (U i = 0; i < scale_bytes / 2u; ++i) {
            // Finite positive FP16 scales 0.03125 .. 2.0 (exercises SwiGLU clamps without NaNs).
            const uint16_t h = static_cast<uint16_t>(k7_f32_to_f16(0.03125f * float(1u + (rng() % 64u))));
            std::memcpy(row + code_bytes + 2u * i, &h, 2);
        }
    }
    return img;
}

template <U T>
inline void run_new_gu(const std::vector<uint8_t>& g, const std::vector<uint8_t>& u, const std::vector<float>& x,
                       U M, float limit, Buffers& o) {
    new_gu_fused<T>(g, u, x, M, limit, o);
}

inline void run_new_gu_any(const std::vector<uint8_t>& g, const std::vector<uint8_t>& u, const std::vector<float>& x,
                           U M, float limit, Buffers& o) {
    switch (fs::gu_group(M, nullptr)) {
        case 1: run_new_gu<1>(g, u, x, M, limit, o); break;
        case 2: run_new_gu<2>(g, u, x, M, limit, o); break;
        case 3: run_new_gu<3>(g, u, x, M, limit, o); break;
        case 4: run_new_gu<4>(g, u, x, M, limit, o); break;
        case 5: run_new_gu<5>(g, u, x, M, limit, o); break;
        case 6: run_new_gu<6>(g, u, x, M, limit, o); break;
        default: CHECK(false);
    }
}

}  // namespace oracle

// ------------------------------------------------------------------------------------------------
// Test 1/2: bit-exact math oracle + negative controls
// ------------------------------------------------------------------------------------------------
static void math_oracle() {
    using namespace oracle;
    std::printf("[oracle] full-geometry shared GU + combine bit-exact suite\n");
    for (U M : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 9u, 12u}) {
        std::mt19937 rng(0x5A17u + 97u * M);
        const float limit = 10.f;
        auto gate = make_w4_image(rng, kInter, 2560u, 320u, kRowStride);
        auto up = make_w4_image(rng, kInter, 2560u, 320u, kRowStride);
        auto x = make_x(rng, M);
        const Packed pk = ref_pack(x, M);
        Buffers ref = alloc_out(M), got = alloc_out(M);
        ref_gu_act(gate, up, pk, M, limit, ref);
        run_new_gu_any(gate, up, x, M, limit, got);
        CHECK(ref.eaq == got.eaq);
        CHECK(ref.eas == got.eas);
        CHECK(ref.easum == got.easum);
        // Non-vacuous: the shared activation must actually be populated.
        bool nonzero = false;
        for (size_t i = 0; i < ref.eaq.size(); ++i)
            if (ref.eaq[i] != 0xA5 && ref.eaq[i] != 0) nonzero = true;
        CHECK(nonzero);

        // Combine: both MAXM variants consume the same activation frame.
        CombineIO ci{};
        ci.sh_down = make_w4_image(rng, kDim, 384u, 48u, kDownRowStride);
        ci.down_img.resize(size_t(M) * 6u * kDim);
        std::uniform_real_distribution<float> fd(-4.f, 4.f);
        for (auto& v : ci.down_img) v = fd(rng);
        ci.idx.resize(size_t(M) * 6u);
        ci.w.resize(size_t(M) * 6u);
        for (U t = 0; t < 6u * M; ++t) {
            ci.idx[t] = int32_t(rng() % 224u);
            ci.w[t] = (rng() % 7u == 0u) ? 0.f : 0.125f * float(1u + (rng() % 16u));
        }
        CombineIO cref = ci, cgot = ci;
        std::vector<float> oref, ogot;
        ref_combine(cref, ref, M, oref);
        if (M <= 6u) new_shared_combine<6>(cgot, ref, M, ogot);
        else new_shared_combine<12>(cgot, ref, M, ogot);
        CHECK(cref.status == cgot.status);
        CHECK(oref.size() == ogot.size());
        CHECK(!std::memcmp(oref.data(), ogot.data(), oref.size() * sizeof(float)));
        std::printf("  M=%2u group(T=%u,g=%u): GU %zu B + combine %zu floats + status=%u bit-exact\n", M,
                    fs::gu_group(M, nullptr), M <= 6u ? 1u : 2u, ref.eaq.size(), oref.size(), cgot.status);
    }

    // ---- Negative controls ----
    {
        const U M = 7; // exercises T=4 with a duplicated padded slot
        std::mt19937 rng(0xBEEFu);
        const float limit = 10.f;
        auto gate = make_w4_image(rng, kInter, 2560u, 320u, kRowStride);
        auto up = make_w4_image(rng, kInter, 2560u, 320u, kRowStride);
        auto x = make_x(rng, M);
        Buffers ref = alloc_out(M), got = alloc_out(M), corrupt = alloc_out(M);
        ref_gu_act(gate, up, ref_pack(x, M), M, limit, ref);
        // Every corrupted weight image must still be reproduced bit-exactly by both
        // implementations, and the family of corruptions must move the output (the
        // oracle is not vacuous). A single nibble is inside the Q8 rounding bin; full
        // row replacement and scale perturbations cross it deterministically.
        bool moved = false;
        for (unsigned variant = 0; variant < 5u; ++variant) {
            auto bad_gate = gate;
            if (variant == 0u) {
                bad_gate[size_t(13u) * kRowStride + 16u * 5u + 3u] ^= 0x40u;
            } else if (variant == 1u) {
                for (U i = 0; i < kRowStride; ++i)
                    bad_gate[size_t(13u) * kRowStride + i] = gate[size_t(14u) * kRowStride + i];
            } else if (variant == 2u) {
                for (U i = 0; i < 2560u; ++i) bad_gate[size_t(13u) * kRowStride + i] ^= 0xFFu;
            } else if (variant == 3u) {
                std::memset(bad_gate.data() + size_t(13u) * kRowStride, 0, kRowStride);
            } else {
                const uint16_t huge = static_cast<uint16_t>(k7_f32_to_f16(4096.f));
                for (U i = 0; i < 160u; ++i)
                    std::memcpy(bad_gate.data() + size_t(13u) * kRowStride + 2560u + 2u * i, &huge, 2);
            }
            run_new_gu_any(bad_gate, up, x, M, limit, corrupt);
            Buffers ref_bad = alloc_out(M);
            ref_gu_act(bad_gate, up, ref_pack(x, M), M, limit, ref_bad);
            CHECK(corrupt.eaq == ref_bad.eaq && corrupt.eas == ref_bad.eas && corrupt.easum == ref_bad.easum);
            moved |= (corrupt.eaq != ref.eaq || corrupt.eas != ref.eas || corrupt.easum != ref.easum);
        }
        CHECK(moved);
        // Corruption of the activation input is observed too.
        auto bad_x = x;
        bad_x[3u * kDim + 17u] += 1.5f;
        run_new_gu_any(gate, up, bad_x, M, limit, got);
        CHECK(got.eaq != ref.eaq);

        // Combine negative controls: inactive (-1), invalid (>= experts), FP16 overflow.
        CombineIO ci{};
        ci.sh_down = make_w4_image(rng, kDim, 384u, 48u, kDownRowStride);
        ci.down_img.resize(size_t(M) * 6u * kDim);
        std::uniform_real_distribution<float> fd(-4.f, 4.f);
        for (auto& v : ci.down_img) v = fd(rng);
        ci.idx.resize(size_t(M) * 6u);
        ci.w.resize(size_t(M) * 6u);
        for (U t = 0; t < 6u * M; ++t) {
            ci.idx[t] = int32_t(rng() % 224u);
            ci.w[t] = 0.25f * float(1u + (rng() % 8u));
        }
        ci.idx[0] = -1;      // inactive tail: masked to weight 0, NO status bit
        ci.w[0] = 1.75f;
        ci.idx[1] = 500;     // out-of-range id with live weight: status bit 0
        ci.w[1] = 0.5f;
        CombineIO cref = ci, cgot = ci;
        std::vector<float> oref, ogot;
        ref_combine(cref, ref, M, oref);
        new_shared_combine<12>(cgot, ref, M, ogot);
        CHECK(cref.status == 1u && cgot.status == 1u);
        CHECK(oref == ogot);
        // FP16 wire overflow -> sticky bit 1 (2u).
        CombineIO ov = ci, ov2 = ci;
        ov.down_img[5u * kDim + 7u] = 1e6f;
        ov.idx[1] = 3; // clear the invalid-id bit so the overflow bit is isolated
        ov.w[1] = 1.f;
        ov.w[5] = 2.f; // slot 5 * 1e6 overflows the FP16 wire
        ov2 = ov;
        ref_combine(ov, ref, M, oref);
        new_shared_combine<12>(ov2, ref, M, ogot);
        CHECK(ov.status == 2u && ov2.status == 2u && oref == ogot);
        auto bad_sh = ci.sh_down;
        bad_sh[size_t(5u) * kDownRowStride + 16u * 2u + 1u] ^= 0x10u;
        CombineIO x1 = ci, x2 = ci;
        x1.sh_down = bad_sh;
        x2.sh_down = bad_sh;
        ref_combine(x1, ref, M, oref);
        new_shared_combine<12>(x2, ref, M, ogot);
        CHECK(oref == ogot && x1.status == x2.status);
    }
    std::printf("  negative controls: weight/input corruption, inactive/invalid ids and FP16 overflow observed\n");
}

// ------------------------------------------------------------------------------------------------
// Test 3: AQL relax / interleave / can_interleave for the 8-step fused sequence
// ------------------------------------------------------------------------------------------------
namespace aqltest {
using namespace vegajet;
using namespace vegajet::kfd;

struct FakeKernels {
    LoadedKernel k[14]{};
    const char* names[14] = {"vj_ds41_verify_router_onepass_m12", "vj_ds41_fitq_groups",
                             "vj_ds41_fitq_act_bridge", "vj_ds41_fitq_t3_gu_m",
                             "vj_ds41_fitq_gu_bridge_m", "vj_ds41_fitq_down_h128_m",
                             "vj_ds41_fitq_shared_gu_fused_t6", "vj_ds41_fitq_shared_combine_m12",
                             "vj_verify_ar_v6_m12", "vj_kfd_stamp_realtime",
                             "vj_ds41_fitq_shared_gu_fused_t4", "vj_ds41_fitq_shared_combine_m6",
                             "vj_ds41_fitq_w4_pack", "vj_ds41_fitq_w4_gu_act"};
    FakeKernels() {
        for (unsigned i = 0; i < 14; ++i) k[i].name = names[i];
    }
};

static constexpr const char* kSel = "vj_ds41_verify_router_onepass_m12";
static constexpr const char* kGrp = "vj_ds41_fitq_groups";
static constexpr const char* kAct = "vj_ds41_fitq_act_bridge";
static constexpr const char* kGu = "vj_ds41_fitq_t3_gu_m";
static constexpr const char* kBr = "vj_ds41_fitq_gu_bridge_m";
static constexpr const char* kDn = "vj_ds41_fitq_down_h128_m";
static constexpr const char* kSgu = "vj_ds41_fitq_shared_gu_fused_t6";
static constexpr const char* kCu = "vj_ds41_fitq_shared_combine_m12";
static constexpr const char* kAr = "vj_verify_ar_v6_m12";

static void build(FakeKernels& fk, std::vector<AqlPrebakedDispatch>& d, const std::vector<const char*>& seq,
                  const std::vector<uint32_t>& bytes) {
    d.assign(seq.size(), AqlPrebakedDispatch{});
    for (size_t i = 0; i < seq.size(); ++i) {
        d[i].kernel = nullptr;
        for (unsigned j = 0; j < 14; ++j)
            if (std::strcmp(fk.names[j], seq[i]) == 0) d[i].kernel = &fk.k[j];
        CHECK(d[i].kernel != nullptr);
        d[i].kernarg_bytes = bytes[i];
        d[i].system_collective = (i + 1 == seq.size()); // AR only
        d[i].barrier = 1;
    }
}

static void run() {
    using namespace vegajet::ds41moe;
    FakeKernels fk;
    const std::vector<const char*> ks_plain = {kGrp, kAct, kGu, kBr, kDn, kSgu, kCu, kAr};
    const std::vector<uint32_t> bytes = {24, 32, 88, 40, 72, 72, 256, 0};

    // ---- router, non-folded: [S] A G T Su B D Cu AR ----
    {
        std::vector<const char*> seq = {kSel};
        seq.insert(seq.end(), ks_plain.begin(), ks_plain.end());
        std::vector<uint32_t> bb = {112};
        bb.insert(bb.end(), bytes.begin(), bytes.end());
        std::vector<AqlPrebakedDispatch> d;
        build(fk, d, seq, bb);
        auto base = prebaked_dispatch_headers(d.data(), d.size(), true);
        auto h = base;
        relax(d.data(), h);
        CHECK(h == base); // pre-interleave order never matches
        std::vector<AqlPrebakedDispatch> di(d.begin() + 1, d.end());
        interleave(di.data(), /*router=*/true, /*folded=*/false, /*shared_fused=*/true);
        CHECK(di[0].kernel->name == kAct && di[1].kernel->name == kGrp);
        CHECK(di[2].kernel->name == kGu && di[3].kernel->name == kSgu);
        CHECK(di[4].kernel->name == kBr && di[5].kernel->name == kDn);
        CHECK(di[6].kernel->name == kCu && di[7].kernel->name == kAr);
        std::vector<const char*> iseq = {kSel};
        iseq.insert(iseq.end(), {kAct, kGrp, kGu, kSgu, kBr, kDn, kCu, kAr});
        std::vector<uint32_t> ibb = {112, 32, 24, 88, 72, 40, 72, 256, 0};
        build(fk, di, iseq, ibb);
        base = prebaked_dispatch_headers(di.data(), di.size(), true);
        h = base;
        relax(di.data(), h);
        for (size_t i = 0; i < di.size(); ++i) {
            const uint16_t want = (i == 1 || i == 4) ? uint16_t(base[i] ^ 256u) : base[i];
            CHECK(h[i] == want); // only act (idx1) and fused shared GU (idx4) drop bit 8
        }
        // Fail-closed: corrupted barrier bit / renamed stage / truncated run.
        auto bad = di;
        bad[1].barrier = 0;
        auto t = prebaked_dispatch_headers(bad.data(), bad.size(), true), saved = t;
        relax(bad.data(), t);
        CHECK(t == saved);
        bad = di;
        bad[4].kernel = &fk.k[12]; // w4_pack is not a fused shared GU symbol
        t = prebaked_dispatch_headers(bad.data(), bad.size(), true), saved = t;
        relax(bad.data(), t);
        CHECK(t == saved);
        for (size_t n = 1; n < di.size(); ++n) {
            auto tt = prebaked_dispatch_headers(di.data(), n, true), ss = tt;
            relax(di.data(), tt);
            CHECK(tt == ss);
        }
    }
    // ---- plain (no router): G A T Su B D Cu AR ----
    {
        std::vector<AqlPrebakedDispatch> d;
        build(fk, d, ks_plain, bytes);
        interleave(d.data(), /*router=*/false, /*folded=*/false, /*shared_fused=*/true);
        CHECK(d[0].kernel->name == kGrp && d[1].kernel->name == kAct);
        CHECK(d[2].kernel->name == kGu && d[3].kernel->name == kSgu);
        auto base = prebaked_dispatch_headers(d.data(), d.size(), true), h = base;
        relax(d.data(), h);
        for (size_t i = 0; i < d.size(); ++i) {
            const uint16_t want = (i == 1 || i == 3) ? uint16_t(base[i] ^ 256u) : base[i];
            CHECK(h[i] == want);
        }
    }
    // ---- folded: S A T Su B D Cu AR (WideArgs carries groups_out) ----
    {
        vjds41verifyonepass::WideArgs w{};
        w.groups_out = 0x12345678ull;
        w.reserved = 0;
        w.route.ids = 0x33445566ull;
        w.route.M = 12;
        w.route.n_experts = 224;
        w.route.dim = 5120;
        w.route.logits_stride = 224;
        w.route.slot_stride = 6;
        w.route.pad = 2;
        std::vector<const char*> seq = {kSel, kAct, kGu, kBr, kDn, kSgu, kCu, kAr};
        std::vector<uint32_t> bb = {112, 32, 88, 40, 72, 72, 256, 0};
        std::vector<AqlPrebakedDispatch> d;
        build(fk, d, seq, bb);
        d[0].kernargs = &w;
        // Pre-fold order is [A T B D Su Cu AR] (groups erased); interleave(folded) -> [A T Su B D Cu AR].
        std::vector<AqlPrebakedDispatch> di(d.begin() + 1, d.end());
        interleave(di.data(), /*router=*/true, /*folded=*/true, /*shared_fused=*/true);
        CHECK(di[0].kernel->name == kAct && di[1].kernel->name == kGu);
        CHECK(di[2].kernel->name == kSgu && di[3].kernel->name == kBr);
        std::vector<const char*> iseq = {kSel, kAct, kGu, kSgu, kBr, kDn, kCu, kAr};
        std::vector<uint32_t> ibb = {112, 32, 88, 72, 40, 72, 256, 0};
        build(fk, d, iseq, ibb);
        d[0].kernargs = &w;
        auto base = prebaked_dispatch_headers(d.data(), d.size(), true), h = base;
        relax(d.data(), h);
        for (size_t i = 0; i < d.size(); ++i) {
            const uint16_t want = (i == 1 || i == 3) ? uint16_t(base[i] ^ 256u) : base[i];
            CHECK(h[i] == want);
        }
        // Without published routes the folded run must stay fenced.
        vjds41verifyonepass::WideArgs badw = w;
        badw.groups_out = 0;
        d[0].kernargs = &badw;
        h = base;
        relax(d.data(), h);
        CHECK(h == base);
        d[0].kernargs = &w;
    }

    // ---- can_interleave with the fused GuFusedArgs step and the legacy W4Gu step ----
    {
        constexpr unsigned m = 12;
        const uint64_t scratch = 0x100000000ull, bytes = 0x2000000ull; // 32 MiB
        const uint64_t table_offset = 12ull * (2*6*5120*4 + 3*6*768*4 + 5136 + 6*784);
        const uint64_t ids = 0x600000000ull, groups = scratch + table_offset;
        const uint64_t ax = 0x2000000000ull, eaq = 0x2100000000ull, eas = 0x2200000000ull, easum = 0x2300000000ull;
        std::unordered_map<std::string, uint64_t> km;
        uint64_t ko = 100;
        for (const char* s : {kGrp, kGu, kBr, kDn, kAct}) km[s] = ko++;
        km[kSgu] = 77;
        km[vjfitqshared::kCombineM12] = 88;
        auto mk_steps = [&](bool fused) {
            std::vector<vmling::VerifyStep> v(8);
            fitq_verify::Prep prep{ids, groups, m, 224};
            v[0].kernel_object = km[kGrp];
            v[0].args = arg_bytes(prep);
            if (fused) {
                vjfitqshared::GuFusedArgs sf{0x3400000000ull, 0x3500000000ull, ax, eaq, eas, easum, m, 6, 5120, 768, 10.f, 0};
                v[5].kernel_object = 77;
                v[5].args = arg_bytes(sf);
            } else {
                fitq_verify::W4Gu sg{0x3400000000ull, 0x3500000000ull, ax, scratch + 12ull * 6u * 5120u * 4u,
                                     eaq, eas, easum, m, 10.f};
                v[5].kernel_object = km[kGrp];
                v[5].args = arg_bytes(sg);
            }
            return v;
        };
        auto ks = mk_steps(true);
        bool pair = true;
        CHECK(can_interleave(ks.data(), static_cast<const vegajet::vmengine::BatchDispatch*>(nullptr), km, 0, m,
                             table_offset, bytes, pair));
        CHECK(!pair);
        // Legacy sequence shape must stay accepted (safe_values path).
        auto ksg = mk_steps(false);
        CHECK(can_interleave(ksg.data(), static_cast<const vegajet::vmengine::BatchDispatch*>(nullptr), km, 0, m,
                             table_offset, bytes, pair));
        // Negative controls: overlap scratch, bad group, dim and unbound kernel object.
        auto bad = mk_steps(true);
        {
            auto a = arg_get<vjfitqshared::GuFusedArgs>(bad[5].args);
            a.eaq = scratch + 0x1000; // alias rank scratch
            bad[5].args = arg_bytes(a);
            CHECK(!can_interleave(bad.data(), static_cast<const vegajet::vmengine::BatchDispatch*>(nullptr), km, 0, m,
                                  table_offset, bytes, pair));
        }
        bad = mk_steps(true);
        {
            auto a = arg_get<vjfitqshared::GuFusedArgs>(bad[5].args);
            a.group = 0;
            bad[5].args = arg_bytes(a);
            CHECK(!can_interleave(bad.data(), static_cast<const vegajet::vmengine::BatchDispatch*>(nullptr), km, 0, m,
                                  table_offset, bytes, pair));
        }
        bad = mk_steps(true);
        {
            auto a = arg_get<vjfitqshared::GuFusedArgs>(bad[5].args);
            a.dim = 4096;
            bad[5].args = arg_bytes(a);
            CHECK(!can_interleave(bad.data(), static_cast<const vegajet::vmengine::BatchDispatch*>(nullptr), km, 0, m,
                                  table_offset, bytes, pair));
        }
        bad = mk_steps(true);
        bad[5].kernel_object = 999; // not one of the six bound fused GU symbols
        CHECK(!can_interleave(bad.data(), static_cast<const vegajet::vmengine::BatchDispatch*>(nullptr), km, 0, m,
                              table_offset, bytes, pair));
        // Router pairing: previous packet is the wide router dispatch.
        vjds41verifyonepass::WideArgs w{};
        w.groups_out = 0;
        w.reserved = 0;
        w.route.x = ax;
        w.route.logits = 0x3000000000ull;
        w.route.ids = ids;
        w.route.weights = 0x3100000000ull;
        w.route.count = 0x3200000000ull;
        w.route.k_eff = 0;
        w.route.M = m;
        w.route.n_experts = 224;
        w.route.dim = 5120;
        w.route.logits_stride = 224;
        w.route.slot_stride = 6;
        w.route.pad = 2;
        vegajet::vmengine::BatchDispatch prev{};
        prev.kernel_object = 55;
        prev.kernarg_bytes = sizeof w;
        std::memcpy(prev.kernarg, &w, sizeof w);
        prev.barrier = true;
        prev.system_collective = 0;
        km["vj_ds41_verify_router_onepass"] = 55;
        auto ksf = mk_steps(true);
        CHECK(can_interleave(ksf.data(), &prev, km, 55, m, table_offset, bytes, pair));
        CHECK(pair);
        // Router whose x mismatches the GU activation must not pair.
        w.route.x = ax + 4;
        std::memcpy(prev.kernarg, &w, sizeof w);
        CHECK(can_interleave(ksf.data(), &prev, km, 55, m, table_offset, bytes, pair));
        CHECK(!pair);
    }
}
}  // namespace aqltest

// ------------------------------------------------------------------------------------------------
// Test 4: real ds41_k7_batch_steps emitter (flag OFF stock vs flag ON fused)
// ------------------------------------------------------------------------------------------------
namespace emittertest {
using namespace vegajet;
namespace ve = vegajet::vmengine;
using U = uint32_t;
using V = uint64_t;
namespace mf = vegajet::vjpack::manifest;

static std::vector<ve::RankState> make_ranks(vmplan::TokenPlan& plan, V& status_va) {
    constexpr V b = 0x10000000;
    plan.launches.resize(4);
    for (auto& l : plan.launches) {
        l.layer = 0;
        l.attrs["fitq_format"] = mf::VJ_FMT_FITQ_T3;
        l.attrs["fitq_signed"] = 1;
    }
    plan.launches[2].attrs["fitq_down_h128"] = 1;
    std::vector<ve::RankState> ranks(3);
    status_va = 0x40000000ull + offsetof(ve::IoBlock, status);
    for (U r = 0; r < 3; ++r) {
        auto& s = ranks[r];
        s.rx = 0x30000000 + r * 0x1000000;
        s.rx_bytes = 0x400000;
        s.flag = s.rx + 0x300000;
        s.ds41_verify_boundary_rx = s.rx + 0x400000;
    }
    for (U r = 0; r < 3; ++r) {
        auto& s = ranks[r];
        s.io = 0x40000000;
        s.batch_M = 12;
        s.batch_values = 0x50000000;
        s.ds41_verify_v3_scratch = 0x60000000;
        s.ds41_verify_v3_scratch_bytes = 64ull << 20;
        s.standalone.resize(4);
        s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>(4);
        s.ds41_verify_layout.launches.resize(4);
        for (U i = 0; i < 4; ++i) s.standalone[i].launch = i;
        const auto val = [&](V i, V size) {
            V va = i * 0x20000;
            for (auto& l : s.ds41_verify_layout.launches) l.push_back({va, size, va});
            return va;
        };
        vjds41spec::K7GuFusedArgs gf{};
        vjds41spec::K7DownArgs da{};
        gf.dim = 5120;
        da.inter = gf.inter = 768;
        gf.q3_stride = 160 * 14;
        da.q3_stride = 24 * 14;
        gf.w4_stride = 2880;
        da.w4_stride = 432;
        da.status = gf.status = status_va;
        da.experts = gf.experts = 224;
        gf.swiglu_limit = 10.f;
        gf.gate_img = 1ull << 32;
        gf.up_img = 2ull << 32;
        gf.sh_gate_img = 4ull << 32;
        gf.sh_up_img = 5ull << 32;
        da.sh_down_img = 6ull << 32;
        da.down_img = b;
        gf.expert_stride = mf::fitq_t3_bytes(768, 5120);
        da.expert_stride = mf::fitq_t3_bytes(5120, 768);
        gf.x = val(1, 20480);
        gf.idx = da.idx = val(2, 24);
        gf.eaq = da.eaq = val(3, 5376);
        gf.eas = da.eas = val(4, 672);
        gf.easum = da.easum = val(5, 672);
        da.w = val(6, 24);
        da.ar.out = val(7, 20480);
        da.hc = val(8, 81920);
        da.post = val(9, 16);
        da.comb = val(10, 64);
        da.ar.me = r;
        da.ar.n = 3;
        da.ar.rx = s.rx;
        da.ar.flag = s.flag;
        for (U i = 0; i < 3; ++i) {
            da.ar.peer_rx[i] = ranks[i].rx;
            da.ar.peer_flag[i] = ranks[i].flag;
        }
        fitq_hdr::RoutedArgs buf{};
        buf.gemv = fitq_hdr::GemvArgs{0x70000000ull, 0x70000020ull, 0x70000040ull, da.down_img, 0x70000080ull, 5120,
                                      768, 1.0f, fitq_hdr::abi_v1};
        buf.ids = gf.idx;
        buf.stride = da.expert_stride;
        buf.experts = 224;
        auto& args = *s.standalone_args;
        args[1] = arg_bytes(buf);
        args[2] = arg_bytes(gf);
        args[3] = arg_bytes(da);
        s.standalone[1].symbol = "vj_ds41_fitq_down_h128";
        s.standalone[2].symbol = "vj_ds41_fitq_t3_gu_m";
        s.standalone[3].symbol = "vj_ds41_fitq_w4_combine";
        V ko = 1;
        for (const char* sym : {"vj_ds41_fitq_groups", "vj_ds41_fitq_act_bridge", "vj_ds41_fitq_t3_gu_m",
                                "vj_ds41_fitq_gu_bridge_m", "vj_ds41_fitq_down_h128_m", "vj_ds41_fitq_w4_pack",
                                "vj_ds41_fitq_w4_gu", "vj_ds41_fitq_w4_act", "vj_ds41_fitq_w4_gu_act",
                                "vj_ds41_fitq_w4_combine"})
            s.ds41_verify_k[sym] = ko++;
        s.ds41_verify_k[vmds41::verify_ar_symbol()] = ko++;
        for (unsigned t = 1; t <= 6; ++t) s.ds41_verify_k[vjfitqshared::gu_fused_symbol(t)] = 1000 + t;
        s.ds41_verify_k[vjfitqshared::kCombineM6] = 2006;
        s.ds41_verify_k[vjfitqshared::kCombineM12] = 2012;
    }
    return ranks;
}

static void run() {
    unsetenv("VJ_DS41_SHARED_COMBINE_FUSED");
    unsetenv("VJ_DS41_VERIFY_AR_V5");
    unsetenv("VJ_DS41_VERIFY_AR_V4");
    unsetenv("VJ_DS41_VERIFY_AR_POST_V3");
    unsetenv("VJ_DS41_VERIFY_AR_POST_V2");
    unsetenv("VJ_DS41_VERIFY_TRUNK_MEGA");
    vmplan::TokenPlan plan;
    V status_va = 0;
    auto ranks = make_ranks(plan, status_va);
    const auto base_of = [](V va) { return 0x50000000ull + va * 12ull; };
    const V xq_b = base_of(1 * 0x20000), idx_b = base_of(2 * 0x20000), eaq_b = base_of(3 * 0x20000);
    const V eas_b = base_of(4 * 0x20000), easum_b = base_of(5 * 0x20000), w_b = base_of(6 * 0x20000);
    const V partial = 0x60000000;

    // ---- stock (flag OFF): 9-step sequence with pack + w4_gu_act ----
    for (U M : {3u, 12u}) {
        std::vector<vmling::VerifyStep> v;
        std::string why;
        const bool ok = ve::ds41hot::ds41_k7_batch_steps(plan, ranks, ranks[0], 2, 3, M, true, &v, &why, false, nullptr, false);
        if (!ok) std::printf("stock emit M=%u failed: %s\n", M, why.c_str());
        CHECK(ok);
        CHECK(v.size() == 9);
        const auto& k = ranks[0].ds41_verify_k;
        CHECK(v[0].kernel_object == k.at("vj_ds41_fitq_groups"));
        CHECK(v[1].kernel_object == k.at("vj_ds41_fitq_act_bridge"));
        CHECK(v[2].kernel_object == k.at("vj_ds41_fitq_t3_gu_m"));
        CHECK(v[3].kernel_object == k.at("vj_ds41_fitq_gu_bridge_m"));
        CHECK(v[4].kernel_object == k.at("vj_ds41_fitq_down_h128_m"));
        CHECK(v[5].kernel_object == k.at("vj_ds41_fitq_w4_pack") && v[5].wg_x == 256 && v[5].grid_x == 20 * 256 && v[5].grid_y == M);
        CHECK(v[6].kernel_object == k.at("vj_ds41_fitq_w4_gu_act") && v[6].wg_x == 1024 && v[6].grid_x == 24 * 1024);
        CHECK(v[7].kernel_object == k.at("vj_ds41_fitq_w4_combine") && v[7].wg_x == 128 && v[7].grid_x == 320 * 128 &&
              v[7].grid_y == 1);
        CHECK(v[8].kernel_object == k.at(vmds41::verify_ar_symbol()) && v[8].system_collective);
    }

    // ---- flag ON: 8-step sequence, fused shared GU + fused shared combine ----
    setenv("VJ_DS41_SHARED_COMBINE_FUSED", "1", 1);
    CHECK(vmds41::fitq_shared_fused_on());
    for (U M : {2u, 3u, 4u, 5u, 6u, 7u, 9u, 12u}) {
        std::vector<vmling::VerifyStep> v;
        std::string why;
        const bool ok = ve::ds41hot::ds41_k7_batch_steps(plan, ranks, ranks[0], 2, 3, M, true, &v, &why, false, nullptr, false);
        if (!ok) std::printf("fused emit M=%u failed: %s\n", M, why.c_str());
        CHECK(ok);
        const auto& k = ranks[0].ds41_verify_k;
        const unsigned gy = M <= 6u ? 1u : 2u;
        const U tpg = (M + gy - 1u) / gy;
        CHECK(v.size() == 8);
        CHECK(v[0].kernel_object == k.at("vj_ds41_fitq_groups"));
        CHECK(v[1].kernel_object == k.at("vj_ds41_fitq_act_bridge"));
        CHECK(v[2].kernel_object == k.at("vj_ds41_fitq_t3_gu_m"));
        CHECK(v[3].kernel_object == k.at("vj_ds41_fitq_gu_bridge_m") && v[3].grid_y == 6 * M);
        CHECK(v[4].kernel_object == k.at("vj_ds41_fitq_down_h128_m") && v[4].grid_y == 6 * M);
        // Fused shared GU (pack + gate/up + SwiGLU + Q8) in one launch.
        CHECK(v[5].kernel_object == k.at(vjfitqshared::gu_fused_symbol(tpg)));
        CHECK(v[5].wg_x == 1024 && v[5].grid_x == 24 * 1024 && v[5].grid_y == gy);
        const auto sg = arg_get<vjfitqshared::GuFusedArgs>(v[5].args);
        CHECK(sg.gate == (4ull << 32) && sg.up == (5ull << 32) && sg.x == xq_b);
        CHECK(sg.eaq == eaq_b && sg.eas == eas_b && sg.easum == easum_b);
        CHECK(sg.m == M && sg.group == tpg && sg.dim == 5120 && sg.inter == 768 && sg.limit == 10.f && sg.reserved == 0);
        // Fused shared down + routed combine: same K7DownArgs ABI.
        CHECK(v[6].kernel_object == k.at(M <= 6u ? vjfitqshared::kCombineM6 : vjfitqshared::kCombineM12));
        CHECK(v[6].wg_x == 256 && v[6].grid_x == 160 * 256 && v[6].grid_y == 1);
        const auto da = arg_get<vjds41spec::K7DownArgs>(v[6].args);
        CHECK(da.pad == M && da.inter == 768 && da.w4_stride == 432 && da.experts == 224);
        CHECK(da.eaq == eaq_b && da.eas == eas_b && da.easum == easum_b && da.idx == idx_b && da.w == w_b);
        CHECK(da.down_img == 0x10000000 && da.sh_down_img == (6ull << 32) && da.status == status_va);
        CHECK(da.ar.out == partial);
        CHECK(v[7].kernel_object == k.at(vmds41::verify_ar_symbol()) && v[7].system_collective);
    }
    // Fail-closed: flag ON but the fused shared GU symbol for the selected T is missing.
    {
        auto bad = ranks;
        bad[0].ds41_verify_k.erase(vjfitqshared::gu_fused_symbol(6));
        std::vector<vmling::VerifyStep> v;
        std::string why;
        CHECK(!ve::ds41hot::ds41_k7_batch_steps(plan, bad, bad[0], 2, 3, 12, true, &v, &why, false, nullptr, false));
        CHECK(why.find("fused shared expert verify objects") != std::string::npos);
    }
    // Flag value must be literal "1".
    setenv("VJ_DS41_SHARED_COMBINE_FUSED", "0", 1);
    CHECK(!vmds41::fitq_shared_fused_on());
    setenv("VJ_DS41_SHARED_COMBINE_FUSED", "1", 1);
}
}  // namespace emittertest

int main() {
    std::printf("== test_ds41_shared_fuse_cpu ==\n");
    math_oracle();
    aqltest::run();
    emittertest::run();
    std::printf("PASS: %d checks (bit-exact oracle, negative controls, AQL scheduling)\n", g_checks);
    return 0;
}
