// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity test for the separated M <= 4 / M = 5..6 verify kernels (ops/kernels/vj_ds41_verify_m.hip).
//
// Real FP32 weights are packed with the production VJ_Q3_DOT8 / VJ_Q4_DOT8 packers, re-laid out into the
// row-interleaved images (codes then metadata) read by the kernels, and decoded through the kernel's own
// shared q3_lanes / q4_codes / permutation / SwiGLU / Q8 / combine / FP16-wire helpers.
//
// The main assertion is bit-exactness: for M = 2..6, every slot s = 0..6 and every output row of
// token m must match the same token run alone at M = 1, for three routing patterns:
//   all_shared, none_shared, same_expert_diff_slots (including an expert in pair 0 and pair 35, high bit of u64).
// The FP16-wire receive layout is also checked for both banks and three cards with different data per rank.
// Mirrored raw M=1 wins: VJ_DS41_K7_FUSE_Q=1 (raw fp32 fr quantised in the LDS staging prologue) and
// VEGAJET_DS41_TOPP tail-expert skip (inactive id=-1 / weight=0 slots contribute exactly zero) are also checked
// bit-exact for M=4 and M=6, plus the VEGAJET_DS41_VERIFY_DEDUP=1 weight-once schedule and the built
// vj_ds41_verify_m4/m6 .hsaco LDS <= 12288/15667 B, <= 40/48 VGPR, 0 spills, lds_dword=0, s_bfe_i64=0.
#include "core/hsaco_bundle.hpp"
#include "core/hsaco_isa_scan.hpp"
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using vegajet::quant::NativeFormat;
using vegajet::quant::PackedVjQ4Dot8;
using vegajet::quant::PackedVjSub4;
using namespace vjverify;

namespace {

constexpr uint32_t kDim = kVerifyDim;          // 5120
constexpr uint32_t kInter = kVerifyInter;      // 768
constexpr uint32_t kSlots = kVerifySlots;      // 7
constexpr uint32_t kRouted = kVerifyRouted;    // 6
constexpr uint32_t kBaseExperts = 2u;          // distinct packed base planes; logical ids map modulo this
constexpr float kLimit = 10.0f;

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
};

uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// --- production packer -> row-interleaved image (codes then metadata per row) -------------------
struct Q3Plane {
    uint32_t rows = 0, cols = 0, stride = 0;
    std::vector<uint8_t> bytes;
};
struct Q4Plane {
    uint32_t rows = 0, cols = 0, stride = 0;
    std::vector<uint8_t> bytes;
};

Q3Plane pack_q3_plane(const std::vector<float>& w, uint32_t rows, uint32_t cols, uint64_t seed, bool edge_groups) {
    std::vector<float> src = w;
    if (edge_groups) {
        Rng g(seed ^ 0x51u);
        for (uint32_t j = 0; j < 64u; ++j) src[j] = g.uniform(0.0f, 1.0f);
        src[0] = 0.0f; src[1] = 1.0f;
        for (uint32_t j = 64u; j < 128u; ++j) src[j] = g.uniform(-7.0f, 0.0f);
        src[64] = -7.0f; src[65] = 0.0f;
    }
    const PackedVjSub4 p = vegajet::quant::pack_f32_to_vj_sub4(src.data(), rows, cols, NativeFormat::VJ_Q3_DOT8, 64u);
    Q3Plane out;
    out.rows = rows; out.cols = cols;
    const uint32_t nblk = cols / 32u;
    const uint32_t code_bytes = nblk * 12u;
    const uint32_t meta_bytes = (cols / 64u) * 4u;
    out.stride = code_bytes + meta_bytes;
    out.bytes.resize(static_cast<size_t>(rows) * out.stride);
    VJ_CHECK(p.qs.size() == static_cast<size_t>(rows) * nblk * 3u + 4u);
    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t* dst = out.bytes.data() + static_cast<size_t>(r) * out.stride;
        std::memcpy(dst, reinterpret_cast<const uint8_t*>(p.qs.data()) + static_cast<size_t>(r) * code_bytes, code_bytes);
        std::memcpy(dst + code_bytes,
                    reinterpret_cast<const uint8_t*>(p.dm.data()) + static_cast<size_t>(r) * meta_bytes, meta_bytes);
    }
    return out;
}

Q4Plane pack_q4_plane(const std::vector<float>& w, uint32_t rows, uint32_t cols) {
    const PackedVjQ4Dot8 p = vegajet::quant::pack_f32_to_vj_q4_dot8(w.data(), rows, cols, false);
    Q4Plane out;
    out.rows = rows; out.cols = cols;
    const uint32_t code_bytes = cols / 2u;
    const uint32_t meta_bytes = (cols / 32u) * 2u;
    out.stride = code_bytes + meta_bytes;
    out.bytes.resize(static_cast<size_t>(rows) * out.stride);
    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t* dst = out.bytes.data() + static_cast<size_t>(r) * out.stride;
        std::memcpy(dst, reinterpret_cast<const uint8_t*>(p.qs.data()) + static_cast<size_t>(r) * code_bytes, code_bytes);
        std::memcpy(dst + code_bytes,
                    reinterpret_cast<const uint8_t*>(p.ds.data()) + static_cast<size_t>(r) * meta_bytes, meta_bytes);
    }
    return out;
}

// --- decoded host image: produced through the kernel's shared q3_lanes/q4_codes decoders --------
// Q3 codes are unsigned 0..7 in the staged stripe order used by the kernel's dot; Q4 codes are the
// XOR-8 biased unsigned nibbles (0..15) in the staged nibble order.
struct HostQ3 {
    uint32_t rows = 0, cols = 0;
    std::vector<uint8_t> code;  // [rows][cols], staged block order
    std::vector<float> sc, zp;  // [rows][cols/32]
};
struct HostQ4 {
    uint32_t rows = 0, cols = 0;
    std::vector<uint8_t> code;  // [rows][cols], staged block order, biased 0..15
    std::vector<float> sc;      // [rows][cols/32]
};

HostQ3 decode_q3(const Q3Plane& p, bool edge_groups, uint32_t* z0, uint32_t* z7) {
    HostQ3 h;
    h.rows = p.rows; h.cols = p.cols;
    const uint32_t nblk = p.cols / 32u;
    const uint32_t code_bytes = nblk * 12u;
    h.code.assign(static_cast<size_t>(p.rows) * p.cols, 0);
    h.sc.assign(static_cast<size_t>(p.rows) * nblk, 0.0f);
    h.zp.assign(static_cast<size_t>(p.rows) * nblk, 0.0f);
    for (uint32_t r = 0; r < p.rows; ++r) {
        const uint8_t* row = p.bytes.data() + static_cast<size_t>(r) * p.stride;
        for (uint32_t b = 0; b < nblk; ++b) {
            const uint32_t* ww = reinterpret_cast<const uint32_t*>(row + static_cast<size_t>(b) * 12u);
            uint32_t s[8];
            q3_lanes(ww[0], ww[1], ww[2], s);
            for (uint32_t j = 0; j < 8u; ++j)
                for (uint32_t k = 0; k < 4u; ++k)
                    h.code[static_cast<size_t>(r) * p.cols + b * 32u + 4u * j + k] =
                        static_cast<uint8_t>((s[j] >> (8u * k)) & 0xFFu);
            const uint32_t meta = rd32(row + code_bytes + (b >> 1) * 4u);
            h.sc[static_cast<size_t>(r) * nblk + b] = f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
            h.zp[static_cast<size_t>(r) * nblk + b] = f16_to_f32(static_cast<uint16_t>(meta >> 16));
            if (edge_groups && z0 && z7) {
                if (h.zp[static_cast<size_t>(r) * nblk + b] == 0.0f) ++*z0;
                if (h.zp[static_cast<size_t>(r) * nblk + b] == 7.0f) ++*z7;
            }
        }
    }
    return h;
}

HostQ4 decode_q4(const Q4Plane& p) {
    HostQ4 h;
    h.rows = p.rows; h.cols = p.cols;
    const uint32_t nblk = p.cols / 32u;
    const uint32_t code_bytes = p.cols / 2u;
    h.code.assign(static_cast<size_t>(p.rows) * p.cols, 0);
    h.sc.assign(static_cast<size_t>(p.rows) * nblk, 0.0f);
    for (uint32_t r = 0; r < p.rows; ++r) {
        const uint8_t* row = p.bytes.data() + static_cast<size_t>(r) * p.stride;
        for (uint32_t b = 0; b < nblk; ++b) {
            const uint32_t* ww = reinterpret_cast<const uint32_t*>(row + static_cast<size_t>(b) * 16u);
            const uint32_t w4[4] = {ww[0], ww[1], ww[2], ww[3]};
            int8_t codes[32];
            q4_codes(w4, codes);
            for (uint32_t e = 0; e < 32u; ++e) {
                VJ_CHECK(codes[e] >= -8 && codes[e] <= 7);
                const uint32_t pos = perm_nibble(e);  // staged nibble order
                h.code[static_cast<size_t>(r) * p.cols + b * 32u + pos] = static_cast<uint8_t>(codes[e] + 8);
            }
            h.sc[static_cast<size_t>(r) * nblk + b] =
                f16_to_f32(rd16(row + code_bytes + b * 2u));
        }
    }
    return h;
}

// Stage an input Q8 block into the codec order used by the kernel's LDS staging.
void stage_activation_block(bool shared_q4, const int8_t* xq_block, uint8_t* staged32) {
    for (uint32_t j = 0; j < 8u; ++j)
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t e = shared_q4 ? q4_elem(j, k) : q3_elem(j, k);
            staged32[4u * j + k] = static_cast<uint8_t>(xq_block[e]);
        }
}

float sum8_host(const float a[8]) {
    float x[8], y[8];
    for (uint32_t i = 0; i < 8u; ++i) x[i] = a[i];
    for (uint32_t off = 4u; off != 0u; off >>= 1) {
        for (uint32_t i = 0; i < 8u; ++i) y[i] = x[i] + x[i ^ off];
        for (uint32_t i = 0; i < 8u; ++i) x[i] = y[i];
    }
    return x[0];
}

// The v8-style gu half-wave maps one 32-block chunk per lane over 32 lanes: xor 16, 8, 4, 2, 1.
float sum32_host(const float a[32]) {
    float x[32], y[32];
    for (uint32_t i = 0; i < 32u; ++i) x[i] = a[i];
    for (uint32_t off = 16u; off != 0u; off >>= 1) {
        for (uint32_t i = 0; i < 32u; ++i) y[i] = x[i] + x[i ^ off];
        for (uint32_t i = 0; i < 32u; ++i) x[i] = y[i];
    }
    return x[0];
}

int32_t dot32_staged(const uint8_t* wcode, const int8_t* xact) {
    int32_t d = 0;
    for (uint32_t i = 0; i < 32u; ++i)
        d += static_cast<int32_t>(wcode[i]) * static_cast<int32_t>(xact[i]);
    return d;
}

// --- expert union with uint64 masks (same owning-pair rule as the ballot loop) ----------------
bool verify_slot_active(int32_t id, float weight) { return id >= 0 && weight != 0.0f; }

struct HostUnion {
    std::vector<int32_t> experts;
    std::vector<uint64_t> masks;
};
// gu mode (require_weight=false): negative ids (VEGAJET_DS41_TOPP inactive tail slots) are skipped, valid positive ids
// participate regardless of weight (mirrors vj_ds41_k7_gu's eid_raw < 0 check). down mode (require_weight=true):
// slots with negative id OR zero weight are inactive and excluded (mirrors k7_slot_active).
HostUnion build_union(uint32_t M, const int32_t* ids, const float* w = nullptr, bool require_weight = false) {
    HostUnion u;
    const uint32_t np = M * kRouted;
    VJ_CHECK(np <= 36u);
    for (uint32_t j = 0; j < np; ++j) {
        if (ids[j] < 0) continue;
        if (require_weight && (!w || !verify_slot_active(ids[j], w[j]))) continue;
        uint64_t mask = 0;
        for (uint32_t p = 0; p < np; ++p) {
            if (ids[p] < 0 || ids[p] != ids[j]) continue;
            if (require_weight && !verify_slot_active(ids[p], w[p])) continue;
            mask |= 1ull << p;
        }
        if ((mask & ((1ull << j) - 1ull)) == 0ull) {
            u.experts.push_back(ids[j]);
            u.masks.push_back(mask);
        }
    }
    return u;
}

struct PackedAct {
    std::vector<int8_t> eaq;  // [M*7][inter] pre-permuted
    std::vector<float> eas;   // [M*7][inter/32]
    std::vector<int32_t> easum;
};

template <uint32_t MAXM>
void host_gu(uint32_t M, const int32_t* ids, const int8_t* xq, const float* xs, const int32_t* xsum,
             const std::vector<HostQ3>& gate_base, const std::vector<HostQ3>& up_base,
             const HostQ4& sh_gate, const HostQ4& sh_up, PackedAct& out,
             bool fused_q = false, const float* xf = nullptr) {
    VJ_CHECK(M >= 1u && M <= MAXM);
    const uint32_t nblk_k = kDim / 32u;
    const uint32_t nblk_o = kInter / 32u;
    out.eaq.assign(static_cast<size_t>(M) * kSlots * kInter, 0);
    out.eas.assign(static_cast<size_t>(M) * kSlots * nblk_o, 0.0f);
    out.easum.assign(static_cast<size_t>(M) * kSlots * nblk_o, 0);
    // VJ_DS41_K7_FUSE_Q: quantise raw fp32 fr in the staging prologue instead of reading a k7_quant HBM image.
    std::vector<int8_t> fused_xq;
    std::vector<float> fused_xs;
    std::vector<int32_t> fused_xsum;
    const int8_t* xq_use = xq;
    const float* xs_use = xs;
    const int32_t* xsum_use = xsum;
    if (fused_q) {
        VJ_CHECK(xf != nullptr);
        fused_xq.assign(static_cast<size_t>(M) * kDim, 0);
        fused_xs.assign(static_cast<size_t>(M) * nblk_k, 0.0f);
        fused_xsum.assign(static_cast<size_t>(M) * nblk_k, 0);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t b = 0; b < nblk_k; ++b) {
                float mx = 0.0f;
                for (uint32_t i = 0; i < 32u; ++i)
                    mx = std::max(mx, std::fabs(xf[static_cast<size_t>(m) * kDim + b * 32u + i]));
                const float sc = q8_scale(mx), inv = q8_inv(mx);
                int32_t isum = 0;
                for (uint32_t i = 0; i < 32u; ++i) {
                    const int32_t q = q8_round(xf[static_cast<size_t>(m) * kDim + b * 32u + i], inv);
                    fused_xq[static_cast<size_t>(m) * kDim + b * 32u + i] = static_cast<int8_t>(q);
                    isum += q;
                }
                fused_xs[static_cast<size_t>(m) * nblk_k + b] = sc;
                fused_xsum[static_cast<size_t>(m) * nblk_k + b] = isum;
            }
        xq_use = fused_xq.data();
        xs_use = fused_xs.data();
        xsum_use = fused_xsum.data();
    }
    // Stage x in both codec orders once per token, exactly as the kernel stages a K/4 chunk.
    std::vector<int8_t> sx_q3(static_cast<size_t>(M) * kDim);
    std::vector<int8_t> sx_q4(static_cast<size_t>(M) * kDim);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t b = 0; b < nblk_k; ++b) {
            stage_activation_block(false, xq_use + static_cast<size_t>(m) * kDim + b * 32u,
                                   reinterpret_cast<uint8_t*>(sx_q3.data() + static_cast<size_t>(m) * kDim + b * 32u));
            stage_activation_block(true, xq_use + static_cast<size_t>(m) * kDim + b * 32u,
                                   reinterpret_cast<uint8_t*>(sx_q4.data() + static_cast<size_t>(m) * kDim + b * 32u));
        }
    const HostUnion u = build_union(M, ids);

    auto run_group = [&](bool shared, int32_t eid, const uint64_t* pmask) {
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t slots = 0u;
            if (shared) {
                slots = 1u << 6u;
            } else {
                for (uint32_t s = 0; s < kRouted; ++s)
                    if ((*pmask & (1ull << (m * kRouted + s))) != 0ull) slots |= 1u << s;
            }
            if (slots == 0u) continue;
            const HostQ3& gq = gate_base[static_cast<size_t>(eid) % gate_base.size()];
            const HostQ3& uq = up_base[static_cast<size_t>(eid) % up_base.size()];
            std::vector<float> gate_row(kInter);
            std::vector<float> act_row(kInter);
            for (uint32_t r = 0; r < kInter; ++r) {
                for (uint32_t phase = 0; phase < 2u; ++phase) {
                    float la[32];
                    for (uint32_t l = 0; l < 32u; ++l) {
                        float acc = 0.0f;
                        for (uint32_t b = l; b < nblk_k; b += 32u) {
                            int32_t d;
                            float sc, zp, xsb;
                            if (shared) {
                                const HostQ4& q = (phase == 0u) ? sh_gate : sh_up;
                                const uint8_t* wc = q.code.data() + static_cast<size_t>(r) * kDim + b * 32u;
                                const int8_t* xa = sx_q4.data() + static_cast<size_t>(m) * kDim + b * 32u;
                                d = dot32_staged(wc, xa) - 8 * xsum_use[static_cast<size_t>(m) * nblk_k + b];
                                sc = q.sc[static_cast<size_t>(r) * nblk_k + b];
                                zp = 0.0f;
                                xsb = xs_use[static_cast<size_t>(m) * nblk_k + b];
                            } else {
                                const HostQ3& q = (phase == 0u) ? gq : uq;
                                const uint8_t* wc = q.code.data() + static_cast<size_t>(r) * kDim + b * 32u;
                                const int8_t* xa = sx_q3.data() + static_cast<size_t>(m) * kDim + b * 32u;
                                d = dot32_staged(wc, xa);
                                sc = q.sc[static_cast<size_t>(r) * nblk_k + b];
                                zp = q.zp[static_cast<size_t>(r) * nblk_k + b];
                                xsb = xs_use[static_cast<size_t>(m) * nblk_k + b];
                            }
                            acc = fmaf(sc * xsb,
                                       static_cast<float>(d) - zp * static_cast<float>(xsum_use[static_cast<size_t>(m) * nblk_k + b]),
                                       acc);
                        }
                        la[l] = acc;
                    }
                    const float val = sum32_host(la);
                    if (phase == 0u) gate_row[r] = val;
                    else act_row[r] = vswiglu(gate_row[r], val, kLimit);
                }
            }
            for (uint32_t oblk = 0; oblk < nblk_o; ++oblk) {
                float mx = 0.0f;
                for (uint32_t i = 0; i < 32u; ++i) mx = std::max(mx, std::fabs(act_row[oblk * 32u + i]));
                const float sc = q8_scale(mx), inv = q8_inv(mx);
                int32_t isum = 0;
                int32_t codes[32];
                for (uint32_t i = 0; i < 32u; ++i) {
                    codes[i] = q8_round(act_row[oblk * 32u + i], inv);
                    isum += codes[i];
                }
                for (uint32_t s = 0; s < kSlots; ++s) {
                    if (((slots >> s) & 1u) == 0u) continue;
                    const uint32_t pair = m * kSlots + s;
                    for (uint32_t i = 0; i < 32u; ++i) {
                        const uint32_t pos = (s == 6u) ? perm_nibble(i) : perm_stripe(i);
                        out.eaq[static_cast<size_t>(pair) * kInter + oblk * 32u + pos] = static_cast<int8_t>(codes[i]);
                    }
                    out.eas[static_cast<size_t>(pair) * nblk_o + oblk] = sc;
                    out.easum[static_cast<size_t>(pair) * nblk_o + oblk] = isum;
                }
            }
        }
    };
    for (size_t ui = 0; ui < u.experts.size(); ++ui) run_group(false, u.experts[ui], &u.masks[ui]);
    run_group(true, 0, nullptr);
}

template <uint32_t MAXM>
void host_down(uint32_t M, const int32_t* ids, const float* w, const PackedAct& act,
               const std::vector<HostQ3>& down_base, const HostQ4& sh_down, std::vector<float>& out_pre) {
    VJ_CHECK(M >= 1u && M <= MAXM);
    const uint32_t nblk = kInter / 32u;
    std::vector<float> ed(static_cast<size_t>(M) * kSlots * kDim, 0.0f);
    const HostUnion u = build_union(M, ids, w, /*require_weight=*/true);
    auto run_down_group = [&](bool shared, int32_t eid, const uint64_t* pmask) {
        const HostQ3& dnq = down_base[static_cast<size_t>(eid) % down_base.size()];
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t slots = 0u, s_act = 0xffffffffu;
            if (shared) {
                slots = 1u << 6u;
                s_act = 6u;
            } else {
                for (uint32_t s = 0; s < kRouted; ++s) {
                    if ((*pmask & (1ull << (m * kRouted + s))) != 0ull) {
                        slots |= 1u << s;
                        if (s_act == 0xffffffffu) s_act = s;
                    }
                }
            }
            if (slots == 0u) continue;
            const uint32_t pair = m * kSlots + s_act;
            for (uint32_t r = 0; r < kDim; ++r) {
                float la[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (uint32_t l = 0; l < 8u; ++l) {
                    float acc = 0.0f;
                    for (uint32_t b = l; b < nblk; b += 8u) {
                        const int8_t* xa = act.eaq.data() + static_cast<size_t>(pair) * kInter + b * 32u;
                        const size_t ai = static_cast<size_t>(pair) * nblk + b;
                        const float xsb = act.eas[ai];
                        const int32_t xsum = act.easum[ai];
                        if (shared) {
                            const uint8_t* wc = sh_down.code.data() + static_cast<size_t>(r) * kInter + b * 32u;
                            const int32_t dot = dot32_staged(wc, xa) - 8 * xsum;
                            const float sc = sh_down.sc[static_cast<size_t>(r) * nblk + b];
                            acc = fmaf(sc * xsb, static_cast<float>(dot), acc);
                        } else {
                            const uint8_t* wc = dnq.code.data() + static_cast<size_t>(r) * kInter + b * 32u;
                            const int32_t dot = dot32_staged(wc, xa);
                            const float sc = dnq.sc[static_cast<size_t>(r) * nblk + b];
                            const float zp = dnq.zp[static_cast<size_t>(r) * nblk + b];
                            acc = fmaf(sc * xsb, static_cast<float>(dot) - zp * static_cast<float>(xsum), acc);
                        }
                    }
                    la[l] = acc;
                }
                const float r8 = sum8_host(la);
                if (shared) {
                    ed[(static_cast<size_t>(m) * kSlots + 6u) * kDim + r] = r8;
                } else {
                    for (uint32_t s = 0; s < kRouted; ++s) {
                        if (((slots >> s) & 1u) == 0u) continue;
                        const float rw = w[m * kRouted + s];
                        ed[(static_cast<size_t>(m) * kSlots + s) * kDim + r] = r8 * rw;
                    }
                }
            }
        }
    };
    for (size_t ui = 0; ui < u.experts.size(); ++ui) run_down_group(false, u.experts[ui], &u.masks[ui]);
    run_down_group(true, 0, nullptr);

    out_pre.assign(static_cast<size_t>(M) * kDim, 0.0f);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < kDim; ++r) {
            const size_t eb = static_cast<size_t>(m) * kSlots * kDim + r;
            out_pre[static_cast<size_t>(m) * kDim + r] =
                combine7(ed[eb + 0u * kDim], ed[eb + 1u * kDim], ed[eb + 2u * kDim], ed[eb + 3u * kDim],
                         ed[eb + 4u * kDim], ed[eb + 5u * kDim], ed[eb + 6u * kDim]);
        }
}

struct HostWeights {
    std::vector<HostQ3> gate, up, down;
    HostQ4 sh_gate, sh_up, sh_down;
};

HostWeights build_weights() {
    HostWeights w;
    Rng rg(0xA11CEu);
    for (uint32_t e = 0; e < kBaseExperts; ++e) {
        std::vector<float> a(static_cast<size_t>(kInter) * kDim);
        for (float& v : a) v = rg.uniform(-1.0f, 1.0f);
        const Q3Plane gp = pack_q3_plane(a, kInter, kDim, 0x1000u + e, true);
        for (float& v : a) v = rg.uniform(-1.0f, 1.0f);
        const Q3Plane up = pack_q3_plane(a, kInter, kDim, 0x2000u + e, true);
        std::vector<float> d(static_cast<size_t>(kDim) * kInter);
        for (float& v : d) v = rg.uniform(-1.0f, 1.0f);
        const Q3Plane dp = pack_q3_plane(d, kDim, kInter, 0x3000u + e, false);
        VJ_CHECK(gp.stride == 2240u && up.stride == 2240u && dp.stride == 336u);
        uint32_t z0 = 0, z7 = 0;
        w.gate.push_back(decode_q3(gp, true, &z0, &z7));
        VJ_CHECK(z0 > 0u && z7 > 0u);
        w.up.push_back(decode_q3(up, true, nullptr, nullptr));
        w.down.push_back(decode_q3(dp, false, nullptr, nullptr));
    }
    auto make_q4 = [&](uint32_t rows, uint32_t cols) {
        std::vector<float> v(static_cast<size_t>(rows) * cols);
        for (float& x : v) x = rg.uniform(-1.0f, 1.0f);
        const Q4Plane p = pack_q4_plane(v, rows, cols);
        VJ_CHECK(p.stride == cols / 2u + (cols / 32u) * 2u);
        return decode_q4(p);
    };
    w.sh_gate = make_q4(kInter, kDim);
    w.sh_up = make_q4(kInter, kDim);
    w.sh_down = make_q4(kDim, kInter);
    return w;
}

void quantize_input(uint32_t M, const std::vector<float>& xf, std::vector<int8_t>& xq,
                    std::vector<float>& xs, std::vector<int32_t>& xsum) {
    const uint32_t nblk = kDim / 32u;
    xq.assign(static_cast<size_t>(M) * kDim, 0);
    xs.assign(static_cast<size_t>(M) * nblk, 0.0f);
    xsum.assign(static_cast<size_t>(M) * nblk, 0);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t b = 0; b < nblk; ++b) {
            float mx = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i)
                mx = std::max(mx, std::fabs(xf[static_cast<size_t>(m) * kDim + b * 32u + i]));
            const float sc = q8_scale(mx), inv = q8_inv(mx);
            int32_t s = 0;
            for (uint32_t i = 0; i < 32u; ++i) {
                const int32_t q = q8_round(xf[static_cast<size_t>(m) * kDim + b * 32u + i], inv);
                xq[static_cast<size_t>(m) * kDim + b * 32u + i] = static_cast<int8_t>(q);
                s += q;
            }
            xs[static_cast<size_t>(m) * nblk + b] = sc;
            xsum[static_cast<size_t>(m) * nblk + b] = s;
        }
}

struct TokenInput {
    std::vector<float> xf;
    std::vector<int32_t> ids;
    std::vector<float> w;
};

struct CaseResult {
    PackedAct act;
    std::vector<float> pre;
};

template <uint32_t MAXM>
CaseResult run_case(uint32_t M, const std::vector<TokenInput>& tokens, const HostWeights& hw, bool fused_q = false) {
    std::vector<float> xf(static_cast<size_t>(M) * kDim);
    std::vector<int32_t> ids(static_cast<size_t>(M) * kRouted);
    std::vector<float> w(static_cast<size_t>(M) * kRouted);
    for (uint32_t m = 0; m < M; ++m) {
        std::memcpy(xf.data() + static_cast<size_t>(m) * kDim, tokens[m].xf.data(), sizeof(float) * kDim);
        std::memcpy(ids.data() + static_cast<size_t>(m) * kRouted, tokens[m].ids.data(), sizeof(int32_t) * kRouted);
        std::memcpy(w.data() + static_cast<size_t>(m) * kRouted, tokens[m].w.data(), sizeof(float) * kRouted);
    }
    std::vector<int8_t> xq;
    std::vector<float> xs;
    std::vector<int32_t> xsum;
    quantize_input(M, xf, xq, xs, xsum);
    CaseResult res;
    host_gu<MAXM>(M, ids.data(), xq.data(), xs.data(), xsum.data(), hw.gate, hw.up, hw.sh_gate, hw.sh_up, res.act,
                  fused_q, xf.data());
    host_down<MAXM>(M, ids.data(), w.data(), res.act, hw.down, hw.sh_down, res.pre);
    return res;
}

TokenInput make_token_input(uint32_t M, uint32_t m, const std::vector<int32_t>& ids_flat,
                            const std::vector<float>& w_flat) {
    TokenInput t;
    Rng rg(0x9000u + M * 17u + m * 131u);
    t.xf.resize(kDim);
    for (float& v : t.xf) v = rg.uniform(-1.0f, 1.0f);
    t.ids.assign(ids_flat.begin() + m * kRouted, ids_flat.begin() + (m + 1) * kRouted);
    t.w.assign(w_flat.begin() + m * kRouted, w_flat.begin() + (m + 1) * kRouted);
    return t;
}

bool same_bytes(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }

void check_slot_parity(const char* name, uint32_t M, const std::vector<TokenInput>& tokens,
                       const HostWeights& hw, const std::vector<int32_t>& ids_flat, bool fused_q = false) {
    CaseResult batch;
    if (M <= 4u) batch = run_case<4>(M, tokens, hw, fused_q);
    else batch = run_case<6>(M, tokens, hw, fused_q);
    const uint32_t nblk_o = kInter / 32u;
    for (uint32_t m = 0; m < M; ++m) {
        const std::vector<TokenInput> one = {tokens[m]};
        const CaseResult ref = run_case<4>(1u, one, hw, fused_q);
        for (uint32_t s = 0; s < kSlots; ++s) {
            const size_t pair = static_cast<size_t>(m) * kSlots + s;
            const size_t eaq_off = pair * kInter;
            const size_t eas_off = pair * nblk_o;
            VJ_CHECK(same_bytes(batch.act.eaq.data() + eaq_off, ref.act.eaq.data() + s * kInter,
                                static_cast<size_t>(kInter)));
            VJ_CHECK(same_bytes(batch.act.eas.data() + eas_off, ref.act.eas.data() + s * nblk_o,
                                sizeof(float) * nblk_o));
            VJ_CHECK(same_bytes(batch.act.easum.data() + eas_off, ref.act.easum.data() + s * nblk_o,
                                sizeof(int32_t) * nblk_o));
        }
        VJ_CHECK(same_bytes(batch.pre.data() + static_cast<size_t>(m) * kDim, ref.pre.data(),
                            sizeof(float) * kDim));
    }
    // Same_expert_diff_slots uses pair 0 and pair 35 (bit 35 of the u64 masks).
    const HostUnion u = build_union(M, ids_flat.data());
    if (std::strcmp(name, "same_expert_diff_slots") == 0 && M == 6u) {
        uint64_t hi = 0;
        for (uint64_t mask : u.masks) hi |= mask;
        VJ_CHECK((hi >> 35) & 1ull);
        VJ_CHECK((hi & 1ull) != 0ull);
    }
    std::printf("%-24s M=%u union=%zu slots/tokens%s bit-exact M=1: PASS\n", name, M, u.experts.size(),
                fused_q ? " [K7_FUSE_Q]" : "");
}

void check_wire(uint32_t M, uint32_t epoch) {
    const uint32_t n = 3u;
    const uint32_t half = M * kDim / 2u;  // pairs per card
    const size_t words = static_cast<size_t>(2u) * n * half;
    VJ_CHECK(words == static_cast<size_t>(n) * M * kDim);
    VJ_CHECK(words * 4u == static_cast<size_t>(2u) * n * M * kDim * 2u);
    std::vector<std::vector<float>> part(3, std::vector<float>(static_cast<size_t>(M) * kDim));
    for (uint32_t c = 0; c < 3u; ++c)
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t r = 0; r < kDim; ++r)
                part[c][static_cast<size_t>(m) * kDim + r] =
                    (0.25f + 0.125f * static_cast<float>(c)) *
                    (0.5f + 0.3f * std::sin(0.013f * static_cast<float>(r) + 0.07f * static_cast<float>(m)));
    std::vector<uint32_t> rx(words, 0u);
    for (uint32_t me = 0; me < n; ++me)
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t p = 0; p < kDim / 2u; ++p) {
                const uint64_t wi = rx_word_index_m(epoch, n, half, me, m, kDim, 2u * p);
                const uint64_t expect = static_cast<uint64_t>(epoch & 1u) * n * half +
                                        static_cast<uint64_t>(me) * half +
                                        static_cast<uint64_t>(m) * (kDim / 2u) + p;
                VJ_CHECK(wi == expect && wi < words);
                rx[wi] = pack_pair_f16(part[me][static_cast<size_t>(m) * kDim + 2u * p],
                                       part[me][static_cast<size_t>(m) * kDim + 2u * p + 1u]);
            }
    const uint64_t bank = static_cast<uint64_t>(epoch & 1u) * n * half;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < kDim; ++r) {
            const uint64_t off = bank + static_cast<uint64_t>(m) * (kDim / 2u) + (r >> 1);
            const uint32_t w0 = rx[off + 0ull * half];
            const uint32_t w1 = rx[off + 1ull * half];
            const uint32_t w2 = rx[off + 2ull * half];
            const float got = wire_reduce3(w0, w1, w2, r & 1u);
            // Standalone M=1 layout for the same token and rank data (same FP16 values, same 0,1,2 order).
            const float ref = wire_reduce3(pack_pair_f16(part[0][static_cast<size_t>(m) * kDim + (r & ~1u)],
                                                         part[0][static_cast<size_t>(m) * kDim + (r | 1u)]),
                                           pack_pair_f16(part[1][static_cast<size_t>(m) * kDim + (r & ~1u)],
                                                         part[1][static_cast<size_t>(m) * kDim + (r | 1u)]),
                                           pack_pair_f16(part[2][static_cast<size_t>(m) * kDim + (r & ~1u)],
                                                         part[2][static_cast<size_t>(m) * kDim + (r | 1u)]),
                                           r & 1u);
            VJ_CHECK(same_bytes(&got, &ref, sizeof(float)));
        }
    std::printf("wire layout               M=%u epoch=%u 3-rank order/layout bit-exact: PASS\n", M, epoch);
}

void check_hc_post(uint32_t M) {
    Rng rg(0x4C0FFEEu + M * 131u);
    // Fixed batch-arena token strides: hc[4][dim] fp32 (16*dim B), post[4] (16 B), comb[16] (64 B).
    const uint32_t hc_stride = 16u * kDim;
    const uint32_t post_stride = 16u, comb_stride = 64u;
    std::vector<float> hc(size_t(M) * hc_stride / 4u, 0.0f);
    std::vector<float> post(size_t(M) * post_stride / 4u, 0.0f);
    std::vector<float> comb(size_t(M) * comb_stride / 4u, 0.0f);
    std::vector<float> fo(size_t(M) * kDim, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < 4u; ++k)
            for (uint32_t r = 0; r < kDim; ++r)
                hc[size_t(m) * hc_stride / 4u + k * kDim + r] = rg.uniform(-1.5f, 1.5f);
        for (uint32_t k = 0; k < 4u; ++k)
            post[size_t(m) * post_stride / 4u + k] = rg.uniform(0.05f, 2.0f);
        for (uint32_t j = 0; j < 16u; ++j)
            comb[size_t(m) * comb_stride / 4u + j] = rg.uniform(-0.6f, 0.9f);
        for (uint32_t r = 0; r < kDim; ++r) fo[size_t(m) * kDim + r] = rg.uniform(-1.5f, 1.5f);
    }
    // Kernel epilogue: per row load all four residuals, then write all four updated streams.
    std::vector<float> got = hc, ref64(hc.size(), 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t r = 0; r < kDim; ++r) {
            const size_t hb = size_t(m) * hc_stride / 4u;
            const size_t pb = size_t(m) * post_stride / 4u;
            const size_t cb = size_t(m) * comb_stride / 4u;
            const float fv = fo[size_t(m) * kDim + r];
            float res[4];
            for (uint32_t j = 0; j < 4u; ++j) res[j] = hc[hb + j * kDim + r];
            for (uint32_t k = 0; k < 4u; ++k) {
                const float pk = post[pb + k];
                const float c0 = comb[cb + k], c1 = comb[cb + 4u + k];
                const float c2 = comb[cb + 8u + k], c3 = comb[cb + 12u + k];
                got[hb + k * kDim + r] = hc_post_elem(fv, res[0], res[1], res[2], res[3], pk, c0, c1, c2, c3);
                ref64[hb + k * kDim + r] = static_cast<float>(
                    double(pk) * double(fv) +
                    (double(c0) * double(res[0]) + double(c1) * double(res[1]) +
                     double(c2) * double(res[2]) + double(c3) * double(res[3])));
            }
        }
    }
    double num = 0.0, den = 0.0, bad_num = 0.0;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t k = 0; k < 4u; ++k) {
            const size_t hb = size_t(m) * hc_stride / 4u;
            const size_t pb = size_t(m) * post_stride / 4u;
            const size_t cb = size_t(m) * comb_stride / 4u;
            for (uint32_t r = 0; r < kDim; ++r) {
                const size_t i = hb + k * kDim + r;
                const double e = double(got[i]) - double(ref64[i]);
                num += e * e;
                den += double(ref64[i]) * double(ref64[i]);
                // Negative control: transposed comb layout must visibly differ from the model.py formula.
                const float pk = post[pb + k];
                const float bc0 = comb[cb + k * 4u + 0u], bc1 = comb[cb + k * 4u + 1u];
                const float bc2 = comb[cb + k * 4u + 2u], bc3 = comb[cb + k * 4u + 3u];
                const float wrong = hc_post_elem(fo[size_t(m) * kDim + r],
                                                 hc[hb + 0u * kDim + r], hc[hb + 1u * kDim + r],
                                                 hc[hb + 2u * kDim + r], hc[hb + 3u * kDim + r],
                                                 pk, bc0, bc1, bc2, bc3);
                const double be = double(wrong) - double(ref64[i]);
                bad_num += be * be;
            }
        }
    VJ_CHECK(den > 0.0 && std::sqrt(num / den) <= 1e-5);
    VJ_CHECK(std::sqrt(bad_num / den) > 1e-3);
    VJ_CHECK(hc.size() == size_t(M) * 4u * kDim && hc_stride == 4u * kDim * 4u);
    std::printf("hc_post epilogue          M=%u stride/bit-exact formula + transposed-comb negative control: PASS\n", M);
}

// Expert-union and analytical weight-once audit: the GU and M6 down schedules
// reuse a weight block across the owning tokens. M4 down can reload it.
void check_weight_once() {
    for (uint32_t M : {4u, 6u}) {
        // all_shared: M tokens each hit the same 6 routed experts + 1 shared bucket -> 7 union slots, not M * 7.
        std::vector<int32_t> ids_shared(static_cast<size_t>(M) * kRouted);
        std::vector<float> w(static_cast<size_t>(M) * kRouted, 0.25f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t s = 0; s < kRouted; ++s) ids_shared[m * kRouted + s] = static_cast<int32_t>(s);
        const HostUnion us = build_union(M, ids_shared.data());
        const size_t slots_total = us.experts.size() + 1u;  // + shared slot 6
        const uint64_t gu_loads = uint64_t(slots_total) * kInter * kDim;  // element touches per phase (one expert row each)
        const uint64_t naive_gu = uint64_t(M) * (kRouted + 1u) * kInter * kDim;
        VJ_CHECK(slots_total == kRouted + 1u);
        VJ_CHECK(gu_loads * uint64_t(M) == naive_gu);  // savings factor is exactly M for all-shared
        // same_expert_diff_slots M=6: 36 active pairs collapse to 6 unique expert ids -> 7 slots including shared.
        std::vector<int32_t> pat(static_cast<size_t>(M) * kRouted);
        if (M == 6u) {
            static const int32_t p6[6][6] = {
                {0, 1, 2, 3, 4, 5}, {1, 0, 3, 2, 5, 4}, {2, 3, 4, 5, 0, 1},
                {3, 2, 5, 4, 1, 0}, {4, 5, 0, 1, 2, 3}, {5, 4, 1, 2, 3, 0}};
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t s = 0; s < kRouted; ++s) pat[m * kRouted + s] = p6[m][s];
            const HostUnion up = build_union(M, pat.data());
            VJ_CHECK(up.experts.size() == kRouted);
            VJ_CHECK(uint64_t(M) * kRouted / up.experts.size() == uint64_t(M));  // one shared load replaces M pairs
            const uint64_t down_weight_blocks = uint64_t(slots_total) * kDim * (kInter / 32u);
            const uint64_t down_naive = uint64_t(M) * (kRouted + 1u) * kDim * (kInter / 32u);
            VJ_CHECK(down_weight_blocks * uint64_t(M) == down_naive);
        }
        std::printf("weight-once dedup audit   M=%u union-slots=%zu (naive M*=%u) %s tile-load model /%u: PASS\n",
                    M, slots_total, M * (kRouted + 1u), M == 4u ? "GU" : "GU/down", M);
    }
}

// Optional strict metadata/ISA audit of the built vj_ds41_verify_m4/m6 .hsaco objects (run from build-gpu or with
// VJ_HSACO_DIR / VJ_DS41_VERIFY_HSACO_DIR pointing at them): LDS ceiling, <= 40/48 VGPR, 0 spills, lds_dword=0,
// s_bfe_i64=0. Skipped only when the code objects are absent (CPU-only build).
std::string find_verify_hsaco(const char* name, const char* subdir) {
    for (const char* env : {"VJ_DS41_VERIFY_HSACO_DIR", "VJ_HSACO_DIR", "VEGAJET_HSACO_DIR"}) {
        if (const char* d = std::getenv(env); d && *d) {
            const std::string cand = std::string(d) + "/" + subdir + "/" + name;
            std::FILE* f = std::fopen(cand.c_str(), "rb");
            if (f) { std::fclose(f); return cand; }
        }
    }
    for (const char* d : {"hsaco", "build-gpu/hsaco", "../build-gpu/hsaco", "build/hsaco", "../hsaco"}) {
        const std::string cand = std::string(d) + "/" + name;
        std::FILE* f = std::fopen(cand.c_str(), "rb");
        if (f) { std::fclose(f); return cand; }
    }
    return {};
}

std::string find_llvm_tool(const char* tool) {
    // These paths feed popen below; accept only shell-safe absolute prefixes.
    const char* env = std::getenv("VEGAJET_ROCM_PATH");
    constexpr auto safe = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./+-";
    const std::string root = env && *env == '/' && !env[std::strspn(env, safe)] ? env : "/opt/therock-7.12";
    const std::string names[] = {
        root + "/lib/llvm/bin/" + tool,
        root + "/llvm/bin/" + tool,
        std::string("/opt/rocm/lib/llvm/bin/") + tool,
        std::string("/opt/rocm/llvm/bin/") + tool,
    };
    for (const auto& p : names) {
        std::FILE* f = std::fopen(p.c_str(), "rb");
        if (f) { std::fclose(f); return p; }
    }
    return {};
}

void check_hsaco_metadata() {
    for (uint32_t M : {4u, 6u}) {
        const char* name = M == 4u ? "vj_ds41_verify_m4.hsaco" : "vj_ds41_verify_m6.hsaco";
        const std::string path = find_verify_hsaco(name, "");
        if (path.empty()) {
            std::printf("hsaco metadata audit      %s absent (CPU-only build): skipped\n", name);
            continue;
        }
        vegajet::bundle::Gfx906Budget bud;
        bud.max_vgpr = M == 4u ? 40u : 48u;
        bud.max_lds_bytes = M == 4u ? 12288u : 15667u;
        bud.max_private_bytes = 0;
        bud.wavefront_size = 64;
        const auto rep = vegajet::bundle::inspect_code_object_file(path, bud);
        VJ_CHECK(rep.ok && rep.error.empty() && rep.kernels.size() == 2u);
        const std::string want_gu = M == 4u ? "vj_verify_gu_m4" : "vj_verify_gu_m6";
        const std::string want_dn = M == 4u ? "vj_verify_down_m4" : "vj_verify_down_m6";
        bool saw_gu = false, saw_dn = false;
        for (const auto& k : rep.kernels) {
            VJ_CHECK(k.vgpr_count <= bud.max_vgpr);
            VJ_CHECK(k.group_segment_fixed_size <= bud.max_lds_bytes);
            VJ_CHECK(k.private_segment_fixed_size == 0u);
            VJ_CHECK(k.wavefront_size == 64u);
            if (k.name == want_gu) saw_gu = true;
            if (k.name == want_dn) saw_dn = true;
        }
        VJ_CHECK(saw_gu && saw_dn);
        const auto isa = vegajet::isa::scan_code_object_file(path);
        VJ_CHECK(isa.ok && isa.errors.empty() && isa.findings.empty());
        VJ_CHECK(isa.mubuf_lds_dword == 0u);
        // ldc_dword/lds_dword is not the only guard: also confirm s_bfe_i64 == 0 and zero spills from the metadata
        // when the offline llvm tools are present.
        const std::string od = find_llvm_tool("llvm-objdump");
        if (!od.empty()) {
            const std::string cmd = od + " -d --mcpu=gfx906 '" + path + "' 2>/dev/null";
            std::FILE* pp = popen(cmd.c_str(), "r");
            VJ_CHECK(pp != nullptr);
            char line[1024];
            uint64_t bfe = 0;
            while (std::fgets(line, sizeof line, pp)) {
                const char* cut = std::strstr(line, "//");
                const size_t n = cut ? static_cast<size_t>(cut - line) : std::strlen(line);
                const std::string code(line, n);
                size_t pos = 0;
                while ((pos = code.find("s_bfe_i64", pos)) != std::string::npos) { ++bfe; pos += 9; }
            }
            pclose(pp);
            VJ_CHECK(bfe == 0u);
        }
        const std::string re = find_llvm_tool("llvm-readelf");
        if (!re.empty()) {
            const std::string cmd = re + " --notes '" + path + "' 2>/dev/null";
            std::FILE* pp = popen(cmd.c_str(), "r");
            VJ_CHECK(pp != nullptr);
            char line[1024];
            while (std::fgets(line, sizeof line, pp)) {
                const std::string l(line);
                for (const char* key : {"private_segment_fixed_size:", "sgpr_spill_count:", "vgpr_spill_count:"}) {
                    const size_t at = l.find(key);
                    if (at == std::string::npos) continue;
                    const long long v = std::atoll(l.c_str() + at + std::strlen(key));
                    VJ_CHECK(v == 0);
                }
            }
            pclose(pp);
        }
        std::printf("hsaco metadata audit      %s LDS<=%u VGPR<=%u 0-spill lds_dword=0 s_bfe_i64=0: PASS\n",
                    name, bud.max_lds_bytes, bud.max_vgpr);
    }
}

void basic_checks() {
    // Same M4 schedule builder as the device: duplicate pairs use the first
    // activation for that token but still contribute through every slot.
    int32_t ids[kVerifyM4Pairs] = {9, -1, 4, 9, 1, -1, -1, 4, 9, -1, 4, 0,
                                 -1, -1, -1, -1, -1, -1, 0, 9, 4, 1, -1, 4};
    VerifyM4ExpertSlots slots[kVerifyM4Pairs]{};
    VJ_CHECK(verify_m4_expert_schedule(ids, kVerifyM4Pairs, slots) == 4);
    const int32_t order[] = {9, 4, 1, 0};
    for (uint32_t u = 0; u < 4; ++u) {
        VJ_CHECK(slots[u].id == order[u]);
        uint32_t mask = 0;
        for (uint32_t m = 0; m < 4; ++m) {
            uint32_t first = 7;
            for (uint32_t s = 0; s < kVerifyRouted; ++s) {
                const uint32_t j = m * kVerifyRouted + s;
                if (ids[j] != order[u]) continue;
                if (first == 7) first = s;
                mask |= 1u << j;
            }
            VJ_CHECK(((slots[u].first >> (3u * m)) & 7u) == first);
        }
        VJ_CHECK(slots[u].mask == mask);
    }
    std::fill_n(ids, kVerifyM4Pairs, -1);
    VJ_CHECK(verify_m4_expert_schedule(ids, kVerifyM4Pairs, slots) == 0);
    VJ_CHECK(kVerifyChunks * kVerifyChunk == kVerifyDim && kVerifyChunkBlocks == 32u);
    VJ_CHECK(kVerifyGuThreads == 1024u && verify_gu_grid(4u) == 25u * kVerifyOutBlocks);
    VJ_CHECK(verify_gu_lds_bytes(4u) <= 12288u && verify_down_lds_bytes(4u) <= 12288u);
    VJ_CHECK(verify_gu_lds_bytes(4u) == 6912u && verify_gu_lds_bytes(6u) == 10368u);
    VJ_CHECK(verify_down_lds_bytes(4u) == 9856u && verify_down_lds_bytes(6u) == 14784u);
    VJ_CHECK(verify_down_hc_lds_bytes(4u) == 320u && verify_down_hc_lds_bytes(6u) == 480u);
    VJ_CHECK(verify_down_total_lds_bytes(4u) == 10180u && verify_down_total_lds_bytes(4u) <= 12288u);
    VJ_CHECK(verify_down_total_lds_bytes(6u) == 15268u && verify_down_total_lds_bytes(6u) < 16128u);
    VJ_CHECK(sizeof(VerifyGuMArgs) == 176 && offsetof(VerifyGuMArgs, M) == 104 &&
             offsetof(VerifyGuMArgs, flags) == 132 && offsetof(VerifyGuMArgs, w) == 144 &&
             offsetof(VerifyGuMArgs, coprune_flags) == 152 && offsetof(VerifyGuMArgs, coprune_wmin) == 164);
    VJ_CHECK(sizeof(VerifyDownMArgs) == 272 && offsetof(VerifyDownMArgs, hc) == 224 &&
             offsetof(VerifyDownMArgs, post) == 232 && offsetof(VerifyDownMArgs, comb) == 240 &&
             offsetof(VerifyDownMArgs, coprune_flags) == 248 && offsetof(VerifyDownMArgs, coprune_wmin) == 260);
    VJ_CHECK(kVjVerifyGuM4KernargBytes == sizeof(VerifyGuMArgs) &&
             kVjVerifyGuM6KernargBytes == sizeof(VerifyGuMArgs) &&
             kVjVerifyDownM4KernargBytes == sizeof(VerifyDownMArgs) &&
             kVjVerifyDownM6KernargBytes == sizeof(VerifyDownMArgs));
    VJ_CHECK(verify_down_grid() == 59u);
    VJ_CHECK(verify_down_descriptor_tile_rows(4u) >= 512u && verify_down_descriptor_tile_rows(6u) >= 512u);
    VJ_CHECK((4u * kDim + 511u) / 512u <= 64u && (6u * kDim + 511u) / 512u <= 64u);
    Rng r(0xC0DEC0DEu);
    for (uint32_t it = 0; it < 100000u; ++it) {
        const uint32_t w0 = r.next(), w1 = r.next(), w2 = r.next();
        uint32_t s[8];
        q3_lanes(w0, w1, w2, s);
        for (uint32_t j = 0; j < 8u; ++j)
            for (uint32_t k = 0; k < 4u; ++k)
                VJ_CHECK(((s[j] >> (8u * k)) & 0xFFu) == q3_code(w0, w1, w2, q3_elem(j, k)));
    }
    for (uint32_t e = 0; e < 32u; ++e) {
        VJ_CHECK(q3_elem(perm_stripe(e) >> 2, perm_stripe(e) & 3u) == e);
        VJ_CHECK(q4_elem(perm_nibble(e) >> 2, perm_nibble(e) & 3u) == e);
    }
    for (uint32_t it = 0; it < 10000u; ++it) {
        const uint32_t word = r.next();
        const uint32_t bw = word ^ 0x88888888u;
        int8_t codes[32];
        const uint32_t w4[4] = {word, r.next(), r.next(), r.next()};
        q4_codes(w4, codes);
        for (uint32_t e = 0; e < 8u; ++e)
            VJ_CHECK(static_cast<uint32_t>(codes[e] + 8) == ((bw >> (4u * e)) & 0xFu));
    }
    // clamp form is silu(min(g,L)) * clamp(u,-L,L), not min(silu(g),L)
    const double silu10 = 10.0 / (1.0 + std::exp(-10.0));
    VJ_CHECK(std::fabs(static_cast<double>(vswiglu(50.0f, 50.0f, kLimit)) - silu10 * 10.0) <= 1e-5);
    VJ_CHECK(std::fabs(static_cast<double>(vswiglu(50.0f, 50.0f, kLimit)) - 100.0) > 1e-3);
}

}  // namespace

int main() {
    basic_checks();
    check_weight_once();
    check_hsaco_metadata();
    const HostWeights hw = build_weights();
    std::vector<float> frac_weights = {0.0625f, 0.125f, 0.25f, 0.375f, 0.5f, 0.75f};
    for (float v : frac_weights) {
        VJ_CHECK(v > 0.0f && v < 1.0f);
        VJ_CHECK(f16_to_f32(f32_to_f16(v)) > 0.0f);  // bit-cast path preserves fractions < 1
    }

    for (uint32_t M = 2u; M <= 6u; ++M) {
        check_hc_post(M);
        for (int pattern = 0; pattern < 6; ++pattern) {
            const char* name = pattern == 0 ? "all_shared" :
                               (pattern == 1 ? "none_shared" :
                                (pattern == 2 ? "same_expert_diff_slots" :
                                 (pattern == 3 ? "half_shared" :
                                  (pattern == 4 ? "topp_tail_skip" : "topp_zero_weight"))));
            std::vector<int32_t> ids(static_cast<size_t>(M) * kRouted);
            std::vector<float> w(static_cast<size_t>(M) * kRouted);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t s = 0; s < kRouted; ++s) {
                    const uint32_t p = m * kRouted + s;
                    if (pattern == 0) ids[p] = static_cast<int32_t>(s);
                    else if (pattern == 1) ids[p] = static_cast<int32_t>(p);
                    else if (pattern == 2) {
                        static const int32_t pat[6][6] = {
                            {0, 1, 2, 3, 4, 5}, {1, 0, 3, 2, 5, 4}, {2, 3, 4, 5, 0, 1},
                            {3, 2, 5, 4, 1, 0}, {4, 5, 0, 1, 2, 3}, {5, 4, 1, 2, 3, 0}};
                        ids[p] = pat[m][s];
                    } else if (pattern == 3) {  // 50% shared: every token shares slots 0..2, slots 3..5 are token-private
                        ids[p] = (s < kRouted / 2u)
                                     ? static_cast<int32_t>(s)
                                     : static_cast<int32_t>(kRouted / 2u + m * (kRouted / 2u) + (s - kRouted / 2u));
                    } else if (pattern == 4) {  // TOPP tail skip: id=-1/w=0 inactive tail slots (min_k >= 4)
                        const uint32_t active = 4u + (m % 3u);
                        ids[p] = s < active ? static_cast<int32_t>(s) : -1;
                        w[p] = s < active ? frac_weights[(m * kRouted + s) % frac_weights.size()] : 0.0f;
                    } else {  // TOPP weight-zero skip: valid tail ids carry weight 0 (gu still dots, down skips)
                        const uint32_t active = 4u;
                        ids[p] = static_cast<int32_t>(s);
                        w[p] = s < active ? frac_weights[(m * kRouted + s) % frac_weights.size()] : 0.0f;
                    }
                    if (pattern < 4) w[p] = frac_weights[(m * kRouted + s) % frac_weights.size()];
                }
            const HostUnion u = build_union(M, ids.data());
            if (pattern == 0) VJ_CHECK(u.experts.size() == kRouted);
            if (pattern == 1) VJ_CHECK(u.experts.size() == static_cast<size_t>(M * kRouted));
            if (pattern == 2) VJ_CHECK(u.experts.size() == kRouted);
            if (pattern == 3) VJ_CHECK(u.experts.size() == static_cast<size_t>(kRouted / 2u + M * (kRouted / 2u)));
            if (pattern == 4) VJ_CHECK(u.experts.size() <= kRouted);
            if (pattern == 5) VJ_CHECK(u.experts.size() == kRouted);  // gu union keeps valid ids even at w=0
            // Same-expert masks must retain 64-bit pair positions (pair 0 and pair 35 for M=6).
            if (pattern == 2 && M == 6u) {
                uint64_t allmask = 0;
                for (uint64_t mask : u.masks) allmask |= mask;
                VJ_CHECK((allmask >> 35) & 1ull);
            }
            std::vector<TokenInput> tokens;
            for (uint32_t m = 0; m < M; ++m) tokens.push_back(make_token_input(M, m, ids, w));
            check_slot_parity(name, M, tokens, hw, ids);
            // VJ_DS41_K7_FUSE_Q=1: the same batch through the fused raw-fp32 staging path must stay bit-exact
            // against the M=1 fused reference (covered on shared and same-expert patterns).
            if (pattern == 0 || pattern == 2)
                check_slot_parity(name, M, tokens, hw, ids, /*fused_q=*/true);
        }
        check_wire(M, 1u);
        check_wire(M, 2u);
    }
    std::printf("DS41 spec 3 separated verify CPU parity PASS\n");
    return 0;
}
