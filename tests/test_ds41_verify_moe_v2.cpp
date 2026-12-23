// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity + gate test for VJ_DS41_VERIFY_MOE_V2=1 (ops/kernels/vj_ds41_verify_m.hip):
//   * vj_verify_gu_m4/m6_v2 stage/quantise only owning tokens per union expert and preserve inactive zeros;
//   * vj_verify_down_m4_v2 streams each unique expert's Q3 / shared W4 tile once (K-outer across owners);
//   * v1 and v2 are compared across M=2..6, shared-expert multi-owner routing, CoPrune ON/OFF, and the
//     fused raw-fp32 GU prologue: Q8 codes/scales/sums and FP32 down outputs must match (max_abs_err <= 1e-5);
//   * VJ_DS41_VERIFY_MOE_V2 defaults OFF and filters both v2 objects out of the loader unless enabled;
//   * optional metadata/ISA audit of vj_ds41_verify_m4_v2/m6_v2 objects when built.
#include "core/hsaco_bundle.hpp"
#include "core/hsaco_isa_scan.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using vegajet::quant::NativeFormat;
using vegajet::quant::PackedVjQ4Dot8;
using vegajet::quant::PackedVjSub4;
using namespace vegajet;
using namespace vjverify;

namespace {

constexpr uint32_t kDim = kVerifyDim;          // 5120
constexpr uint32_t kInter = kVerifyInter;      // 768
constexpr uint32_t kSlots = kVerifySlots;      // 7
constexpr uint32_t kRouted = kVerifyRouted;    // 6
constexpr uint32_t kBaseExperts = 2u;
constexpr uint32_t kLogicalExperts = 64u;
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

struct Q3Plane { uint32_t rows = 0, cols = 0, stride = 0; std::vector<uint8_t> bytes; };
struct Q4Plane { uint32_t rows = 0, cols = 0, stride = 0; std::vector<uint8_t> bytes; };

Q3Plane pack_q3_plane(const std::vector<float>& w, uint32_t rows, uint32_t cols) {
    const PackedVjSub4 p = vegajet::quant::pack_f32_to_vj_sub4(w.data(), rows, cols, NativeFormat::VJ_Q3_DOT8, 64u);
    Q3Plane out;
    out.rows = rows; out.cols = cols;
    const uint32_t nblk = cols / 32u, code_bytes = nblk * 12u, meta_bytes = (cols / 64u) * 4u;
    out.stride = code_bytes + meta_bytes;
    out.bytes.resize(static_cast<size_t>(rows) * out.stride);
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
    const uint32_t code_bytes = cols / 2u, meta_bytes = (cols / 32u) * 2u;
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

struct HostQ3 { uint32_t rows = 0, cols = 0; std::vector<uint8_t> code; std::vector<float> sc, zp; };
struct HostQ4 { uint32_t rows = 0, cols = 0; std::vector<uint8_t> code; std::vector<float> sc; };

HostQ3 decode_q3(const Q3Plane& p) {
    HostQ3 h;
    h.rows = p.rows; h.cols = p.cols;
    const uint32_t nblk = p.cols / 32u, code_bytes = nblk * 12u;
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
        }
    }
    return h;
}

HostQ4 decode_q4(const Q4Plane& p) {
    HostQ4 h;
    h.rows = p.rows; h.cols = p.cols;
    const uint32_t nblk = p.cols / 32u, code_bytes = p.cols / 2u;
    h.code.assign(static_cast<size_t>(p.rows) * p.cols, 0);
    h.sc.assign(static_cast<size_t>(p.rows) * nblk, 0.0f);
    for (uint32_t r = 0; r < p.rows; ++r) {
        const uint8_t* row = p.bytes.data() + static_cast<size_t>(r) * p.stride;
        for (uint32_t b = 0; b < nblk; ++b) {
            const uint32_t* ww = reinterpret_cast<const uint32_t*>(row + static_cast<size_t>(b) * 16u);
            const uint32_t w4[4] = {ww[0], ww[1], ww[2], ww[3]};
            int8_t codes[32];
            q4_codes(w4, codes);
            for (uint32_t e = 0; e < 32u; ++e) h.code[static_cast<size_t>(r) * p.cols + b * 32u + perm_nibble(e)] =
                static_cast<uint8_t>(codes[e] + 8);
            h.sc[static_cast<size_t>(r) * nblk + b] = f16_to_f32(rd16(row + code_bytes + b * 2u));
        }
    }
    return h;
}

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

struct HostUnion {
    std::vector<int32_t> experts;
    std::vector<uint64_t> masks;
};

HostUnion build_union(uint32_t M, const int32_t* ids, const float* w = nullptr, bool require_weight = false) {
    HostUnion u;
    const uint32_t np = M * kRouted;
    for (uint32_t j = 0; j < np; ++j) {
        if (ids[j] < 0) continue;
        if (require_weight && (!w || w[j] == 0.0f)) continue;
        uint64_t mask = 0;
        for (uint32_t p = 0; p < np; ++p) {
            if (ids[p] < 0 || ids[p] != ids[j]) continue;
            if (require_weight && (!w || w[p] == 0.0f)) continue;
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
    std::vector<int8_t> eaq;
    std::vector<float> eas;
    std::vector<int32_t> easum;
};

struct Counters {
    uint64_t gu_staged_blocks = 0;
    uint64_t down_weight_loads = 0;
    uint32_t union_routed = 0;
    uint32_t dropped_pairs = 0;
};

struct PreparedRoute {
    std::vector<int32_t> ids;   // effective ids after CoPrune filtering (-1 inactive)
    std::vector<float> down_w;  // Eq. 6 renormalized down weights (or raw when off)
    std::vector<float> renorm;
    bool cp_enabled = false;
    uint32_t dropped_pairs = 0;
};

PreparedRoute prepare_route(uint32_t M, const std::vector<int32_t>& raw_ids, const std::vector<float>& raw_w,
                            const vjcoprune::Config& cfg) {
    const uint32_t np = M * kRouted;
    PreparedRoute r;
    r.ids.assign(np, -1);
    r.down_w.assign(np, 0.0f);
    r.renorm.assign(M, 1.0f);
    r.cp_enabled = cfg.enabled;
    if (cfg.enabled) {
        vjcoprune::HostOutput out;
        VJ_CHECK(vjcoprune::select_host(raw_ids.data(), raw_w.data(), kLogicalExperts, kRouted, M, cfg, out));
        for (uint32_t p = 0; p < np; ++p) {
            if (raw_ids[p] >= 0) {
                if (out.admitted[p]) r.ids[p] = raw_ids[p];
                else ++r.dropped_pairs;
            }
        }
        std::vector<float> S(M, 0.0f), kept(M, 0.0f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t j = 0; j < kRouted; ++j) {
                const uint32_t p = m * kRouted + j;
                if (raw_ids[p] >= 0 && raw_w[p] > 0.0f) S[m] += raw_w[p];
            }
        for (uint32_t p = 0; p < np; ++p)
            if (r.ids[p] >= 0) kept[p / kRouted] += raw_w[p];
        for (uint32_t m = 0; m < M; ++m)
            r.renorm[m] = kept[m] > 0.0f ? (S[m] / kept[m]) : 1.0f;
        for (uint32_t p = 0; p < np; ++p)
            r.down_w[p] = r.ids[p] >= 0 ? raw_w[p] * r.renorm[p / kRouted] : 0.0f;
        // The device kernel applies wp * s_cp_renorm; host w_hat must agree.
        for (uint32_t p = 0; p < np; ++p)
            VJ_CHECK(std::fabs(r.down_w[p] - out.w_hat[p]) <= 1e-6f + 1e-5f * std::fabs(out.w_hat[p]));
    } else {
        for (uint32_t p = 0; p < np; ++p) {
            if (raw_ids[p] >= 0) {
                r.ids[p] = raw_ids[p];
                r.down_w[p] = raw_w[p];
            }
        }
    }
    return r;
}

template <uint32_t MAXM>
void host_gu(uint32_t M, const int32_t* ids, const int8_t* xq, const float* xs, const int32_t* xsum,
             const std::vector<HostQ3>& gate_base, const std::vector<HostQ3>& up_base,
             const HostQ4& sh_gate, const HostQ4& sh_up, PackedAct& out,
             bool fused_q, const float* xf, bool v2, Counters& cnt) {
    VJ_CHECK(M >= 1u && M <= MAXM);
    const uint32_t nblk_k = kDim / 32u, nblk_o = kInter / 32u;
    out.eaq.assign(static_cast<size_t>(M) * kSlots * kInter, 0);
    out.eas.assign(static_cast<size_t>(M) * kSlots * nblk_o, 0.0f);
    out.easum.assign(static_cast<size_t>(M) * kSlots * nblk_o, 0);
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
    cnt.union_routed = static_cast<uint32_t>(u.experts.size());
    uint64_t active_tokens_sum = M;  // trailing shared slot stages every token
    for (size_t ui = 0; ui < u.experts.size(); ++ui) {
        uint32_t owners = 0;
        for (uint32_t m = 0; m < M; ++m)
            if ((u.masks[ui] & (0x3Full << (6u * m))) != 0ull) ++owners;
        VJ_CHECK(owners > 0);
        active_tokens_sum += owners;
    }
    // Every output block WG executes two phases * nblk_k staging chunks; v1 stages all M tokens for
    // each active union group, v2 stages only owner tokens (shared still stages all M).
    const uint64_t per_token_blocks = uint64_t(nblk_o) * 2u * nblk_k;
    cnt.gu_staged_blocks = (v2 ? active_tokens_sum : uint64_t(u.experts.size() + 1u) * M) * per_token_blocks;

    auto run_group = [&](bool shared, int32_t eid, const uint64_t* pmask) {
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t slots = 0u;
            if (shared) {
                slots = 1u << 6u;
            } else {
                for (uint32_t s = 0; s < kRouted; ++s)
                    if ((*pmask & (1ull << (m * kRouted + s))) != 0ull) slots |= 1u << s;
            }
            if (slots == 0u) continue;  // non-owning token: v2 never stages or quantises it
            const HostQ3& gq = gate_base[static_cast<size_t>(eid) % gate_base.size()];
            const HostQ3& uq = up_base[static_cast<size_t>(eid) % up_base.size()];
            std::vector<float> gate_row(kInter), act_row(kInter);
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
                int32_t isum = 0, codes[32];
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
            if (shared) {
                // VEGAJET_DS41_TOPP / CoPrune inactive slots get an exact zero activation block.
                for (uint32_t s = 0; s < kRouted; ++s) {
                    if (ids[m * kRouted + s] >= 0) continue;
                    const uint32_t zpair = m * kSlots + s;
                    for (uint32_t oblk = 0; oblk < nblk_o; ++oblk) {
                        for (uint32_t i = 0; i < 32u; ++i)
                            out.eaq[static_cast<size_t>(zpair) * kInter + oblk * 32u + perm_stripe(i)] = 0;
                        out.eas[static_cast<size_t>(zpair) * nblk_o + oblk] = 0.0f;
                        out.easum[static_cast<size_t>(zpair) * nblk_o + oblk] = 0;
                    }
                }
            }
        }
    };
    for (size_t ui = 0; ui < u.experts.size(); ++ui) run_group(false, u.experts[ui], &u.masks[ui]);
    run_group(true, 0, nullptr);
}

template <uint32_t MAXM>
void host_down(uint32_t M, const int32_t* ids, const float* w, const PackedAct& act,
               const std::vector<HostQ3>& down_base, const HostQ4& sh_down,
               std::vector<float>& out_pre, bool v2, Counters& cnt) {
    VJ_CHECK(M >= 1u && M <= MAXM);
    const uint32_t nblk = kInter / 32u;
    std::vector<float> ed(static_cast<size_t>(M) * kSlots * kDim, 0.0f);
    const HostUnion u = build_union(M, ids, w, /*require_weight=*/true);

    // Group owner masks / first active slot per token (shared owns slot 6 for every token).
    auto group_slots = [&](bool shared, const uint64_t* pmask, uint32_t m, uint32_t* slots, uint32_t* s_act) {
        uint32_t sl = 0u, sa = 0xffffffffu;
        if (shared) {
            sl = 1u << 6u;
            sa = 6u;
        } else {
            for (uint32_t s = 0; s < kRouted; ++s)
                if ((*pmask & (1ull << (m * kRouted + s))) != 0ull) {
                    sl |= 1u << s;
                    if (sa == 0xffffffffu) sa = s;
                }
        }
        *slots = sl;
        *s_act = sa;
    };
    uint64_t v1_group_token_sum = 0;
    for (size_t ui = 0; ui < u.experts.size(); ++ui) {
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t sl = 0, sa = 0;
            group_slots(false, &u.masks[ui], m, &sl, &sa);
            if (sl != 0u) ++v1_group_token_sum;
        }
    }
    v1_group_token_sum += M;  // shared
    // v1 M<=4 loads the tile per owning token; v1 M>4 was already weight-once. v2 is weight-once at both.
    cnt.down_weight_loads = (v2 || MAXM > 4u ? uint64_t(u.experts.size() + 1u) : v1_group_token_sum) *
                            uint64_t(kDim) * nblk;

    auto write_group_v1 = [&](bool shared, int32_t eid, const uint64_t* pmask) {
        const HostQ3& dnq = down_base[static_cast<size_t>(eid) % down_base.size()];
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t slots = 0, s_act = 0;
            group_slots(shared, pmask, m, &slots, &s_act);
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
                        ed[(static_cast<size_t>(m) * kSlots + s) * kDim + r] = r8 * w[m * kRouted + s];
                    }
                }
            }
        }
    };

    auto write_group_v2 = [&](bool shared, int32_t eid, const uint64_t* pmask) {
        const HostQ3& dnq = down_base[static_cast<size_t>(eid) % down_base.size()];
        uint32_t slots[MAXM], s_act[MAXM];
        for (uint32_t m = 0; m < MAXM; ++m) { slots[m] = 0u; s_act[m] = 0xffffffffu; }
        for (uint32_t m = 0; m < M; ++m) group_slots(shared, pmask, m, &slots[m], &s_act[m]);
        float la[MAXM][8];
        for (uint32_t r = 0; r < kDim; ++r) {
            for (uint32_t m = 0; m < MAXM; ++m)
                for (uint32_t l = 0; l < 8u; ++l) la[m][l] = 0.0f;
            for (uint32_t l = 0; l < 8u; ++l) {
                for (uint32_t b = l; b < nblk; b += 8u) {
                    // Load the Q3 / W4 tile ONCE per (expert,row,block), then dot every owning token.
                    const uint8_t* wc = shared
                        ? (sh_down.code.data() + static_cast<size_t>(r) * kInter + b * 32u)
                        : (dnq.code.data() + static_cast<size_t>(r) * kInter + b * 32u);
                    const float sc = shared ? sh_down.sc[static_cast<size_t>(r) * nblk + b]
                                            : dnq.sc[static_cast<size_t>(r) * nblk + b];
                    const float zp = shared ? 0.0f : dnq.zp[static_cast<size_t>(r) * nblk + b];
                    for (uint32_t m = 0; m < M; ++m) {
                        if (slots[m] == 0u) continue;
                        const uint32_t pair = m * kSlots + s_act[m];
                        const int8_t* xa = act.eaq.data() + static_cast<size_t>(pair) * kInter + b * 32u;
                        const size_t ai = static_cast<size_t>(pair) * nblk + b;
                        const int32_t dot = dot32_staged(wc, xa);
                        const float xsb = act.eas[ai];
                        const int32_t xsum = act.easum[ai];
                        if (shared) {
                            la[m][l] = fmaf(sc * xsb, static_cast<float>(dot - 8 * xsum), la[m][l]);
                        } else {
                            la[m][l] = fmaf(sc * xsb, static_cast<float>(dot) - zp * static_cast<float>(xsum), la[m][l]);
                        }
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m) {
                if (slots[m] == 0u) continue;
                const float r8 = sum8_host(la[m]);
                if (shared) {
                    ed[(static_cast<size_t>(m) * kSlots + 6u) * kDim + r] = r8;
                } else {
                    for (uint32_t s = 0; s < kRouted; ++s) {
                        if (((slots[m] >> s) & 1u) == 0u) continue;
                        ed[(static_cast<size_t>(m) * kSlots + s) * kDim + r] = r8 * w[m * kRouted + s];
                    }
                }
            }
        }
    };

    if (v2) {
        for (size_t ui = 0; ui < u.experts.size(); ++ui) write_group_v2(false, u.experts[ui], &u.masks[ui]);
        write_group_v2(true, 0, nullptr);
    } else {
        for (size_t ui = 0; ui < u.experts.size(); ++ui) write_group_v1(false, u.experts[ui], &u.masks[ui]);
        write_group_v1(true, 0, nullptr);
    }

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
        const Q3Plane gp = pack_q3_plane(a, kInter, kDim);
        for (float& v : a) v = rg.uniform(-1.0f, 1.0f);
        const Q3Plane up = pack_q3_plane(a, kInter, kDim);
        std::vector<float> d(static_cast<size_t>(kDim) * kInter);
        for (float& v : d) v = rg.uniform(-1.0f, 1.0f);
        const Q3Plane dp = pack_q3_plane(d, kDim, kInter);
        w.gate.push_back(decode_q3(gp));
        w.up.push_back(decode_q3(up));
        w.down.push_back(decode_q3(dp));
    }
    auto make_q4 = [&](uint32_t rows, uint32_t cols) {
        std::vector<float> v(static_cast<size_t>(rows) * cols);
        for (float& x : v) x = rg.uniform(-1.0f, 1.0f);
        return decode_q4(pack_q4_plane(v, rows, cols));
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

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    VJ_CHECK(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        VJ_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

void make_pattern(uint32_t M, int pattern, std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.assign(static_cast<size_t>(M) * kRouted, -1);
    w.assign(static_cast<size_t>(M) * kRouted, 0.0f);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t s = 0; s < kRouted; ++s) {
            const uint32_t p = m * kRouted + s;
            if (pattern == 0) {  // all_shared: every token owns all 6 experts -> multi-owner at every slot
                ids[p] = static_cast<int32_t>(s);
                w[p] = 3.0f - 0.25f * static_cast<float>(s);
            } else if (pattern == 1) {  // same_expert_diff_slots: each expert in every token at another slot
                ids[p] = static_cast<int32_t>((s + m) % kRouted);
                w[p] = 2.0f - 0.2f * static_cast<float>((s + 3u * m) % kRouted);
            } else {  // half_shared + inactive tail: shared multi-owner + single-owner private experts
                if (s < 3u) {
                    ids[p] = static_cast<int32_t>(s);
                    w[p] = 5.0f - static_cast<float>(s);
                } else if (s < 5u) {
                    ids[p] = static_cast<int32_t>(3u + m * 2u + (s - 3u));
                    w[p] = 2.0f - 0.1f * static_cast<float>(s);
                } else if ((m & 1u) == 0u) {
                    ids[p] = static_cast<int32_t>(3u + M * 2u + m);
                    w[p] = 1.0f;
                } else {
                    ids[p] = -1;  // VEGAJET_DS41_TOPP inactive tail
                    w[p] = 0.0f;
                }
            }
        }
}

std::vector<TokenInput> make_tokens(uint32_t M, const std::vector<int32_t>& ids, const std::vector<float>& w) {
    std::vector<TokenInput> tokens;
    for (uint32_t m = 0; m < M; ++m) {
        TokenInput t;
        Rng rg(0x9000u + M * 17u + m * 131u);
        t.xf.resize(kDim);
        for (float& v : t.xf) v = rg.uniform(-1.0f, 1.0f);
        t.ids.assign(ids.begin() + m * kRouted, ids.begin() + (m + 1) * kRouted);
        t.w.assign(w.begin() + m * kRouted, w.begin() + (m + 1) * kRouted);
        tokens.push_back(std::move(t));
    }
    return tokens;
}

void check_case(const char* name, uint32_t M, const std::vector<TokenInput>& tokens, const HostWeights& hw,
                const vjcoprune::Config& cfg, bool fused_q) {
    const size_t np = static_cast<size_t>(M) * kRouted;
    std::vector<float> xf(static_cast<size_t>(M) * kDim);
    std::vector<int32_t> ids(np);
    std::vector<float> w(np);
    for (uint32_t m = 0; m < M; ++m) {
        std::memcpy(xf.data() + static_cast<size_t>(m) * kDim, tokens[m].xf.data(), sizeof(float) * kDim);
        std::memcpy(ids.data() + static_cast<size_t>(m) * kRouted, tokens[m].ids.data(), sizeof(int32_t) * kRouted);
        std::memcpy(w.data() + static_cast<size_t>(m) * kRouted, tokens[m].w.data(), sizeof(float) * kRouted);
    }
    const PreparedRoute prep = prepare_route(M, ids, w, cfg);
    std::vector<int8_t> xq;
    std::vector<float> xs;
    std::vector<int32_t> xsum;
    if (!fused_q) quantize_input(M, xf, xq, xs, xsum);
    PackedAct act1, act2;
    Counters c1, c2;
    auto run_gu = [&](PackedAct& act, Counters& cnt, bool v2) {
        if (M <= 4u) {
            host_gu<4u>(M, prep.ids.data(), fused_q ? nullptr : xq.data(), fused_q ? nullptr : xs.data(),
                        fused_q ? nullptr : xsum.data(), hw.gate, hw.up, hw.sh_gate, hw.sh_up, act,
                        fused_q, xf.data(), v2, cnt);
        } else {
            host_gu<6u>(M, prep.ids.data(), fused_q ? nullptr : xq.data(), fused_q ? nullptr : xs.data(),
                        fused_q ? nullptr : xsum.data(), hw.gate, hw.up, hw.sh_gate, hw.sh_up, act,
                        fused_q, xf.data(), v2, cnt);
        }
    };
    run_gu(act1, c1, false);
    run_gu(act2, c2, true);
    VJ_CHECK(act1.eaq == act2.eaq);
    VJ_CHECK(act1.easum == act2.easum);
    const double eas_err = max_abs_diff(act1.eas, act2.eas);
    VJ_CHECK(eas_err <= 1e-5);
    // Inactive (negative-id / CoPruned) slots must carry exact zero activation blocks in both paths.
    for (size_t p = 0; p < np; ++p) {
        if (prep.ids[p] >= 0) continue;
        const uint32_t m = static_cast<uint32_t>(p / kRouted), s = static_cast<uint32_t>(p % kRouted);
        const uint32_t pair = m * kSlots + s;
        for (uint32_t i = 0; i < kInter; ++i)
            VJ_CHECK(act2.eaq[static_cast<size_t>(pair) * kInter + i] == 0);
        for (uint32_t b = 0; b < kInter / 32u; ++b) {
            VJ_CHECK(act2.eas[static_cast<size_t>(pair) * (kInter / 32u) + b] == 0.0f);
            VJ_CHECK(act2.easum[static_cast<size_t>(pair) * (kInter / 32u) + b] == 0);
        }
    }
    std::vector<float> pre1, pre2;
    if (M <= 4u) {
        host_down<4u>(M, prep.ids.data(), prep.down_w.data(), act1, hw.down, hw.sh_down, pre1, false, c1);
        host_down<4u>(M, prep.ids.data(), prep.down_w.data(), act2, hw.down, hw.sh_down, pre2, true, c2);
    } else {
        host_down<6u>(M, prep.ids.data(), prep.down_w.data(), act1, hw.down, hw.sh_down, pre1, false, c1);
        host_down<6u>(M, prep.ids.data(), prep.down_w.data(), act2, hw.down, hw.sh_down, pre2, true, c2);
    }
    const double pre_err = max_abs_diff(pre1, pre2);
    VJ_CHECK(pre_err <= 1e-5);
    VJ_CHECK(c2.gu_staged_blocks <= c1.gu_staged_blocks);
    if (M <= 4u) VJ_CHECK(c2.down_weight_loads <= c1.down_weight_loads);
    else VJ_CHECK(c2.down_weight_loads == c1.down_weight_loads);
    VJ_CHECK(c1.union_routed == c2.union_routed);
    if (cfg.enabled) VJ_CHECK(prep.dropped_pairs > 0u);
    std::printf("%-18s M=%u cp=%u fuse=%u union=%u drop=%u GU-staged %llu->%llu down-loads %llu->%llu "
                "max_abs_err pre=%.3g eas=%.3g: PASS\n",
                name, M, cfg.enabled ? 1u : 0u, fused_q ? 1u : 0u, c1.union_routed, prep.dropped_pairs,
                (unsigned long long)c1.gu_staged_blocks, (unsigned long long)c2.gu_staged_blocks,
                (unsigned long long)c1.down_weight_loads, (unsigned long long)c2.down_weight_loads,
                pre_err, eas_err);
}

void test_default_off() {
    ::unsetenv("VJ_DS41_VERIFY_MOE_V2");
    VJ_CHECK(!vmds41::verify_moe_v2_on());
    VJ_CHECK(!vmds41::verify_moe_v2_object_enabled(vmds41::kVerifyM4V2Object));
    VJ_CHECK(!vmds41::verify_moe_v2_object_enabled(vmds41::kVerifyM6V2Object));
    VJ_CHECK(vmds41::verify_moe_v2_object_enabled("vj_ds41_verify_m4.hsaco"));
    VJ_CHECK(vmds41::verify_moe_v2_object_enabled("vj_ds41_verify_m6.hsaco"));
    for (const char* off : {"0", "off", "false", "no", ""}) {
        ::setenv("VJ_DS41_VERIFY_MOE_V2", off, 1);
        VJ_CHECK(!vmds41::verify_moe_v2_on());
        VJ_CHECK(!vmds41::verify_moe_v2_object_enabled(vmds41::kVerifyM4V2Object));
        VJ_CHECK(!vmds41::verify_moe_v2_object_enabled(vmds41::kVerifyM6V2Object));
    }
    ::setenv("VJ_DS41_VERIFY_MOE_V2", "1", 1);
    VJ_CHECK(vmds41::verify_moe_v2_on());
    VJ_CHECK(vmds41::verify_moe_v2_object_enabled(vmds41::kVerifyM4V2Object));
    VJ_CHECK(vmds41::verify_moe_v2_object_enabled(vmds41::kVerifyM6V2Object));
    ::unsetenv("VJ_DS41_VERIFY_MOE_V2");
    // v1 ABI and LDS constants are untouched by the opt-in v2 object.
    VJ_CHECK(sizeof(VerifyGuMArgs) == 176 && sizeof(VerifyDownMArgs) == 272);
    VJ_CHECK(verify_gu_lds_bytes(4u) == 6912u && verify_down_total_lds_bytes(4u) == 10180u);
    VJ_CHECK(verify_down_total_lds_bytes(6u) == 15268u);
    std::printf("default-off env/object gate (v2 never enabled without VJ_DS41_VERIFY_MOE_V2=1): PASS\n");
}

std::string find_hsaco(const char* name) {
    for (const char* env : {"VJ_DS41_VERIFY_HSACO_DIR", "VJ_HSACO_DIR", "VEGAJET_HSACO_DIR"}) {
        if (const char* d = std::getenv(env); d && *d) {
            const std::string cand = std::string(d) + "/" + name;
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

void check_hsaco_v2(const char* name, uint32_t max_vgpr, uint32_t max_lds, const char* sym_gu, const char* sym_dn,
                    const char* forbidden0, const char* forbidden1) {
    const std::string path = find_hsaco(name);
    if (path.empty()) {
        std::printf("hsaco v2 audit            %s absent (CPU-only build): skipped\n", name);
        return;
    }
    vegajet::bundle::Gfx906Budget bud;
    bud.max_vgpr = max_vgpr;
    bud.max_lds_bytes = max_lds;
    bud.max_private_bytes = 0;
    bud.wavefront_size = 64;
    const auto rep = vegajet::bundle::inspect_code_object_file(path, bud);
    VJ_CHECK(rep.ok && rep.error.empty() && rep.kernels.size() == 2u);
    bool saw_gu = false, saw_dn = false;
    for (const auto& k : rep.kernels) {
        VJ_CHECK(k.vgpr_count <= max_vgpr);
        VJ_CHECK(k.group_segment_fixed_size <= max_lds);
        VJ_CHECK(k.private_segment_fixed_size == 0u);
        VJ_CHECK(k.wavefront_size == 64u);
        VJ_CHECK(k.name != forbidden0 && k.name != forbidden1);
        if (k.name == sym_gu) saw_gu = true;
        if (k.name == sym_dn) saw_dn = true;
    }
    VJ_CHECK(saw_gu && saw_dn);
    const auto isa = vegajet::isa::scan_code_object_file(path);
    VJ_CHECK(isa.ok && isa.errors.empty() && isa.findings.empty());
    VJ_CHECK(isa.mubuf_lds_dword == 0u);
    std::printf("hsaco v2 audit            %s (2 kernels %s/%s, VGPR<=%u, LDS<=%u, 0-spill, lds_dword=0): PASS\n",
                name, sym_gu, sym_dn, max_vgpr, max_lds);
}

}  // namespace

int main() {
    test_default_off();
    check_hsaco_v2("vj_ds41_verify_m4_v2.hsaco", 40u, 12288u, "vj_verify_gu_m4_v2", "vj_verify_down_m4_v2",
                   "vj_verify_gu_m4", "vj_verify_down_m4");
    check_hsaco_v2("vj_ds41_verify_m6_v2.hsaco", 48u, 16099u, "vj_verify_gu_m6_v2", "vj_verify_down_m6_v2",
                   "vj_verify_gu_m6", "vj_verify_down_m6");
    const HostWeights hw = build_weights();
    vjcoprune::Config cp_off;
    cp_off.enabled = false;
    vjcoprune::Config cp_on;
    cp_on.enabled = true; cp_on.k_min = 2u; cp_on.max_unique = 4u; cp_on.w_min = 0.0f;
    for (uint32_t M = 2u; M <= 6u; ++M) {
        struct Case { const char* name; int pattern; vjcoprune::Config cfg; bool fused; };
        // CoPrune ON: k_min=2 keeps the two shared core experts; max_unique=4 (< unique) drops residual tails.
        const Case cases[] = {
            {"all_shared", 0, cp_off, false},
            {"same_expert_diff", 1, cp_off, false},
            {"half_shared_topp", 2, cp_off, false},
            {"half_shared_cp", 2, cp_on, false},
        };
        for (const Case& cs : cases) {
            std::vector<int32_t> ids;
            std::vector<float> w;
            make_pattern(M, cs.pattern, ids, w);
            const auto tokens = make_tokens(M, ids, w);
            check_case(cs.name, M, tokens, hw, cs.cfg, cs.fused);
        }
        if (M == 4u || M == 6u) {
            std::vector<int32_t> ids;
            std::vector<float> w;
            make_pattern(M, 2, ids, w);
            const auto tokens = make_tokens(M, ids, w);
            check_case("half_shared_fusedq", M, tokens, hw, cp_off, true);
        }
    }
    std::printf("DS41 verify MoE v2 CPU parity/gate test PASS\n");
    return 0;
}
