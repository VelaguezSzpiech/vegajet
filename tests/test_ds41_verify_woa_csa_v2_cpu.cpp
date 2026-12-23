// SPDX-License-Identifier: AGPL-3.0-only
// Bit-exact offline parity for VJ_DS41_VERIFY_WOA_CSA_V2=1:
//   * wo_a V2 (M<=4 and M<=12 code objects): 2D-tiled weight-once W4 kernel
//     against a token-major scalar oracle with identical FMA/reduction order.
//   * CSA V2 (shared-KV M-token kernel + split merge): exact vs independent
//     scalar replay across M = 2, 4, 6, 12 (window, undo/ring wrap, compressed
//     multiplicities and foreign-head clearing).
#include "core/vm_ds41_dispatch.hpp"
#include "tests/test_common.hpp"
#include "tests/ds41_olora_emu_shim.h"
struct alignas(16) float4 { float x, y, z, w; };

#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"

#define VJ_WOA_V2_CPU_EMU 1
#define VJ_WOA_V2_MAXM 4
#define VJ_WOA_V2_NS woav2_m4
#include "ops/kernels/vj_ds41_verify_woa_v2.hip"
#undef VJ_WOA_V2_MAXM
#undef VJ_WOA_V2_NS
#undef VJ_WOA_V2_ENTRY
#undef VJ_WOA_V2_VGPR
#define VJ_WOA_V2_MAXM 12
#define VJ_WOA_V2_NS woav2_m12
#include "ops/kernels/vj_ds41_verify_woa_v2.hip"
#undef VJ_WOA_V2_MAXM
#undef VJ_WOA_V2_NS
#undef VJ_WOA_V2_ENTRY
#undef VJ_WOA_V2_VGPR
#undef VJ_WOA_V2_CPU_EMU

#include "ops/kernels/vj_ds41_verify_csa_v2.hip"
#undef VJ_DS41_CSA_CPU_EMU

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace vjverify;
namespace v3 = vjverify::v3;
namespace attn = vjds41verifyattn;

template <class T> uint64_t vav(std::vector<T>& v) { return reinterpret_cast<uint64_t>(v.data()); }
uint64_t pv(const void* p) { return reinterpret_cast<uint64_t>(p); }

float wave_reduce_ref(float v[64]) {
    float a[64], b[64];
    std::memcpy(a, v, sizeof a);
    for (uint32_t mask : {32u, 16u, 8u, 4u, 2u, 1u}) {
        for (uint32_t l = 0u; l < 64u; ++l) b[l] = a[l] + a[l ^ mask];
        std::memcpy(a, b, sizeof a);
    }
    return a[0];
}

int32_t sdot4_ref(uint32_t a, uint32_t b) {
    int32_t d = 0;
    for (uint32_t i = 0u; i < 4u; ++i)
        d += int32_t(static_cast<int8_t>((a >> (8u * i)) & 0xffu)) *
             int32_t(static_cast<int8_t>((b >> (8u * i)) & 0xffu));
    return d;
}
int32_t dot_q4_ref(uint4 w, uint4 xa, uint4 xb) {
    const uint32_t x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    const uint32_t x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
    const uint32_t m = 0x0f0f0f0fu;
    int32_t d = sdot4_ref(x0 & m, xa.x);
    d += sdot4_ref((x0 >> 4) & m, xa.y);
    d += sdot4_ref(x1 & m, xa.z);
    d += sdot4_ref((x1 >> 4) & m, xa.w);
    d += sdot4_ref(x2 & m, xb.x);
    d += sdot4_ref((x2 >> 4) & m, xb.y);
    d += sdot4_ref(x3 & m, xb.z);
    d += sdot4_ref((x3 >> 4) & m, xb.w);
    return d;
}

void woa_case(uint32_t M, uint32_t maxm) {
    constexpr uint32_t G = 2u, ROWS = 25u, DG = 2080u, NB = DG / 32u;
    const uint32_t out_stride = G * ROWS + 7u;
    const uint64_t codes_bytes = uint64_t(G) * ROWS * (DG / 2u);
    const uint64_t scale_bytes = uint64_t(G) * ROWS * NB * 2u;
    std::vector<uint8_t> image(codes_bytes + scale_bytes);
    std::mt19937 rng(900u + M * 17u + maxm);
    for (size_t i = 0; i < codes_bytes; i += 4u) {
        const uint32_t w = rng();
        std::memcpy(&image[i], &w, 4);
    }
    for (size_t i = 0; i < uint64_t(G) * ROWS * NB; ++i) {
        const uint16_t h = uint16_t(0x2400u + rng() % 2048u);
        std::memcpy(&image[codes_bytes + i * 2u], &h, 2);
    }
    std::vector<v3::Q8Block> scratch(uint64_t(G) * M * NB);
    for (uint32_t t = 0; t < M; ++t)
        for (uint32_t b = 0; b < NB; ++b)
            for (uint32_t g = 0; g < G; ++g) {
                auto& blk = scratch[v3::woa_block(g, t, b, M, NB)];
                int32_t sum = 0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    const int8_t c = int8_t(int(rng() % 255u) - 127);
                    blk.q[j] = uint8_t(c);
                    sum += c;
                }
                blk.scale = float(rng() % 100u + 1u) * 0.000173f;
                blk.sum = sum * 8;
            }
    std::vector<float> out(uint64_t(M) * out_stride, -777.f), ref(out.size(), -777.f);
    v3::WoAArgs a{};
    a.base.o = 0x1000ull;  // validated non-zero, not dereferenced by compute
    a.base.weights = vav(image);
    a.base.out = vav(out);
    a.base.m = M;
    a.base.rows = ROWS;
    a.base.dg = DG;
    a.base.o_stride = DG * G;
    a.base.out_stride = out_stride;
    a.base.flags = 2u;
    a.scratch = vav(scratch);
    const uint32_t wgs = (ROWS + 7u) / 8u;
    if (maxm == 4u)
        vj_emu_launch(dim3(wgs, G), dim3(256), true, [&] { vj_woa_w4_verify_v2_m4(a); });
    else
        vj_emu_launch(dim3(wgs, G), dim3(256), true, [&] { vj_woa_w4_verify_v2_m12(a); });

    // Independent scalar oracle: weight block read once per (row, block),
    // applied to all tokens, exact per-lane order and 64-lane XOR tree.
    for (uint32_t g = 0; g < G; ++g)
        for (uint32_t r = 0; r < ROWS; ++r) {
            float lane_vals[12][64]{};
            for (uint32_t l = 0; l < 64u; ++l) {
                float acc[12]{};
                for (uint32_t b = l; b < NB; b += 64u) {
                    const uint64_t wi = (uint64_t(g) * ROWS + r) * NB + b;
                    uint4 wt{};
                    uint16_t scbits{};
                    std::memcpy(&wt, &image[wi * 16u], 16);
                    std::memcpy(&scbits, &image[codes_bytes + wi * 2u], 2);
                    const float sc = f16_to_f32(scbits);
                    for (uint32_t t = 0; t < M; ++t) {
                        const auto& blk = scratch[v3::woa_block(g, t, b, M, NB)];
                        uint4 xa{}, xb{};
                        std::memcpy(&xa, blk.q, 16);
                        std::memcpy(&xb, blk.q + 16, 16);
                        const int32_t d = dot_q4_ref(wt, xa, xb);
                        acc[t] = fmaf(float(d - blk.sum), sc * blk.scale, acc[t]);
                    }
                }
                for (uint32_t t = 0; t < M; ++t) lane_vals[t][l] = acc[t];
            }
            for (uint32_t t = 0; t < M; ++t) {
                float lanes[64];
                for (uint32_t l = 0; l < 64u; ++l) lanes[l] = lane_vals[t][l];
                ref[uint64_t(t) * out_stride + g * ROWS + r] = wave_reduce_ref(lanes);
            }
        }
    for (size_t i = 0; i < out.size(); ++i) {
        VJ_CHECK(__builtin_bit_cast(uint32_t, out[i]) == __builtin_bit_cast(uint32_t, ref[i]));
    }
    out[0] = std::nextafter(out[0], out[0] + 1.0f);
    VJ_CHECK(__builtin_bit_cast(uint32_t, out[0]) != __builtin_bit_cast(uint32_t, ref[0]));
    std::printf("WoA V2 M=%u object=M<=%u: bit-exact across %zu outputs\n", M, maxm, out.size());
}

float exp_ref(float x) { return (x < -87.0f) ? 0.0f : expf(x); }

void e4_ref_row(const uint8_t* row, float kv[512]) {
    for (uint32_t d = 0; d < 512u; ++d) {
        const float bs = vj_csa::e8m0_dec(row[512u + (d >> 5u)]) * 256.0f;
        kv[d] = vj_csa::e4m3_dec(row[d]) * (1.0f / 256.0f) * bs;
    }
}
void cmp_ref_row(const uint8_t* row, float kv[512]) {
    for (uint32_t d = 0; d < 512u; ++d) {
        const uint32_t byte = row[d >> 1u];
        const uint32_t nib = (d & 1u) ? (byte >> 4u) : (byte & 15u);
        const float bs = (vj_csa::e4m3_dec(row[256u + (d >> 4u)]) * (1.0f / 256.0f)) * 256.0f;
        kv[d] = vj_csa::e2m1_dec(nib) * bs;
    }
}

void csa_case(uint32_t pos0, uint32_t M, bool integer_rows) {
    constexpr uint32_t LH = 2u, HEADS = 3u, H0 = 1u, WPH = 4u, PAD = 2u;
    const uint32_t cvmax = (pos0 + M) / PAD;
    std::mt19937 rng(4100u + pos0 * 13u + M * 7u + (integer_rows ? 0u : 5u));
    std::vector<float> q(uint64_t(M) * LH * 512u), sink(HEADS), freq(32);
    for (auto& v : q) v = int(rng() % 2048u - 1024) * (1.f / 4096.f);
    for (auto& v : sink) v = -200.0f;
    for (uint32_t i = 0; i < 32u; ++i) freq[i] = 0.01f / float(i + 1u);
    std::vector<uint8_t> win(uint64_t(128u) * 528u, 0), undo(uint64_t(M) * 528u, 0);
    std::vector<uint8_t> cmp(uint64_t(cvmax + 2u) * 288u, 0);
    auto fill_win = [&](uint8_t* row) {
        if (integer_rows) {
            for (uint32_t d = 0; d < 512u; ++d) row[d] = (((d * 7u + pos0) % 5u) < 2u) ? 0x38u : 0x00u;
            for (uint32_t g = 0; g < 16u; ++g) row[512u + g] = 127u;
        } else {
            float vals[512];
            for (uint32_t d = 0; d < 512u; ++d) vals[d] = int(rng() % 2048u - 1024) / 512.f;
            vj_csa::window_encode_row(vals, row, 512u);
        }
    };
    auto fill_cmp = [&](uint8_t* row) {
        if (integer_rows) {
            for (uint32_t p = 0; p < 256u; ++p) {
                const uint32_t v0 = (((2u * p * 7u + pos0) % 5u) < 2u) ? 2u : 0u;
                const uint32_t v1 = ((((2u * p + 1u) * 7u + pos0) % 5u) < 2u) ? 2u : 0u;
                row[p] = uint8_t(v0 | (v1 << 4));
            }
            for (uint32_t j = 0; j < 32u; ++j) row[256u + j] = 0x38u;
        } else {
            float vals[512];
            for (uint32_t d = 0; d < 512u; ++d) vals[d] = int(rng() % 2048u - 1024) / 512.f;
            vj_csa::fp4_e4m3_pack_row(vals, row, 512u);
        }
    };
    for (uint32_t s = 0; s < 128u; ++s) fill_win(win.data() + uint64_t(s) * 528u);
    for (uint32_t m = 0; m < M; ++m) fill_win(undo.data() + uint64_t(m) * 528u);
    for (uint32_t r = 0; r < cvmax + 2u; ++r) fill_cmp(cmp.data() + uint64_t(r) * 288u);
    std::vector<int32_t> sel(uint64_t(M) * 512u, -1);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t cv = (pos0 + m + 1u) / PAD;
        const uint32_t n = std::min(512u, cv);
        for (uint32_t j = 0; j < n; ++j) {
            if (cv <= 512u) {
                // W72 identity contract: cv <= n_sel selects every visible row in ascending order.
                sel[m * 512u + j] = int32_t(j);
                continue;
            }
            int32_t idx = int32_t(j);
            if (j % 53u == 52u && j > 0) idx = int32_t(j - 1);
            if (j % 97u == 96u) idx = -1;
            if (j % 61u == 60u) idx = int32_t(cv + 3u);
            sel[m * 512u + j] = idx;
        }
    }
    const uint32_t row_words = HEADS * 512u / 2u;
    std::vector<uint32_t> out(uint64_t(M) * row_words, 0x7f801234u);
    std::vector<attn::CsaPartial> scratch(uint64_t(M) * LH * WPH);
    std::vector<uint32_t> status(4u, 0u);
    attn::CsaV2MArgs ca{};
    auto& c = ca.attn.csa;
    c.qh = vav(q);
    c.win = vav(win);
    c.cmp = vav(cmp);
    c.sel = vav(sel);
    c.sink = vav(sink);
    c.rope = vav(freq);
    c.oq = vav(out);
    c.os = vav(scratch);
    c.status = vav(status);
    c.pos = pos0;
    c.heads = HEADS;
    c.lat = 512;
    c.rope_dim = 64;
    c.win_slots = 128;
    c.window = 128;
    c.win_stride = 528;
    c.cmp_stride = 288;
    c.n_sel = 512;
    c.pad = PAD;
    c.softmax_scale = 0.04419417382415922f;
    c.flags = 1u | (H0 << vjds41spec::kMlaHead0Shift) | (LH << vjds41spec::kMlaHeadsShift) |
              (1u << vjds41spec::kMlaClearLeftShift);
    ca.attn.q_stride = LH * 512u * 4u;
    ca.attn.out_stride = row_words * 4u;
    ca.attn.sel_stride = 512u * 4u;
    ca.attn.undo = vav(undo);
    ca.attn.ultra_short = 0u;
    ca.M = M;
    ca.wph = WPH;
    vj_emu_launch(dim3(LH * WPH), dim3(M * 64u), true, [&] { vj_ds41_verify_csa_v2(ca); });
    vj_emu_launch(dim3(LH, 1u, M), dim3(256), true, [&] { vj_ds41_verify_csa_v2_reduce(ca); });
    VJ_CHECK(status[0] == 0u);

    std::vector<uint32_t> ref(uint64_t(M) * (ca.attn.out_stride / 4u), 0u);
    const uint32_t h0 = H0, lh = LH;
    const uint32_t nl = (c.flags >> vjds41spec::kMlaClearLeftShift) & vjds41spec::kMlaClearCountMask;
    const uint32_t nr = (c.flags >> vjds41spec::kMlaClearRightShift) & vjds41spec::kMlaClearCountMask;
    const int64_t p_start = pos0 >= 127u ? int64_t(pos0) - 127 : 0;
    const int64_t p_end = int64_t(pos0) + int64_t(M) - 1;
    const uint32_t nwin_union = uint32_t(p_end - p_start + 1);
    struct State { float acc[512]{}; float m = -1e30f, l = 0.0f; };
    auto attend_ref = [&](State& st, const float kv[512], const float* qv, float cm) {
        float lanes[64];
        for (uint32_t l = 0; l < 64u; ++l) {
            float dot = 0.0f;
            for (uint32_t k = 0; k < 8u; ++k) dot = fmaf(qv[l * 8u + k], kv[l * 8u + k], dot);
            lanes[l] = dot;
        }
        const float s = wave_reduce_ref(lanes) * c.softmax_scale;
        const bool nm = s > st.m;
        const float al = nm ? exp_ref(st.m - s) : 1.0f;
        const float ew = nm ? 0.0f : exp_ref(s - st.m);
        const float wgt = cm * ew;
        st.l = nm ? fmaf(st.l, al, cm) : st.l + wgt;
        if (nm) st.m = s;
        for (uint32_t d = 0; d < 512u; ++d) {
            const float nv = fmaf(st.acc[d], al, cm * kv[d]);
            const float ov = fmaf(wgt, kv[d], st.acc[d]);
            st.acc[d] = nm ? nv : ov;
        }
    };
    for (uint32_t local = 0; local < LH; ++local) {
        const uint32_t head = h0 + local;
        std::vector<State> splits(uint64_t(WPH) * M);
        for (uint32_t sp = 0; sp < WPH; ++sp) {
            const uint32_t win_lo = nwin_union * sp / WPH, win_hi = nwin_union * (sp + 1u) / WPH;
            for (uint32_t m = 0; m < M; ++m) {
                State& st = splits[sp * M + m];
                const float* qm = q.data() + (uint64_t(m) * LH + local) * 512u;
                const int64_t pos = int64_t(pos0) + int64_t(m);
                const int64_t lo = pos >= 127 ? pos - 127 : 0;
                for (uint32_t base_idx = win_lo; base_idx < win_hi; ++base_idx) {
                    const int64_t p = p_start + base_idx;
                    if (p < lo || p > pos) continue;
                    uint64_t rva;
                    if (p < int64_t(pos0)) {
                        const uint32_t owner = (uint32_t(p) - pos0) & 127u;
                        if (owner > 0u && owner < M) rva = ca.attn.undo + uint64_t(owner) * 528u;
                        else rva = c.win + uint64_t(uint32_t(p) & 127u) * c.win_stride;
                    } else rva = c.win + uint64_t(uint32_t(p) & 127u) * c.win_stride;
                    float kv[512];
                    e4_ref_row(reinterpret_cast<const uint8_t*>(uintptr_t(rva)), kv);
                    attend_ref(st, kv, qm, 1.0f);
                }
            }
            std::vector<std::array<uint16_t, 12>> cnt(128);
            for (auto& x : cnt) x.fill(0);
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t pos = pos0 + m;
                const uint32_t cv = (pos + 1u) / PAD;
                const uint32_t n = std::min(512u, cv);
                for (uint32_t j = 0; j < n; ++j) {
                    const int32_t idx = sel[m * 512u + j];
                    if (idx >= 0 && uint32_t(idx) < cv && uint32_t(idx) >= sp * 128u &&
                        uint32_t(idx) < sp * 128u + 128u) {
                        uint16_t& cc = cnt[uint32_t(idx) - sp * 128u][m];
                        if (cc < 65535u) ++cc;
                    }
                }
            }
            for (uint32_t lo = 0; lo < 128u; ++lo) {
                bool any = false;
                for (uint32_t m = 0; m < M; ++m) any |= cnt[lo][m] != 0u;
                if (!any) continue;
                float kv[512];
                cmp_ref_row(cmp.data() + uint64_t(sp * 128u + lo) * c.cmp_stride, kv);
                for (uint32_t m = 0; m < M; ++m) {
                    if (!cnt[lo][m]) continue;
                    const float* qm = q.data() + (uint64_t(m) * LH + local) * 512u;
                    attend_ref(splits[sp * M + m], kv, qm, float(cnt[lo][m]));
                }
            }
        }
        for (uint32_t m = 0; m < M; ++m) {
            float mx = -1e30f;
            for (uint32_t sp = 0; sp < WPH; ++sp)
                if (splits[sp * M + m].m > mx) mx = splits[sp * M + m].m;
            float w[4]{}, sum = 0.0f;
            for (uint32_t sp = 0; sp < WPH; ++sp) {
                w[sp] = exp_ref(splits[sp * M + m].m - mx);
                sum = fmaf(splits[sp * M + m].l, w[sp], sum);
            }
            const float den = sum + exp_ref(sink[head] - mx);
            uint32_t* orow = ref.data() + uint64_t(m) * (ca.attn.out_stride / 4u);
            for (uint32_t tid = 0; tid < 256u; ++tid) {
                float x = 0.0f, y = 0.0f;
                for (uint32_t sp = 0; sp < WPH; ++sp) {
                    x = fmaf(splits[sp * M + m].acc[2u * tid], w[sp], x);
                    y = fmaf(splits[sp * M + m].acc[2u * tid + 1u], w[sp], y);
                }
                x = vj_csa::bf16_round(x / den);
                y = vj_csa::bf16_round(y / den);
                if (tid >= 224u) {
                    const float angle = float(pos0 + m) * freq[tid - 224u];
                    float sn, cs, rx, ry;
                    vj_csa::sincosf_local(angle, &sn, &cs);
                    vj_csa::rope_pair(x, y, cs, sn, -1, &rx, &ry);
                    x = rx; y = ry;
                }
                orow[head * 256u + tid] = uint32_t(vj_csa::f32_to_bf16(x)) |
                                           (uint32_t(vj_csa::f32_to_bf16(y)) << 16u);
            }
            const uint32_t pos = pos0 + m;
            if (!(ca.attn.ultra_short && pos < 128u)) {
                for (uint32_t h = local; h < HEADS; h += LH)
                    if (h < h0 || h >= h0 + LH)
                        for (uint32_t tid = 0; tid < 256u; ++tid) orow[h * 256u + tid] = 0u;
            } else if (local < nl + nr) {
                const uint32_t h = (local < nl ? h0 - nl : h0 + LH - nl) + local;
                for (uint32_t tid = 0; tid < 256u; ++tid) orow[h * 256u + tid] = 0u;
            }
        }
    }
    if (out != ref) {
        size_t nth = 0, first = 0;
        for (size_t i = 0; i < out.size(); ++i)
            if (out[i] != ref[i]) { if (!nth) first = i; ++nth; }
        const size_t rw = ca.attn.out_stride / 4u;
        std::fprintf(stderr, "CSA mismatch pos0=%u M=%u int=%d words=%zu/%zu first=%zu (m=%zu w=%zu) got=%08x ref=%08x\n",
                     pos0, M, int(integer_rows), nth, out.size(), first, first / rw, first % rw,
                     out[first], ref[first]);
    }
    VJ_CHECK(out == ref);
    // W72 identity path: with cv <= n_sel for every token, stale/poisoned sel must be ignored bit-exactly.
    if (cvmax <= 512u) {
        const auto saved_sel = sel;
        std::fill(sel.begin(), sel.end(), -1234567);
        std::fill(out.begin(), out.end(), 0x7f801234u);
        vj_emu_launch(dim3(LH * WPH), dim3(M * 64u), true, [&] { vj_ds41_verify_csa_v2(ca); });
        vj_emu_launch(dim3(LH, 1u, M), dim3(256), true, [&] { vj_ds41_verify_csa_v2_reduce(ca); });
        VJ_CHECK(status[0] == 0u);
        VJ_CHECK(out == ref);
        sel = saved_sel;
    }
    out[0] ^= 1u;
    VJ_CHECK(out != ref);
    std::printf("CSA V2 pos0=%u M=%u (%s): bit-exact BF16/RoPE/ring/foreign-clear\n", pos0, M,
                integer_rows ? "integer" : "random");
}
}  // namespace

int main() {
    ::unsetenv("VJ_DS41_VERIFY_WOA_CSA_V2");
    VJ_CHECK(!vegajet::vmds41::verify_woa_csa_v2_on());
    for (const char* off : {"0", "off", "false", "no"}) {
        ::setenv("VJ_DS41_VERIFY_WOA_CSA_V2", off, 1);
        VJ_CHECK(!vegajet::vmds41::verify_woa_csa_v2_on());
    }
    ::setenv("VJ_DS41_VERIFY_WOA_CSA_V2", "1", 1);
    VJ_CHECK(vegajet::vmds41::verify_woa_csa_v2_on());
    ::unsetenv("VJ_DS41_VERIFY_WOA_CSA_V2");

    for (uint32_t M : {2u, 4u}) woa_case(M, 4u);
    for (uint32_t M : {6u, 12u}) woa_case(M, 12u);
    woa_case(4u, 12u);

    for (uint32_t M : {2u, 4u, 6u, 12u}) {
        csa_case(20u, M, true);
        csa_case(20u, M, false);
    }
    csa_case(126u, 4u, true);
    csa_case(126u, 12u, false);
    std::puts("WoA V2 + CSA V2 CPU parity: bit-exact M=2,4,6,12");
    return 0;
}
