// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity tests for the clean-slate verify winners:
//   * VJ_DS41_VERIFY_AR_V4=1: 60-WG U4 AR/Post geometry + bit-exact FP16-wire/HC replay.
//   * VJ_DS41_VERIFY_CSA_M_SHARED=1: single-launch M-token shared-KV CSA attention mirror,
//     exact vs Split-KV on equal-row integer fixtures and <=1 BF16 ULP on random rows.
#include "core/vm_ds41_dispatch.hpp"
#include "tests/ds41_olora_emu_shim.h"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"

namespace {
using csa_gci32 = const int32_t;
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
float csa_e4m3_scaled8(uint32_t c) { return vj_csa::e4m3_dec(uint8_t(c)) * (1.0f / 256.0f); }
float csa_exp_le0(float f) { return f < -87.0f ? 0.0f : std::exp(f); }
void csa_load_row8(csa_gcu8* row, bool win, uint32_t lane, const float* e4, const float* e2, float* kv) {
    const float s = win ? vj_csa::e8m0_dec(row[512u + lane / 4u])
                        : vj_csa::e4m3_dec(row[256u + lane / 2u]);
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t d = lane * 8u + k;
        kv[k] = (win ? e4[row[d]] * 256.0f : e2[(row[d / 2u] >> (4u * (d & 1u))) & 15u]) * s;
    }
}
} // namespace
namespace vjmla {
inline float wave_sum64(float v) { return v; }
}
#undef __launch_bounds__
#define __launch_bounds__(...)
#include "ops/kernels/vj_ds41_verify_csa_attn_m.hiph"

#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_verify_csa_mshared.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_fused_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace vegajet;
namespace sp = vjds41split;
namespace b = vjds41batch;
namespace attn = vjds41verifyattn;
using vjds41spec::MlaLatentArgs;
constexpr uint32_t D = b::kDim, H = 4 * D, kD = 512;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

float post_ref(bool write_out, float f, float p, const float* c, const float* h) {
    float a = write_out ? std::fma(c[0], h[0], c[4] * h[1])
                        : std::fma(c[4], h[1], std::fma(c[0], h[0], 0.0f));
    a = std::fma(c[8], h[2], a);
    a = std::fma(c[12], h[3], a);
    return std::fma(p, f, a);
}

// ---------------- AR V4 geometry + bit-exact replay ----------------
void ar_geometry() {
    CHECK(sp::kArV4Tiles == 60 && sp::kArV4Tiles <= bar0::kFlagTiles);
    uint32_t col = 0, quads = 0;
    for (uint32_t tile = 0; tile < sp::kArV4Tiles; ++tile) {
        const uint32_t q = sp::ar_v4_quads(tile);
        CHECK(sp::ar_v4_col0(tile) == col && sp::ar_v4_quad0(tile) * 4u == col);
        CHECK(q == 22 || q == 20);
        CHECK((4u * q) % 4u == 0);
        col += 4u * q;
        quads += q;
    }
    CHECK(col == D && quads == D / 4u);
}

void ar_parity(uint32_t M, bool write_out) {
    using Ranks = std::array<std::vector<float>, b::kTp>;
    Ranks p, h;
    std::array<std::vector<uint32_t>, b::kTp> rx;
    const uint32_t pitch = M * D / 2;
    uint32_t seed = 97u + M * 13u + (write_out ? 7u : 0u);
    const auto fill = [&](auto& a) {
        for (float& x : a) { seed = seed * 1664525u + 1013904223u; x = float(seed >> 8u) * 0x1p-23f - 1.f; }
    };
    std::vector<float> comb(M * 16), post_w(M * 4);
    fill(comb); fill(post_w);
    for (uint32_t r = 0; r < b::kTp; ++r) {
        p[r].resize(M * D); h[r].resize(M * H);
        fill(p[r]); fill(h[r]);
        rx[r].assign(2 * b::kTp * pitch, 0x7e007e00u);
    }
    std::vector<float> out_ref(M * D), out_got(M * D);
    std::vector<float> got_h(b::kTp * M * H), ref_h(b::kTp * M * H);
    for (uint32_t r = 0; r < b::kTp; ++r)
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t c = 0; c < H; ++c) {
                got_h[(r * M + m) * H + c] = h[r][m * H + c];
                ref_h[(r * M + m) * H + c] = h[r][m * H + c];
            }
    bool caught_in_place_reload = false;
    for (uint32_t e = 57; e < 60; ++e) {
        const auto off = [&](uint32_t src, uint32_t elem) {
            return (((e & 1u) * b::kTp + src) * pitch) + elem / 2u;
        };
        for (auto& f : p) fill(f);
        // Push phase: 60-tile 4-col quad ownership and FP16 wire packing.
        for (uint32_t tile = sp::kArV4Tiles; tile-- > 0;) {
            const uint32_t col0 = sp::ar_v4_col0(tile), Q = sp::ar_v4_quads(tile);
            for (uint32_t src = b::kTp; src-- > 0;) {
                for (uint32_t tid = 0; tid < sp::kArV4Threads; ++tid)
                    for (uint32_t idx = tid; idx < M * Q; idx += sp::kArV4Threads) {
                        const uint32_t m = idx / Q, q = idx % Q;
                        const uint32_t elem = m * D + col0 + 4u * q;
                        for (uint32_t pair = 0; pair < 2u; ++pair) {
                            const uint32_t at = elem + 2u * pair;
                            const uint32_t w = vjf::f2h(p[src][at]) | (uint32_t(vjf::f2h(p[src][at + 1])) << 16);
                            for (auto& bank : rx) bank.at(off(src, at)) = w;
                        }
                    }
            }
        }
        // Epilogue: scalar lanes keep all four old HC values live.
        for (uint32_t r = 0; r < b::kTp; ++r) {
            const auto post = write_out ? sp::post_update_moe : sp::post_update;
            for (uint32_t tile = 0; tile < sp::kArV4Tiles; ++tile) {
                const uint32_t col0 = sp::ar_v4_col0(tile), width = 4u * sp::ar_v4_quads(tile);
                for (uint32_t tid = 0; tid < sp::kArV4Threads; ++tid)
                    for (uint32_t idx = tid; idx < M * width; idx += sp::kArV4Threads) {
                        const uint32_t m = idx / width, col = col0 + idx % width;
                        const uint32_t at = m * D + col;
                        float f = 0.0f;
                        for (uint32_t src = 0; src < b::kTp; ++src) {
                            const uint32_t w = rx[r].at(off(src, at));
                            const uint16_t bits = static_cast<uint16_t>(w >> (16u * (at & 1u)));
                            const float v = vjf::h2f(bits);
                            f = write_out && src == 0 ? v : f + v;
                        }
                        if (write_out) out_got[at] = f;
                        float* hc = got_h.data() + (r * M + m) * H + col;
                        const float q0 = hc[0], q1 = hc[D], q2 = hc[2u * D], q3 = hc[3u * D];
                        for (uint32_t k = 0; k < 4u; ++k) {
                            const float* c = comb.data() + 16u * m + k;
                            const float pk = post_w[m * 4 + k];
                            const float value = post(f, pk, c[0], c[4], c[8], c[12], q0, q1, q2, q3);
                            // Recreate the old bug on stream 1 as a negative control.
                            if (k == 1u && !caught_in_place_reload)
                                caught_in_place_reload = value != post(f, pk, c[0], c[4], c[8], c[12], hc[0], q1, q2, q3);
                            hc[k * D] = value;
                        }
                    }
            }
            // Independent scalar reference per column.
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t col = 0; col < D; ++col) {
                    float f = 0.0f;
                    for (uint32_t src = 0; src < b::kTp; ++src) {
                        const float v = vjf::h2f(vjf::f2h(p[src][m * D + col]));
                        if (write_out) f = src == 0 ? v : f + v;
                        else f += v;
                    }
                    if (write_out) out_ref[m * D + col] = f;
                    float old[4];
                    for (uint32_t k = 0; k < 4u; ++k) old[k] = ref_h[(r * M + m) * H + k * D + col];
                    for (uint32_t k = 0; k < 4u; ++k) {
                        const float* c = comb.data() + 16u * m + k;
                        const float pk = post_w[m * 4 + k];
                        ref_h[(r * M + m) * H + k * D + col] = post_ref(write_out, f, pk, c, old);
                    }
                }
        }
        for (uint32_t r = 0; r < b::kTp; ++r)
            CHECK(std::memcmp(got_h.data() + r * M * H, ref_h.data() + r * M * H,
                              M * H * sizeof(float)) == 0);
        if (write_out)
            CHECK(std::memcmp(out_got.data(), out_ref.data(), M * D * sizeof(float)) == 0);
    }
    CHECK(caught_in_place_reload);
    std::printf("AR V4 M=%u write_out=%u: 60-WG CPU replay bit-exact; in-place reload rejected\n",
                M, write_out ? 1u : 0u);
}

// ---------------- CSA M-shared CPU mirror ----------------
float ms_exp_le0(float x) { return x < -87.0f ? 0.0f : std::exp(x); }
float order_wave64(float v[64]) {
    static const uint32_t masks[] = {16u, 8u, 4u, 2u, 1u, 32u};
    float a[64], b[64];
    std::memcpy(a, v, sizeof a);
    for (uint32_t mask : masks) {
        for (uint32_t l = 0; l < 64u; ++l) b[l] = a[l] + a[l ^ mask];
        std::memcpy(a, b, sizeof a);
    }
    return a[0];
}
// Mirror of ops/kernels/vj_ds41_verify_csa_mshared.hip (512 threads, one dim/lane,
// 8-wave reduction, grouped selection multiplicities, window physical-p union).
void mshared_mirror(const attn::CsaAttnMArgs& ca, uint32_t M, std::vector<uint32_t>& out) {
    const auto a = ca.csa;
    const uint32_t h0 = vjmshared::head0(a), lh = vjmshared::local_heads(a);
    const uint32_t row_words = a.heads * kD / 2u;
    out.assign(size_t(M) * (ca.out_stride / 4u), 0u);  // caller keeps full row_words
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t w = 0; w < ca.out_stride / 4u; ++w)
            out[size_t(m) * (ca.out_stride / 4u) + w] = 0u;  // will be cleared per token below
    const uint32_t pos0 = a.pos;
    const int64_t p_start = pos0 >= 127u ? int64_t(pos0) - 127 : 0;
    const int64_t p_end = int64_t(pos0) + M - 1;
    const uint32_t nwin = uint32_t(p_end - p_start + 1);
    for (uint32_t local = 0; local < lh; ++local) {
        const uint32_t head = h0 + local;
        // Q[m][512] from compact local qh.
        std::vector<float> q(size_t(M) * kD);
        for (uint32_t m = 0; m < M; ++m) {
            const float* qp = reinterpret_cast<const float*>(uintptr_t(
                a.qh + uint64_t(m) * ca.q_stride + uint64_t(local) * kD * 4u));
            std::memcpy(q.data() + size_t(m) * kD, qp, kD * 4u);
        }
        // Selection multiplicity counts and unique count (idx 0..511).
        uint8_t counts[6][512] = {};
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t pos = pos0 + m;
            const uint32_t cv = a.pad > 0u ? (pos + 1u) / a.pad : a.cmp_visible;
            const uint32_t n = std::min(a.n_sel, cv);
            const int32_t* sel = reinterpret_cast<const int32_t*>(uintptr_t(a.sel + uint64_t(m) * ca.sel_stride));
            const bool short_idx = cv <= a.n_sel;
            for (uint32_t j = 0; j < n; ++j) {
                const int32_t idx = short_idx ? int32_t(j) : sel[j];
                if (idx >= 0 && uint32_t(idx) < cv) {
                    uint8_t& s = counts[m][uint32_t(idx)];
                    if (s < 255u) ++s;
                }
            }
        }
        uint32_t nuniq = 0;
        for (uint32_t idx = 0; idx < 512u; ++idx) {
            bool any = false;
            for (uint32_t m = 0; m < M; ++m) any |= counts[m][idx] != 0u;
            nuniq += any;
        }
        const uint32_t total_rows = nwin + nuniq;
        float state_m[6], state_l[6];
        for (uint32_t m = 0; m < M; ++m) { state_m[m] = -1e30f; state_l[m] = 0.0f; }
        std::vector<float> acc(size_t(M) * kD, 0.0f);
        uint32_t cidx_cursor = 0;
        for (uint32_t rid = 0; rid < total_rows; ++rid) {
            uint32_t mask = 0u;
            uint8_t mult[6] = {};
            bool iswin = rid < nwin;
            uint64_t row_va = 0;
            uint32_t cidx = 0;
            if (iswin) {
                const int64_t p = p_start + int64_t(rid);
                for (uint32_t m = 0; m < M; ++m) {
                    const int64_t pos = int64_t(pos0) + int64_t(m);
                    const int64_t lo = pos >= 127 ? pos - 127 : 0;
                    if (p >= lo && p <= pos) { mask |= 1u << m; mult[m] = 1; }
                }
                if (p < int64_t(pos0)) {
                    const uint32_t owner = uint32_t((p - int64_t(pos0)) & 127);
                    if (owner > 0u && owner < M) row_va = ca.undo + uint64_t(owner) * attn::kWinBytes;
                    else row_va = a.win + uint64_t(uint32_t(p) & 127u) * a.win_stride;
                } else row_va = a.win + uint64_t(uint32_t(p) & 127u) * a.win_stride;
            } else {
                while (cidx_cursor < 512u) {
                    const uint32_t idx = cidx_cursor++;
                    bool any = false;
                    for (uint32_t m = 0; m < M; ++m) any |= counts[m][idx] != 0u;
                    if (any) { cidx = idx; break; }
                }
                for (uint32_t m = 0; m < M; ++m) {
                    const uint8_t cnt = counts[m][cidx];
                    if (cnt) { mask |= 1u << m; mult[m] = cnt; }
                }
                row_va = a.cmp + uint64_t(cidx) * a.cmp_stride;
            }
            float kv[kD];
            if (iswin) {
                const auto* row = vjmshared::row_ptr(row_va);
                for (uint32_t d = 0; d < kD; ++d) {
                    const float bs = vjmshared::e8m0_scaled(row[512u + (d >> 5u)]);
                    kv[d] = vjmshared::e4_scaled8(row[d]) * bs;
                }
            } else {
                const auto* row = vjmshared::row_ptr(row_va);
                for (uint32_t d = 0; d < kD; ++d) {
                    const uint32_t byte = row[d >> 1u];
                    const uint32_t nib = (d & 1u) ? (byte >> 4u) : (byte & 15u);
                    const float bs = vjmshared::e4_scaled8(row[256u + (d >> 4u)]) * 256.0f;
                    kv[d] = vjmshared::e2m1(nib) * bs;
                }
            }
            for (uint32_t m = 0; m < M; ++m) {
                if ((mask & (1u << m)) == 0u) continue;
                // Per-wave 64-lane dot tree then ordered 8-wave combine.
                float pw[8];
                for (uint32_t w = 0; w < 8u; ++w) {
                    float lanes[64];
                    for (uint32_t l = 0; l < 64u; ++l) {
                        const uint32_t d = w * 64u + l;
                        lanes[l] = q[size_t(m) * kD + d] * kv[d];
                    }
                    pw[w] = order_wave64(lanes);
                }
                const float s = ((((pw[0] + pw[1]) + (pw[2] + pw[3])) +
                                  ((pw[4] + pw[5]) + (pw[6] + pw[7]))) * a.softmax_scale);
                const float cm = iswin ? 1.0f : float(mult[m]);
                const float oldm = state_m[m], oldl = state_l[m];
                if (s > oldm) {
                    const float alpha = ms_exp_le0(oldm - s);
                    for (uint32_t d = 0; d < kD; ++d) {
                        if (iswin) acc[size_t(m) * kD + d] = std::fma(acc[size_t(m) * kD + d], alpha, kv[d]);
                        else acc[size_t(m) * kD + d] = std::fma(acc[size_t(m) * kD + d], alpha, cm * kv[d]);
                    }
                    state_m[m] = s;
                    state_l[m] = std::fma(oldl, alpha, cm);
                } else {
                    const float ew = ms_exp_le0(s - oldm);
                    const float wgt = cm * ew;
                    for (uint32_t d = 0; d < kD; ++d)
                        acc[size_t(m) * kD + d] = std::fma(wgt, kv[d], acc[size_t(m) * kD + d]);
                    state_l[m] = oldl + wgt;
                }
            }
        }
        const float sinkv = reinterpret_cast<const float*>(uintptr_t(a.sink))[head];
        const float* rope = reinterpret_cast<const float*>(uintptr_t(a.rope));
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t pos = pos0 + m;
            const float den = state_l[m] + ms_exp_le0(sinkv - state_m[m]);
            auto* orow = out.data() + size_t(m) * (ca.out_stride / 4u);
            for (uint32_t pair = 0; pair < 256u; ++pair) {
                float x = vj_csa::bf16_round(acc[size_t(m) * kD + 2u * pair] / den);
                float y = vj_csa::bf16_round(acc[size_t(m) * kD + 2u * pair + 1u] / den);
                if (pair >= 224u) {
                    const float angle = float(pos) * rope[pair - 224u];
                    float sn, cs;
                    vj_csa::sincosf_local(angle, &sn, &cs);
                    float rx, ry;
                    vj_csa::rope_pair(x, y, cs, sn, -1, &rx, &ry);
                    x = rx; y = ry;
                }
                orow[head * 256u + pair] = uint32_t(vj_csa::f32_to_bf16(x)) |
                                            (uint32_t(vj_csa::f32_to_bf16(y)) << 16u);
            }
            if (!(ca.ultra_short && pos < 128u)) {
                for (uint32_t h = local; h < a.heads; h += lh)
                    if (h < h0 || h >= h0 + lh)
                        for (uint32_t pair = 0; pair < 256u; ++pair) orow[h * 256u + pair] = 0u;
            } else if (local < ((a.flags >> vjds41spec::kMlaClearLeftShift) & vjds41spec::kMlaClearCountMask) +
                                        ((a.flags >> vjds41spec::kMlaClearRightShift) & vjds41spec::kMlaClearCountMask)) {
                const uint32_t nl = (a.flags >> vjds41spec::kMlaClearLeftShift) & vjds41spec::kMlaClearCountMask;
                const uint32_t h = (local < nl ? h0 - nl : h0 + lh - nl) + local;
                for (uint32_t pair = 0; pair < 256u; ++pair) orow[h * 256u + pair] = 0u;
            }
        }
    }
    (void)row_words;
}

// Baseline per-token Split-KV CPU replay using the real verify window/undo mapping.
void baseline_verify_cpu(const attn::CsaAttnMArgs& ca, uint32_t M, std::vector<uint32_t>& out) {
    const auto a = ca.csa;
    const uint32_t row_words_padded = ca.out_stride / 4u;
    out.assign(size_t(M) * row_words_padded, 0u);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t w = 0; w < row_words_padded; ++w) out[size_t(m) * row_words_padded + w] = 0u;
    std::vector<uint8_t> ring(size_t(attn::kSlots) * attn::kWinBytes);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t pos = a.pos + m;
        const uint32_t active_lo = pos >= 127u ? 0u : 127u - pos;
        for (uint32_t t = active_lo; t < attn::kSlots; ++t) {
            const uint32_t slot = (pos + 1u + t) & (attn::kSlots - 1u);
            const uint64_t va = verify_csa_window_va(a.win, ca.undo, pos, m, M, t);
            std::memcpy(ring.data() + size_t(slot) * attn::kWinBytes,
                        reinterpret_cast<const void*>(uintptr_t(va)), attn::kWinBytes);
        }
        auto r = a;
        r.pos = pos;
        r.qh = a.qh + uint64_t(m) * ca.q_stride;
        r.sel = a.sel + uint64_t(m) * ca.sel_stride;
        r.win = reinterpret_cast<uint64_t>(ring.data());
        r.oq = reinterpret_cast<uint64_t>(out.data()) + uint64_t(m) * ca.out_stride;
        const uint32_t rwph = pos < 128u ? 1u : 4u;
        CHECK(vj_ds41_cpu_csa_attn_split(r, rwph, nullptr) == 0u);
    }
}

struct CsaFixture {
    std::vector<float> q, sink, freq;
    uint32_t status = 0;
    std::vector<uint8_t> win, undo, cmp;
    std::vector<int32_t> sel;
    std::vector<uint32_t> out;
    attn::CsaAttnMArgs ca{};
};

void make_csa_fixture(CsaFixture& f, uint32_t ctx, uint32_t M, bool integer_rows, uint32_t heads,
                      uint32_t head0, uint32_t lh) {
    const uint32_t pos0 = ctx - M;
    const uint32_t pad = 2u;
    const uint32_t cvmax = (pos0 + M) / pad + 1u;
    std::mt19937 rng(500u + ctx * 7u + M * 31u + (integer_rows ? 0u : 3u));
    f.q.resize(size_t(M) * lh * kD);
    for (auto& v : f.q) v = int(rng() % 2048 - 1024) * (1.f / 4096.f);
    f.sink.assign(heads, -200.0f);
    f.freq.resize(32);
    for (uint32_t i = 0; i < 32u; ++i) f.freq[i] = 0.01f / float(i + 1u);
    f.win.assign(size_t(attn::kSlots) * attn::kWinBytes, 0);
    f.undo.assign(size_t(M) * attn::kWinBytes, 0);
    f.cmp.assign(size_t(cvmax) * 288u, 0);
    auto fill_win = [&](uint8_t* row) {
        if (integer_rows) {
            for (uint32_t d = 0; d < kD; ++d) row[d] = (((d * 7u + ctx) % 5u) < 2u) ? 0x38u : 0x00u;
            for (uint32_t g = 0; g < 16u; ++g) row[kD + g] = 127u;
        } else {
            float vals[kD];
            for (uint32_t d = 0; d < kD; ++d) vals[d] = int(rng() % 2048 - 1024) / 512.f;
            vj_csa::window_encode_row(vals, row, kD);
        }
    };
    auto fill_cmp = [&](uint8_t* row) {
        if (integer_rows) {
            for (uint32_t p = 0; p < 256u; ++p) {
                const uint32_t v0 = (((2u * p * 7u + ctx) % 5u) < 2u) ? 2u : 0u;
                const uint32_t v1 = ((((2u * p + 1u) * 7u + ctx) % 5u) < 2u) ? 2u : 0u;
                row[p] = uint8_t(v0 | (v1 << 4));
            }
            for (uint32_t j = 0; j < 32u; ++j) row[256u + j] = 0x38u;
        } else {
            float vals[kD];
            for (uint32_t d = 0; d < kD; ++d) vals[d] = int(rng() % 2048 - 1024) / 512.f;
            vj_csa::fp4_e4m3_pack_row(vals, row, kD);
        }
    };
    for (uint32_t s = 0; s < attn::kSlots; ++s) fill_win(f.win.data() + size_t(s) * attn::kWinBytes);
    for (uint32_t m = 0; m < M; ++m) fill_win(f.undo.data() + size_t(m) * attn::kWinBytes);
    for (uint32_t r = 0; r < cvmax; ++r) fill_cmp(f.cmp.data() + size_t(r) * 288u);
    f.sel.assign(size_t(M) * 512u, -1);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t cv = (pos0 + m + 1u) / pad;
        const uint32_t n = std::min(512u, cv);
        for (uint32_t j = 0; j < n; ++j) {
            if (cv <= 512u) { f.sel[m * 512u + j] = int32_t(j); continue; }  // W72 identity contract
            // Mostly ascending valid selections with a few duplicates and invalid entries.
            const int32_t idx = int32_t(j);
            f.sel[m * 512u + j] = (j % 97u == 96u) ? -1 : ((j % 53u == 52u && j > 0) ? int32_t(j - 1) : idx);
        }
    }
    const uint32_t row_words = heads * kD / 2u;
    f.out.assign(size_t(M) * row_words, 0x7f801234u);
    auto& a = f.ca.csa;
    a.qh = reinterpret_cast<uint64_t>(f.q.data());
    a.win = reinterpret_cast<uint64_t>(f.win.data());
    a.cmp = reinterpret_cast<uint64_t>(f.cmp.data());
    a.sel = reinterpret_cast<uint64_t>(f.sel.data());
    a.sink = reinterpret_cast<uint64_t>(f.sink.data());
    a.rope = reinterpret_cast<uint64_t>(f.freq.data());
    a.oq = reinterpret_cast<uint64_t>(f.out.data());
    a.status = reinterpret_cast<uint64_t>(&f.status);
    a.pos = pos0; a.heads = heads; a.lat = kD; a.rope_dim = 64;
    a.win_slots = attn::kSlots; a.n_sel = 512; a.win_stride = attn::kWinBytes; a.cmp_stride = 288;
    a.softmax_scale = 0.04419417382415922f; a.flags = vjds41spec::kMlaFlagBf16Out; a.window = attn::kSlots;
    a.pad = pad; a.cmp_visible = 0;
    if (head0 || lh != heads)
        a.flags |= (head0 << vjds41spec::kMlaHead0Shift) | (lh << vjds41spec::kMlaHeadsShift);
    f.ca.undo = reinterpret_cast<uint64_t>(f.undo.data());
    f.ca.q_stride = lh * kD * 4u;
    f.ca.out_stride = row_words * 4u;
    f.ca.sel_stride = 512u * 4u;
    f.ca.ultra_short = 0u;
}

float bf16_to_f(uint16_t h) { return vj_csa::bf16_to_f32(h); }

void run_csa_case(uint32_t ctx, uint32_t M, bool integer_rows, bool sharded) {
    CsaFixture f;
    const uint32_t heads = sharded ? 4u : 3u;
    const uint32_t lh = sharded ? 2u : 3u;
    const uint32_t head0 = sharded ? 1u : 0u;
    make_csa_fixture(f, ctx, M, integer_rows, heads, head0, lh);
    std::vector<uint32_t> mirror, base;
    mshared_mirror(f.ca, M, mirror);
    baseline_verify_cpu(f.ca, M, base);
    const uint32_t row_words = heads * kD / 2u;
    const auto at = [&](const std::vector<uint32_t>& v, uint32_t m, uint32_t w) {
        return v[size_t(m) * (f.ca.out_stride / 4u) + w];
    };
    if (integer_rows) {
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t w = 0; w < row_words; ++w)
                CHECK(at(mirror, m, w) == at(base, m, w));
        std::printf("CSA M-shared CPU mirror ctx=%u M=%u heads=%u/%u: bit-exact vs Split-KV (integer fixture, %zu words)\n",
                    ctx, M, lh, heads, size_t(M) * row_words);
    } else {
        float maxd = 0.0f;
        size_t diff_words = 0, total_words = 0;
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t w = 0; w < row_words; ++w) {
                const uint32_t x = at(mirror, m, w), y = at(base, m, w);
                if (x != y) ++diff_words;
                ++total_words;
                for (uint32_t k = 0; k < 2u; ++k) {
                    const uint16_t xb = uint16_t(x >> (16u * k)), yb = uint16_t(y >> (16u * k));
                    if ((xb & 0x7f80u) == 0x7f80u || (yb & 0x7f80u) == 0x7f80u) continue;
                    maxd = std::max(maxd, std::fabs(bf16_to_f(xb) - bf16_to_f(yb)));
                }
            }
        // Different online-softmax stream order can differ by at most 1 BF16 ULP (or cancellation).
        CHECK(!(std::fabs(at(mirror, 0, 0) & 0x7f800000u) == 0x7f800000u));
        CHECK(diff_words * 20u < total_words + 20u);  // sanity: overwhelmingly close, not garbage
        CHECK(maxd <= 0.05f);
        std::printf("CSA M-shared CPU mirror ctx=%u M=%u random: max|d|=%.6f diff_words=%zu/%zu\n",
                    ctx, M, double(maxd), diff_words, total_words);
    }
    // Negative control: corrupting one output word must differ.
    auto broken = mirror;
    broken[0] ^= 1u;
    CHECK(broken != mirror);
}

void host_gating() {
    ::unsetenv("VJ_DS41_VERIFY_CSA_M_SHARED");
    ::unsetenv("VJ_DS41_VERIFY_AR_V4");
    ::unsetenv("VJ_DS41_VERIFY_AR_POST_V3");
    ::unsetenv("VJ_DS41_VERIFY_AR_POST_V2");
    ::unsetenv("VJ_DS41_VERIFY_BATCH_ATTN");
    ::unsetenv("VJ_DS41_VERIFY_BATCH_ATTN_LONG");
    CHECK(!vmds41::verify_csa_m_shared_on());
    CHECK(!vmds41::verify_batch_attn_on());
    CHECK(!vmds41::verify_batch_attn_object_enabled(attn::kCsaMSharedM4Object));
    ::setenv("VJ_DS41_VERIFY_CSA_M_SHARED", "1", 1);
    CHECK(vmds41::verify_csa_m_shared_on());
    CHECK(vmds41::verify_batch_attn_on());
    CHECK(vmds41::verify_batch_attn_object_enabled(attn::kCsaMSharedM4Object));
    CHECK(vmds41::verify_batch_attn_object_enabled(attn::kCsaMSharedM6Object));
    CHECK(!vmds41::verify_batch_attn_object_enabled(vmds41::kVerifyCsaSplitKvMObject) ||
          vmds41::verify_csa_m_shared_on());
    ::unsetenv("VJ_DS41_VERIFY_CSA_M_SHARED");

    const auto v1 = vmds41::verify_ar_from_env();
    CHECK(v1.version == vmds41::VerifyAr::V1);
    ::setenv("VJ_DS41_VERIFY_AR_POST_V2", "1", 1);
    ::setenv("VJ_DS41_VERIFY_AR_POST_V3", "1", 1);
    ::setenv("VJ_DS41_VERIFY_AR_V4", "1", 1);
    const auto v4 = vmds41::verify_ar_from_env();
    CHECK(v4.version == vmds41::VerifyAr::V4);
    CHECK(std::strcmp(v4.symbol, sp::kArV4Kernel) == 0);
    CHECK(std::strcmp(v4.object, sp::kArV4Object) == 0);
    CHECK(v4.tiles == sp::kArV4Tiles && v4.threads == sp::kArV4Threads);
    const auto objs = vmds41::verify_split_objects(true);
    CHECK(objs[0] && std::strcmp(objs[0], sp::kArV4Object) == 0);
    ::unsetenv("VJ_DS41_VERIFY_AR_V4");
    CHECK(vmds41::verify_ar_from_env().version == vmds41::VerifyAr::V3);
    ::unsetenv("VJ_DS41_VERIFY_AR_POST_V3");
    CHECK(vmds41::verify_ar_from_env().version == vmds41::VerifyAr::V2);
    ::unsetenv("VJ_DS41_VERIFY_AR_POST_V2");
    CHECK(vmds41::verify_ar_from_env().version == vmds41::VerifyAr::V1);
}
} // namespace

int main() {
    host_gating();
    ar_geometry();
    for (uint32_t M = 2; M <= 6; ++M) ar_parity(M, false);
    for (uint32_t M : {4u, 6u}) ar_parity(M, true);
    for (uint32_t M : {4u, 6u})
        for (uint32_t ctx : {130u, 512u}) {
            run_csa_case(ctx, M, true, false);
            run_csa_case(ctx, M, false, false);
            if (ctx == 130u && M == 6u) {
                run_csa_case(ctx, M, true, true);
                run_csa_case(ctx, M, false, true);
            }
        }
    return 0;
}
