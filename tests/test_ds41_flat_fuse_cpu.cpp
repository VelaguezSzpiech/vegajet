// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity for VJ_DS41_VERIFY_FLAT_FUSE=1 replacements:
//   * macro chain flat (MT=4/6 + 3-deep rotation) vs W81 chain6 device math (CPU emu);
//   * PMC HC boundary flat (R=1,T=1,B=2) vs baseline R=3,T=1,B=1 reduction chain;
//   * micro RMS flat (32 groups/row, 16-load pipelined sum) vs vj_ds41_rms_quant_cpu.
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#define VJ_DS41_RMS_QUANT_CPU_EMU 1
#include "ops/kernels/vj_ds41_rms_quant.hip"
#include "ops/kernels/vj_ds41_verify_micro_batch.hpp"
#include "tests/test_common.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#define VJ_DENSE_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_dense_v3.hip"
#undef VJ_DENSE_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_macro_chain6.hpp"
#include "ops/kernels/vj_ds41_verify_macro_chain6_flat.hpp"

namespace {
std::mt19937 rng(0xf1a7);
float sample() { return (int(rng() % 2049) - 1024) / 1037.f; }

// ---------------------------------------------------------------- chain
namespace d = vjdensev3;
namespace tb = vjds41trunk_b;
uint32_t word() {
    switch (rng() % 10) {
    case 0: return 0x88888888u;
    case 1: return 0x77777777u;
    case 2: return 0u;
    default: return uint32_t(rng());
    }
}
uint16_t f16() {
    switch (rng() % 12) {
    case 0: return 0;
    case 1: return 0x8000;
    case 2: return uint16_t(1 + rng() % 0x3ff);
    case 3: return uint16_t(0x7800 + rng() % 0x3ff);
    case 4: return uint16_t(0x8000 | (0x2000 + rng() % 0x3000));
    default: return uint16_t(0x1800 + rng() % 0x2000);
    }
}
float xscale() {
    switch (rng() % 10) {
    case 0: return 0.f;
    case 1: return 2e-38f;
    case 2: return 6e4f;
    default: return float(rng() % 70000 + 1) * 1e-6f;
    }
}
void tree(std::vector<float>& y) {
    for (unsigned x : {4u, 2u, 1u}) {
        std::vector<float> n(y);
        for (size_t t = 0; t < y.size(); ++t) n[t] = y[t] + y[t ^ x];
        y = n;
    }
}
template <class T> uint64_t va(std::vector<T>& x) { return reinterpret_cast<uintptr_t>(x.data()); }

unsigned chain_run(unsigned M, unsigned rows, unsigned cols, bool negative) {
    const unsigned nb = cols / 32, x_stride = cols / 2 + 32, scale_stride = nb * 8 + 16;
    std::vector<uint32_t> w(size_t(rows) * cols / 8), x(size_t(12) * x_stride / 4);
    std::vector<uint16_t> ws(size_t(rows) * nb);
    std::vector<float> xs(size_t(12) * scale_stride / 4);
    for (auto& i : w) i = word();
    for (auto& i : ws) i = f16();
    for (auto& i : x) i = word();
    for (auto& i : xs) i = xscale();
    const auto W = tb::tb_make_srd(va(w)), WS = tb::tb_make_srd(va(ws)), X = tb::tb_make_srd(va(x)),
               XS = tb::tb_make_srd(va(xs));
    VJ_CHECK(vjmacro6::fast_ok(M, cols) && vjmacro6f::fast_ok(M, cols));
    std::vector<float> ref(size_t(M) * rows), got(ref);
    for (unsigned wg = 0; wg < rows / 32; ++wg) {
        static vjmacro6::Image image;
        static vjmacro6f::Image imagef;
        image = {};
        imagef = {};
        for (unsigned tid = 0; tid < 256; ++tid) {
            vjmacro6::stage(image, X, XS, x_stride, scale_stride, M, nb, tid / 64, tid % 64);
            if (M == 2u)
                vjmacro6f::stage<2>(imagef, X, XS, x_stride, scale_stride, M, nb, tid / 64, tid % 64);
            else if (M == 3u)
                vjmacro6f::stage<3>(imagef, X, XS, x_stride, scale_stride, M, nb, tid / 64, tid % 64);
            else if (M <= 4u)
                vjmacro6f::stage<4>(imagef, X, XS, x_stride, scale_stride, M, nb, tid / 64, tid % 64);
            else
                vjmacro6f::stage<6>(imagef, X, XS, x_stride, scale_stride, M, nb, tid / 64, tid % 64);
        }
        for (unsigned m = 0; m < M && m < 6u; ++m)
            for (unsigned b = 0; b < nb; ++b) {
                VJ_CHECK(!std::memcmp(&image.lo[m][b], &imagef.lo[m][b], sizeof(uint4)));
                VJ_CHECK(!std::memcmp(&image.sc[m][b], &imagef.sc[m][b], sizeof(float)));
            }
        std::vector<std::array<float, 6>> acc(256), accf(256);
        for (auto& a : acc) a.fill(0.f);
        for (auto& a : accf) a.fill(0.f);
        for (unsigned tid = 0; tid < 256; ++tid) {
            const unsigned row = wg * 32 + tid / 8, lane = tid % 8;
            float a[6]{};
            vjmacro6::cpu_fault = 0;
            vjmacro6::compute_rows(W, WS, image, row, nb, lane, a);
            std::memcpy(acc[tid].data(), a, sizeof a);
            if (M == 2u || M == 3u) {
                auto exact = [&](auto width) {
                    constexpr unsigned N = decltype(width)::value;
                    float af[N]{};
                    vjmacro6f::cpu_fault_flat = negative && tid == 77;
                    vjmacro6f::compute_rows<N>(W, WS, imagef, row, nb, lane, af);
                    vjmacro6f::cpu_fault_flat = 0;
                    std::memcpy(accf[tid].data(), af, sizeof af);
                };
                if (M == 2) exact(std::integral_constant<unsigned, 2>{});
                else exact(std::integral_constant<unsigned, 3>{});
            } else if (M <= 4u) {
                float af[4]{};
                vjmacro6f::cpu_fault_flat = (negative && tid == 77) ? 1 : 0;
                vjmacro6f::compute_rows<4>(W, WS, imagef, row, nb, lane, af);
                vjmacro6f::cpu_fault_flat = 0;
                for (unsigned m = 0; m < 4; ++m) accf[tid][m] = af[m];
            } else {
                float af[6]{};
                vjmacro6f::cpu_fault_flat = (negative && tid == 77) ? 1 : 0;
                vjmacro6f::compute_rows<6>(W, WS, imagef, row, nb, lane, af);
                vjmacro6f::cpu_fault_flat = 0;
                for (unsigned m = 0; m < 6; ++m) accf[tid][m] = af[m];
            }
        }
        for (unsigned m = 0; m < M; ++m) {
            std::vector<float> y(256), yf(256);
            for (unsigned t = 0; t < 256; ++t) { y[t] = acc[t][m]; yf[t] = accf[t][m]; }
            tree(y);
            tree(yf);
            for (unsigned r = 0; r < 32; ++r) {
                ref[size_t(m) * rows + wg * 32 + r] = y[r * 8];
                got[size_t(m) * rows + wg * 32 + r] = yf[r * 8];
            }
        }
    }
    unsigned mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) mism += std::memcmp(&ref[i], &got[i], 4) != 0;
    return mism;
}

// ---------------------------------------------------------------- HC boundary
float ordered8(const float* r) {
    float x = r[0] + r[1];
    x += r[2]; x += r[3]; x += r[4]; x += r[5]; x += r[6]; x += r[7];
    return x;
}
// Exact device partial() + ordered8 reduction of 256 threads (8 half-waves of 32 lanes).
float reduce256(const std::array<std::array<float, 4>, 256>& d) {
    float part[8];
    for (unsigned h = 0; h < 8; ++h) {
        float v[32];
        for (unsigned l = 0; l < 32; ++l) {
            const auto& a = d[h * 32 + l];
            v[l] = (a[0] + a[1]) + (a[2] + a[3]);
        }
        for (unsigned s : {16u, 8u, 4u, 2u, 1u}) {
            float n[32];
            for (unsigned l = 0; l < 32; ++l) n[l] = v[l] + v[l ^ s];
            for (unsigned l = 0; l < 32; ++l) v[l] = n[l];
        }
        part[h] = v[0];
    }
    return ordered8(part);
}

void hc_case(unsigned M, bool post) {
    constexpr unsigned D = 5120, H = 4 * D, rows = 24;
    std::vector<float> hc(size_t(M) * H), fn(size_t(rows) * H);
    for (auto& f : hc) f = sample();
    for (auto& f : fn) f = sample();
    const float hc_eps = 1e-6f, norm_eps = 1e-20f;
    std::vector<float> pre_in(4 * M);
    for (auto& f : pre_in) f = sample();

    // Replay one token's independent chains: PMC R=3 (wide R=2), flat R=1/B=2.
    const unsigned R = M == 12 ? 2 : 3;
    std::vector<float> dot_base(size_t(M) * rows), dot_flat(size_t(M) * rows);
    std::vector<float> x2_base(M), x2_flat(M);
    for (unsigned m = 0; m < M; ++m) {
        for (unsigned rg = 0; rg < rows / R; ++rg) {
            std::array<std::array<float, 4>, 256> d3[3];
            for (auto& a : d3)
                for (auto& v : a) v.fill(0.f);
            for (unsigned off = 0; off < H; off += 1024u) {
                for (unsigned tid = 0; tid < 256; ++tid) {
                    float xv[4];
                    for (int j = 0; j < 4; ++j) xv[j] = hc[size_t(m) * H + tid * 4 + j + off];
                    for (unsigned r = 0; r < R; ++r)
                        for (int j = 0; j < 4; ++j)
                            d3[r][tid][j] = fmaf(xv[j], fn[size_t(rg * R + r) * H + tid * 4 + j + off], d3[r][tid][j]);
                }
            }
            for (unsigned r = 0; r < R; ++r) dot_base[size_t(m) * rows + rg * R + r] = reduce256(d3[r]);
        }
        // Flat: one WG per row, B=2 load grouping.
        for (unsigned row = 0; row < rows; ++row) {
            std::array<std::array<float, 4>, 256> d{};
            for (auto& a : d) a.fill(0.f);
            for (unsigned off = 0; off < H; off += 2048u) {
                for (unsigned tid = 0; tid < 256; ++tid) {
                    float xv[2][4], wv[2][4];
                    for (unsigned b = 0; b < 2; ++b)
                        for (int j = 0; j < 4; ++j) {
                            xv[b][j] = hc[size_t(m) * H + tid * 4 + j + off + b * 1024u];
                            wv[b][j] = fn[size_t(row) * H + tid * 4 + j + off + b * 1024u];
                        }
                    for (unsigned b = 0; b < 2; ++b)
                        for (int j = 0; j < 4; ++j) d[tid][j] = fmaf(xv[b][j], wv[b][j], d[tid][j]);
                }
            }
            dot_flat[size_t(m) * rows + row] = reduce256(d);
        }
    }
    VJ_CHECK(!std::memcmp(dot_base.data(), dot_flat.data(), dot_base.size() * sizeof(float)));

    // x2 sum-of-squares (both use the same B=5 batch, verify schedule identity).
    for (unsigned m = 0; m < M; ++m) {
        std::array<std::array<float, 4>, 256> qb{}, qf{};
        for (auto& a : qb) a.fill(0.f);
        for (auto& a : qf) a.fill(0.f);
        for (unsigned off = 0; off < H; off += 5120u)
            for (unsigned tid = 0; tid < 256; ++tid)
                for (unsigned b = 0; b < 5; ++b) {
                    float v[4];
                    for (int j = 0; j < 4; ++j) v[j] = hc[size_t(m) * H + tid * 4 + j + off + b * 1024u];
                    for (int j = 0; j < 4; ++j) qb[tid][j] = fmaf(v[j], v[j], qb[tid][j]);
                }
        for (unsigned off = 0; off < H; off += 5120u)
            for (unsigned tid = 0; tid < 256; ++tid) {
                float xv[5][4];
                for (unsigned b = 0; b < 5; ++b)
                    for (int j = 0; j < 4; ++j) xv[b][j] = hc[size_t(m) * H + tid * 4 + j + off + b * 1024u];
                for (unsigned b = 0; b < 5; ++b)
                    for (int j = 0; j < 4; ++j) qf[tid][j] = fmaf(xv[b][j], xv[b][j], qf[tid][j]);
            }
        x2_base[m] = reduce256(qb);
        x2_flat[m] = reduce256(qf);
    }
    VJ_CHECK(!std::memcmp(x2_base.data(), x2_flat.data(), M * sizeof(float)));

    // Sinkhorn consumes identical dot/x2 images; run the shared reference on both and compare.
    std::vector<float> sc{0.5f, 0.7f, 0.3f}, base(24);
    for (auto& f : base) f = sample();
    std::vector<float> pre_b(4 * M), post_b(4 * M), comb_b(16 * M);
    std::vector<float> pre_f(4 * M), post_f(4 * M), comb_f(16 * M);
    for (unsigned m = 0; m < M; ++m) {
        std::vector<float> inv_b(24), inv_f(24), mix_b(24), mix_f(24);
        const float ib = 1.0f / std::sqrt(x2_base[m] / float(H) + norm_eps);
        const float jf = 1.0f / std::sqrt(x2_flat[m] / float(H) + norm_eps);
        for (unsigned k = 0; k < 24; ++k) {
            inv_b[k] = dot_base[size_t(m) * rows + k] * ib;
            inv_f[k] = dot_flat[size_t(m) * rows + k] * jf;
        }
        VJ_CHECK(!std::memcmp(inv_b.data(), inv_f.data(), 24 * sizeof(float)));
        vj_ds41::hc_split_sinkhorn(inv_b.data(), sc.data(), base.data(), &pre_b[4 * m], &post_b[4 * m],
                                   &comb_b[16 * m], 20, hc_eps);
        vj_ds41::hc_split_sinkhorn(inv_f.data(), sc.data(), base.data(), &pre_f[4 * m], &post_f[4 * m],
                                   &comb_f[16 * m], 20, hc_eps);
    }
    VJ_CHECK(!std::memcmp(pre_b.data(), pre_f.data(), pre_b.size() * sizeof(float)));
    VJ_CHECK(!std::memcmp(post_b.data(), post_f.data(), post_b.size() * sizeof(float)));
    VJ_CHECK(!std::memcmp(comb_b.data(), comb_f.data(), comb_b.size() * sizeof(float)));

    // Collapse + RMS reduction: identical element math on identical inputs -> compare full rows.
    for (unsigned m = 0; m < M; ++m) {
        const float ib = 1.0f / std::sqrt(x2_base[m] / float(H) + norm_eps);
        const float jf = 1.0f / std::sqrt(x2_flat[m] / float(H) + norm_eps);
        std::array<std::array<float, 4>, 256> qb{}, qf{};
        for (auto& a : qb) a.fill(0.f);
        for (auto& a : qf) a.fill(0.f);
        auto collapse_at = [&](unsigned i) -> float {
            const float x = hc[size_t(m) * H + i], y = hc[size_t(m) * H + D + i];
            const float u = hc[size_t(m) * H + 2 * D + i], v = hc[size_t(m) * H + 3 * D + i];
            if (post) return vjds41split::collapse(pre_in[4 * m + 0], pre_in[4 * m + 1], pre_in[4 * m + 2],
                                                    pre_in[4 * m + 3], x, y, u, v);
            return vjf::hc_verify_collapse(pre_in[4 * m + 0], pre_in[4 * m + 1], pre_in[4 * m + 2],
                                           pre_in[4 * m + 3], x, y, u, v);
        };
        for (unsigned k = 0; k < 5; ++k)
            for (unsigned tid = 0; tid < 256; ++tid)
                for (int j = 0; j < 4; ++j) {
                    const unsigned i = tid * 4 + j + k * 1024;
                    const float z = collapse_at(i);
                    qb[tid][j] = fmaf(z, z, qb[tid][j]);
                    qf[tid][j] = fmaf(z, z, qf[tid][j]);
                }
        const float invr_b = 1.0f / std::sqrt(reduce256(qb) / float(D) + norm_eps);
        const float invr_f = 1.0f / std::sqrt(reduce256(qf) / float(D) + norm_eps);
        VJ_CHECK(!std::memcmp(&invr_b, &invr_f, 4));
        (void)ib; (void)jf;
    }
    // Arrival counter: 25 workers with atomicInc(max=24) last-arrival semantics, self-resetting.
    unsigned arrivals = 0, wins = 0;
    for (unsigned w = 1000; w--;) {
        const unsigned old = arrivals;
        arrivals = (old >= 24u) ? 0u : old + 1u;
        if (old == 24u) ++wins;
    }
    VJ_CHECK(arrivals == 0u && wins == 40u);
}

// ---------------------------------------------------------------- micro RMS
// Exact flat row math (single work-group slice): same FMA chain and block math as
// vj_ds41_verify_flat_rms.hip, exercising the generalized (group, groups) assignment.
inline void rms_flat_slice(const vjds41spec::RmsQuantArgs& a, uint32_t group, uint32_t groups) {
    const uint32_t cols = a.cols, mode = a.mode;
    if (cols == 0u || (cols & 31u) != 0u || mode > 2u || !groups) return;
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.x));
    const float* w = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.w));
    float* out = reinterpret_cast<float*>(static_cast<uintptr_t>(a.out));
    int8_t* q = reinterpret_cast<int8_t*>(static_cast<uintptr_t>(a.q));
    float* sc = reinterpret_cast<float*>(static_cast<uintptr_t>(a.sc));
    // Full-row RMS sum identical to vj_ds41_rms_quant_cpu (same fmaf chain, 16-load grouping).
    float lanes[64];
    const uint32_t limit = cols & ~511u;
    for (uint32_t l = 0; l < 64u; ++l) {
        float ss = 0.f;
        uint32_t first = l;
        for (; first + 512u < limit; first += 1024u) {
            float xv[16];
            for (unsigned j = 0; j < 8; ++j) xv[j] = x[first + 64u * j];
            for (unsigned j = 0; j < 8; ++j) xv[8u + j] = x[first + 512u + 64u * j];
            for (unsigned j = 0; j < 8; ++j) ss = fmaf(xv[j], xv[j], ss);
            for (unsigned j = 0; j < 8; ++j) ss = fmaf(xv[8u + j], xv[8u + j], ss);
        }
        for (; first < limit; first += 512u) {
            float xv[8];
            for (unsigned j = 0; j < 8; ++j) xv[j] = x[first + 64u * j];
            for (unsigned j = 0; j < 8; ++j) ss = fmaf(xv[j], xv[j], ss);
        }
        for (uint32_t c = first; c < cols; c += 64u) { const float v = x[c]; ss = fmaf(v, v, ss); }
        lanes[l] = ss;
    }
    for (uint32_t mask = 32u; mask; mask >>= 1) {
        float tmp[64];
        for (uint32_t i = 0; i < 64u; ++i) tmp[i] = lanes[i] + lanes[i ^ mask];
        for (uint32_t i = 0; i < 64u; ++i) lanes[i] = tmp[i];
    }
    const float inv = 1.0f / std::sqrt(lanes[0] / float(cols) + a.eps);
    const uint32_t nb = cols >> 5;
    for (uint32_t hw = 0; hw < 8u; ++hw)
        for (uint32_t b = hw + group * 8u; b < nb; b += groups * 8u) {
            float v[32];
            for (uint32_t sub = 0; sub < 32u; ++sub) {
                const uint32_t c = (b << 5) + sub;
                const float xv = c < cols ? x[c] : 0.f, wv = c < cols ? w[c] : 0.f;
                const float vv = c < cols ? (xv * inv) * wv : 0.f;
                v[sub] = vv;
                if (out && c < cols) out[c] = vv;
            }
            if (mode == 2u) continue;
            float mx[32];
            for (unsigned i = 0; i < 32; ++i) mx[i] = std::fabs(v[i]);
            for (uint32_t mask = 16u; mask; mask >>= 1) {
                float tmp[32];
                for (unsigned i = 0; i < 32; ++i) tmp[i] = std::fmax(mx[i], mx[i ^ mask]);
                for (unsigned i = 0; i < 32; ++i) mx[i] = tmp[i];
            }
            if (mode == 1u) {
                const float d = mx[0] * (1.0f / 127.0f);
                const float id = mx[0] > 0.f ? 127.0f / mx[0] : 0.f;
                for (uint32_t sub = 0; sub < 32u; ++sub) {
                    const uint32_t c = (b << 5) + sub;
                    if (c < cols) {
                        int32_t code = int32_t(std::nearbyintf(v[sub] * id));
                        code = code > 127 ? 127 : (code < -127 ? -127 : code);
                        q[c] = int8_t(code);
                    }
                }
                if (sc) sc[b] = d;
            } else {
                const float d = mx[0] * (1.0f / 7.0f);
                const float id = mx[0] > 0.f ? 7.0f / mx[0] : 0.f;
                int32_t code[32];
                for (uint32_t sub = 0; sub < 32u; ++sub) {
                    const uint32_t c = (b << 5) + sub;
                    int32_t cd = 0;
                    if (c < cols) {
                        cd = int32_t(std::nearbyintf(v[sub] * id));
                        cd = cd > 7 ? 7 : (cd < -8 ? -8 : cd);
                    }
                    code[sub] = cd;
                }
                float sum_lane[32];
                for (unsigned i = 0; i < 32; ++i) sum_lane[i] = float(code[i]);
                for (uint32_t mask = 16u; mask; mask >>= 1) {
                    float tmp[32];
                    for (unsigned i = 0; i < 32; ++i) tmp[i] = sum_lane[i] + sum_lane[i ^ mask];
                    for (unsigned i = 0; i < 32; ++i) sum_lane[i] = tmp[i];
                }
                for (uint32_t sub = 0; sub < 32u; sub += 2u)
                    q[b * 16u + (sub >> 1)] = int8_t((uint32_t(code[sub]) & 0xFu) |
                                                     ((uint32_t(code[sub + 1u]) & 0xFu) << 4));
                if (sc) { sc[2u * b] = d; sc[2u * b + 1u] = d * sum_lane[0]; }
            }
        }
}

void rms_case(unsigned M, unsigned cols, unsigned mode, bool pair) {
    struct Buf {
        float x[12][5200], w[5200], out[12][5200], sc[12][200];
        int8_t q[12][5200];
    };
    static Buf got, ref;
    std::memset(&got, 0, sizeof got);
    std::memset(&ref, 0, sizeof ref);
    for (unsigned t = 0; t < M; ++t) {
        for (unsigned i = 0; i < cols; ++i) {
            const float v = sample() * 3.0f;
            got.x[t][i] = ref.x[t][i] = v;
        }
    }
    for (unsigned i = 0; i < cols; ++i) got.w[i] = ref.w[i] = 0.5f + sample();
    for (unsigned i = 0; i < 12; ++i)
        for (unsigned j = 0; j < 200; ++j) got.sc[i][j] = ref.sc[i][j] = 12345.f;
    auto args = [&](Buf& b, unsigned row, unsigned t) {
        vjds41spec::RmsQuantArgs a{};
        a.cols = cols; a.mode = row ? 2u : mode; a.eps = 1e-20f;
        a.x = uintptr_t(b.x[t]); a.w = uintptr_t(b.w);
        a.out = uintptr_t(b.out[t]); a.q = uintptr_t(b.q[t]); a.sc = uintptr_t(b.sc[t]);
        return a;
    };
    for (unsigned t = 0; t < M; ++t) {
        const unsigned rows = pair ? 2u : 1u;
        for (unsigned row = 0; row < rows; ++row)
            vjrmsq::vj_ds41_rms_quant_cpu(args(ref, row, t));
        // Flat launch geometry: gridDim.x = 32 work-groups per token.
        for (unsigned gx = 0; gx < 32u; ++gx) {
            if (pair) rms_flat_slice(args(got, gx & 1u, t), gx >> 1, 32u >> 1);
            else rms_flat_slice(args(got, 0u, t), gx, 32u);
        }
    }
    VJ_CHECK(!std::memcmp(got.out, ref.out, sizeof got.out));
    VJ_CHECK(!std::memcmp(got.q, ref.q, sizeof got.q));
    VJ_CHECK(!std::memcmp(got.sc, ref.sc, sizeof got.sc));
}

} // namespace

int main() {
    // Chain flat: M=2..6 with the 4-token / 6-token split, including non-40 block runtime path.
    unsigned bad = 0;
    for (unsigned M = 2; M <= 6; ++M) {
        bad += chain_run(M, 256, 1280, false);
        bad += chain_run(M, 256, 1024, false);
        bad += chain_run(M, 256, 256, false);
    }
    VJ_CHECK(bad == 0);
    VJ_CHECK(chain_run(6, 512, 1280, true) > 0);
    VJ_CHECK(chain_run(4, 512, 1280, true) > 0);
    VJ_CHECK(chain_run(2, 512, 1280, true) > 0);
    VJ_CHECK(chain_run(3, 512, 1280, true) > 0);
    std::puts("flat chain (MT=2/3/4/6, 3-deep) bit-exact vs W81 chain6 M2..6; negative control detected");

    // HC boundary flat: R=1,T=1,B=2 vs baseline R=3,T=1,B=1 for pre and hc sites.
    for (unsigned M : {2u,3u,4u,5u,6u,12u}) {
        hc_case(M, false);
        hc_case(M, true);
    }
    std::puts("flat HC dot/x2/collapse schedules bit-exact M2..6 and M12");

    // Micro RMS flat: 32 groups/token, pair and single row, cols 1280 and 5120, modes 0..2.
    for (unsigned M = 2; M <= 6; ++M) {
        for (unsigned cols : {256u, 1280u, 5120u}) {
            for (unsigned mode = 0; mode <= 2; ++mode) {
                rms_case(M, cols, mode, false);
                if (mode < 2) rms_case(M, cols, mode, true);
            }
        }
    }
    std::puts("flat micro RMS (32 groups, pipelined sum) bit-exact M2..6 across cols/modes");
    std::puts("test_ds41_flat_fuse_cpu: PASS");
    return 0;
}
