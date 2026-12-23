// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU verification for the ultra-lean M=2 (MaxM=2) DS41 verify lane:
//   1. dense_v5 M=2 template bit-exact vs M=1 per-token and M=4 template across M=2,3,4;
//   2. kernel-faithful pmc_gu2 / pmc_down2 owner-group arithmetic vs M=1 per-token and MaxM=4 across M=2,3,4,
//      including Q3 pair metadata, duplicate/inactive slots, Q8 permutation, route multiply and combine7;
//   3. VJ_DS41_VERIFY_LEAN_M2 env / K_min=1 cost-aware depth selection and the P_RAW throughput replay
//      (lean M=2 beats both Raw M=1 106.71 tok/s and M=3 on hard prose).
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v5.hip"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_m12.hpp"
#include "ops/kernels/vj_ds41_verify_pmc.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "core/spec_cascade.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/ds41_defaults.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {

namespace d = vjdensev3;
namespace s = vjsol;
namespace tb = vjds41trunk_b;
namespace v = vjverify;

std::mt19937 rng(8702);
float sample() { return (int(rng() % 2049) - 1024) / 1031.f; }
template <class T> uint64_t va(std::vector<T>& x) { return reinterpret_cast<uintptr_t>(x.data()); }

void exact_bytes(const void* a, const void* b, size_t n) { VJ_CHECK(!std::memcmp(a, b, n)); }
void negative_control(const void* gold, const void* got, size_t n) {
    std::vector<unsigned char> bad(static_cast<const unsigned char*>(got),
                                   static_cast<const unsigned char*>(got) + n);
    bad[n / 2] ^= 1u;
    VJ_CHECK(std::memcmp(gold, bad.data(), n) != 0);
}

// ---------------------------------------------------------------------------------------------------------
// 1. Dense v5 MaxM=2 (new object) vs MaxM=4 vs per-token M=1 reference, M=2,3,4.
// ---------------------------------------------------------------------------------------------------------
template <unsigned F>
void dense_parity() {
    constexpr unsigned n = 33, stride = n + 3;
    const unsigned cols = F == d::kW4A4 ? 1280u : 5120u;
    const unsigned blocks = cols / 32u, row = F == d::kQ8 ? cols : cols / 2u;
    std::vector<uint32_t> w(n * row / 4), x(6 * cols / 4);
    std::vector<uint16_t> ws(n * blocks);
    std::vector<float> xs(6 * blocks * 2);
    for (auto& i : w) i = rng();
    for (auto& i : x) i = rng();
    for (auto& i : ws) i = 0x2400 + rng() % 1024;
    for (auto& i : xs) i = std::abs(sample()) + 0.01f;

    // Per-token dense_v3 replay (Width=1, M=1) is the serial M=1 oracle.
    std::vector<float> ref(4 * stride, -123.f);
    for (unsigned m = 0; m < 4; ++m) {
        d::Args one{va(w), va(ws), va(x) + m * cols, va(xs) + m * blocks * 8, va(ref) + m * stride * 4,
                    n, cols, F, 0u, 1u, cols, blocks * 8, stride * 4};
        d::replay<1, F>(one);
    }

    auto replay = [&](unsigned M, unsigned Width) {
        std::vector<float> got(M * stride, -123.f);
        auto run = [&](auto width_tag) {
            constexpr unsigned W = decltype(width_tag)::value;
            d::Args a{va(w), va(ws), va(x), va(xs), va(got), n, cols, F, 0u, M, cols, blocks * 8, stride * 4};
            VJ_CHECK(d::compatible(a));
            const auto dual = s::single(a);
            for (unsigned wg = 0; wg < s::grid(dual); ++wg) {
                const bool second = wg >= s::groups(dual.rows_a);
                const unsigned begin = (wg - (second ? s::groups(dual.rows_a) : 0)) * s::rows;
                const auto weights = tb::tb_make_srd(second ? dual.w_b : dual.w_a),
                           scales = tb::tb_make_srd(second ? dual.ws_b : dual.ws_a);
                const unsigned count = std::min(s::rows, (second ? dual.rows_b : dual.rows_a) - begin);
                float accum[s::threads][W]{};
                for (unsigned b = 0; b < blocks; b += s::span<F>) {
                    s::Tile<W, F> tile{};
                    for (unsigned t = 0; t < s::threads; ++t) s::stage(tile, dual, t, b);
                    for (unsigned t = 0; t < count * 8; ++t)
                        s::product(tile, weights, scales, (begin + t / 8) * blocks + b + t % 8, t % 8, accum[t],
                                   blocks - b);
                }
                for (unsigned t = 0; t < count * 8; t += 8)
                    for (unsigned mm = 0; mm < M; ++mm) {
                        for (unsigned r = 4; r; r /= 2)
                            for (unsigned j = 0; j < r; ++j) accum[t + j][mm] += accum[t + j + r][mm];
                        tb::tb_store_f32(second ? dual.y_b : dual.y_a, mm * stride + begin + t / 8,
                                         accum[t][mm]);
                    }
            }
        };
        if (Width == 1) run(std::integral_constant<unsigned, 1>{});
        else if (Width == 2) run(std::integral_constant<unsigned, 2>{});
        else if (Width == 3) run(std::integral_constant<unsigned, 3>{});
        else if (Width == 6) run(std::integral_constant<unsigned, 6>{});
        else run(std::integral_constant<unsigned, 4>{});
        return got;
    };

    const auto m1 = replay(1, 1);
    const auto m6 = replay(6, 6);
    const auto m4 = replay(4, 4);
    const auto m3 = replay(3, 4);
    const auto exact3 = replay(3, 3);
    exact_bytes(m3.data(), exact3.data(), 3 * stride * 4);
    negative_control(m3.data(), exact3.data(), 3 * stride * 4);
    const auto m2 = replay(2, 4);
    const auto m2_lean = replay(2, 2);
    exact_bytes(m1.data(), m6.data(), stride * sizeof(float));
    exact_bytes(m1.data(), m2.data(), stride * sizeof(float));
    negative_control(m6.data(), m1.data(), stride * sizeof(float));
    exact_bytes(ref.data(), m4.data(), 4 * stride * 4);
    exact_bytes(ref.data(), m3.data(), 3 * stride * 4);
    exact_bytes(ref.data(), m2.data(), 2 * stride * 4);
    exact_bytes(ref.data(), m2_lean.data(), 2 * stride * 4);
    exact_bytes(m2.data(), m2_lean.data(), 2 * stride * 4);
    negative_control(ref.data(), m2_lean.data(), 2 * stride * 4);
}

// ---------------------------------------------------------------------------------------------------------
// 2. Kernel-faithful host replay of the PMC GU/DOWN owner grouping and exact dot/FMA order.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kE = 4, kSlots = 7, kGuBlocks = 160, kInter = 768, kOb = 24;
constexpr uint32_t kDownBlocks = 24, kDim = 5120;
const int kIds[4][6] = {
    {0, 0, 1, 2, -1, 3},
    {0, 1, 2, 2, 3, -1},
    {1, 0, 3, 1, -1, 2},
    {0, 1, 2, 3, 0, 1},
};

uint32_t xorshift(uint32_t& st) {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return st;
}
float h2f_host(uint32_t h) { return v::f16_to_f32(static_cast<uint16_t>(h & 0xFFFFu)); }

struct Weights {
    std::vector<int8_t> gu;        // [expert/shared][phase][row][block][elem]
    std::vector<uint32_t> gu_meta; // [expert/shared][phase][row][block]
    std::vector<int8_t> dn;        // [expert/shared][row][block][elem]
    std::vector<uint32_t> dn_meta; // [expert/shared][row][block]

    Weights() {
        uint32_t st = 0x9e3779b9u;
        auto gen = [&]() { return xorshift(st); };
        gu.resize((kE + 1) * 2 * kInter * kGuBlocks * 32);
        gu_meta.resize((kE + 1) * 2 * kInter * kGuBlocks);
        auto gidx = [&](uint32_t e, uint32_t ph, uint32_t r, uint32_t b) -> size_t {
            return ((((size_t)e * 2 + ph) * kInter + r) * kGuBlocks + b) * 32;
        };
        auto gmidx = [&](uint32_t e, uint32_t ph, uint32_t r, uint32_t b) -> size_t {
            return (((size_t)e * 2 + ph) * kInter + r) * kGuBlocks + b;
        };
        for (uint32_t e = 0; e <= kE; ++e) {
            const bool shared = e == kE;
            for (uint32_t ph = 0; ph < 2; ++ph)
                for (uint32_t r = 0; r < kInter; ++r) {
                    uint32_t pair_meta = 0;
                    for (uint32_t b = 0; b < kGuBlocks; ++b) {
                        if (shared) {
                            gu_meta[gmidx(e, ph, r, b)] = uint16_t(0x2800u + gen() % 0x1400u);
                        } else {
                            if ((b & 1u) == 0u)
                                pair_meta = (0x3400u + gen() % 0x800u) | ((0x3c00u + gen() % 0x800u) << 16);
                            gu_meta[gmidx(e, ph, r, b)] = pair_meta;
                        }
                        int8_t* dst = &gu[gidx(e, ph, r, b)];
                        uint32_t w[4] = {gen(), gen(), gen(), gen()};
                        for (uint32_t i = 0; i < 32; ++i)
                            dst[i] = shared ? static_cast<int8_t>(v::q4_code(w[i / 8u], i))
                                            : static_cast<int8_t>(v::q3_code(w[0], w[1], w[2], i));
                    }
                }
        }
        dn.resize((kE + 1) * kDim * kDownBlocks * 32);
        dn_meta.resize((kE + 1) * kDim * kDownBlocks);
        auto didx = [&](uint32_t e, uint32_t r, uint32_t b) -> size_t {
            return (((size_t)e * kDim + r) * kDownBlocks + b) * 32;
        };
        auto dmidx = [&](uint32_t e, uint32_t r, uint32_t b) -> size_t {
            return ((size_t)e * kDim + r) * kDownBlocks + b;
        };
        for (uint32_t e = 0; e <= kE; ++e) {
            const bool shared = e == kE;
            for (uint32_t r = 0; r < kDim; ++r) {
                uint32_t pair_meta = 0;
                for (uint32_t b = 0; b < kDownBlocks; ++b) {
                    if (shared) {
                        dn_meta[dmidx(e, r, b)] = uint16_t(0x2800u + gen() % 0x1400u);
                    } else {
                        if ((b & 1u) == 0u)
                            pair_meta = (0x3400u + gen() % 0x800u) | ((0x3c00u + gen() % 0x800u) << 16);
                        dn_meta[dmidx(e, r, b)] = pair_meta;
                    }
                    int8_t* dst = &dn[didx(e, r, b)];
                    uint32_t w[4] = {gen(), gen(), gen(), gen()};
                    for (uint32_t i = 0; i < 32; ++i)
                        dst[i] = shared ? static_cast<int8_t>(v::q4_code(w[i / 8u], i))
                                        : static_cast<int8_t>(v::q3_code(w[0], w[1], w[2], i));
                }
            }
        }
    }
};

struct Acts {
    std::vector<int8_t> x;
    std::vector<float> xs;
    std::vector<int32_t> xsum;
    explicit Acts(uint32_t Mmax = 4) {
        uint32_t st = 0x1234567u;
        auto gen = [&]() { xorshift(st); return int32_t(xorshift(st) % 255u) - 127; };
        x.resize(Mmax * kGuBlocks * 32);
        xs.resize(Mmax * kGuBlocks);
        xsum.resize(Mmax * kGuBlocks);
        for (uint32_t m = 0; m < Mmax; ++m)
            for (uint32_t b = 0; b < kGuBlocks; ++b) {
                int32_t sum = 0;
                for (uint32_t i = 0; i < 32; ++i) {
                    const int8_t c = static_cast<int8_t>(gen());
                    x[(m * kGuBlocks + b) * 32 + i] = c;
                    sum += c;
                }
                xs[m * kGuBlocks + b] = 0.00073f * float(1 + (xorshift(st) % 31u));
                xsum[m * kGuBlocks + b] = sum;
            }
    }
};

struct GuOut {
    std::vector<int8_t> code;
    std::vector<float> scale;
    std::vector<int32_t> sum;
    uint32_t M = 0;
    explicit GuOut(uint32_t m = 0) : M(m) {
        code.assign(m * kSlots * kOb * 32, 0);
        scale.assign(m * kSlots * kOb, 0.f);
        sum.assign(m * kSlots * kOb, 0);
    }
};

int32_t dot_signed(const int8_t* w, const int8_t* x) {
    int32_t s = 0;
    for (uint32_t i = 0; i < 32; ++i) s += int32_t(w[i]) * int32_t(x[i]);
    return s;
}
float sum32_reduce(const float (&a_in)[32]) {
    float a[32];
    std::copy_n(a_in, 32, a);
    for (uint32_t off = 16; off; off >>= 1)
        for (uint32_t i = 0; i < off; ++i) a[i] += a[i + off];
    return a[0];
}
float sum8_reduce(const float (&a_in)[8]) {
    float a[8];
    std::copy_n(a_in, 8, a);
    for (uint32_t off = 4; off; off >>= 1)
        for (uint32_t i = 0; i < off; ++i) a[i] += a[i + off];
    return a[0];
}

template <uint32_t MaxM>
void simulate_gu(const Weights& W, const Acts& A, uint32_t M, const std::vector<std::array<int, 6>>& ids,
                 GuOut& out, uint32_t token_base = 0u) {
    VJ_CHECK(M <= MaxM && ids.size() == M);
    out = GuOut(M);
    for (uint32_t e = 0; e <= kE; ++e) {
        const bool shared = e == kE;
        uint32_t own = shared ? ((1u << M) - 1u) : 0u;
        if (!shared)
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t j = 0; j < 6; ++j)
                    if (ids[m][j] == int(e)) own |= 1u << m;
        if (!own) continue;
        for (uint32_t m = 0; m < M; ++m) {
            if (!(own & (1u << m))) continue;
            const uint32_t am = token_base + m;
            const int8_t* xm = &A.x[am * kGuBlocks * 32];
            const float* xsm = &A.xs[am * kGuBlocks];
            const int32_t* xsmm = &A.xsum[am * kGuBlocks];
            auto widx = [&](uint32_t ph, uint32_t r, uint32_t b) -> size_t {
                return ((((size_t)e * 2 + ph) * kInter + r) * kGuBlocks + b) * 32;
            };
            auto midx = [&](uint32_t ph, uint32_t r, uint32_t b) -> size_t {
                return (((size_t)e * 2 + ph) * kInter + r) * kGuBlocks + b;
            };
            for (uint32_t ob = 0; ob < kOb; ++ob) {
                float vals[32];
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t row = ob * 32 + r;
                    float phase_val[2];
                    for (uint32_t ph = 0; ph < 2; ++ph) {
                        float lane_acc[32] = {};
                        for (uint32_t lane = 0; lane < 32; ++lane) {
                            float acc = 0.f;
                            for (uint32_t j = 0; j < 5; ++j) {
                                const uint32_t b = j * 32 + lane;
                                const int32_t dd = dot_signed(&W.gu[widx(ph, row, b)], xm + b * 32);
                                const uint32_t meta = W.gu_meta[midx(ph, row, b)];
                                const float sc = h2f_host(meta) * xsm[b];
                                if (shared)
                                    acc = fmaf(sc, float(dd), acc);
                                else
                                    acc = fmaf(sc, fmaf(-h2f_host(meta >> 16), float(xsmm[b]), float(dd)), acc);
                            }
                            lane_acc[lane] = acc;
                        }
                        phase_val[ph] = sum32_reduce(lane_acc);
                    }
                    vals[r] = v::vswiglu(phase_val[0], phase_val[1], 10.0f);
                }
                float mx = 0.f;
                for (uint32_t r = 0; r < 32; ++r) mx = std::max(mx, std::fabs(vals[r]));
                const float scale = v::q8_scale(mx);
                const float inv = v::q8_inv(mx);
                int32_t sum = 0;
                int8_t codes[32];
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    const int32_t code = v::q8_round(vals[lane], inv);
                    codes[lane] = static_cast<int8_t>(code);
                    sum += code;
                }
                auto store_slot = [&](uint32_t slot) {
                    const uint32_t q = (m * kSlots + slot) * kOb + ob;
                    for (uint32_t lane = 0; lane < 32; ++lane) {
                        const uint32_t pos = shared ? v::perm_nibble(lane) : v::perm_stripe(lane);
                        out.code[q * 32u + pos] = codes[lane];
                    }
                    out.scale[q] = scale;
                    out.sum[q] = sum;
                };
                if (shared) store_slot(6);
                else
                    for (uint32_t j = 0; j < 6; ++j)
                        if (ids[m][j] == int(e)) store_slot(j);
            }
        }
    }
}

struct DownOut {
    uint32_t M = 0;
    std::vector<float> partial;
    std::vector<float> y;
    explicit DownOut(uint32_t m = 0) : M(m), partial(size_t(kSlots) * m * kDim, 0.f), y(size_t(m) * kDim, 0.f) {}
};
struct DownActs {
    std::vector<int8_t> code;
    std::vector<float> scale;
    std::vector<int32_t> sum;
    explicit DownActs(uint32_t M) : code(M * kSlots * kDownBlocks * 32), scale(M * kSlots * kDownBlocks),
                                    sum(M * kSlots * kDownBlocks) {
        uint32_t st = 0xabcdef1u;
        auto gen = [&]() { return int32_t(xorshift(st) % 255u) - 127; };
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t sl = 0; sl < kSlots; ++sl)
                for (uint32_t b = 0; b < kDownBlocks; ++b) {
                    const uint32_t q = (m * kSlots + sl) * kDownBlocks + b;
                    int32_t sm = 0;
                    for (uint32_t i = 0; i < 32; ++i) {
                        const int8_t c = static_cast<int8_t>(gen());
                        code[q * 32 + i] = c;
                        sm += c;
                    }
                    scale[q] = 0.00091f * float(1 + (xorshift(st) % 29u));
                    sum[q] = sm;
                }
    }
};

template <uint32_t MaxM>
void simulate_down(const Weights& W, const DownActs& A, uint32_t M,
                   const std::vector<std::array<int, 6>>& ids, const std::vector<std::array<float, 6>>& route,
                   DownOut& out, uint32_t token_base = 0u) {
    VJ_CHECK(M <= MaxM && ids.size() == M && route.size() == M);
    out = DownOut(M);
    auto widx = [&](uint32_t e, uint32_t r, uint32_t b) -> size_t {
        return (((size_t)e * kDim + r) * kDownBlocks + b) * 32;
    };
    auto midx = [&](uint32_t e, uint32_t r, uint32_t b) -> size_t {
        return ((size_t)e * kDim + r) * kDownBlocks + b;
    };
    for (uint32_t e = 0; e <= kE; ++e) {
        const bool shared = e == kE;
        std::array<uint16_t, MaxM> owners{};
        uint32_t n = 0;
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t mask = 0;
            if (shared) mask = 1u << 6;
            else
                for (uint32_t j = 0; j < 6; ++j)
                    if (ids[m][j] == int(e)) mask |= 1u << j;
            if (mask) owners[n++] = vjverify::downv3::owner(m, mask);
        }
        if (!n) continue;
        for (uint32_t o = 0; o < n; ++o) {
            const uint32_t m = vjverify::downv3::token_of(owners[o]);
            const uint32_t slots = vjverify::downv3::slots_of(owners[o]);
            const uint32_t act_slot = (token_base + m) * kSlots + __builtin_ctz(slots);
            for (uint32_t r = 0; r < kDim; ++r) {
                float lane_sum[8] = {};
                for (uint32_t b = 0; b < 8; ++b) {
                    float acc = 0.f;
                    for (uint32_t j = 0; j < 3; ++j) {
                        const uint32_t blk = b + j * 8;
                        const uint32_t aq = act_slot * kDownBlocks + blk;
                        const int32_t dd = dot_signed(&W.dn[widx(e, r, blk)], &A.code[aq * 32]);
                        const uint32_t meta = W.dn_meta[midx(e, r, blk)];
                        const float sc = h2f_host(meta) * A.scale[aq];
                        if (shared)
                            acc = fmaf(sc, float(dd), acc);
                        else
                            acc = fmaf(sc, float(dd) - h2f_host(meta >> 16) * float(A.sum[aq]), acc);
                    }
                    lane_sum[b] = acc;
                }
                const float sm = sum8_reduce(lane_sum);
                if (shared) {
                    out.partial[(size_t(6) * M + m) * kDim + r] = sm;
                } else {
                    for (uint32_t sl = 0; sl < 6; ++sl)
                        if (slots & (1u << sl))
                            out.partial[(size_t(sl) * M + m) * kDim + r] = sm * route[m][sl];
                }
            }
        }
    }
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < kDim; ++r) {
            float sm[7];
            for (uint32_t sl = 0; sl < 7; ++sl) sm[sl] = out.partial[(size_t(sl) * M + m) * kDim + r];
            out.y[size_t(m) * kDim + r] = v::combine7(sm[0], sm[1], sm[2], sm[3], sm[4], sm[5], sm[6]);
        }
}

void gu_down_parity() {
    const Weights W;
    const Acts A(6);
    std::vector<std::array<int, 6>> all_ids(4);
    for (uint32_t m = 0; m < 4; ++m)
        for (uint32_t j = 0; j < 6; ++j) all_ids[m][j] = kIds[m][j];

    std::vector<GuOut> gu_ref(4);
    for (uint32_t m = 0; m < 4; ++m) {
        std::vector<std::array<int, 6>> one{all_ids[m]};
        simulate_gu<1>(W, A, 1, one, gu_ref[m], m);
    }
    auto check_gu = [&](const GuOut& got, uint32_t M) {
        for (uint32_t m = 0; m < M; ++m) {
            exact_bytes(gu_ref[m].code.data(), got.code.data() + size_t(m) * kSlots * kOb * 32,
                        size_t(kSlots) * kOb * 32);
            exact_bytes(gu_ref[m].scale.data(), got.scale.data() + size_t(m) * kSlots * kOb,
                        size_t(kSlots) * kOb * 4);
            exact_bytes(gu_ref[m].sum.data(), got.sum.data() + size_t(m) * kSlots * kOb,
                        size_t(kSlots) * kOb * 4);
        }
    };
    std::vector<std::array<int, 6>> ids2(all_ids.begin(), all_ids.begin() + 2);
    std::vector<std::array<int, 6>> ids3(all_ids.begin(), all_ids.begin() + 3);
    GuOut gu2_m2, gu2_m4, gu3, gu4;
    simulate_gu<2>(W, A, 2, ids2, gu2_m2);
    simulate_gu<4>(W, A, 2, ids2, gu2_m4);
    simulate_gu<4>(W, A, 3, ids3, gu3);
    simulate_gu<4>(W, A, 4, all_ids, gu4);
    auto ids6 = all_ids;
    ids6.push_back(all_ids[1]);
    ids6.push_back(all_ids[0]);
    GuOut gu6, gu1;
    simulate_gu<6>(W, A, 6, ids6, gu6);
    simulate_gu<4>(W, A, 1, {all_ids.front()}, gu1);
    check_gu(gu6, 1);  // only compare row zero
    check_gu(gu1, 1);
    check_gu(gu2_m2, 2);
    check_gu(gu2_m4, 2);
    check_gu(gu3, 3);
    GuOut exact3;
    simulate_gu<3>(W, A, 3, ids3, exact3);
    check_gu(exact3, 3);
    check_gu(gu4, 4);
    exact_bytes(gu2_m2.code.data(), gu2_m4.code.data(), gu2_m2.code.size());
    exact_bytes(gu2_m2.scale.data(), gu2_m4.scale.data(), gu2_m2.scale.size() * 4);
    exact_bytes(gu2_m2.sum.data(), gu2_m4.sum.data(), gu2_m2.sum.size() * 4);
    negative_control(gu_ref[0].code.data(), gu2_m2.code.data(), size_t(kSlots) * kOb * 32);

    // Down: same route patterns; route weights are positive unique per (token,slot).
    std::vector<std::array<float, 6>> route(4);
    for (uint32_t m = 0; m < 4; ++m)
        for (uint32_t j = 0; j < 6; ++j) route[m][j] = 0.125f * float(1 + j) + 0.03125f * float(m);
    const DownActs DA(6);
    std::vector<DownOut> dn_ref(4);
    for (uint32_t m = 0; m < 4; ++m) {
        std::vector<std::array<int, 6>> onei{all_ids[m]};
        std::vector<std::array<float, 6>> oner{route[m]};
        simulate_down<1>(W, DA, 1, onei, oner, dn_ref[m], m);
    }
    auto check_down = [&](const DownOut& got, uint32_t M) {
        for (uint32_t m = 0; m < M; ++m) {
            exact_bytes(dn_ref[m].y.data(), got.y.data() + size_t(m) * kDim, size_t(kDim) * 4);
            for (uint32_t sl = 0; sl < kSlots; ++sl)
                exact_bytes(dn_ref[m].partial.data() + size_t(sl) * kDim,
                            got.partial.data() + (size_t(sl) * M + m) * kDim, size_t(kDim) * 4);
        }
    };
    std::vector<std::array<int, 6>> down_ids2(all_ids.begin(), all_ids.begin() + 2);
    std::vector<std::array<int, 6>> down_ids3(all_ids.begin(), all_ids.begin() + 3);
    std::vector<std::array<float, 6>> route2(route.begin(), route.begin() + 2);
    std::vector<std::array<float, 6>> route3(route.begin(), route.begin() + 3);
    DownOut dn2_m2, dn2_m4, dn3, dn4;
    simulate_down<2>(W, DA, 2, down_ids2, route2, dn2_m2);
    simulate_down<4>(W, DA, 2, down_ids2, route2, dn2_m4);
    simulate_down<4>(W, DA, 3, down_ids3, route3, dn3);
    simulate_down<4>(W, DA, 4, all_ids, route, dn4);
    auto route6 = route;
    route6.push_back(route[1]);
    route6.push_back(route[0]);
    DownOut dn6, dn1;
    simulate_down<6>(W, DA, 6, ids6, route6, dn6);
    simulate_down<4>(W, DA, 1, {all_ids.front()}, {route.front()}, dn1);
    check_down(dn1, 1);
    exact_bytes(dn1.y.data(), dn6.y.data(), kDim * sizeof(float));
    for (unsigned sl = 0; sl < kSlots; ++sl)
        exact_bytes(dn1.partial.data() + sl * kDim, dn6.partial.data() + sl * 6 * kDim, kDim * sizeof(float));
    check_down(dn2_m2, 2);
    check_down(dn2_m4, 2);
    check_down(dn3, 3);
    DownOut down3;
    simulate_down<3>(W, DA, 3, down_ids3, route3, down3);
    check_down(down3, 3);
    negative_control(dn3.y.data(), down3.y.data(), down3.y.size() * sizeof(float));
    check_down(dn4, 4);
    exact_bytes(dn2_m2.y.data(), dn2_m4.y.data(), dn2_m2.y.size() * 4);
    exact_bytes(dn2_m2.partial.data(), dn2_m4.partial.data(), dn2_m2.partial.size() * 4);
    negative_control(dn_ref[0].y.data(), dn2_m2.y.data(), size_t(kDim) * 4);
}

// ---------------------------------------------------------------------------------------------------------
// 3. Env / dispatch / K_min=1 cost-aware selection and P_RAW replay.
// ---------------------------------------------------------------------------------------------------------
void env_and_cost_replay() {
    using namespace vegajet;
    auto save = [](const char* k) {
        const char* v = std::getenv(k);
        return std::string(v ? v : "");
    };
    const char* keys[] = {"VJ_DS41_VERIFY_M2_ULTRA", "VJ_DS41_VERIFY_LEAN_M2", "VJ_DS41_DSPARK", "VJ_DS41_DSPARK_DYN_DEPTH",
                          "VJ_DS41_DSPARK_K_MIN", "VEGAJET_DSPARK_P_MIN", "VJ_DS41_VERIFY_PMC_KILL",
                          "VJ_DS41_DEPTH_GOV"};
    std::array<bool, std::size(keys)> had{};
    std::array<std::string, std::size(keys)> saved{};
    for (size_t i = 0; i < std::size(keys); ++i) {
        had[i] = std::getenv(keys[i]) != nullptr;
        saved[i] = save(keys[i]);
        unsetenv(keys[i]);
    }
    auto restore = [&]() {
        for (size_t i = 0; i < std::size(keys); ++i) {
            if (had[i]) setenv(keys[i], saved[i].c_str(), 1);
            else unsetenv(keys[i]);
        }
    };

    // Env truthiness and dispatch selection.
    VJ_CHECK(!vmds41::verify_lean_m2_on() && !spec_cascade::verify_lean_m2_from_env());
    for (const char* v : {"1", "on", "true", "yes"}) {
        setenv("VJ_DS41_VERIFY_LEAN_M2", v, 1);
        VJ_CHECK(vmds41::verify_lean_m2_on() && spec_cascade::verify_lean_m2_from_env());
    }
    for (const char* v : {"", "0", "off", "false", "no"}) {
        setenv("VJ_DS41_VERIFY_LEAN_M2", v, 1);
        VJ_CHECK(!vmds41::verify_lean_m2_on());
    }
    unsetenv("VJ_DS41_VERIFY_LEAN_M2");
    setenv("VJ_DS41_VERIFY_PMC_KILL", "1", 1);
    VJ_CHECK(std::string(vmengine::ds41hot::ds41_verify_gu_symbol(2)) == "vj_verify_pmc_gu4");
    VJ_CHECK(std::string(vmengine::ds41hot::ds41_verify_down_symbol(2, true)) == "vj_verify_pmc_down4");
    setenv("VJ_DS41_VERIFY_M2_ULTRA", "1", 1);
    for (unsigned m : {2u, 3u, 4u, 6u}) {
        VJ_CHECK(vmengine::ds41hot::ds41_verify_gu_symbol(m) == "vj_verify_pmc_gu" + std::to_string(m));
        VJ_CHECK(vmengine::ds41hot::ds41_verify_down_symbol(m, true) == "vj_verify_pmc_down" + std::to_string(m));
    }
    unsetenv("VJ_DS41_VERIFY_M2_ULTRA");
    setenv("VJ_DS41_VERIFY_LEAN_M2", "1", 1);
    VJ_CHECK(std::string(vmengine::ds41hot::ds41_verify_gu_symbol(1)) == vjpmc::gu(1));
    VJ_CHECK(std::string(vmengine::ds41hot::ds41_verify_down_symbol(1, true)) == vjpmc::down(1));
    VJ_CHECK(std::string(vmengine::ds41hot::ds41_verify_gu_symbol(2)) == vjpmc::gu2);
    VJ_CHECK(std::string(vmengine::ds41hot::ds41_verify_down_symbol(2, true)) == vjpmc::down2);
    VJ_CHECK(v::verify_gu_grid(2) == 312u);
    VJ_CHECK(312u * 4u >= 240u && 312u * 4u / 60u != 40u);  // 1,248 waves = 20.8 waves/CU
    unsetenv("VJ_DS41_VERIFY_PMC_KILL");
    unsetenv("VJ_DS41_VERIFY_LEAN_M2");

    // ds41_defaults: K_MIN default stays 2 unless the lean flag is armed.
    setenv("VJ_DS41_DSPARK", "1", 1);
    unsetenv("VJ_DS41_DSPARK_K_MIN");
    setenv("VJ_DS41_VERIFY_LEAN_M2", "0", 1);
    apply_ds41_promoted_defaults();
    VJ_CHECK(std::getenv("VJ_DS41_DSPARK_K_MIN") &&
             std::string(std::getenv("VJ_DS41_DSPARK_K_MIN")) == "2");
    unsetenv("VJ_DS41_DSPARK_K_MIN");
    setenv("VJ_DS41_VERIFY_LEAN_M2", "1", 1);
    apply_ds41_promoted_defaults();
    VJ_CHECK(std::getenv("VJ_DS41_DSPARK_K_MIN") &&
             std::string(std::getenv("VJ_DS41_DSPARK_K_MIN")) == "1");
    // Clean the promoted defaults we may have set.
    for (const char* k : {"VJ_DS41_DSPARK_DYN_DEPTH", "VJ_DS41_DSPARK_K_MIN", "VEGAJET_DSPARK_P_MIN",
                          "VJ_DS41_DEPTH_GOV", "VJ_DS41_DSPARK_FAST_DRAFT", "VJ_DS41_DSPARK_STRAIGHT",
                          "VJ_DS41_DSPARK_ULTRA_DRAFT", "VJ_DS41_DSPARK_ULTRA_V2", "VJ_DS41_DSPARK_ULTRA_V3",
                          "VJ_DS41_DSPARK_MARKOV_CONF"})
        unsetenv(k);

    // Cost-aware K_min=1 selection with the opt-in flag.
    std::string note;
    unsetenv("VJ_DS41_VERIFY_LEAN_M2");
    unsetenv("VJ_DS41_DSPARK");
    unsetenv("VJ_DS41_DSPARK_K_MIN");
    setenv("VJ_DS41_DSPARK", "1", 1);
    auto def = spec_cascade::dspark_confidence_from_env({}, &note);
    VJ_CHECK(def.min_keep == 2u && !def.lean_m2);
    setenv("VJ_DS41_VERIFY_LEAN_M2", "1", 1);
    auto lean = spec_cascade::dspark_confidence_from_env({}, &note);
    VJ_CHECK(lean.min_keep == 1u && lean.lean_m2 && lean.max_keep == 5u);
    // P_RAW: p1=0.85 (confident), p2=0.30, p3=0.10, p4=0.05; E_draft(M=4) ~ 1.13.
    const float p_raw[5] = {0.85f, 0.30f, 0.10f, 0.05f, 0.01f};
    VJ_CHECK(spec_cascade::dspark_confidence_keep_probs(p_raw, 5, def) == 2u);   // default M=3
    VJ_CHECK(spec_cascade::dspark_confidence_keep_probs(p_raw, 5, lean) == 1u);  // lean M=2
    const auto choice = spec_cascade::dspark_lean_m2_choose(p_raw, 5, lean);
    VJ_CHECK(choice.k == 1u);
    VJ_CHECK(std::fabs(choice.expected - 1.85) < 1e-6);  // float p1=0.85 promoted to double
    VJ_CHECK(std::fabs(choice.cost_ms - 15.5) < 1e-12);
    const double tok_s_m2 = choice.rate * 1000.0;
    auto forced_m3 = lean;
    forced_m3.min_keep = 2u;
    const auto choice_m3 = spec_cascade::dspark_lean_m2_choose(p_raw, 5, forced_m3);
    VJ_CHECK(choice_m3.k == 2u);
    const double tok_s_m3 = choice_m3.rate * 1000.0;
    const double tok_s_raw = 1000.0 / 9.37;
    VJ_CHECK(tok_s_raw >= 106.71);
    VJ_CHECK(tok_s_m2 > 106.71 && tok_s_m2 > tok_s_m3 && tok_s_m3 < 106.71);
    std::printf("  P_RAW lean M=2: k=%u expected=%.3f tok cost=%.3f ms -> %.2f tok/s vs M=3 %.2f vs raw %.2f\n",
                choice.k, choice.expected, choice.cost_ms, tok_s_m2, tok_s_m3, tok_s_raw);
    // Sweep the p1>=0.70, p2<0.35 hard-prose wedge: lean M=2 always wins both raw and M=3.
    for (const auto& pr : std::array<std::array<float, 2>, 4>{{{0.70f, 0.30f}, {0.80f, 0.30f},
                                                                {0.90f, 0.25f}, {0.95f, 0.20f}}}) {
        const float probs[5] = {pr[0], pr[1], 0.10f, 0.05f, 0.01f};
        const auto ch = spec_cascade::dspark_lean_m2_choose(probs, 5, lean);
        auto f3 = lean;
        f3.min_keep = 2u;
        const auto c3 = spec_cascade::dspark_lean_m2_choose(probs, 5, f3);
        VJ_CHECK(ch.k == 1u && ch.rate * 1000.0 > 106.71 && ch.rate > c3.rate);
        VJ_CHECK(c3.rate * 1000.0 < 106.71);
    }

    // Depth governor shares the lean M=2 seed and picks k=1 (M=2) over k=0 raw and k=2 (M=3).
    spec_cascade::DepthCostConfig dgc;
    dgc.enabled = true;
    spec_cascade::CostAwareDepthGovernor gov(spec_cascade::depth_gov_from_env(dgc, &note));
    VJ_CHECK(std::fabs(gov.verify_ms(2) - 13.5) < 1e-12);
    VJ_CHECK(std::fabs(gov.draft_ms() - 2.0) < 1e-12);
    const auto dec = gov.evaluate(5, p_raw, 5);
    VJ_CHECK(dec.k == 1u && !dec.raw_step);
    VJ_CHECK(dec.rate * 1000.0 > 106.71);
    const double rate_m3 = gov.cycle_rate(2, p_raw, 5) * 1000.0;
    VJ_CHECK(rate_m3 < 106.71 && dec.rate * 1000.0 > rate_m3);
    // Deterministic greedy replay: truncated k=1 draft vs full M=1 target stream commits identical tokens.
    std::vector<int32_t> target(128);
    for (int j = 0; j < 128; ++j) target[j] = 5000 + j;
    std::vector<int32_t> out(target.begin(), target.begin() + 24);
    size_t pos = 24;
    while (out.size() < target.size()) {
        const uint32_t k = spec_cascade::dspark_lean_m2_choose(p_raw, 5, lean).k;
        std::vector<int32_t> draft;
        for (uint32_t j = 0; j < k && pos + j < target.size(); ++j) draft.push_back(target[pos + j]);
        size_t acc = 0;
        while (acc < draft.size() && pos + acc < target.size() && draft[acc] == target[pos + acc]) ++acc;
        const size_t take = std::min(target.size() - pos, acc + 1u);
        for (size_t j = 0; j < take; ++j) out.push_back(target[pos++]);
    }
    VJ_CHECK(out == target);
    restore();
}

}  // namespace

int main() {
    dense_parity<d::kW4A4>();
    dense_parity<d::kQ8>();
    dense_parity<d::kW4A8>();
    std::puts("  dense v5 M=2/3/4: bit-exact vs per-token M=1 and MaxM=4 (W4A4/Q8/W4A8)");
    gu_down_parity();
    std::puts("  pmc_gu{2,3}/pmc_down{2,3} CPU replay: bit-exact vs M=1 and MaxM=4 across M=2/3/4 (Q3/Q4/slots/combine7)");
    std::puts("  k=0 M=1 == M=2/M=6 row 0: dense v5, GU codes/scales/sums, DOWN partials and combine7");
#ifndef VJ_M1_ORACLE_ONLY
    env_and_cost_replay();
#endif
    std::printf("test_ds41_verify_lean_m2_cpu: PASS\n");
    return 0;
}
