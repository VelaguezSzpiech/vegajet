// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v5.hip"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace d = vjdensev3;
namespace s = vjsol;
namespace tb = vjds41trunk_b;
namespace v = vjverify;
namespace dn = vjverify::downv3;
std::mt19937 rng(44);
float sample() {
    return (int(rng() % 2049) - 1024) / 1031.f;
}
template <class T> uint64_t va(std::vector<T>& x) {
    return reinterpret_cast<uintptr_t>(x.data());
}
void exact(const std::vector<float>& ref, std::vector<float>& got) {
    VJ_CHECK(ref.size() == got.size() && !std::memcmp(ref.data(), got.data(), ref.size() * 4));
    // A one-bit fault must fail even when the decoded token wouldn't change.
    reinterpret_cast<unsigned char*>(got.data())[0] ^= 1;
    VJ_CHECK(std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0);
}

template <unsigned Width, unsigned F> void dense(unsigned M, unsigned k, bool fused) {
    constexpr unsigned n = 35, stride = n + 3;
    constexpr bool four = F == d::kW4A4;
    const unsigned blocks = k / 32, row = F == d::kQ8 ? k : k / 2;
    std::vector<uint32_t> w(n * row / 4), x(M * k / 4), tmp(s::quant_bytes / 4);
    std::vector<uint16_t> ws(n * blocks);
    std::vector<float> raw(M * (k + 1)), xs(M * blocks * 2), ref(6 * stride, -999.f), got(ref);
    for (auto& i : w)
        i = rng();
    for (auto& i : x)
        i = rng();
    for (auto& i : ws)
        i = 0x2000 + rng() % 3000;
    for (auto& i : xs)
        i = std::abs(sample());
    for (auto& i : raw)
        i = sample();
    std::fill_n(raw.begin(), 32, 0.f);
    d::Args a{va(w),           va(ws), fused ? va(raw) : va(x), fused ? 0 : va(xs),      va(ref),   n, k, F,
              unsigned(fused), M,      fused ? 4 * (k + 1) : k, fused ? 0u : blocks * 8, stride * 4};
    VJ_CHECK(d::compatible(a));
    d::replay<Width, F>(a);
    a.y = va(got);
    auto dual = s::single(a);
    if (!four) {
        dual.rows_a = 17;
        dual.rows_b = n - 17;
        dual.w_b = a.w + 17 * row;
        dual.ws_b = a.ws + 17 * blocks * 2;
        dual.y_b = a.y + 17 * 4;
        dual.y_b_tok_bytes = stride * 4;
        VJ_CHECK(d::dual_compatible(dual));
    }
    if (fused) {
        auto q = s::prepare(dual, va(tmp));
        const auto g = s::quant_grid(q);
        VJ_CHECK(g.y == M && g.x * 8 == blocks);
        VJ_CHECK(q.stride == a.x_tok_bytes && q.scale == q.q + M * dual.x_tok_bytes);
        for (unsigned m = 0; m < g.y; ++m)
            for (unsigned wg = 0; wg < g.x; ++wg)
                for (unsigned b = wg * 8; b < (wg + 1) * 8; ++b) {
                    auto in = tb::tb_make_srd(q.src + m * q.stride + b * 128);
                    float mx = 0;
                    for (unsigned i = 0; i < 8; ++i)
                        mx = std::max(mx, d::max_abs4(tb::tb_ld128_cached(in, i * 16)));
                    unsigned j = m * blocks + b;
                    for (unsigned i = 0; i < 8; ++i) {
                        unsigned code = d::pack_codes<F>(tb::tb_ld128_cached(in, i * 16), mx);
                        if (four)
                            tmp[j * 4 + i / 2] |= code << (16 * (i % 2));
                        else
                            tmp[j * 8 + i] = code;
                    }
                    tb::tb_store_f32(q.scale, j * (four ? 2 : 1), four ? mx * (1.f / 7) : mx / 127);
                }
    }
    for (unsigned wg = 0; wg < s::grid(dual); ++wg) {
        const bool second = wg >= s::groups(dual.rows_a);
        const unsigned begin = (wg - (second ? s::groups(dual.rows_a) : 0)) * s::rows;
        const auto weights = tb::tb_make_srd(second ? dual.w_b : dual.w_a),
                   scales = tb::tb_make_srd(second ? dual.ws_b : dual.ws_a);
        unsigned count = std::min(s::rows, (second ? dual.rows_b : dual.rows_a) - begin);
        float accum[s::threads][Width]{};
        for (unsigned b = 0; b < blocks; b += s::span<F>) {
            s::Tile<Width, F> tile{};
            for (unsigned t = 0; t < s::threads; ++t)
                s::stage(tile, dual, t, b);
            for (unsigned t = 0; t < count * 8; ++t)
                s::product(tile, weights, scales, (begin + t / 8) * blocks + b + t % 8, t % 8, accum[t], blocks - b);
        }
        for (unsigned t = 0; t < count * 8; t += 8)
            for (unsigned m = 0; m < M; ++m) {
                for (unsigned r = 4; r; r /= 2)
                    for (unsigned j = 0; j < r; ++j)
                        accum[t + j][m] += accum[t + j + r][m];
                tb::tb_store_f32(second ? dual.y_b : dual.y_a, m * stride + begin + t / 8, accum[t][m]);
            }
    }
    exact(ref, got);
}

// VJ_DS41_VERIFY_DENSE_TILE_FUSE=1 CPU replay: quantise raw FP32 blocks directly into
// the v5 Tile layout exactly as stage_fused_quant does (same pack_codes/store_codes
// and 8-lane max) and compare the output bit-exactly with the dense_v3 reference.
template <unsigned Width, unsigned F> void dense_fq(unsigned M, unsigned k) {
    constexpr unsigned n = 35, ystride = n + 3;
    const unsigned blocks = k / 32, row = F == d::kQ8 ? k : k / 2;
    const unsigned xstr = 4u * (k + 4u);  // 16-byte aligned raw FP32 token stride
    std::vector<uint32_t> w(n * row / 4);
    std::vector<uint16_t> ws(n * blocks);
    std::vector<float> raw(M * (k + 4u)), ref(Width * ystride, -999.f), got(ref);
    for (auto& i : w) i = rng();
    for (auto& i : ws) i = 0x2000 + rng() % 3000;
    for (auto& i : raw) i = sample();
    std::fill_n(raw.begin(), 32, 0.f);
    d::Args a{va(w), va(ws), va(raw), 0u, va(ref), n, k, F, d::kFuseQ, M, xstr, 0u, ystride * 4u};
    VJ_CHECK(d::compatible(a));
    d::replay<Width, F>(a);
    a.y = va(got);
    const auto dual = s::single(a);
    const auto x = tb::tb_make_srd(dual.x);
    for (unsigned wg = 0; wg < s::grid(dual); ++wg) {
        const bool second = wg >= s::groups(dual.rows_a);
        const unsigned begin = (wg - (second ? s::groups(dual.rows_a) : 0)) * s::rows;
        const auto weights = tb::tb_make_srd(second ? dual.w_b : dual.w_a),
                   scales = tb::tb_make_srd(second ? dual.ws_b : dual.ws_a);
        const unsigned count = std::min(s::rows, (second ? dual.rows_b : dual.rows_a) - begin);
        float accum[s::threads][Width]{};
        for (unsigned base = 0; base < blocks; base += s::span<F>) {
            const unsigned cnt = std::min(s::span<F>, blocks - base);
            s::Tile<Width, F> tile{};
            for (unsigned m = 0; m < M; ++m)
                for (unsigned b = 0; b < cnt; ++b) {
                    uint4 v[8];
                    float mx = 0.f;
                    for (unsigned sub = 0; sub < 8; ++sub) {
                        v[sub] = tb::tb_ld128_cached(x, m * xstr + (base + b) * 128u + sub * 16u);
                        mx = std::max(mx, d::max_abs4(v[sub]));
                    }
                    uint32_t q[8];
                    for (unsigned sub = 0; sub < 8; ++sub) q[sub] = d::pack_codes<F>(v[sub], mx);
                    for (unsigned sub = 0; sub < 8; ++sub) {
                        const uint32_t next = F == d::kW4A8 ? q[sub ^ 1u] : 0u;
                        if constexpr (F == d::kW4A8)
                            d::store_codes<Width, F>(tile, m, b, sub, q[sub], next, mx);
                        else
                            d::store_codes<Width, F>(tile.bank[0], m, b, sub, q[sub], next, mx);
                    }
                }
            for (unsigned m = M; m < Width; ++m)
                for (unsigned b = 0; b < cnt; ++b) {
                    if constexpr (F == d::kW4A8) {
                        tile.lo[m][b] = make_uint4(0, 0, 0, 0);
                        tile.hi[m][b] = make_uint4(0, 0, 0, 0);
                        tile.sc[m][b] = 0.0f;
                    } else {
                        auto& st = tile.bank[0];
                        st.lo[m][b] = make_uint4(0, 0, 0, 0);
                        if constexpr (F != d::kW4A4) st.hi[m][b] = make_uint4(0, 0, 0, 0);
                        st.sc[m][b] = 0.0f;
                    }
                }
            for (unsigned t = 0; t < count * 8; ++t)
                s::product(tile, weights, scales, (begin + t / 8) * blocks + base + t % 8, t % 8,
                           accum[t], blocks - base);
        }
        for (unsigned t = 0; t < count * 8; t += 8)
            for (unsigned m = 0; m < M; ++m) {
                for (unsigned r = 4; r; r /= 2)
                    for (unsigned j = 0; j < r; ++j) accum[t + j][m] += accum[t + j + r][m];
                tb::tb_store_f32(second ? dual.y_b : dual.y_a, m * ystride + begin + t / 8, accum[t][m]);
            }
    }
    exact(ref, got);
}

// Packed triplet oracle: compare independent scalar decode to the permuted
// Q3 stripe / Q4 XOR dot, including the shared Q3 metadata for adjacent blocks.
float dot(unsigned expert, unsigned slot, bool shared, bool packed) {
    std::mt19937 gen(1 + expert * 64 + slot);
    float a[8]{};
    for (unsigned k = 0; k < 24; ++k) {
        unsigned q[4], lanes[8];
        for (auto& i : q)
            i = gen();
        v::q3_lanes(q[0], q[1], q[2], lanes);
        int sum = 0, dot = 0;
        for (unsigned i = 0; i < 32; ++i) {
            int x = int(gen() % 255) - 127;
            unsigned p = v::perm_stripe(i);
            int code = shared ? v::q4_code(q[i / 8], i) : int(v::q3_code(q[0], q[1], q[2], i));
            if (packed)
                code =
                    shared ? int(((q[i / 8] >> (4 * (i % 8))) & 15) ^ 8) : int((lanes[p / 4] >> (8 * (p % 4))) & 255);
            sum += x;
            dot += x * code;
        }
        if (shared && packed) dot -= 8 * sum;
        const float delta = shared ? float(dot) : std::fma(-v::f16_to_f32(0x4100 + k / 2), float(sum), float(dot));
        a[k % 8] = std::fma(v::f16_to_f32(0x2400 + k / 2) * float(k + 1) / 128, delta, a[k % 8]);
    }
    for (unsigned r = 4; r; r /= 2)
        for (unsigned i = 0; i < r; ++i)
            a[i] += a[i + r];
    return a[0];
}
void down(unsigned M, unsigned U) {
    int ids[36];
    float route[36];
    std::vector<unsigned> experts;
    std::array<uint64_t, 36> pairs{};
    for (unsigned p = 0; p < M * 6; ++p) {
        ids[p] = U && p % 11 != 3 ? int(p % U) : -1;
        if (p == 1) ids[p] = ids[0];
        route[p] = p % 7 == 4 ? 0.f : std::abs(sample());
        if (ids[p] < 0 || !route[p]) continue;
        if (!pairs[ids[p]]) experts.push_back(ids[p]);
        pairs[ids[p]] |= 1ull << p;
    }
    experts.push_back(36);
    unsigned n = experts.size();
    std::vector<float> planes(s::down_bytes(M) / 4, 0.f), ref(M * dn::kDim), got(ref);
    VJ_CHECK(s::combine_grid(M) * s::combine_threads * 4 == ref.size());
    VJ_CHECK(planes.size() == dn::kSlots * ref.size());
    std::vector<unsigned> seen(n * dn::kGrid);
    float prod[37][6]{};
    for (auto e : experts) {
        uint16_t owners[6]{};
        for (unsigned m = 0; m < M; ++m) {
            if (e == 36)
                owners[m] = dn::owner(m, 64);
            else
                dn::compact(pairs[e], m, owners);
        }
        for (unsigned i = 0; i < M && owners[i]; ++i)
            prod[e][dn::token_of(owners[i])] = dot(e, dn::activation_slot(owners[i]), e == 36, true);
    }
    for (unsigned wg = 0; wg < s::workers; ++wg)
        for (unsigned t = wg; t < seen.size(); t += s::workers) {
            unsigned e = experts[s::task_expert(t)], row = s::task_row(t);
            VJ_CHECK(++seen[t] == 1 && row + 32 <= dn::kDim);
            for (unsigned m = 0; m < M; ++m)
                for (unsigned j = 0; j < 7; ++j) {
                    unsigned p = m * 6 + j;
                    if (j == 6 ? e != 36 : e == 36 || !(pairs[e] & (1ull << p))) continue;
                    for (unsigned r = row; r < row + 32; ++r)
                        planes[s::slot_offset(M, m, j, r)] = (prod[e][m] + r) * (j == 6 ? 1.f : route[p]);
                }
        }
    for (auto count : seen)
        VJ_CHECK(count == 1);
    for (unsigned m = 0; m < M; ++m) {
        float scalar[7]{};
        for (unsigned j = 0; j < 6; ++j) {
            unsigned p = m * 6 + j, first = m * 6;
            if (ids[p] < 0 || !route[p]) continue;
            while (ids[first] != ids[p] || !route[first])
                ++first;
            scalar[j] = dot(ids[p], m * 7 + first % 6, false, false);
        }
        scalar[6] = dot(36, m * 7 + 6, true, false);
        for (unsigned r = 0; r < dn::kDim; ++r) {
            unsigned i = m * dn::kDim + r;
            float slots[7];
            for (unsigned j = 0; j < 7; ++j) {
                unsigned p = m * 6 + j;
                slots[j] = planes[i + j * ref.size()];
                float val = j == 6 ? scalar[j] + r : ids[p] < 0 || !route[p] ? 0.f : (scalar[j] + r) * route[p];
                ref[i] = j ? ref[i] + val : val;
            }
            got[i] = v::combine7(slots[0], slots[1], slots[2], slots[3], slots[4], slots[5], slots[6]);
        }
    }
    exact(ref, got);
}

float reduce(const float* x, const float* w, unsigned n, bool vector) {
    float partial[256];
    for (unsigned t = 0; t < 256; ++t) {
        float chain[4]{};
        if (vector) {
            for (unsigned c = t * 4; c < n; c += 1024)
                for (unsigned i = 0; i < 4; ++i)
                    chain[i] = std::fma(x[c + i], w[c + i], chain[i]);
        } else
            for (unsigned i = 0; i < 4; ++i)
                for (unsigned c = t * 4 + i; c < n; c += 1024)
                    chain[i] = std::fma(x[c], w[c], chain[i]);
        partial[t] = (chain[0] + chain[1]) + (chain[2] + chain[3]);
    }
    for (unsigned r = 16; r; r /= 2)
        for (unsigned j = 0; j < 256; ++j)
            if (j % 32 < r) partial[j] += partial[j + r];
    return vjhcmega::ordered8(partial[0], partial[32], partial[64], partial[96], partial[128], partial[160],
                              partial[192], partial[224]);
}
void hc(unsigned M) {
    constexpr unsigned D = dn::kDim;
    std::vector<float> h(4 * D), w(4 * D), norm(D), z(D), ref, got;
    for (auto& i : w)
        i = sample();
    for (auto& i : norm)
        i = sample();
    for (unsigned m = 0; m < M; ++m) {
        for (auto& i : h)
            i = sample();
        float p[] = {sample(), sample(), sample(), sample()};
        for (bool vec : {false, true}) {
            auto& dst = vec ? got : ref;
            dst.push_back(reduce(h.data(), w.data(), 4 * D, vec));
            for (unsigned c = 0; c < D; ++c) {
                if (vec)
                    z[c] = vjds41split::collapse(p[0], p[1], p[2], p[3], h[c], h[D + c], h[2 * D + c], h[3 * D + c]);
                else
                    z[c] = std::fma(p[0], h[c], p[1] * h[D + c]) + std::fma(p[2], h[2 * D + c], p[3] * h[3 * D + c]);
            }
            float inv = 1.f / std::sqrt(reduce(z.data(), z.data(), D, vec) / D + 1e-20f);
            dst.push_back(inv);
            for (unsigned c = 0; c < D; c += 32) {
                float mx = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    float y = z[c + i] * inv;
                    if (m % 2) z[c + i] = y = y * norm[c + i];
                    dst.push_back(y);
                }
                const unsigned step = vec ? 4 : 1;
                for (unsigned i = 0; i < 32; i += step)
                    for (unsigned j = 0; j < step; ++j)
                        mx = std::max(mx, std::abs(z[c + i + j]));
                float d = vjf::q8_scale(mx) * (m % 2 ? 1.f : inv);
                int sum = 0;
                for (unsigned i = 0; i < 32; i += step) {
                    uint32_t packed = 0;
                    for (unsigned j = 0; j < step; ++j)
                        packed |= uint32_t(uint8_t(vjf::q8_code(z[c + i + j], mx))) << (8 * j);
                    for (unsigned j = 0; j < step; ++j) {
                        int code = int8_t(packed >> (8 * j));
                        dst.push_back(float(code));
                        sum += code;
                    }
                }
                dst.push_back(d);
                dst.push_back(vjf::f2h(d));
                dst.push_back(vjf::f2h(d * sum));
            }
        }
    }
    exact(ref, got);
}
template <unsigned W> void run(unsigned M) {
    for (bool fused : {true, false}) {
        for (auto k : {1280u, 2560u, 2816u})
            dense<W, d::kW4A4>(M, k, fused);
        dense<W, d::kQ8>(M, 5120, fused);
        dense<W, d::kW4A8>(M, 5120, fused);
    }
    for (auto k : {1280u, 2560u, 2816u})
        dense_fq<W, d::kW4A4>(M, k);
    dense_fq<W, d::kQ8>(M, 5120);
    dense_fq<W, d::kW4A8>(M, 5120);
    for (unsigned u : {0u, 2u, 12u, 20u, 36u})
        down(M, u);
    hc(M);
}
} // namespace
int main() {
    for (unsigned m = 2; m <= 6; ++m) {
        if (m <= 4)
            run<4>(m);
        else
            run<6>(m);
    }
    std::puts("SOL v2 CPU exact: M=2..6 dense/dual, compact down, HC/RMS/Q8 and negative controls");
}
