// SPDX-License-Identifier: AGPL-3.0-only
// Bit-exact CPU replay of VJ_DS41_VERIFY_DENSE_V6 against two v5 oracles:
//   (1) vjsol::stage / vjsol::product driven per thread exactly as the v5
//       kernel's grid/K loop does (the code that runs on the GPU today), and
//   (2) the independent vjdensev3::replay row oracle.
// v6 is driven through its own device functions (stage, lane_of, row_of,
// prefetch, stream) per thread, with the xor-4/2/1 ds_swizzle tree emulated
// lane-parallel. Every output float is compared with memcmp; untouched
// sentinels and a negative control are checked too.
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v5.hip"
#define VJ_DV6_V3_INCLUDED 1
#include "ops/kernels/vj_ds41_verify_dense_v6.hip"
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
namespace v6 = vjdv6;
namespace tb = vjds41trunk_b;
std::mt19937 rng(0x77d6);

template <class T> uint64_t va(std::vector<T>& x) { return reinterpret_cast<uintptr_t>(x.data()); }

uint16_t f16_scale() {
    switch (rng() % 16) {
    case 0: return 0x0000;                          // zero scale
    case 1: return 0x8000;                          // negative zero
    case 2: return uint16_t(0x0001 + rng() % 0x3ff); // subnormal
    case 3: return uint16_t(0x7800 + rng() % 0x3ff); // large
    case 4: return uint16_t(0x8000 | (0x2000 + rng() % 0x3000)); // negative
    default: return uint16_t(0x1800 + rng() % 0x2000);
    }
}
float act_scale() {
    switch (rng() % 12) {
    case 0: return 0.f;
    case 1: return 1e-30f;
    case 2: return 3.5e4f;
    default: return float(rng() % 100000 + 1) * 1e-6f;
    }
}
uint32_t code_word() {
    switch (rng() % 10) {
    case 0: return 0x80808080u; // -128 bytes / -8 nibbles
    case 1: return 0x7f7f7f7fu;
    case 2: return 0u;
    default: return uint32_t(rng());
    }
}

struct Case {
    unsigned F, M, cols, rows_a, rows_b;
};

struct Data {
    std::vector<uint32_t> wa, wb, x;
    std::vector<uint16_t> wsa, wsb;
    std::vector<float> xs;
    unsigned stride_a, stride_b;
};

Data make(const Case& c) {
    Data g;
    const unsigned nb = c.cols / 32, row_bytes = c.cols / 2; // both formats carry W4 weights
    g.wa.resize(size_t(c.rows_a) * row_bytes / 4);
    g.wb.resize(size_t(std::max(c.rows_b, 1u)) * row_bytes / 4);
    for (auto& i : g.wa) i = code_word();
    for (auto& i : g.wb) i = code_word();
    g.wsa.resize(size_t(c.rows_a) * nb);
    g.wsb.resize(size_t(std::max(c.rows_b, 1u)) * nb);
    for (auto& i : g.wsa) i = f16_scale();
    for (auto& i : g.wsb) i = f16_scale();
    const unsigned x_tok = c.F == d::kW4A4 ? c.cols / 2 : c.cols;
    g.x.resize(size_t(6) * x_tok / 4); // six token planes: dead tokens must never be read past M
    for (auto& i : g.x) i = code_word();
    g.xs.resize(size_t(6) * nb * 2);
    for (auto& i : g.xs) i = act_scale();
    g.stride_a = c.rows_a + 5;
    g.stride_b = std::max(c.rows_b, 1u) + 7;
    return g;
}

d::DualArgs args(const Case& c, Data& g, std::vector<float>& ya, std::vector<float>& yb) {
    const unsigned nb = c.cols / 32;
    d::DualArgs a{};
    a.w_a = va(g.wa); a.ws_a = va(g.wsa);
    a.w_b = c.rows_b ? va(g.wb) : 0; a.ws_b = c.rows_b ? va(g.wsb) : 0;
    a.x = va(g.x); a.xs = va(g.xs);
    a.y_a = va(ya); a.y_b = c.rows_b ? va(yb) : 0;
    a.rows_a = c.rows_a; a.rows_b = c.rows_b; a.cols = c.cols; a.format = c.F;
    a.flags = 0; a.M = c.M;
    a.x_tok_bytes = c.F == d::kW4A4 ? c.cols / 2 : c.cols;
    a.xs_tok_bytes = c.F == d::kW4A4 ? nb * 8 : nb * 4;
    a.y_a_tok_bytes = g.stride_a * 4; a.y_b_tok_bytes = c.rows_b ? g.stride_b * 4 : 0;
    return a;
}

// (1) v5 as dispatched: vjsol::grid WGs of vjsol::threads, span<F> K steps.
template <unsigned F> void run_v5(const d::DualArgs& dual) {
    constexpr unsigned W = 6;
    const unsigned blocks = dual.cols / 32;
    for (unsigned wg = 0; wg < s::grid(dual); ++wg) {
        const bool second = wg >= s::groups(dual.rows_a);
        const unsigned begin = (wg - (second ? s::groups(dual.rows_a) : 0)) * s::rows;
        const auto weights = tb::tb_make_srd(second ? dual.w_b : dual.w_a),
                   scales = tb::tb_make_srd(second ? dual.ws_b : dual.ws_a);
        const unsigned count = std::min(s::rows, (second ? dual.rows_b : dual.rows_a) - begin);
        std::vector<std::array<float, W>> accum(s::threads);
        for (auto& a : accum) a.fill(0.f);
        for (unsigned b = 0; b < blocks; b += s::span<F>) {
            static s::Tile<W, F> tile;
            tile = {};
            for (unsigned t = 0; t < s::threads; ++t) s::stage(tile, dual, t, b);
            for (unsigned t = 0; t < count * 8; ++t) {
                float acc[W];
                std::memcpy(acc, accum[t].data(), sizeof acc);
                s::product(tile, weights, scales, (begin + t / 8) * blocks + b + t % 8, t % 8, acc, blocks - b);
                std::memcpy(accum[t].data(), acc, sizeof acc);
            }
        }
        for (unsigned t = 0; t < count * 8; t += 8)
            for (unsigned m = 0; m < dual.M; ++m) {
                for (unsigned r = 4; r; r /= 2)
                    for (unsigned j = 0; j < r; ++j) accum[t + j][m] += accum[t + j + r][m];
                tb::tb_store_f32(second ? dual.y_b : dual.y_a,
                                 m * ((second ? dual.y_b_tok_bytes : dual.y_a_tok_bytes) / 4) + begin + t / 8,
                                 accum[t][m]);
            }
    }
}

// (2) independent row oracle.
template <unsigned F> void run_replay(const d::DualArgs& a) {
    d::Args aa{a.w_a, a.ws_a, a.x, a.xs, a.y_a, a.rows_a, a.cols, a.format, a.flags, a.M,
               a.x_tok_bytes, a.xs_tok_bytes, a.y_a_tok_bytes};
    d::replay<6, F>(aa);
    if (a.rows_b) {
        d::Args bb{a.w_b, a.ws_b, a.x, a.xs, a.y_b, a.rows_b, a.cols, a.format, a.flags, a.M,
                   a.x_tok_bytes, a.xs_tok_bytes, a.y_b_tok_bytes};
        d::replay<6, F>(bb);
    }
}

// v6 per thread, ds_swizzle xor tree emulated with simultaneous lane reads.
// perturb != 0 is the negative control: it reverses the lane's chain order.
template <unsigned F> void run_v6(const d::DualArgs& a, bool perturb = false) {
    constexpr unsigned T = v6::tokens<F>, threads = v6::Geo<F>::threads, waves = threads / 64;
    const unsigned blocks = a.cols / 32;
    static v6::Image<F> image;
    for (unsigned wg = 0; wg < v6::grid(a); ++wg) {
        image = {};
        for (unsigned w = 0; w < waves; ++w)
            for (unsigned l = 0; l < 64; ++l) v6::stage<F>(image, a, w, l);
        std::vector<std::array<float, T>> acc(threads);
        std::vector<v6::Row> rows(threads);
        std::vector<v6::Lane> lanes(threads);
        for (unsigned t = 0; t < threads; ++t) {
            lanes[t] = v6::lane_of<F>(wg, t);
            rows[t] = v6::row_of<F>(a, v6::lane_of<F>(wg, t / 64 * 64).grow, lanes[t].grow);
            acc[t].fill(0.f);
            if (!rows[t].valid) continue;
            tb::TrunkBlock q[v6::kDepthOf<F>]{};
            v6::prefetch<F, 0, v6::kDepthOf<F> / 2>(rows[t], blocks, lanes[t].l, q);
            v6::prefetch<F, v6::kDepthOf<F> / 2, v6::kDepthOf<F>>(rows[t], blocks, lanes[t].l, q);
            float r[T]{};
            if (!perturb) {
                v6::stream<F>(image, rows[t], blocks, lanes[t].l, lanes[t].m0, q, r);
            } else { // reversed chain: must not match bit-for-bit
                v6::Link k{0, 0};
                const uint32_t roff = (rows[t].row * blocks + lanes[t].l) * 16u, soff = (rows[t].row * blocks + lanes[t].l) * 2u;
                for (int j = int(blocks / 8) - 1; j >= 0; --j)
                    v6::consume_tok<F, T>(tb::tb_fetch<F>(rows[t].w, rows[t].ws, roff, soff, unsigned(j) * 8u), image,
                                          lanes[t].m0, lanes[t].l + unsigned(j) * 8u, r, k);
            }
            std::memcpy(acc[t].data(), r, sizeof r);
        }
        for (unsigned j = 0; j < T; ++j) {
            std::vector<float> y(threads);
            for (unsigned t = 0; t < threads; ++t) y[t] = acc[t][j];
            for (unsigned x : {4u, 2u, 1u}) { // ds_swizzle bitmask mode: lane ^ x within 32
                std::vector<float> n(y);
                for (unsigned t = 0; t < threads; ++t) n[t] = y[t] + y[t ^ x];
                y = n;
            }
            for (unsigned t = 0; t < threads; ++t) {
                const unsigned m = lanes[t].m0 + j;
                if (rows[t].valid && !lanes[t].l && m < a.M)
                    tb::tb_store_f32(rows[t].second ? a.y_b : a.y_a,
                                     rows[t].row + m * ((rows[t].second ? a.y_b_tok_bytes : a.y_a_tok_bytes) / 4), y[t]);
            }
        }
    }
}

template <unsigned F> unsigned check(const Case& c) {
    Data g = make(c);
    const size_t na = size_t(6) * g.stride_a, nbs = size_t(6) * g.stride_b;
    std::vector<float> a5(na, -999.f), b5(nbs, -999.f), ar(na, -999.f), br(nbs, -999.f), a6(na, -999.f), b6(nbs, -999.f);
    auto A5 = args(c, g, a5, b5), AR = args(c, g, ar, br), A6 = args(c, g, a6, b6);
    VJ_CHECK(v6::supported(A6));
    // v5 requires K blocks aligned to its 8-lane staging span (Q8: 16).
    const bool have5 = (c.cols / 32) % (F == d::kQ8 ? 16u : 8u) == 0;
    if (have5) run_v5<F>(A5);
    else { a5 = std::vector<float>(na, -999.f); b5 = std::vector<float>(nbs, -999.f); }
    run_replay<F>(AR);
    if (!have5) { a5 = ar; b5 = br; }
    run_v6<F>(A6);
    const bool ok5 = !std::memcmp(a5.data(), a6.data(), na * 4) && !std::memcmp(b5.data(), b6.data(), nbs * 4);
    const bool okr = !std::memcmp(ar.data(), a6.data(), na * 4) && !std::memcmp(br.data(), b6.data(), nbs * 4);
    unsigned written = 0, mism = 0;
    for (size_t i = 0; i < na; ++i) { written += a6[i] != -999.f; mism += std::memcmp(&a5[i], &a6[i], 4) != 0; }
    for (size_t i = 0; i < nbs; ++i) { written += b6[i] != -999.f; mism += std::memcmp(&b5[i], &b6[i], 4) != 0; }
    // Sentinels: exactly M x rows outputs written (finite or not), nothing past M or past rows.
    unsigned expect = c.M * (c.rows_a + c.rows_b), sentinel_ok = 1;
    for (unsigned m = 0; m < 6; ++m)
        for (unsigned r = 0; r < g.stride_a; ++r) {
            const bool live = m < c.M && r < c.rows_a;
            if (!live && std::memcmp(&a6[m * g.stride_a + r], &a5[m * g.stride_a + r], 4)) sentinel_ok = 0;
            if (!live && a6[m * g.stride_a + r] != -999.f) sentinel_ok = 0;
        }
    // Negative control: reversed chain order must change at least one bit.
    std::vector<float> an(na, -999.f), bn(nbs, -999.f);
    auto AN = args(c, g, an, bn);
    run_v6<F>(AN, true);
    const bool neg = std::memcmp(an.data(), a6.data(), na * 4) || std::memcmp(bn.data(), b6.data(), nbs * 4);
    std::printf("%-5s M=%u K=%-5u rows=%u+%u grid=%u: v6==v5%s %s, v6==replay %s, mismatches=%u, written=%u/%u, "
                "sentinels %s, negative-control %s\n",
                F == d::kW4A8 ? "W4A8" : "W4A4", c.M, c.cols, c.rows_a, c.rows_b, v6::grid(A6), have5 ? "" : "(n/a:=replay)", ok5 ? "BITEXACT" : "DIFF",
                okr ? "BITEXACT" : "DIFF", mism, written, expect, sentinel_ok ? "ok" : "BAD", neg ? "detected" : "MISSED");
    VJ_CHECK(ok5 && okr && sentinel_ok && neg);
    return mism;
}
} // namespace

int main() {
    unsigned bad = 0;
    // Live M=6 shapes (rank 0, pos 33 capture): dual wq_a+wkv, and wo_b.
    bad += check<d::kW4A8>({d::kW4A8, 6, 5120, 1280, 512});
    bad += check<d::kW4A4>({d::kW4A4, 6, 3072, 5120, 0});
    // Other M, ragged last WG, single matrix, A/B split mid-WG, smaller/larger K.
    for (unsigned M : {2u, 3u, 4u, 5u})
        bad += check<d::kW4A8>({d::kW4A8, M, 5120, 1280, 512});
    bad += check<d::kW4A8>({d::kW4A8, 6, 2560, 44, 20});
    bad += check<d::kW4A8>({d::kW4A8, 5, 3840, 37, 0});
    bad += check<d::kW4A8>({d::kW4A8, 6, 5120, 100, 61});
    for (unsigned M : {2u, 5u})
        bad += check<d::kW4A4>({d::kW4A4, M, 3072, 5120, 0});
    bad += check<d::kW4A4>({d::kW4A4, 6, 4096, 77, 0});
    bad += check<d::kW4A4>({d::kW4A4, 6, 2048, 32, 17});
    // Host contract: shapes that must stay on v5.
    d::DualArgs q{};
    q.format = d::kW4A8; q.M = 6; q.cols = 6144; q.rows_a = 8544; q.w_a = q.ws_a = q.y_a = 1;
    VJ_CHECK(!v6::supported(q)); // Engram 8544x6144: image would exceed LDS
    q.format = d::kQ8; q.cols = 5120; q.rows_a = 512;
    VJ_CHECK(!v6::supported(q)); // Q8 stays on v5
    q.format = d::kW4A4; q.cols = 3072; q.rows_a = 5120; q.flags = 1;
    VJ_CHECK(!v6::supported(q)); // fused-quant input stays on v5's prep path
    q.flags = 0; q.cols = 1024;
    VJ_CHECK(!v6::supported(q)); // fewer than two prefetch rounds
    q.format = d::kW4A8; q.cols = 5120; q.rows_a = 1282; q.rows_b = 510; q.w_b = q.ws_b = q.y_b = 1;
    VJ_CHECK(!v6::supported(q)); // A/B split off a wave boundary
    std::printf("dense_v6 CPU parity: %s (%u mismatching floats)\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
