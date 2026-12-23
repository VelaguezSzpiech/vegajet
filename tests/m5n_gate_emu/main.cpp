// SPDX-License-Identifier: AGPL-3.0-only
// Same random input to both builds of unit.cpp; every output buffer (guard bytes included) must match bit for bit.
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <random>
#include <vector>
#include "ops/gemv_q8_fused.hpp"
#include "ops/kernels/vj_m5n_gdp_abi.hpp"
#define __device__
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"
#include "ops/kernels/m5n/m5n_abi.hpp"
using namespace vegajet::m5n;
std::mt19937 rng(7);
float rf(float s = 1.0f) { return std::normal_distribution<float>(0, s)(rng); }
std::vector<float> fv(size_t n, float s = 1.0f) { std::vector<float> v(n); for (auto& x : v) x = rf(s); return v; }
template <class T> std::vector<T> bv(size_t n) { std::vector<T> v(n); for (auto& x : v) x = T(rng()); return v; }
std::vector<uint16_t> f16v(size_t n) { std::vector<uint16_t> v(n); for (auto& x : v) { _Float16 h = _Float16(rf(0.02f)); memcpy(&x, &h, 2); } return v; }
std::vector<uint16_t> bf16v(size_t n) { std::vector<uint16_t> v(n); for (auto& x : v) { float f = rf(0.05f); uint32_t u; memcpy(&u, &f, 4); x = u >> 16; } return v; }
template <class T> uint64_t u(const std::vector<T>& v) { return reinterpret_cast<uint64_t>(v.data()); }
void* lib[2];
int fails = 0, cases = 0;
template <class F> F sym(int i, const char* n) { void* p = dlsym(lib[i], n); if (!p) { printf("no %s\n", n); exit(2); } return (F)p; }
void check(const char* name, const std::vector<std::vector<uint8_t>>& a, const std::vector<std::vector<uint8_t>>& b, const std::vector<std::vector<uint8_t>>& before) {
    ++cases;
    bool same = a == b, wrote = a != before;
    if (!same || !wrote) { ++fails; printf("FAIL %s%s\n", name, same ? " (no output)" : ""); }
}
template <class T> std::vector<uint8_t> bytes(const std::vector<T>& v) { auto* p = reinterpret_cast<const uint8_t*>(v.data()); return {p, p + v.size() * sizeof(T)}; }
// Runs f(lib) for both builds from the same initial state of the output vectors.
template <class F, class... V> void both(const char* name, F f, V&... outs) {
    std::vector<std::vector<uint8_t>> res[2], init{bytes(outs)...};
    for (int i = 0; i < 2; ++i) {
        size_t k = 0;
        ((memcpy(outs.data(), init[k].data(), init[k].size()), ++k), ...);
        f(i);
        res[i] = {bytes(outs)...};
    }
    check(name, res[0], res[1], init);
}
char nm[200];
void gdp() {
    for (uint32_t nh : {1u, 3u}) for (uint32_t dim : {1024u, 3072u}) for (uint32_t m = 1; m <= 4; ++m) for (uint32_t pos : {0u, 2u, 13u}) {
        const uint32_t ps = nh * 704 + nh * 64 + 32;
        auto proj = fv(m * ps), x = fv(m * dim), dt = fv(nh), ne = fv(nh), cw = fv(nh * 704 * 4), on = fv(nh * 64);
        for (auto& v : ne) v = -fabsf(v);
        auto wd = bv<int8_t>(nh * dim), wb = bv<int8_t>(3 * nh * dim);
        auto wdd = f16v(nh * dim / 32), wbd = f16v(3 * nh * dim / 32);
        auto conv = fv(8 * nh * 704), s = fv(size_t(8) * nh * 64 * 128, 0.01f), out = fv(m * (nh * 64 + 16));
        GdpKA a{};
        a.proj = u(proj); a.x = u(x); a.w_decay = u(wd); a.w_decay_d = u(wdd); a.w_beta = u(wb); a.w_beta_d = u(wbd);
        a.dt_bias = u(dt); a.neg_exp_a = u(ne); a.conv_w = u(cw); a.conv_ring = u(conv); a.s_ring = u(s); a.o_norm = u(on); a.out = u(out);
        a.nh = nh; a.dim = dim; a.proj_stride = ps; a.x_stride = dim; a.out_stride = nh * 64 + 16; a.pos = pos; a.m = m;
        snprintf(nm, 200, "gdp nh %u dim %u m %u pos %u", nh, dim, m, pos);
        both(nm, [&](int i) { sym<void (*)(const GdpKA*)>(i, "k_gdp")(&a); }, conv, s, out);
    }
}
void fmv() {
    for (uint32_t rows : {4u, 10u, 129u}) for (uint32_t m = 1; m <= 4; ++m) {
        auto w16 = bf16v(size_t(rows) * kMixDim); auto w32 = fv(size_t(rows) * kMixDim); auto x = fv(4 * kMixDim), y = fv(4 * rows + 8);
        FmvKA a{reinterpret_cast<const float*>(w16.data()), x.data(), y.data(), rows};
        snprintf(nm, 200, "fmv rows %u m %u", rows, m);
        if (m > 1) both(nm, [&](int i) { sym<void (*)(const FmvKA*, uint32_t)>(i, "k_fmv_rows")(&a, m); }, y);
        y = fv(y.size()), a.y = y.data();
        both(nm, [&](int i) { sym<void (*)(const FmvKA*, uint32_t, int)>(i, "k_fmv_loop")(&a, m, 0); }, y);
        a.w = w32.data(), y = fv(y.size()), a.y = y.data();
        both(nm, [&](int i) { sym<void (*)(const FmvKA*, uint32_t, int)>(i, "k_fmv_loop")(&a, m, 1); }, y);
    }
}
void gemv() {
    for (int hnorm : {0, 1}) for (uint32_t K : {256u, 512u, 768u, 3072u}) for (uint32_t m = 1; m <= 4; ++m) for (uint32_t mode : {0u, 1u, 2u}) {
        if (hnorm && K > 1024) continue;
        const uint32_t rows[2] = {K < 1024 ? 100u : 97u, 64},  // emulated shuffles need whole waves: rows % (64 / lanes) == 0
                        rpg = vegajet::ops::gemv_q8_fused_rows_per_group(K), rg = 3;
        auto x = fv(4 * (K + 32)); for (uint32_t i = 0; i < 64; ++i) x[i] = 0;  // zero blocks too
        auto on = fv(K);
        std::vector<int8_t> wq[2]; std::vector<uint16_t> wd[2]; std::vector<float> y[2];
        vegajet::ops::GemvQ8FusedKA a{};
        a.x = u(x); a.cols = K; a.x_stride = K + 32; a.m = m; a.nseg = 2; a.rg = rg; a.accumulate = mode; a.scale = 0.7f;
        for (int s = 0; s < 2; ++s) {
            wq[s] = bv<int8_t>(size_t(rows[s]) * K); wd[s] = f16v(rows[s] * K / 32); y[s] = fv(4 * (rows[s] + 5));
            a.wq[s] = u(wq[s]); a.wd[s] = u(wd[s]); a.y[s] = u(y[s]); a.rows[s] = rows[s]; a.y_stride[s] = rows[s] + 5;
            a.wg_end[s] = (s ? a.wg_end[0] : 0) + (rows[s] + rpg * rg - 1) / (rpg * rg);
        }
        snprintf(nm, 200, "gemv hnorm %d K %u m %u mode %u", hnorm, K, m, mode);
        both(nm, [&](int i) { sym<void (*)(const void*, const float*)>(i, "k_gemv")(&a, hnorm ? on.data() : nullptr); }, y[0], y[1]);
    }
}
void moe() {
    using namespace m5n;
    for (uint32_t hs : {1376u, 1344u}) for (uint32_t nt = 1; nt <= 4; ++nt) {
        const uint32_t items = 2;  // the grid holds one more: item >= nitems
        const uint64_t stride = uint64_t(hs) * 768 / 2 + hs * 768 / 32;
        auto w = bv<uint8_t>(3 * stride);
        for (int e = 0; e < 3; ++e) for (uint64_t i = uint64_t(hs) * 384; i < stride; ++i) w[e * stride + i] = w[e * stride + i] % 9 ? 118 + w[e * stride + i] % 8 : 0;
        std::vector<Item> it(3); uint32_t n = items;
        it[0] = {2, nt, {1, 0, 3, 2}}; it[1] = {0, nt % 4 + 1, {3, 2, 1, 0}}; it[2] = {1, 1, {0}};
        auto z = bv<int8_t>(4 * 768); auto zs = fv(4 * 24, 0.01f);
        auto h = bv<int8_t>(3 * 4 * hs); auto hsc = fv(3 * 4 * hs / 32, 0.01f);
        UpArgs a{w.data(), stride, it.data(), &n, z.data(), zs.data(), h.data(), hsc.data(), hs};
        snprintf(nm, 200, "moe up hs %u ntok %u", hs, nt);
        both(nm, [&](int i) { sym<void (*)(const UpArgs*, uint32_t)>(i, "k_up")(&a, 3); }, h, hsc);
        for (uint32_t nc : {1u, 2u, 4u}) for (int one : {0, 1}) for (uint32_t block : {256u, 1024u}) {
            if (one && nt > 1) continue;
            if (one) it[1].ntok = 1;
            auto part = fv(3 * 4 * nc * 768);
            DownArgs d{w.data(), stride, it.data(), &n, h.data(), hsc.data(), part.data(), hs, nc};
            snprintf(nm, 200, "moe down hs %u ntok %u nchunk %u one %d block %u", hs, nt, nc, one, block);
            both(nm, [&](int i) { sym<void (*)(const DownArgs*, uint32_t, int, uint32_t)>(i, "k_down")(&d, 3, one, block); }, part);
        }
    }
    for (uint32_t nc : {1u, 2u, 4u}) {
        auto part = fv(10 * 4 * nc * 768), wt = fv(10), out = fv(768);
        std::vector<uint32_t> ref(10); for (auto& r : ref) r = rng() % 40;
        ReduceArgs a{part.data(), ref.data(), wt.data(), nullptr, nc};
        snprintf(nm, 200, "reduce nchunk %u", nc);
        both(nm, [&](int i) { sym<void (*)(const ReduceArgs*, float*)>(i, "k_reduce")(&a, out.data()); }, out);
    }
}
int main(int n, char** v) {  // old.so new.so [only this group]
    for (int i = 0; i < 2; ++i) if (!(lib[i] = dlopen(v[1 + i], RTLD_NOW | RTLD_LOCAL))) { printf("%s\n", dlerror()); return 2; }
    int c = 0;
    const struct { const char* n; void (*f)(); } T[] = {{"gdp", gdp}, {"fmv", fmv}, {"gemv", gemv}, {"moe", moe}};
    for (auto& t : T) { if (n > 3 && strcmp(v[3], t.n)) continue; c = cases; int f0 = fails; t.f(); printf("%-5s %3d cases, %d differ\n", t.n, cases - c, fails - f0); fflush(stdout); }
    return fails != 0;
}
