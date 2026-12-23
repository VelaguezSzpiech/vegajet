// SPDX-License-Identifier: AGPL-3.0-only
// No HIP runtime. Replay the production stripe and schedule helpers against
// one-row projections, including the 64th/65th route and the second LDS bank.
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v5_m12.hip"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#define VJ_VERIFY_M12
#include "ops/kernels/vj_ds41_verify_router_onepass.hip"
#undef VJ_VERIFY_M12
#include "core/ds41_verify_cache.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
namespace b = vjburst;
namespace v = vjverify;
namespace tb = vjds41trunk_b;
namespace d = vjdensev3;
std::mt19937 rng(4712);
template<class T> uint64_t va(std::vector<T>& x) { return reinterpret_cast<uintptr_t>(x.data()); }
float sample() { return (int(rng() >> 16) - 32768) / 32768.f; }
void exact(float x, float y) { VJ_CHECK(!std::memcmp(&x, &y, sizeof x)); }
template<unsigned F> void dense(unsigned M, unsigned cols) {
    constexpr unsigned rows = 25, stride = 28;
    unsigned nb = cols / 32;
    std::vector<unsigned> x(M * cols / 4), w(rows * cols / 4);
    std::vector<uint16_t> ws(rows * nb);
    std::vector<float> xs(M * nb * 2), ref(M * stride, -123.f), got(ref);
    for (auto& i : x) i = rng();
    for (auto& i : w) i = rng();
    for (auto& i : ws) i = 0x2400 + rng() % 1024;
    for (auto& i : xs) i = sample();
    d::Args a{va(w), va(ws), va(x), va(xs), va(got), rows, cols, F, 0, M, cols, nb * 8, stride * 4};
    VJ_CHECK(d::compatible(a, b::width) && !d::compatible(a));
    auto dual = vjsol::single(a);
    for (unsigned m = 0; m < M; ++m) {
        auto one = a;
        one.x += m * a.x_tok_bytes; one.xs += m * a.xs_tok_bytes;
        one.y = va(ref) + m * a.y_tok_bytes; one.M = 1;
        d::replay<1, F>(one);
    }
    float acc[rows][8][2][6]{};
    for (unsigned k = 0; k < nb; k += 16) {
        b::Tile<F> tile{};
        for (unsigned t = 0; t < vjsol::threads; ++t) b::stage(tile, dual, k, t);
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned j = 0; j < 16 && k + j < nb; j += 8)
                for (unsigned l = 0; l < 8; ++l)
                    b::product(tile, tb::tb_make_srd(a.w), tb::tb_make_srd(a.ws),
                               r * nb + k + j + l, j + l, acc[r][l]);
    }
    for (unsigned r = 0; r < rows; ++r) for (unsigned m = 0; m < M; ++m) {
        for (unsigned i = 4; i; i >>= 1)
            for (unsigned l = 0; l < i; ++l) acc[r][l][m/6][m%6] += acc[r][l+i][m/6][m%6];
        got[m * stride + r] = acc[r][0][m/6][m%6];
    }
    VJ_CHECK(!std::memcmp(got.data(), ref.data(), got.size() * 4));
    reinterpret_cast<unsigned char*>(&got[(M - 1) * stride])[0] ^= 1;
    VJ_CHECK(std::memcmp(got.data(), ref.data(), got.size() * 4));
}
// One representative GU output block and down row per owner. The serial
// oracle decodes columns directly, not via either consumer permutation.
float projection(unsigned seed, unsigned token, bool shared, bool packed, bool down) {
    std::mt19937 gen(seed);
    float acc[32]{};
    unsigned lanes = down ? 8 : 32;
    for (unsigned k = 0; k < (down ? 24u : 160u); ++k) {
        unsigned w[4], stripe[8];
        for (auto& z : w) z = gen();
        v::q3_lanes(w[0], w[1], w[2], stripe);
        int dot = 0, sum = 0;
        for (unsigned i = 0; i < 32; ++i) {
            int x = int((gen() + token) % 255) - 127;
            unsigned j = v::perm_stripe(i);
            int q = shared ? v::q4_code(w[i / 8], i) : int(v::q3_code(w[0], w[1], w[2], i));
            if (packed) q = shared ? int(((w[i/8] >> (4*(i%8))) & 15) ^ 8) : int((stripe[j/4] >> (8*(j%4))) & 7);
            sum += x; dot += q * x;
        }
        float c = shared ? float(dot - (packed ? 8 * sum : 0)) : std::fma(-3.125f, float(sum), float(dot));
        acc[k % lanes] = std::fma(c, .00017345f, acc[k % lanes]);
    }
    for (unsigned n = lanes / 2; n; n >>= 1) for (unsigned i = 0; i < n; ++i) acc[i] += acc[i+n];
    return acc[0];
}
// Check complete output blocks, including the scalar-to-Dot4 consumer
// permutations and exactly rounded scales/sums, on both sides of row six.
void gu_blocks(unsigned M, bool shared) {
    for (unsigned m = 0; m < M; ++m) {
        std::array<int8_t, 32> codes[2]{};
        int sums[2]{};
        float scales[2]{};
        for (unsigned packed : {0u, 1u}) {
            float y[32], mx = 0;
            for (unsigned r = 0; r < 32; ++r) {
                y[r] = v::vswiglu(projection(101 + 2*r, m, shared, packed, false),
                                   projection(102 + 2*r, m, shared, packed, false), 10);
                mx = std::max(mx, std::fabs(y[r]));
            }
            scales[packed] = v::q8_scale(mx);
            for (unsigned r = 0; r < 32; ++r) {
                int q = v::q8_round(y[r], v::q8_inv(mx));
                unsigned at = !packed ? r : shared ? v::perm_nibble(r) : v::perm_stripe(r);
                codes[packed][at] = q;
                sums[packed] += q;
            }
        }
        exact(scales[0], scales[1]);
        VJ_CHECK(sums[0] == sums[1]);
        for (unsigned j = 0; j < 8; ++j) for (unsigned k = 0; k < 4; ++k) {
            auto col = shared ? v::q4_elem(j,k) : v::q3_elem(j,k);
            VJ_CHECK(codes[0][col] == codes[1][4*j+k]);
        }
    }
}
void moe(unsigned M, unsigned U) {
    unsigned np = 6 * M;
    std::vector<int> ids(np);
    for (unsigned i = 0; i < np; ++i) ids[i] = U ? int(i % U) : -1;
    if (U == 18) { ids[4] = ids[3]; ids[np-2] = -1; ids[np-1] = ids[0]; }
    b::Group tmp[b::pairs+1]{}, sorted[b::pairs+1]{};
    for (unsigned i = 0; i <= np; ++i) b::collect(ids.data(), np, i, tmp[i]);
    unsigned count = b::rank(tmp, np, np);
    VJ_CHECK(count == U + 1);
    for (unsigned i = 0; i <= np; ++i) if (tmp[i].owners) {
        unsigned p = i == np ? 0 : b::rank(tmp, np, i);
        VJ_CHECK(p < count && !sorted[p].owners);
        sorted[p] = tmp[i];
    }
    std::vector<int> writes(M*7*24);
    std::vector<float> plane(vjsol::down_bytes(M)/4);
    for (unsigned wg = 0; wg < vjsol::workers; ++wg)
        for (unsigned task = wg; task < 24 * count; task += vjsol::workers) {
            unsigned i = task / 24, ob = task % 24;
            const auto& g = sorted[i];
            if (i) VJ_CHECK(__builtin_popcount(g.owners) <= __builtin_popcount(sorted[i-1].owners));
            for (unsigned m = 0; m < M; ++m) if (g.owners & (1u << m)) {
                unsigned mask = g.masks[m] | (!i ? 64 : 0);
                VJ_CHECK(mask);
                for (unsigned j = 0; j < 7; ++j) if (mask & (1u << j)) {
                    VJ_CHECK(++writes[(m*7+j)*24+ob] == 1);
                    if (j < 6) VJ_CHECK(ids[m*6+j] == (i ? g.expert : -1));
                }
                if (ob) continue;
                const unsigned seed = 2 * g.expert + 71;
                auto gu = [&](bool packed) {
                    return v::vswiglu(projection(seed, m, !i, packed, false), projection(seed+1, m, !i, packed, false), 10);
                };
                exact(gu(true), gu(false));
                auto own = v::downv3::owner(m, i ? mask : 64);
                VJ_CHECK(v::downv3::activation_slot(own) == m * 7 + __builtin_ctz(i ? mask : 64));
                float y = projection(seed, m, !i, true, true);
                for (unsigned j = 0; j < 7; ++j) if (v::downv3::slots_of(own) & (1u << j))
                    plane[vjsol::slot_offset(M, m, j, 0)] = y * (j == 6 ? 1.f : .13f * (j+1));
            }
        }
    for (int w : writes) VJ_CHECK(w == 1);
    for (unsigned m = 0; m < M; ++m) {
        float ref = 0, z[7];
        for (unsigned j = 0; j < 7; ++j) {
            int e = j == 6 ? 0 : ids[m*6+j];
            float y = e < 0 ? 0 : projection(2*e+71, m, j == 6, false, true) * (j == 6 ? 1.f : .13f * (j+1));
            ref = j ? ref + y : y;
            z[j] = plane[(j*M + m) * 5120];
            exact(y, z[j]);
        }
        exact(ref, v::combine7(z[0],z[1],z[2],z[3],z[4],z[5],z[6]));
    }
}
void boundary(unsigned M) {
    constexpr unsigned D = 5120;
    const unsigned tile_rows = v::verify_down_descriptor_tile_rows(M);
    VJ_CHECK((D*M + tile_rows - 1)/tile_rows <= 64);
    std::vector<uint16_t> wire(2*3*M*D);
    for (auto& h : wire) h = (rng() & 0x83ff) | 0x3800;
    for (unsigned tile = 0; tile < 40; ++tile) for (unsigned m = 0; m < M; ++m)
        for (unsigned t = 0; t < 128; ++t) {
            unsigned c = tile * 128 + t;
            float scalar = 0, batch = 0;
            for (unsigned r = 0; r < 3; ++r) {
                auto i = ((3+r)*M + m)*D + c;
                auto j = ((3+r)*M*D/2 + m*D/2 + c/2)*2 + t%2;
                scalar += v::f16_to_f32(wire[i]); batch += v::f16_to_f32(wire[j]);
            }
            exact(scalar, batch);
            float h[4], p[4], sum = 0;
            for (unsigned k = 0; k < 4; ++k) { h[k] = sample(); p[k] = sample(); sum = std::fma(h[k], p[k], sum); }
            exact(std::fma(.3f,scalar,sum), vjds41split::post_update(batch,.3f,p[0],p[1],p[2],p[3],h[0],h[1],h[2],h[3]));
            exact(std::fma(p[0],h[0],p[1]*h[1]) + std::fma(p[2],h[2],p[3]*h[3]),
                  vjds41split::collapse(p[0],p[1],p[2],p[3],h[0],h[1],h[2],h[3]));
        }
    VJ_CHECK(vegajet::ds41cache::cut_mask(129-M,M,128) == (1u << (M-1)));
}
void router(unsigned M) {
    constexpr unsigned n = 136, dim = 5120;
    std::vector<float> x(M*dim), bias(n), logits(n*M), weights(6*M);
    std::vector<uint16_t> w(n*dim);
    std::vector<int> ids(6*M);
    for (float& z : x) z = sample();
    for (auto& z : w) z = (rng() & 0x807f) | 0x3c00;
    unsigned count = 0;
    vjds41verifyonepass::Args a{va(x),va(w),va(logits),va(bias),va(ids),va(weights),0,uintptr_t(&count),M,n,dim,n,6,0,1,1.5f};
    VJ_CHECK(vj_ds41_verify_router_onepass_cpu_run(a));
    for (unsigned m = 0; m < M; ++m) {
        std::array<int,n> order{};
        std::iota(order.begin(), order.end(), 0);
        float score[n];
        for (unsigned r = 0; r < n; ++r) {
            float lane[64]{};
            for (unsigned k = 0; k < dim; ++k) {
                unsigned bits = unsigned(w[r*dim+k]) << 16;
                float f;
                std::memcpy(&f, &bits, 4);
                unsigned l = (k/8)%64;
                lane[l] = fmaf(f, x[m*dim+k], lane[l]);
            }
            for (unsigned d = 32; d; d >>= 1) for (unsigned l = 0; l < d; ++l) lane[l] += lane[l+d];
            exact(lane[0],logits[m*n+r]);
            score[r] = sqrtf(log1pf(expf(lane[0])));
        }
        std::stable_sort(order.begin(),order.end(),[&](int i,int j){return score[i] > score[j];});
        float sum = 0;
        for (unsigned j = 0; j < 6; ++j) sum += score[order[j]];
        for (unsigned j = 0; j < 6; ++j) {
            VJ_CHECK(ids[m*6+j] == order[j]);
            exact(weights[m*6+j], (score[order[j]]/(sum + 1e-20f))*1.5f);
        }
    }
}
} // namespace
int main() {
    for (unsigned M = 7; M <= b::width; ++M) {
        for (unsigned cols : {256u, 1280u, 5120u}) {
            dense<d::kW4A4>(M,cols); dense<d::kQ8>(M,cols); dense<d::kW4A8>(M,cols);
        }
        for (bool shared : {true,false}) gu_blocks(M,shared);
        for (unsigned u : {0u,1u,18u,6*M}) moe(M,u);
        boundary(M); router(M);
    }
    std::puts("M7..12 dense, owner schedule, GU/down, HC/AR, router and cache cuts exact");
}
