// SPDX-License-Identifier: AGPL-3.0-only
// clang++ -std=c++20 -O2 -ffp-contract=off -I. tests/test_ds41_verify_wob_ar_v7_cpu.cpp -o oracle
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#include "ops/kernels/vj_ds41_verify_wob_ar_v7.hip"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
namespace ar = vjwar6;
namespace v5 = ar::v5;
namespace sol = vjsol;
constexpr unsigned D = ar::kTiles * ar::kRows, F = ar::kW4A4;
using Words = std::vector<uint32_t>;
using Floats = std::vector<float>;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
struct Path {
    std::array<Words, 3> rx;
    Floats partial;
    explicit Path(unsigned m) : partial(m * D) {
        for (auto& bank : rx) bank.assign(3 * m * D, 0xdeadbeef);
    }
    ar::sp::ArArgs args(unsigned m, unsigned rank, unsigned epoch) {
        ar::sp::ArArgs a{};
        a.M = m; a.epoch = epoch; a.me = rank;
        a.partial = uintptr_t(partial.data());
        for (unsigned p = 0; p < 3; ++p) a.peer_rx[p] = uintptr_t(rx[p].data());
        a.rx = a.peer_rx[rank];
        return a;
    }
};

template<unsigned M>
void project(unsigned m, unsigned blocks, unsigned tiles, std::mt19937& rng,
             ar::sp::ArArgs ref, ar::sp::ArArgs opt) {
    const unsigned rows = tiles * ar::kRows;
    const unsigned stride = blocks + (tiles == 1 ? 4 : 0); // exercise non-packed token pitches too
    Words w(rows * blocks * 4), x(m * stride * 4);
    std::vector<uint16_t> ws(rows * blocks);
    Floats xs(m * stride * 2);
    for (auto& v : w) v = rng();
    for (auto& v : x) v = rng();
    for (auto& v : ws) v = 0x1400 + rng() % 0x2000;
    for (auto& v : xs) v = float(1 + rng() % 65535) * 0x1p-19f;
    sol::DualArgs d{};
    d.x = uintptr_t(x.data()); d.xs = uintptr_t(xs.data()); d.M = m;
    d.x_tok_bytes = stride * 16; d.xs_tok_bytes = stride * 8; d.cols = blocks * 32;
    d.w_a = uintptr_t(w.data()); d.ws_a = uintptr_t(ws.data());
    auto sw = sol::tb_make_srd(d.w_a), ss = sol::tb_make_srd(d.ws_a);
    sol::Tile<M, F> old[8]{};
    // V6 stages one 32-block slice at a time. Keep copies to replay across all rows.
    for (unsigned b = 0; b < blocks; b += 32)
        for (unsigned t = 0; t < 32 * M; ++t) sol::stage<M,F>(old[b/32], d, t, b);
    for (unsigned tile = 0; tile < tiles; ++tile) {
        float a[1024][M]{}, b[1024][M]{};
        for (unsigned t = 0; t < 1024; ++t) {
            unsigned rb = (tile * 128 + t / 8) * blocks + t % 8;
            for (unsigned base = 0; base < blocks; base += 32)
                sol::product<M,F>(old[base/32], sw, ss, rb+base, t%8, a[t], 32);
            vjwar7::project<M>(d, tile, t, b[t]);
        }
        check(!memcmp(a, b, sizeof a), "lane FMA bits");
        float ya[M * 128], yb[M * 128];
        for (unsigned r = 0; r < 128; ++r) for (unsigned j = 0; j < m; ++j) {
            // V6 lane zero: XOR 4, XOR 2, XOR 1.
            auto reduce = [&](auto& acc) {
                auto p = acc + 8*r;
                auto pair = [&](unsigned i) { return p[i][j] + p[i+4][j]; };
                return (pair(0) + pair(2)) + (pair(1) + pair(3));
            };
            reinterpret_cast<float*>(ref.partial)[j*D + tile*128 + r] = ya[j*128+r] = reduce(a);
            reinterpret_cast<float*>(opt.partial)[j*D + tile*128 + r] = yb[j*128+r] = reduce(b);
        }
        for (unsigned t = 0; t < m * v5::pushes; ++t) {
            ar::push_rows(ref, tile, t, ya);
            ar::push_rows(opt, tile, t, yb);
        }
    }
    for (unsigned j = 0; j < m; ++j)
        check(!memcmp(reinterpret_cast<float*>(ref.partial) + j*D,
                      reinterpret_cast<float*>(opt.partial) + j*D, rows*sizeof(float)), "partial");
}

// Small fixed readout for per-token greedy parity without a model pack.
// This does not substitute for an end-to-end live model comparison.
unsigned greedy(const v5::F4* hc) {
    float logits[16]{};
    for (unsigned i = 0; i < D; ++i)
        for (unsigned j = 0; j < 4; ++j)
            logits[i % 16] += hc[i][j] * float(int((i + 3*j) % 7) - 3);
    return unsigned(std::max_element(logits, logits + 16) - logits);
}

template<unsigned M> void run(unsigned m) {
    std::mt19937 rng(1701 + m);
    Path ref(m), opt(m);
    for (unsigned epoch : {1u, 2u}) {
        for (unsigned r = 0; r < 3; ++r) {
            std::fill(opt.partial.begin(), opt.partial.end(), -999.f);
            project<M>(m, r == 1 ? 64 : 96, 40, rng, ref.args(m,r,epoch), opt.args(m,r,epoch));
        }
        check(ref.rx == opt.rx, "TP3 wire banks");
        v5::Weights mix[M*4];
        for (auto& v : mix) v = {0.5f,-0.27f,0.61f,float(rng()%1000)*0.001f,1.f};
        for (unsigned r = 0; r < 3; ++r) {
            auto a = ref.args(m,r,epoch), b = opt.args(m,r,epoch);
            std::vector<v5::F4> h(m*D);
            for (auto& v : h) for (unsigned j=0; j<4; ++j) v[j] = float(rng()%1000)*0.001f;
            auto k = h, bad = h;
            a.hc = uintptr_t(h.data()); b.hc = uintptr_t(k.data());
            ar::sp::Scratch sa{}, sb{};
            a.scratch = uintptr_t(&sa); b.scratch = uintptr_t(&sb);
            for (unsigned tile=0; tile<40; ++tile) for (unsigned t=0; t<1024; ++t) {
                v5::finish_opt_t<false,1024>(a,tile,t,true,mix);
                vjwar7::finish(b,tile,t,true,mix);
            }
            check(!memcmp(h.data(), k.data(), h.size()*sizeof(h[0])), "HC bits");
            for (unsigned j = 0; j < m; ++j)
                check(greedy(h.data() + j*D) == greedy(k.data() + j*D), "fixture greedy ID");
            for (unsigned t=0; t<1024; ++t) vjwar7::finish(b,0,t,false,mix);
            check(sb.failed[0] == 1 && !memcmp(h.data(), k.data(), h.size()*sizeof(h[0])), "fail closed");
            auto& word = opt.rx[r][((epoch&1)*3+1)*m*D/2];
            word ^= 0x8000; b.hc = uintptr_t(bad.data());
            vjwar7::finish(b,0,0,true,mix);
            check(memcmp(bad.data(), h.data(), sizeof(h[0])), "corrupted rank 1 escaped");
            word ^= 0x8000;
        }
    }
    for (unsigned blocks : {32u,128u,160u,192u,224u,256u})
        project<M>(m,blocks,1,rng,ref.args(m,0,1),opt.args(m,0,1));
    std::printf("PASS M=%u lane/partial/wire/HC, fixture greedy IDs, both epochs, negative control, K tails\n",m);
}
} // namespace
int main() { run<4>(4); run<6>(6); run<12>(12); }
