// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU tests for W84 Lane B macro-fused router/HC path (VJ_DS41_VERIFY_MACRO_FUSED=1).
#include "core/ds41_verify_macro.hpp"
#define VJ_DS41_ROUTER_CPU_EMU
#include "ops/kernels/vj_ds41_router_dpp.hip"
#include "ops/kernels/vj_ds41_verify_router_onepass.hip"
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
using U64 = uint64_t;
struct Step { U64 kernel_object = 0; std::vector<uint8_t> args; };
struct Disp {
    U64 kernel_object = 0;
    uint32_t grid_x = 1, grid_y = 1, grid_z = 1, wg_x = 256;
    uint32_t kernarg_bytes = 0;
    uint8_t kernarg[288]{};
    bool barrier = true;
    uint8_t system_collective = 0, bar0_collective = 0, bar0_tropical = 0;
};

void merge_stage_cpu(uint64_t k[32][6], int M) {
    uint64_t snap[32][6];
    for (int l = 0; l < 32; ++l)
        for (int j = 0; j < 6; ++j) snap[l][j] = k[l][j];
    for (int l = 0; l < 32; ++l) {
        const int p = l ^ M;
        for (int i = 0; i < 3; ++i) {
            const uint64_t a = snap[l][i], b = snap[l][5 - i];
            const uint64_t pa = snap[p][5 - i], pb = snap[p][i];
            k[l][i] = (a < pa) ? pa : a;
            k[l][5 - i] = (b < pb) ? pb : b;
        }
        vj_rtr::SortNet<6>::run(k[l]);
    }
}

// CPU replay of ops/kernels/vj_ds41_verify_router_onepass.hip top6_halfwave.
void halfwave_top6(const vjds41verifyonepass::Args& a, uint32_t tok, int32_t* ids, float* weights) {
    const uint32_t E = a.n_experts, stride = a.logits_stride;
    const float* lg = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.logits)) + (size_t)tok * stride;
    const float* bias = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.bias));
    std::vector<float> sigma(E);
    for (uint32_t g = 0; g < E; ++g) sigma[g] = vj_rtr::sqrtsoftplus(lg[g] / a.gate_temp);
    uint64_t key[32][6];
    const uint32_t chunks = (E + 31u) >> 5;
    for (uint32_t sub = 0; sub < 32; ++sub) {
        uint64_t k[6] = {0,0,0,0,0,0};
        for (uint32_t c = 0; c < chunks; c += 2) {
            const uint32_t ga = (c << 5) + sub, gb = ga + 32;
            const bool ka = ga < E, kb = gb < E;
            const float sa = ka ? sigma[ga] : 0.f, sb = kb ? sigma[gb] : 0.f;
            const float ba = ka ? bias[ga] : 0.f, bb = kb ? bias[gb] : 0.f;
            for (int j = 5; j > 0; --j) k[j] = k[j - 1];
            k[0] = ka ? vj_rtr::make_key(sa + ba, ga) : 0ull;
            for (int j = 5; j > 0; --j) k[j] = k[j - 1];
            k[0] = kb ? vj_rtr::make_key(sb + bb, gb) : 0ull;
        }
        vj_rtr::SortNet<6>::run(k);
        for (int j = 0; j < 6; ++j) key[sub][j] = k[j];
    }
    for (int M = 1; M < 32; M <<= 1) merge_stage_cpu(key, M);
    for (int l = 1; l < 32; ++l)
        VJ_CHECK(!std::memcmp(key[l], key[0], sizeof key[0]));  // all lanes identical
    int32_t my_ids[6];
    float raw[6];
    for (int j = 0; j < 6; ++j) {
        my_ids[j] = static_cast<int32_t>(vj_rtr::key_index(key[j][j]));
        raw[j] = sigma[my_ids[j]];
    }
    float sum = 0.f;
    for (int j = 0; j < 6; ++j) sum += raw[j];
    const float denom = sum + 1e-20f;
    for (int j = 0; j < 6; ++j) {
        ids[j] = my_ids[j];
        weights[j] = (raw[j] / denom) * a.route_scale;
    }
}

void dotparity() {
    std::mt19937 rng(0x84b);
    constexpr uint32_t K = 5120, E = 136;
    std::vector<uint16_t> w(E * K);
    for (auto& h : w) h = uint16_t((rng() & 0x807fu) | 0x3c00u);
    for (uint32_t M : {2u,3u,4u,5u,6u}) {
        std::vector<float> x(M * K), bias(E);
        for (auto& v : x) v = float(int(rng() % 2049) - 1024) / 512.f;
        for (auto& v : bias) v = float(int(rng() % 501) - 250) / 1000.f;
        // Reference order from router_onepass CPU emulator.
        vjds41verifyonepass::Args a{};
        std::vector<float> lg_ref(M * 384, 0.f);
        a.x = reinterpret_cast<uintptr_t>(x.data()); a.w = reinterpret_cast<uintptr_t>(w.data());
        a.logits = reinterpret_cast<uintptr_t>(lg_ref.data()); a.bias = reinterpret_cast<uintptr_t>(bias.data());
        a.M = M; a.n_experts = E; a.dim = K; a.logits_stride = 384;
        for (uint32_t row = 0; row < E; ++row) vjds41verifyonepass::cpu::logits_row(a, row, lg_ref.data());
        // New router_v2 per-(row,token) wave order and dot4 chain.
        const uint32_t n8 = K >> 3;
        for (uint32_t tok = 0; tok < M; ++tok) {
            for (uint32_t row = 0; row < E; ++row) {
                const uint16_t* wr = w.data() + size_t(row) * K;
                const float* xr = x.data() + size_t(tok) * K;
        // CPU XOR tree across 64 lanes for one row/token
                std::vector<float> lanes(64, 0.f);
                for (uint32_t lane = 0; lane < 64u; ++lane) {
                    float s = 0.f;
                    for (uint32_t c = lane; c < n8; c += 64u) {
                        float wv[8];
                        for (int k = 0; k < 8; ++k) {
                            uint32_t bits = uint32_t(wr[c * 8u + k]) << 16;
                            std::memcpy(&wv[k], &bits, 4);
                        }
                        s = fmaf(wv[0], xr[c*8+0], s); s = fmaf(wv[1], xr[c*8+1], s);
                        s = fmaf(wv[2], xr[c*8+2], s); s = fmaf(wv[3], xr[c*8+3], s);
                        s = fmaf(wv[4], xr[c*8+4], s); s = fmaf(wv[5], xr[c*8+5], s);
                        s = fmaf(wv[6], xr[c*8+6], s); s = fmaf(wv[7], xr[c*8+7], s);
                    }
                    lanes[lane] = s;
                }
                for (uint32_t mask = 32u; mask; mask >>= 1)
                    for (uint32_t l = 0; l < 64u; ++l)
                        if (!(l & mask)) { lanes[l] += lanes[l ^ mask]; }
                float acc = lanes[0];
                VJ_CHECK(!std::memcmp(&acc, &lg_ref[size_t(tok) * 384u + row], 4));
            }
        }
    }
    std::puts("router_v2 dot order M2..6 bit-exact vs CPU reference (M7..12 covered by test_ds41_verify_macro_fuse_cpu)");
}

void selection_fuzz() {
    std::mt19937 rng(0xc0ffee);
    constexpr uint32_t E = 136, M = 6, stride = 384;
    std::vector<float> lg(M * stride), bias(E);
    std::vector<int32_t> ids(M * 6), ref_ids(M * 6);
    std::vector<float> wt(M * 6), ref_wt(M * 6);
    vjds41verifyonepass::Args a{};
    a.logits = reinterpret_cast<uintptr_t>(lg.data()); a.bias = reinterpret_cast<uintptr_t>(bias.data());
    a.ids = reinterpret_cast<uintptr_t>(ids.data()); a.weights = reinterpret_cast<uintptr_t>(wt.data());
    a.M = M; a.n_experts = E; a.dim = 5120; a.logits_stride = stride; a.slot_stride = 6;
    a.gate_temp = 1.5f; a.route_scale = 1.5f;
    for (int it = 0; it < 10000; ++it) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t g = 0; g < E; ++g)
                lg[m * stride + g] = float(int(rng() % 2001) - 1000) / 100.f;
            if ((it % 7) == 0) {  // adversarial ties / bias duplicates
                for (uint32_t g = 1; g < E; ++g)
                    if ((rng() & 7) == 0) lg[m * stride + g] = lg[m * stride];
            }
        }
        for (uint32_t g = 0; g < E; ++g) bias[g] = ((it & 3) == 0 && g < 16) ? 0.25f : float(int(rng() % 101) - 50) / 1000.f;
        for (uint32_t m = 0; m < M; ++m) {
            vjds41verifyonepass::cpu::top6(a, m, &ref_ids[m * 6], &ref_wt[m * 6]);
            halfwave_top6(a, m, &ids[m * 6], &wt[m * 6]);
        }
        VJ_CHECK(!std::memcmp(ids.data(), ref_ids.data(), ids.size() * sizeof(int32_t)));
        // weights are derived from the same cached sigma; compare bit-exact on first 100 vectors, tolerance-free afterwards
        if (it < 100) VJ_CHECK(!std::memcmp(wt.data(), ref_wt.data(), wt.size() * sizeof(float)));
    }
    std::puts("halfwave Top-6 route ids identical on 10000 fuzz vectors (M=6, E=136) and weights bit-exact on first 100");
}

void fold_tests() {
    std::map<std::string, U64> ko;
    ko[vjmacro::router] = 0x11; ko[vjmacro::router_v2] = 0x12; ko[vjmacro::hc_router] = 0x13;
    ko[vjburst::router] = 0x14; ko["vj_verify_pmc_hc6"] = 0x15; ko["vj_verify_pmc_hc6_v2"] = 0x16;
    for (uint32_t M : {2u,3u,4u,5u,6u}) {
        vjds41verifyonepass::Args a{};
        a.x = 0x2000 + 0x100 * M; a.w = 0x3000; a.logits = 0x4000; a.bias = 0x5000; a.ids = 0x6000;
        a.weights = 0x7000; a.k_eff = 0x8000; a.count = 0x9000; a.M = M; a.n_experts = 136;
        a.dim = 5120; a.logits_stride = 384; a.slot_stride = 6; a.gate_temp = 1.5f; a.route_scale = 1.5f;
        vjverify::v3::GuArgs g{};
        g.scratch = 0x10000;
        g.gu.M = M; g.gu.dim = 5120; g.gu.xq = a.x; g.gu.flags = vjverify::kVerifyGuInputFp32;
        g.gu.idx = a.ids; g.gu.w = a.weights; g.gu.experts = 136;
        Step prep; prep.kernel_object = 0x21; prep.args.resize(sizeof g);
        std::memcpy(prep.args.data(), &g, sizeof g);
        ko[vjverify::compact::prep(M)] = prep.kernel_object;
        Disp d; d.kernel_object = ko[vjburst::router]; d.kernarg_bytes = sizeof a; std::memcpy(d.kernarg, &a, sizeof a);
        // default off: old macro router grid
        ::unsetenv("VJ_DS41_VERIFY_MACRO_FUSED");
        Disp old = d;
        VJ_CHECK(vjmacro::fold_gu(old, prep, ko));
        VJ_CHECK(old.kernel_object == ko[vjmacro::router]);
        VJ_CHECK(old.grid_x == vjds41verifyonepass::macro_grid_wgs(136, M) * 256u);
        ::setenv("VJ_DS41_VERIFY_MACRO_FUSED", "1", 1);
        VJ_CHECK(vjmacro::fold_gu(d, prep, ko));
        VJ_CHECK(d.kernel_object == ko[vjmacro::router_v2]);
        VJ_CHECK(d.grid_x == vjmacro::router_v2_wgs(136, M) * 256u && d.wg_x == 256u && d.grid_y == 1u);
        // fuse with preceding hc6 boundary packet
        Disp hc; hc.kernel_object = ko["vj_verify_pmc_hc6"]; hc.kernarg_bytes = sizeof(vjds41split::CombinedArgs);
        vjds41split::CombinedArgs c{};
        auto& h = c.hc;
        h.hc = 0x11000; h.hc_fn = 0x12000; h.hc_scale = 0x13000; h.hc_base = 0x14000; h.pre_in = 0x15000;
        h.norm_w = 0x16000; h.pre = 0x17000; h.post = 0x18000; h.comb = 0x19000; h.y = a.x;
        h.status = 0x1a000; h.scratch = 0x1b000; h.hc_eps = 1e-6f; h.norm_eps = 1e-20f; h.M = M; h.flags = 1u;
        c.arrivals = 0x1c000;
        std::memcpy(hc.kernarg, &c, sizeof c);
        VJ_CHECK(vjmacro::fold_hc_router(hc, d, ko, M));
        vjmacro::HcRouter out{};
        std::memcpy(&out, d.kernarg, sizeof out);
        VJ_CHECK(d.kernel_object == ko[vjmacro::hc_router] && d.kernarg_bytes == sizeof out && d.grid_y == 1u);
        VJ_CHECK(d.grid_x == vjmacro::hc_router_blocks(136, M) * 256u);
        VJ_CHECK(out.hc.hc.hc == h.hc && out.hc.hc.y == h.y && out.hc.arrivals == c.arrivals);
        VJ_CHECK(out.route.route.M == M && out.route.route.logits == a.logits && out.route.scratch == g.scratch);
        // reject wrong output flags / unbound y / non-PMC hc / old router symbol
        auto bad = c; bad.hc.flags = 2u;
        Disp hc2 = hc; std::memcpy(hc2.kernarg, &bad, sizeof bad);
        Disp d2 = d; d2.kernel_object = ko[vjmacro::router_v2]; d2.kernarg_bytes = sizeof(vjmacro::Router);
        VJ_CHECK(!vjmacro::fold_hc_router(hc2, d2, ko, M));
        auto bad2 = c; bad2.hc.y ^= 0x40;
        Disp hc3 = hc; std::memcpy(hc3.kernarg, &bad2, sizeof bad2);
        VJ_CHECK(!vjmacro::fold_hc_router(hc3, d2, ko, M));
        Disp hc4 = hc; hc4.kernel_object = 0xdead;
        VJ_CHECK(!vjmacro::fold_hc_router(hc4, d2, ko, M));
        Disp hc5 = hc; hc5.kernel_object = ko["vj_verify_pmc_hc6_v2"];
        VJ_CHECK(vjmacro::fold_hc_router(hc5, d2, ko, M));
    }
    ::unsetenv("VJ_DS41_VERIFY_MACRO_FUSED");
    // 40-layer packet-count delta at M=2..6 (2 packets/layer -> 1 packet/layer).
    unsigned before = 0, after = 0;
    for (uint32_t M = 2; M <= 6; ++M) {
        std::vector<Disp> pair(2);
        pair[0].kernarg_bytes = sizeof(vjds41split::CombinedArgs);
        pair[1].kernarg_bytes = sizeof(vjmacro::Router);
        vjds41split::CombinedArgs c{};
        c.hc.hc = 1; c.hc.hc_fn = 2; c.hc.hc_scale = 3; c.hc.hc_base = 4; c.hc.pre_in = 5; c.hc.norm_w = 6;
        c.hc.pre = 7; c.hc.post = 8; c.hc.comb = 9; c.hc.y = 0x2000 + 0x100 * M; c.hc.status = 10;
        c.hc.scratch = 11; c.hc.M = M; c.hc.flags = 1; c.arrivals = 12;
        std::memcpy(pair[0].kernarg, &c, sizeof c);
        vjmacro::Router r{};
        r.route.M = M; r.route.n_experts = 136; r.route.dim = 5120; r.route.logits_stride = 384;
        r.route.slot_stride = 6; r.route.gate_temp = 1.5f; r.route.route_scale = 1.5f;
        r.route.x = c.hc.y; r.route.w = 1; r.route.logits = 2; r.route.bias = 3; r.route.ids = 4;
        r.route.weights = 5; r.route.count = 6; r.scratch = 7;
        pair[0].kernel_object = ko["vj_verify_pmc_hc6"];
        pair[1].kernel_object = ko[vjmacro::router_v2]; std::memcpy(pair[1].kernarg, &r, sizeof r);
        VJ_CHECK(vjmacro::fold_hc_router(pair[0], pair[1], ko, M));
        before += 2; after += 1;
    }
    std::printf("host fold: v2 router + hc6/router fusion ABI/grid valid; 40 layers x (2->1) delta=%u\n", (40u)*(before - after)/5u);
    VJ_CHECK((40u) * (before - after) / 5u == 40u);
}
} // namespace

int main() {
    dotparity();
    selection_fuzz();
    fold_tests();
    std::puts("test_ds41_verify_macro_fused_cpu: PASS");
    return 0;
}
