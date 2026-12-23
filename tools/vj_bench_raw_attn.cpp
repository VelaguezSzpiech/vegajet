// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only: run under the rig queue on one leased card.
#include "tools/vj_bench_raw_common.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_dual_qkv_rms.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include <random>

namespace {
using namespace vjrawbench;
using namespace vjds41trunk_b;
using namespace vjds41spec;

void qkv(const std::string& dir, std::mt19937& rng) {
    Kernel dual(dir, "vj_ds41_trunk_gemv_b.hsaco", "vj_ds41_trunk_gemv_dual_ultra");
    Kernel rms(dir, "vj_ds41_rms_quant_fast.hsaco", "vj_ds41_rms_quant_pair_fast");
    Kernel fused(dir, kDualQkvRmsV2Object, kDualQkvRmsV2Symbol);
    constexpr unsigned q = 1280, kv = 512, k = 5120, rows = q + kv;
    constexpr unsigned wbytes = rows * k / 2, sbytes = rows * k / 16;
    constexpr unsigned obytes = rows * 8 + q + q / 8;
    Buffer w(size_t(layers) * wbytes), ws(size_t(layers) * sbytes), x(k), xs(k / 8), gamma(rows * 4);
    Buffer out0(layers * obytes), out1(layers * obytes), counters(kDualRmsScratchBytes);
    std::vector<uint32_t> codes(wbytes / 4);
    std::vector<uint16_t> scales(sbytes / 2);
    for (unsigned l = 0; l < layers; ++l) {
        for (auto& i : codes) i = rng();
        for (auto& i : scales) i = uint16_t(0x2000u + rng() % 256u);
        w.upload(codes, size_t(l) * wbytes); ws.upload(scales, size_t(l) * sbytes);
    }
    std::vector<uint8_t> in(k);
    for (auto& i : in) i = uint8_t(rng());
    x.upload(in);
    xs.upload(std::vector<float>(k / 32, 0.003f)); gamma.upload(std::vector<float>(rows, 0.875f));
    counters.fill(0); out0.fill(0x36); out1.fill(0x53);
    auto launch = [&](bool fast, unsigned l) {
        DualQkvRmsArgs a{};
        auto& g = a.gemv;
        g.w_a = w + uint64_t(l) * wbytes; g.w_b = g.w_a + q * k / 2;
        g.ws_a = ws + uint64_t(l) * sbytes; g.ws_b = g.ws_a + q * k / 16;
        g.x = x; g.xs = xs; g.y_a = (fast ? out1 : out0) + uint64_t(l) * obytes; g.y_b = g.y_a + q * 4;
        g.rows_a = q; g.rows_b = kv; g.cols = k; g.grid_a = q / 4; g.grid_b = kv / 4; g.flags = vegajet::vmds41::kTrunkW4A8;
        a.q_gamma = gamma; a.kv_gamma = gamma + q * 4;
        a.qn = g.y_b + kv * 4; a.kvn = a.qn + q * 4; a.qq = a.kvn + kv * 4; a.qs = a.qq + q;
        a.counters = counters; a.eps = 1e-20f; a.q_mode = 1; // Q8
        const unsigned grid = g.grid_a + g.grid_b;
        if (fast) fused.launch(a, grid, 128);
        else {
            dual.launch(g, grid, 128);
            RmsQuantPairArgs pair{};
            pair.q.x = g.y_a; pair.q.w = a.q_gamma; pair.q.out = a.qn; pair.q.q = a.qq; pair.q.sc = a.qs;
            pair.q.cols = q; pair.q.mode = a.q_mode; pair.q.eps = a.eps;
            pair.kv.x = g.y_b; pair.kv.w = a.kv_gamma; pair.kv.out = a.kvn;
            pair.kv.cols = kv; pair.kv.mode = 2; pair.kv.eps = a.eps;
            rms.launch(pair, 2, 512);
        }
    };
    for (unsigned l = 0; l < layers; ++l) { launch(false, l); launch(true, l); }
    exact(out0, out1, "dual GEMV and RMS/quant outputs");
    status_ok(counters);
    const double b = time([&](unsigned l) { launch(false,l); }, 0.25);
    const double f = time([&](unsigned l) { launch(true,l); }, 0.25);
    status_ok(counters);
    result("dual plus pair vs fused QKV/RMS", b, f);
}

void csa(const std::string& dir, std::mt19937& rng) {
    Kernel ultra(dir, "vj_ds41_csa_attn_ultra.hsaco", "vj_ds41_csa_attn_ultra");
    Kernel baseline(dir, "vj_ds41_csa_attn.hsaco", "vj_ds41_csa_attn");
    Kernel fast(dir, "vj_ds41_csa_fast.hsaco", "vj_ds41_csa_fast");
    constexpr unsigned heads = 64, d = 512, wbytes = 128 * 528, cbytes = 128 * 288, obytes = heads * d * 2;
    Buffer query(layers * heads * d * 4), win(layers * wbytes), cmp(layers * cbytes);
    Buffer sink(heads * 4), rope(32 * 4), sel(128 * 4), status(4), out0(layers * obytes), out1(layers * obytes);
    std::vector<float> q(layers * heads * d), freq(32), sinks(heads, -0.5f);
    for (auto& f : q) f = (int(rng() % 2048) - 1024) * (1.f / 4096.f);
    for (unsigned i = 0; i < 32; ++i) freq[i] = 0.01f / (i + 1);
    query.upload(q); sink.upload(sinks); rope.upload(freq);
    std::vector<int32_t> s(128);
    for (unsigned r = 0; r < 128; ++r) s[r] = r % 7 ? int(r) : -1;
    sel.upload(s);
    for (unsigned l = 0; l < layers; ++l) {
        std::vector<uint8_t> w(wbytes), c(cbytes);
        for (unsigned r = 0; r < 128; ++r) {
            for (unsigned j = 0; j < d; ++j) w[r * 528 + j] = uint8_t(8 + rng() % 80 + (rng() & 128));
            for (unsigned j = 0; j < 16; ++j) w[r * 528 + d + j] = uint8_t(116 + rng() % 3);
            for (unsigned j = 0; j < 256; ++j) c[r * 288 + j] = uint8_t(rng());
            for (unsigned j = 0; j < 32; ++j) c[r * 288 + 256 + j] = uint8_t(1 + rng() % 6);
        }
        win.upload(w, l * wbytes); cmp.upload(c, l * cbytes);
    }
    status.fill(0);
    for (const unsigned ctx : {20u, 128u, 512u}) {
        out0.fill(0x36); out1.fill(0x53);
        auto launch = [&](bool opt, unsigned l) {
            MlaLatentArgs a{};
            a.qh = query + uint64_t(l) * heads * d * 4; a.win = win + l * wbytes; a.cmp = cmp + l * cbytes;
            a.sel = sel; a.sink = sink; a.rope = rope; a.oq = (opt ? out1 : out0) + l * obytes; a.status = status;
            a.pos = ctx - 1; a.heads = heads; a.lat = d; a.rope_dim = 64;
            a.win_slots = a.window = 128; a.n_sel = 128; a.win_stride = 528; a.cmp_stride = 288;
            a.flags = kMlaFlagBf16Out; a.pad = 4; a.softmax_scale = 0.04419417382415922f;
            (opt ? fast : (ctx <= 128 ? ultra : baseline)).launch(a, heads, 256);
        };
        for (unsigned l = 0; l < layers; ++l) { launch(false,l); launch(true,l); }
        exact(out0, out1, "CSA BF16 output"); status_ok(status);
        const double b = time([&](unsigned l) { launch(false,l); }, 0.23);
        const double f = time([&](unsigned l) { launch(true,l); }, 0.23);
        status_ok(status);
        const auto label = "CSA ctx=" + std::to_string(ctx) + (ctx > 128 ? " (wrapped baseline)" : " (ultra baseline)");
        result(label.c_str(), b, f);
    }
}
}

int main(int argc, char** argv) try {
    if (argc != 2) { std::fprintf(stderr, "usage: vj_bench_raw_attn HSACO_DIR\n"); return 2; }
    check(hipSetDevice(0));
    std::mt19937 rng(408);
    qkv(argv[1], rng); csa(argv[1], rng);
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
