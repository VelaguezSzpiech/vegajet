// SPDX-License-Identifier: AGPL-3.0-only
// Standalone microbenchmark + bit-exact A/B verifier for the 3 dense-trunk v2 kernels:
//   1. vj_ds41_sol_csa          vs vj_ds41_sol_csa_v2
//   2. vj_ds41_fitq_shared_gu   vs vj_ds41_fitq_shared_gu_v2
//   3. vj_ds41_sol_dual         vs vj_ds41_sol_dual_v2
//
//   bench_dense_trunk --cpu-test             offline ABI & geometry self-test (no GPU)
//   bench_dense_trunk --silicon HSACO_DIR    exclusive lease: old vs new bit-exact + us/call + GB/s (< 60 s)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "tests/bench_op_common.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_raw_sol.hpp"
#include "ops/kernels/vj_ds41_hc_pre_v2.hpp"
#include "ops/kernels/vj_ds41_dual_qkv_rms.hpp"

namespace {
using namespace vjbench;
using Clock = std::chrono::steady_clock;
using Kernel = vegajet::kfd::LoadedKernel;
using vegajet::kfd::Device;

struct alignas(16) K7GuFusedArgsLocal {
    uint64_t gate_img, up_img;
    uint64_t expert_stride;
    uint64_t sh_gate_img, sh_up_img;
    uint64_t x;
    uint64_t idx;
    uint64_t eaq, eas, easum;
    uint64_t status;
    uint32_t dim, inter, q3_stride, w4_stride, experts;
    float swiglu_limit;
};
struct alignas(16) SharedGuV2Args {
    K7GuFusedArgsLocal base;
    uint64_t scratch;
    uint64_t reserved;
};
static_assert(sizeof(K7GuFusedArgsLocal) == 112, "K7GuFusedArgsLocal");
static_assert(sizeof(SharedGuV2Args) == 128, "SharedGuV2Args");
static_assert(sizeof(vjds41spec::MlaLatentArgs) == 128, "MlaLatentArgs");
static_assert(sizeof(vjds41trunk_b::DualQkvRmsArgs) == 160, "DualQkvRmsArgs");

uint64_t alloc_gpu(Device& d, size_t bytes) {
    auto va = d.vram_arena(0).alloc(bytes);
    check(va && !(va & 63), "bad GPU allocation");
    return va;
}

template <class Args>
void run_one(Device& d, const Kernel& k, uint32_t wgs, uint32_t wg_x, const Args& a, uint32_t reps) {
    check(!Device::drain_requested(), "drain requested");
    const uint32_t order[1] = {0};
    check(d.submit_group(order, 1, reps, [&](size_t r) {
        for (uint32_t i = 0; i < reps; ++i) {
            Args copy = a;
            if (!d.enqueue_kernel(r, k, wgs * wg_x, 1, 1, wg_x, 1, 1, &copy, sizeof(copy), true, 0)) return false;
        }
        return true;
    }), "AQL submit failed");
    check(d.wait_group_rank(0), "AQL wait timeout");
}

template <class Args>
double bench_us(Device& d, const Kernel& k, uint32_t wgs, uint32_t wg_x, const Args& a, uint32_t batch = 64, uint32_t trials = 7) {
    run_one(d, k, wgs, wg_x, a, 8); // warmup
    std::vector<double> samples;
    samples.reserve(trials);
    for (uint32_t t = 0; t < trials; ++t) {
        const auto t0 = Clock::now();
        run_one(d, k, wgs, wg_x, a, batch);
        const auto t1 = Clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / double(batch));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

int cpu_test() {
    check(sizeof(vjds41spec::MlaLatentArgs) == 128, "MlaLatentArgs != 128");
    check(sizeof(K7GuFusedArgsLocal) == 112, "K7GuFusedArgsLocal != 112");
    check(sizeof(SharedGuV2Args) == 128, "SharedGuV2Args != 128");
    check(offsetof(SharedGuV2Args, scratch) == 112, "SharedGuV2Args.scratch != 112");
    check(sizeof(vjds41trunk_b::DualQkvRmsArgs) == 160, "DualQkvRmsArgs != 160");
    check(sizeof(vjhcv2::VjDs41HcPreV2Args) == 152, "VjDs41HcPreV2Args != 152");
    std::cout << "{\"cpu_test\":\"pass\",\"abi_checks\":6}\n";
    return 0;
}

int silicon(const std::string& dir) {
    Device d;
    std::string err;
    if (!d.init(3.0, 64, &err)) throw std::runtime_error(err);
    check(d.num_gpus() >= 1, "need at least 1 GPU");
    check(d.devices()[0].n_cu == 60 && d.devices()[0].gfx_target_version == 90006, "device 0 is not 60-CU gfx906");
    d.set_dispatch_fences(vegajet::kfd::kFenceScopeSystem, vegajet::kfd::kFenceScopeSystem);

    load(d, dir + "/vj_kfd_base.hsaco", 0);
    Summary sum;
    auto load_k = [&](const std::string& obj, const std::string& sym) {
        load(d, dir + "/" + obj, 0);
        return kernel(d, 0, dir + "/" + obj, sym, sum, 48);  // project hard limit
    };
    const Kernel k_csa_old = load_k("vj_ds41_sol_csa.hsaco", "vj_ds41_sol_csa");
    const Kernel k_csa_new = load_k("vj_ds41_sol_csa_v2.hsaco", "vj_ds41_sol_csa_v2");
    const Kernel k_sgu_old = load_k("vj_ds41_fitq_shared.hsaco", "vj_ds41_fitq_shared_gu");
    const Kernel k_sgu_new = load_k("vj_ds41_fitq_shared_gu_v2.hsaco", "vj_ds41_fitq_shared_gu_v2");
    const Kernel k_dual_old = load_k("vj_ds41_sol_dual.hsaco", "vj_ds41_sol_dual");
    const Kernel k_dual_new = load_k("vj_ds41_sol_dual_v2.hsaco", "vj_ds41_sol_dual_v2");

    std::mt19937 rng(20261221);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

    // ---- 1. SOL CSA (pos=48, ratio=1, lh=22) ----
    d.vram_arena(0).reset();
    bool csa_exact = true;
    double csa_old_us = 0, csa_new_us = 0;
    const uint64_t csa_bytes = 22 * 512 * 4 + 49 * 528 + 49 * 288 + 22 * 512 * 2;
    {
        const uint32_t heads = 64, h0 = 0, lh = 22, nl = 0, nr = 2, pos = 48;
        std::vector<float> qh(lh * 512), sink(heads), rope(32);
        for (auto& v : qh) v = dist(rng);
        for (auto& v : sink) v = dist(rng);
        for (int i = 0; i < 32; ++i) rope[i] = std::pow(10000.0f, -float(2 * i) / 64.0f);
        std::vector<uint8_t> win(128 * 528), cmp(512 * 288);
        for (size_t s = 0; s < 128; ++s) {
            for (int i = 0; i < 512; ++i) { uint8_t b = rng() & 0xffu; if ((b & 0x7fu) == 0x7fu) b = 0x38u; win[s * 528 + i] = b; }
            for (int i = 0; i < 16; ++i) win[s * 528 + 512 + i] = uint8_t(116 + (rng() % 7));
        }
        for (size_t s = 0; s < 512; ++s) {
            for (int i = 0; i < 256; ++i) cmp[s * 288 + i] = uint8_t(rng() & 0xffu);
            for (int i = 0; i < 32; ++i) cmp[s * 288 + 256 + i] = uint8_t(0x18u + (rng() % 0x20u));
        }
        std::vector<int32_t> sel(512);
        for (int i = 0; i < 512; ++i) sel[i] = i % 49;

        vjds41spec::MlaLatentArgs a{};
        a.qh = alloc_gpu(d, qh.size() * 4);
        a.win = alloc_gpu(d, win.size());
        a.cmp = alloc_gpu(d, cmp.size());
        a.sel = alloc_gpu(d, sel.size() * 4);
        a.sink = alloc_gpu(d, sink.size() * 4);
        a.rope = alloc_gpu(d, rope.size() * 4);
        a.os = alloc_gpu(d, vjsol::kCsaBytes);
        a.oq = alloc_gpu(d, heads * 256 * 4);
        a.status = alloc_gpu(d, 64);
        a.heads = heads; a.pos = pos; a.lat = 512; a.rope_dim = 64;
        a.n_sel = 512; a.cmp_visible = pos + 1; a.window = 128;
        a.win_slots = 128; a.win_stride = 528; a.cmp_stride = 288;
        a.softmax_scale = 0.0441941738f;
        a.flags = vjds41spec::kMlaFlagBf16Out | (h0 << 8) | (lh << 16) | (nl << 1) | (nr << 24);
        put(d, 0, a.qh, qh); put(d, 0, a.win, win); put(d, 0, a.cmp, cmp);
        put(d, 0, a.sel, sel); put(d, 0, a.sink, sink); put(d, 0, a.rope, rope);
        put(d, 0, a.os, std::vector<uint8_t>(vjsol::kCsaBytes, 0));
        put(d, 0, a.status, std::vector<uint32_t>(16, 0));

        put(d, 0, a.oq, std::vector<uint32_t>(heads * 256, 0xdeadbeefu));
        run_one(d, k_csa_old, lh * 4, 256, a, 1);
        auto oq_old = vjbench::get<uint32_t>(d, 0, a.oq, heads * 256);

        put(d, 0, a.oq, std::vector<uint32_t>(heads * 256, 0xdeadbeefu));
        run_one(d, k_csa_new, lh * 4, 256, a, 1);
        auto oq_new = vjbench::get<uint32_t>(d, 0, a.oq, heads * 256);
        csa_exact = (oq_old == oq_new);

        if (std::getenv("PROBE")) for (uint32_t pp : {0u, 4u, 16u, 48u, 100u, 200u, 400u}) {
            auto z = a; z.pos = pp; z.cmp_visible = pp + 1; 
            std::cerr << "csa pos=" << pp << " old=" << bench_us(d, k_csa_old, lh * 4, 256, z, 128, 5) << " new=" << bench_us(d, k_csa_new, lh * 4, 256, z, 128, 5) << "\n"; }
        if (std::getenv("PROBE")) { auto z = a; z.heads = 0;
            std::cerr << "csa rejected-at-once old=" << bench_us(d, k_csa_old, lh * 4, 256, z, 128, 5) << " new=" << bench_us(d, k_csa_new, lh * 4, 256, z, 128, 5) << "\n"; }
        { double o=0,w=0; std::cerr << "csa ABBA:";
          for (int r = 0; r < 4; ++r) {
            double x1,x2;
            if (r % 2 == 0) { x1 = bench_us(d, k_csa_old, lh * 4, 256, a, 256, 5); x2 = bench_us(d, k_csa_new, lh * 4, 256, a, 256, 5); }
            else { x2 = bench_us(d, k_csa_new, lh * 4, 256, a, 256, 5); x1 = bench_us(d, k_csa_old, lh * 4, 256, a, 256, 5); }
            std::cerr << (r % 2 ? " [new first]" : " [old first]") << " old=" << x1 << " new=" << x2; o += x1 / 4; w += x2 / 4; }
          std::cerr << "\n"; csa_old_us = o; csa_new_us = w; }
    }

    // ---- 2. FITQ Shared GU ----
    d.vram_arena(0).reset();
    bool sgu_exact = true;
    double sgu_old_us = 0, sgu_new_us = 0;
    const uint64_t sgu_bytes = 2ull * 768 * 160 * 18 + 5120 * 4;
    {
        std::vector<float> x(5120);
        for (auto& v : x) v = dist(rng);
        std::vector<uint8_t> sh_g(768 * 2880), sh_u(768 * 2880);
        auto fill_w4 = [&](std::vector<uint8_t>& img) {
            for (int r = 0; r < 768; ++r) {
                uint8_t* p = img.data() + r * 2880;
                for (int i = 0; i < 2560; ++i) p[i] = uint8_t(rng() & 0xffu);
                for (int b = 0; b < 160; ++b) {
                    uint16_t h = uint16_t(((rng() & 1u) << 15) | ((8u + (rng() % 4u)) << 10) | (rng() & 0x3ffu));
                    std::memcpy(p + 2560 + b * 2, &h, 2);
                }
            }
        };
        fill_w4(sh_g); fill_w4(sh_u);

        SharedGuV2Args a2{};
        a2.base.sh_gate_img = alloc_gpu(d, sh_g.size());
        a2.base.sh_up_img = alloc_gpu(d, sh_u.size());
        a2.base.x = alloc_gpu(d, x.size() * 4);
        a2.base.eaq = alloc_gpu(d, 7 * 768);
        a2.base.eas = alloc_gpu(d, 7 * 24 * 4);
        a2.base.easum = alloc_gpu(d, 7 * 24 * 4);
        a2.base.status = alloc_gpu(d, 64);
        a2.base.dim = 5120; a2.base.inter = 768; a2.base.w4_stride = 2880; a2.base.swiglu_limit = 7.0f;
        a2.scratch = alloc_gpu(d, 4096);
        a2.reserved = 0;
        put(d, 0, a2.base.sh_gate_img, sh_g); put(d, 0, a2.base.sh_up_img, sh_u);
        put(d, 0, a2.base.x, x);
        put(d, 0, a2.scratch, std::vector<uint8_t>(4096, 0));
        put(d, 0, a2.base.status, std::vector<uint32_t>(16, 0));

        put(d, 0, a2.base.eaq, std::vector<uint8_t>(7 * 768, 0));
        put(d, 0, a2.base.eas, std::vector<float>(7 * 24, 0.f));
        put(d, 0, a2.base.easum, std::vector<int32_t>(7 * 24, 0));
        run_one(d, k_sgu_old, 24, 512, a2.base, 1);
        auto eaq_old = vjbench::get<uint8_t>(d, 0, a2.base.eaq, 7 * 768);
        auto eas_old = vjbench::get<float>(d, 0, a2.base.eas, 7 * 24);
        auto easum_old = vjbench::get<int32_t>(d, 0, a2.base.easum, 7 * 24);

        put(d, 0, a2.base.eaq, std::vector<uint8_t>(7 * 768, 0));
        put(d, 0, a2.base.eas, std::vector<float>(7 * 24, 0.f));
        put(d, 0, a2.base.easum, std::vector<int32_t>(7 * 24, 0));
        run_one(d, k_sgu_new, 24, 1024, a2, 1);
        auto eaq_new = vjbench::get<uint8_t>(d, 0, a2.base.eaq, 7 * 768);
        auto eas_new = vjbench::get<float>(d, 0, a2.base.eas, 7 * 24);
        auto easum_new = vjbench::get<int32_t>(d, 0, a2.base.easum, 7 * 24);
        sgu_exact = (eaq_old == eaq_new && eas_old == eas_new && easum_old == easum_new);
        { int n1=0,mx=0,n2=0,n3=0,nan=0; double rel=0;
          for (size_t i=0;i<eaq_old.size();++i) if (eaq_old[i]!=eaq_new[i]) { ++n1; mx=std::max(mx,std::abs(int(int8_t(eaq_old[i]))-int(int8_t(eaq_new[i])))); }
          for (size_t i=0;i<eas_old.size();++i) { if (std::isnan(eas_old[i])||std::isnan(eas_new[i])) ++nan; if (eas_old[i]!=eas_new[i]) { ++n2; rel=std::max(rel,double(std::fabs(eas_old[i]-eas_new[i])/std::fabs(eas_old[i]))); if (n2<4) std::cerr<<"eas["<<i<<"] "<<eas_old[i]<<" vs "<<eas_new[i]<<"\n"; } }
          for (size_t i=0;i<easum_old.size();++i) if (easum_old[i]!=easum_new[i]) { ++n3; if (n3<4) std::cerr<<"easum["<<i<<"] "<<easum_old[i]<<" vs "<<easum_new[i]<<"\n"; }
          std::cerr<<"shared_gu diff: eaq "<<n1<<"/"<<eaq_old.size()<<" max "<<mx<<", eas "<<n2<<"/"<<eas_old.size()<<" maxrel "<<rel<<" nan "<<nan<<", easum "<<n3<<"\n"; }

        { double o=0,w=0; std::cerr << "sgu ABBA:";
          for (int r = 0; r < 4; ++r) {
            double x1,x2;
            if (r % 2 == 0) { x1 = bench_us(d, k_sgu_old, 24, 512, a2.base, 256, 5); x2 = bench_us(d, k_sgu_new, 24, 1024, a2, 256, 5); }
            else { x2 = bench_us(d, k_sgu_new, 24, 1024, a2, 256, 5); x1 = bench_us(d, k_sgu_old, 24, 512, a2.base, 256, 5); }
            std::cerr << (r % 2 ? " [new first]" : " [old first]") << " old=" << x1 << " new=" << x2; o += x1 / 4; w += x2 / 4; }
          std::cerr << "\n"; sgu_old_us = o; sgu_new_us = w; }

    }

    // ---- 3. SOL Dual ----
    d.vram_arena(0).reset();
    bool dual_exact = true;
    double dual_old_us = 0, dual_new_us = 0;
    const uint64_t dual_bytes = 24ull * 20480 * 4 + 20480 * 4 + (1280ull + 512) * 160 * 18 + (5120 + 1280 + 512) * 4;
    {
        std::vector<float> x(20480), hc_fn(24 * 20480), norm_w(5120, 1.0f), qg(1280, 1.0f), kvg(512, 1.0f);
        for (auto& v : x) v = dist(rng);
        for (auto& v : hc_fn) v = 0.05f * dist(rng);
        std::vector<float> pre_in = {0.25f, 0.30f, 0.20f, 0.25f}, hc_scale = {0.1f, 0.1f, 0.1f}, hc_base(24, 0.01f);
        std::vector<uint8_t> wa(1280 * 2560), wb(512 * 2560);
        for (auto& b : wa) b = uint8_t(rng() & 0xffu);
        for (auto& b : wb) b = uint8_t(rng() & 0xffu);
        std::vector<uint16_t> wsa(1280 * 160), wsb(512 * 160);
        for (auto& h : wsa) h = uint16_t(((rng() & 1u) << 15) | ((9u + (rng() % 3u)) << 10) | (rng() & 0x3ffu));
        for (auto& h : wsb) h = uint16_t(((rng() & 1u) << 15) | ((9u + (rng() % 3u)) << 10) | (rng() & 0x3ffu));

        vjhcv2::VjDs41HcPreV2Args h{};
        h.x = alloc_gpu(d, x.size() * 4);
        h.pre_in = alloc_gpu(d, 64);
        h.norm_w = alloc_gpu(d, norm_w.size() * 4);
        h.hc_fn = alloc_gpu(d, hc_fn.size() * 4);
        h.hc_scale = alloc_gpu(d, 64);
        h.hc_base = alloc_gpu(d, 256);
        h.scratch = alloc_gpu(d, 4096);
        h.pre = alloc_gpu(d, 64);
        h.post = alloc_gpu(d, 64);
        h.comb = alloc_gpu(d, 64);
        h.yq8 = alloc_gpu(d, 5120);
        h.yq8s = alloc_gpu(d, 160 * 4);
        h.status = alloc_gpu(d, 64);
        h.n = 1; h.dim = 5120; h.iters = 20; h.flags = 1; h.norm_eps = 1e-6f; h.hc_eps = 1e-6f;
        put(d, 0, h.x, x); put(d, 0, h.pre_in, pre_in); put(d, 0, h.norm_w, norm_w);
        put(d, 0, h.hc_fn, hc_fn); put(d, 0, h.hc_scale, hc_scale); put(d, 0, h.hc_base, hc_base);
        put(d, 0, h.scratch, std::vector<uint8_t>(4096, 0));
        put(d, 0, h.status, std::vector<uint32_t>(16, 0));

        uint64_t h_va = alloc_gpu(d, 256);
        std::vector<uint8_t> hbuf(sizeof(h));
        std::memcpy(hbuf.data(), &h, sizeof(h));
        put(d, 0, h_va, hbuf);

        vjds41trunk_b::DualQkvRmsArgs a{};
        a.gemv.w_a = alloc_gpu(d, wa.size());
        a.gemv.ws_a = alloc_gpu(d, wsa.size() * 2);
        a.gemv.y_a = alloc_gpu(d, 1280 * 4);
        a.gemv.w_b = alloc_gpu(d, wb.size());
        a.gemv.ws_b = alloc_gpu(d, wsb.size() * 2);
        a.gemv.y_b = alloc_gpu(d, 512 * 4);
        a.gemv.x = h.yq8; a.gemv.xs = h.yq8s;
        a.gemv.rows_a = 1280; a.gemv.rows_b = 512; a.gemv.cols = 5120;
        a.gemv.grid_a = 40; a.gemv.grid_b = 16; a.gemv.flags = 0;
        a.gemv.reserved = h_va;
        a.q_gamma = alloc_gpu(d, qg.size() * 4);
        a.kv_gamma = alloc_gpu(d, kvg.size() * 4);
        a.qn = alloc_gpu(d, 1280 * 4);
        a.kvn = alloc_gpu(d, 512 * 4);
        a.qq = alloc_gpu(d, 1280);
        a.qs = alloc_gpu(d, 128 * 4);
        a.counters = alloc_gpu(d, 512);
        a.eps = 1e-6f; a.q_mode = 0;
        put(d, 0, a.gemv.w_a, wa); put(d, 0, a.gemv.ws_a, wsa);
        put(d, 0, a.gemv.w_b, wb); put(d, 0, a.gemv.ws_b, wsb);
        put(d, 0, a.q_gamma, qg); put(d, 0, a.kv_gamma, kvg);
        put(d, 0, a.counters, std::vector<uint8_t>(512, 0));

        run_one(d, k_dual_old, 104, 512, a, 1);
        auto qn_old = vjbench::get<float>(d, 0, a.qn, 1280);
        auto kvn_old = vjbench::get<float>(d, 0, a.kvn, 512);
        auto pre_old = vjbench::get<float>(d, 0, h.pre, 4);
        auto post_old = vjbench::get<float>(d, 0, h.post, 4);
        auto comb_old = vjbench::get<float>(d, 0, h.comb, 16);

        auto a_new = a;
        a_new.gemv.grid_a = 20; a_new.gemv.grid_b = 8;
        run_one(d, k_dual_new, 52, 1024, a_new, 1);
        auto qn_new = vjbench::get<float>(d, 0, a.qn, 1280);
        auto kvn_new = vjbench::get<float>(d, 0, a.kvn, 512);
        auto pre_new = vjbench::get<float>(d, 0, h.pre, 4);
        auto post_new = vjbench::get<float>(d, 0, h.post, 4);
        auto comb_new = vjbench::get<float>(d, 0, h.comb, 16);
        dual_exact = (qn_old == qn_new && kvn_old == kvn_new && pre_old == pre_new && post_old == post_new && comb_old == comb_new);

        if (std::getenv("PROBE")) {
            auto go = [&](const char* n, vjhcv2::VjDs41HcPreV2Args hh) {
                std::memcpy(hbuf.data(), &hh, sizeof(hh)); put(d, 0, h_va, hbuf);
                std::cerr << "dual " << n << " old=" << bench_us(d, k_dual_old, 104, 512, a, 128, 5) << "\n"; };
            auto z = h; go("full", z); z.iters = 1; go("sinkhorn-1-round", z);
            z = h; z.n = 0; go("no-mix(projection only)", z);
            z = h; z.norm_w = 0; go("no-norm", z);
            auto b = a; b.gemv.rows_a = 1; std::memcpy(hbuf.data(), &h, sizeof(h)); put(d, 0, h_va, hbuf);
            std::cerr << "dual rejected-at-once old=" << bench_us(d, k_dual_old, 104, 512, b, 128, 5) << "\n";
            put(d, 0, h.scratch, std::vector<uint8_t>(4096, 0)); put(d, 0, a.counters, std::vector<uint8_t>(512, 0)); put(d, 0, h.status, std::vector<uint32_t>(16, 0));
        }
        { double o=0,w=0; std::cerr << "dual ABBA:";
          for (int r = 0; r < 4; ++r) {
            double x1,x2;
            if (r % 2 == 0) { x1 = bench_us(d, k_dual_old, 104, 512, a, 256, 5); x2 = bench_us(d, k_dual_new, 52, 1024, a_new, 256, 5); }
            else { x2 = bench_us(d, k_dual_new, 52, 1024, a_new, 256, 5); x1 = bench_us(d, k_dual_old, 104, 512, a, 256, 5); }
            std::cerr << (r % 2 ? " [new first]" : " [old first]") << " old=" << x1 << " new=" << x2; o += x1 / 4; w += x2 / 4; }
          std::cerr << "\n"; dual_old_us = o; dual_new_us = w; }
    }

    auto gbs = [](uint64_t b, double us) { return us > 0 ? (double(b) / (us * 1e-6)) / 1e9 : 0.0; };
    std::ostringstream out;
    out << std::boolalpha << "{"
        << "\"all_bit_exact\":" << (csa_exact && sgu_exact && dual_exact) << ","
        << "\"sol_csa\":{\"bit_exact\":" << csa_exact << ",\"old_us\":" << csa_old_us << ",\"new_us\":" << csa_new_us
        << ",\"delta_ms_40L\":" << (csa_new_us - csa_old_us) * 0.04 << ",\"old_gbs\":" << gbs(csa_bytes, csa_old_us)
        << ",\"new_gbs\":" << gbs(csa_bytes, csa_new_us) << ",\"speedup\":" << (csa_old_us / csa_new_us) << "},"
        << "\"shared_gu\":{\"bit_exact\":" << sgu_exact << ",\"old_us\":" << sgu_old_us << ",\"new_us\":" << sgu_new_us
        << ",\"delta_ms_40L\":" << (sgu_new_us - sgu_old_us) * 0.04 << ",\"old_gbs\":" << gbs(sgu_bytes, sgu_old_us)
        << ",\"new_gbs\":" << gbs(sgu_bytes, sgu_new_us) << ",\"speedup\":" << (sgu_old_us / sgu_new_us) << "},"
        << "\"sol_dual\":{\"bit_exact\":" << dual_exact << ",\"old_us\":" << dual_old_us << ",\"new_us\":" << dual_new_us
        << ",\"delta_ms_40L\":" << (dual_new_us - dual_old_us) * 0.04 << ",\"old_gbs\":" << gbs(dual_bytes, dual_old_us)
        << ",\"new_gbs\":" << gbs(dual_bytes, dual_new_us) << ",\"speedup\":" << (dual_old_us / dual_new_us) << "},"
        << "\"total_delta_ms_40L\":" << ((csa_new_us - csa_old_us) + (sgu_new_us - sgu_old_us) + (dual_new_us - dual_old_us)) * 0.04
        << "}\n";
    std::cout << out.str();
    return (csa_exact && sgu_exact && dual_exact) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "--cpu-test") return cpu_test();
        if (argc >= 3 && std::string(argv[1]) == "--silicon") return silicon(argv[2]);
        std::cerr << "usage: bench_dense_trunk (--cpu-test | --silicon HSACO_DIR)\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
