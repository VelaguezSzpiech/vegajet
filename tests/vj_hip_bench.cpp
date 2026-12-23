// HIP-runtime (libamdhip64) launcher for VegaJet Ling-3.2-Air .hsaco kernels: same CLI/data/ABI as
// src/tests/bench_op_ling.cpp, but via hipModuleLoad + hipModuleLaunchKernel so rocprofv3 can profile it.
#include "ops/kernels/vj_ling_abi.hpp"
#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using Clock = std::chrono::steady_clock;

static void ck(hipError_t e, const char* w) {
    if (e != hipSuccess) { std::fprintf(stderr, "HIP %s: %s\n", w, hipGetErrorString(e)); std::exit(1); }
}
static uint64_t alloc(size_t n) {
    void* p = nullptr; ck(hipMalloc(&p, n), "hipMalloc"); return reinterpret_cast<uint64_t>(p);
}
static void up(uint64_t p, const void* s, size_t n) { ck(hipMemcpy(reinterpret_cast<void*>(p), s, n, hipMemcpyHostToDevice), "H2D"); }
static void dn(void* d, uint64_t p, size_t n) { ck(hipMemcpy(d, reinterpret_cast<void*>(p), n, hipMemcpyDeviceToHost), "D2H"); }

static void fill_q4k(std::vector<uint8_t>& buf, uint32_t seed) {
    uint32_t st = seed;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st; };
    for (size_t b = 0; b < buf.size() / 144u; ++b) {
        uint8_t* p = buf.data() + b * 144u;
        uint16_t d = 0x2400u, dmin = 0x2000u;
        std::memcpy(p, &d, 2); std::memcpy(p + 2, &dmin, 2);
        for (int i = 4; i < 16; ++i) p[i] = uint8_t((rnd() >> 24) & 0x1fu);
        for (int i = 16; i < 144; ++i) p[i] = uint8_t(rnd() >> 24);
    }
}
static hipFunction_t load(const std::string& dir, const char* file, const char* sym) {
    hipModule_t mod = nullptr; hipFunction_t fn = nullptr;
    std::string path = dir + "/" + file;
    ck(hipModuleLoad(&mod, path.c_str()), ("hipModuleLoad " + path).c_str());
    ck(hipModuleGetFunction(&fn, mod, sym), sym);
    return fn;
}
static double bench(hipFunction_t fn, uint32_t gx, uint32_t gy, uint32_t wg,
                    const void* ap, size_t nbytes, int iters) {
    size_t n = nbytes;
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<void*>(ap),
                   HIP_LAUNCH_PARAM_BUFFER_SIZE, &n, HIP_LAUNCH_PARAM_END};
    const uint32_t blocks_x = (gx >= wg && (gx % wg) == 0u) ? (gx / wg) : gx;
    for (int i = 0; i < 5; ++i) {
        ck(hipModuleLaunchKernel(fn, blocks_x, gy, 1, wg, 1, 1, 0, nullptr, nullptr, cfg), "launch");
        ck(hipDeviceSynchronize(), "sync");
    }
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i)
        ck(hipModuleLaunchKernel(fn, blocks_x, gy, 1, wg, 1, 1, 0, nullptr, nullptr, cfg), "launch");
    ck(hipDeviceSynchronize(), "sync");
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / double(iters);
}

static void run_kq_gu(const std::string& dir, int iters, bool q8) {
    const char* sym = q8 ? "vj_ling_kq_gu_q8_1212" : "vj_ling_kq_gu_1212";
    hipFunction_t fn = load(dir, "vj_ling_kq_moe.hsaco", sym);
    constexpr uint32_t K = 2560, ROWS = 256, NSLOTS = 8, NEXPERTS = 16, ROW_B = (K / 256u) * 144u;
    const uint64_t exp_stride = uint64_t(ROWS) * ROW_B;
    std::vector<uint8_t> wg(size_t(NEXPERTS) * exp_stride), wu(size_t(NEXPERTS) * exp_stride);
    fill_q4k(wg, 101); fill_q4k(wu, 202);
    std::vector<int32_t> ids(NSLOTS);
    for (uint32_t s = 0; s < NSLOTS; ++s) ids[s] = int32_t((s * 2 + 1) % NEXPERTS);
    std::vector<int8_t> xq(K); std::vector<float> xd(K / 32u);
    for (uint32_t i = 0; i < K; ++i) xq[i] = int8_t((int(i * 17) % 121) - 60);
    for (uint32_t i = 0; i < K / 32u; ++i) xd[i] = 0.01f * float((i % 7) + 1);
    uint64_t g = alloc(wg.size()), u = alloc(wu.size()), id = alloc(ids.size() * 4);
    uint64_t xqv = alloc(xq.size()), xdv = alloc(xd.size() * 4);
    up(g, wg.data(), wg.size()); up(u, wu.data(), wu.size()); up(id, ids.data(), ids.size() * 4);
    up(xqv, xq.data(), xq.size()); up(xdv, xd.data(), xd.size() * 4);
    const double bytes = double(NSLOTS) * 2.0 * double(ROWS) * double(ROW_B);
    if (!q8) {
        uint64_t mid = alloc(NSLOTS * ROWS * 4);
        vjling::VjLingKqGuArgs a{};
        a.gate = reinterpret_cast<const void*>(g); a.up = reinterpret_cast<const void*>(u);
        a.ids = reinterpret_cast<const int32_t*>(id); a.xq = reinterpret_cast<const int8_t*>(xqv);
        a.xd = reinterpret_cast<const float*>(xdv); a.mid = reinterpret_cast<float*>(mid);
        a.k = K; a.rows = ROWS; a.gate_row_bytes = ROW_B; a.up_row_bytes = ROW_B;
        a.gate_expert_stride = exp_stride; a.up_expert_stride = exp_stride;
        a.clamp = 0.0f; a.nslots = NSLOTS; a.gate_row0 = 0; a.up_row0 = 0; a.mid_stride = ROWS;
        double us = bench(fn, (ROWS / 8u) * 64u, NSLOTS, 64, &a, sizeof(a), iters);
        std::printf("[bench_op_ling] %-28s us=%7.2f  BW=%6.1f GB/s  (%.2f MB)\n",
                    sym, us, (bytes / (us * 1e-6)) / 1e9, bytes / 1e6);
    } else {
        uint64_t q8v = alloc(NSLOTS * ROWS), dv = alloc(NSLOTS * (ROWS / 32u) * 4);
        vjling::VjLingKqGuQ8Args a{};
        a.gate = reinterpret_cast<const void*>(g); a.up = reinterpret_cast<const void*>(u);
        a.ids = reinterpret_cast<const int32_t*>(id); a.xq = reinterpret_cast<const int8_t*>(xqv);
        a.xd = reinterpret_cast<const float*>(xdv); a.out_q8 = reinterpret_cast<int8_t*>(q8v);
        a.out_d = reinterpret_cast<float*>(dv);
        a.k = K; a.rows = ROWS; a.gate_row_bytes = ROW_B; a.up_row_bytes = ROW_B;
        a.gate_expert_stride = exp_stride; a.up_expert_stride = exp_stride;
        a.clamp = 0.0f; a.nslots = NSLOTS; a.gate_row0 = 0; a.up_row0 = 0;
        a.q8_stride = ROWS; a.d_stride = ROWS / 32u;
        double us = bench(fn, (ROWS / 32u) * 256u, NSLOTS, 256, &a, sizeof(a), iters);
        std::printf("[bench_op_ling] %-28s us=%7.2f  BW=%6.1f GB/s  (%.2f MB)\n",
                    sym, us, (bytes / (us * 1e-6)) / 1e9, bytes / 1e6);
    }
}

static void run_kq_down(const std::string& dir, int iters) {
    const char* sym = "vj_ling_kq_down_12";
    hipFunction_t fn = load(dir, "vj_ling_kq_moe.hsaco", sym);
    constexpr uint32_t D = 2560, K = 256, NSLOTS = 8, NEXPERTS = 16, ROW_B = (K / 256u) * 144u;
    const uint64_t exp_stride = uint64_t(D) * ROW_B;
    std::vector<uint8_t> wd(size_t(NEXPERTS) * exp_stride); fill_q4k(wd, 303);
    std::vector<int32_t> ids(NSLOTS);
    for (uint32_t s = 0; s < NSLOTS; ++s) ids[s] = int32_t((s * 2) % NEXPERTS);
    std::vector<int8_t> mq(NSLOTS * K); std::vector<float> md(NSLOTS * (K / 32u));
    for (size_t i = 0; i < mq.size(); ++i) mq[i] = int8_t((int(i * 13) % 121) - 60);
    for (size_t i = 0; i < md.size(); ++i) md[i] = 0.015f * float((i % 5) + 1);
    uint64_t w = alloc(wd.size()), id = alloc(ids.size() * 4), mqv = alloc(mq.size());
    uint64_t mdv = alloc(md.size() * 4), out = alloc(NSLOTS * D * 4);
    up(w, wd.data(), wd.size()); up(id, ids.data(), ids.size() * 4);
    up(mqv, mq.data(), mq.size()); up(mdv, md.data(), md.size() * 4);
    vjling::VjLingKqDownArgs a{};
    a.w = reinterpret_cast<const void*>(w); a.ids = reinterpret_cast<const int32_t*>(id);
    a.mid_q8 = reinterpret_cast<const int8_t*>(mqv); a.mid_d = reinterpret_cast<const float*>(mdv);
    a.out = reinterpret_cast<float*>(out);
    a.d_model = D; a.k = K; a.row_bytes_full = ROW_B; a.k_off_bytes = 0;
    a.expert_stride = exp_stride; a.nslots = NSLOTS; a.mid_stride = K; a.mid_d_stride = K / 32u;
    double us = bench(fn, (D / 32u) * 256u, NSLOTS, 256, &a, sizeof(a), iters);
    const double bytes = double(NSLOTS) * double(D) * double(ROW_B);
    std::printf("[bench_op_ling] %-28s us=%7.2f  BW=%6.1f GB/s  (%.2f MB)\n",
                sym, us, (bytes / (us * 1e-6)) / 1e9, bytes / 1e6);
}

static void run_router(const std::string& dir, int iters) {
    const char* sym = "vj_ling_group_router_top8_kernel";
    hipFunction_t fn = load(dir, "vj_vm_group_router.hsaco", sym);
    constexpr uint32_t E = 512;
    std::vector<float> logits(E), bias(E);
    for (uint32_t i = 0; i < E; ++i) {
        logits[i] = std::sin(float(i) * 0.37f) * 3.0f;
        bias[i] = std::cos(float(i) * 0.19f) * 0.25f;
    }
    uint64_t l = alloc(E * 4), b = alloc(E * 4), id = alloc(8 * 4), wv = alloc(8 * 4);
    up(l, logits.data(), E * 4); up(b, bias.data(), E * 4);
    vjling::RouterArgs a{};
    a.logits = reinterpret_cast<const float*>(l); a.bias = reinterpret_cast<const float*>(b);
    a.ids = reinterpret_cast<int32_t*>(id); a.weights = reinterpret_cast<float*>(wv);
    a.logit_stride = E; a.norm_w = 1; a.w_scale = 2.5f;
    double us = bench(fn, 512, 1, 512, &a, sizeof(a), iters);
    std::vector<int32_t> ids(8); std::vector<float> wts(8);
    dn(ids.data(), id, 8 * 4); dn(wts.data(), wv, 8 * 4);
    std::printf("[bench_op_ling] %-28s us=%7.2f  top0=%d(%.4f) top1=%d(%.4f)\n",
                sym, us, ids[0], wts[0], ids[1], wts[1]);
}

static void run_kda(const std::string& dir, int iters) {
    const char* sym = "vj_kda_recur_chunk_kernel";
    hipFunction_t fn = load(dir, "vj_vm_kda.hsaco", sym);
    constexpr uint32_t H = 11, D = 128, DI = H * D;
    const uint32_t proj_stride = 5 * DI + H;
    uint64_t proj = alloc(proj_stride * 4), cwq = alloc(DI * 4 * 4), cwk = alloc(DI * 4 * 4);
    uint64_t cwv = alloc(DI * 4 * 4), cin = alloc(3 * DI * 3 * 4), dtb = alloc(DI * 4);
    uint64_t sa = alloc(H * 4), nw = alloc(D * 4), sin = alloc(H * D * D * 4), out = alloc(DI * 4);
    ck(hipMemset(reinterpret_cast<void*>(cwq), 0, DI * 4 * 4), "memset");
    ck(hipMemset(reinterpret_cast<void*>(cwk), 0, DI * 4 * 4), "memset");
    ck(hipMemset(reinterpret_cast<void*>(cwv), 0, DI * 4 * 4), "memset");
    ck(hipMemset(reinterpret_cast<void*>(cin), 0, 3 * DI * 3 * 4), "memset");
    ck(hipMemset(reinterpret_cast<void*>(dtb), 0, DI * 4), "memset");
    std::vector<float> z(H * D * D, 0.01f);
    up(sin, z.data(), z.size() * 4); up(proj, z.data(), proj_stride * 4);
    up(nw, z.data(), D * 4); up(sa, z.data(), H * 4);
    vjling::KdaArgs a{};
    a.proj = reinterpret_cast<const float*>(proj); a.conv_wq = reinterpret_cast<const float*>(cwq);
    a.conv_wk = reinterpret_cast<const float*>(cwk); a.conv_wv = reinterpret_cast<const float*>(cwv);
    a.conv_in = reinterpret_cast<const float*>(cin); a.conv_out = reinterpret_cast<float*>(cin);
    a.dt_bias = reinterpret_cast<const float*>(dtb); a.ssm_a = reinterpret_cast<const float*>(sa);
    a.norm_w = reinterpret_cast<const float*>(nw); a.state_in = reinterpret_cast<const float*>(sin);
    a.state_out = reinterpret_cast<float*>(sin); a.out = reinterpret_cast<float*>(out);
    a.T = 1; a.proj_stride = proj_stride;
    a.off_q = 0; a.off_k = DI; a.off_v = 2 * DI; a.off_f = 3 * DI; a.off_g = 4 * DI; a.off_beta = 5 * DI;
    a.out_stride = DI; a.n_snap = 1; a.conv_slot_stride = 3 * DI * 3; a.state_slot_stride = H * D * D;
    a.gate_lower_bound = -5.0f; a.eps = 1e-6f;
    double us = bench(fn, H * 1024u, 1, 1024, &a, sizeof(a), iters);
    const double bytes = double(H * D * D) * 8.0;
    std::printf("[bench_op_ling] %-28s us=%7.2f  BW=%6.1f GB/s  (H=%u, %.2f MB R+W)\n",
                sym, us, (bytes / (us * 1e-6)) / 1e9, H, bytes / 1e6);
}

static void usage(const char* p) {
    std::printf("Usage: %s [--hsaco-dir DIR] [--case all|kq_gu|kq_gu_q8|kq_down|router|kda] [--iters N]\n"
                "  HIP runtime wrapper around VegaJet .hsaco (libamdhip64, rocprofv3-visible).\n"
                "  default hsaco-dir: build/gpu-gfx906/hsaco\n", p);
}

int main(int argc, char** argv) {
    std::string dir = "build/gpu-gfx906/hsaco";
    std::string which = "all";
    int iters = 100;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) { usage(argv[0]); return 0; }
        else if (!std::strcmp(argv[i], "--hsaco-dir") && i + 1 < argc) dir = argv[++i];
        else if (!std::strcmp(argv[i], "--case") && i + 1 < argc) which = argv[++i];
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "unknown arg: %s\n", argv[i]); usage(argv[0]); return 2; }
    }
    ck(hipSetDevice(0), "hipSetDevice");
    if (which == "all" || which == "kq_gu") run_kq_gu(dir, iters, false);
    if (which == "all" || which == "kq_gu_q8") run_kq_gu(dir, iters, true);
    if (which == "all" || which == "kq_down") run_kq_down(dir, iters);
    if (which == "all" || which == "router") run_router(dir, iters);
    if (which == "all" || which == "kda") run_kda(dir, iters);
    return 0;
}
