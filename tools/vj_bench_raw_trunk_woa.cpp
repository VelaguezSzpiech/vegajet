// SPDX-License-Identifier: AGPL-3.0-only
// Run only under the rig queue. Argument: directory containing the built HSACOs.
#include "core/vm_ds41_dispatch.hpp"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace vd = vegajet::vmds41;
#define HIP(call) do { auto err = (call); if (err != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err)); std::exit(1); } } while (0)

struct Shape { const char* name; unsigned rows, cols, groups, fmt; bool fused; };
static void run(const std::string& dir, Shape s) {
    const bool woa = s.groups != 0;
    const char* env = std::getenv("VJ_DS41_RAW_650GBS");
    const bool raw = env && !std::strcmp(env, "1");
    double base_us = 0;
    const size_t rows = s.rows * (woa ? s.groups : 1);
    const size_t codes = rows * s.cols / (s.fmt == vd::kTrunkQ8 ? 1 : 2);
    const size_t bytes = codes + rows * s.cols / 16;
    uint8_t *w, *x, *y;
    const size_t xb = woa ? 2 * s.groups * s.cols : 4 * s.cols;
    HIP(hipMalloc((void**)&w, bytes)); HIP(hipMalloc((void**)&x, xb + s.cols));
    HIP(hipMalloc((void**)&y, rows * 4));
    std::vector<uint8_t> data(65536);
    unsigned seed = 41;
    for (auto& b : data) { seed = seed * 1664525u + 1013904223u; b = seed >> 24; }
    for (size_t i = 0; i < codes; i += data.size())
        HIP(hipMemcpy(w+i, data.data(), std::min(data.size(), codes-i), hipMemcpyHostToDevice));
    HIP(hipMemset(w+codes, 0x28, bytes-codes)); // finite FP16 scales
    HIP(hipMemset(x, 0x3e, xb + s.cols));
    if (woa) {
        std::vector<uint16_t> bf(xb / 2);
        for (size_t i = 0; i < bf.size(); ++i) bf[i] = 0x3e00u | (data[i] & 127u) | ((data[i] & 128u) << 8);
        HIP(hipMemcpy(x, bf.data(), xb, hipMemcpyHostToDevice));
    } else if (s.fused) {
        std::vector<float> fp(s.cols);
        for (size_t i = 0; i < fp.size(); ++i) fp[i] = (int(data[i]) - 128) / 128.f;
        HIP(hipMemcpy(x, fp.data(), xb, hipMemcpyHostToDevice));
    } else HIP(hipMemcpy(x, data.data(), s.cols, hipMemcpyHostToDevice));
    std::vector<float> output(rows), ref;
    hipModule_t mod{};
    hipEvent_t start, stop;
    HIP(hipEventCreate(&start)); HIP(hipEventCreate(&stop));
    for (int v3 : {0, 1}) {
        setenv("VJ_DS41_TRUNK_WOA_V3", v3 && !raw ? "1" : "0", 1);
        vegajet::vmling::Dispatch d;
        std::string why;
        bool ok;
        if (woa) {
            vd::WoAIn a{};
            a.raw_650 = raw && v3;
            a.w4 = true; a.groups = s.groups; a.R = s.rows; a.dg = s.cols;
            a.o_stride = s.groups * s.cols; a.out_stride = rows;
            a.o = uintptr_t(x); a.wo_a = uintptr_t(w); a.out = uintptr_t(y);
            a.o_bytes = xb; a.wo_a_bytes = bytes; a.out_bytes = rows * 4;
            ok = vd::pack_wo_a(a, &d, &why);
        } else {
            vd::TrunkGemvIn a{};
            a.raw_650 = raw && v3;
            a.w = uintptr_t(w); a.ws = uintptr_t(w+codes); a.x = uintptr_t(x);
            a.xs = uintptr_t(x+xb); a.y = uintptr_t(y);
            a.rows = s.rows; a.cols = s.cols; a.fmt = s.fmt; a.fuse_q = s.fused;
            a.x_bytes = xb; a.xs_bytes = s.cols; a.y_bytes = rows * 4;
            ok = vd::pack_trunk_gemv(a, &d, &why);
        }
        if (!ok) { std::fprintf(stderr, "%s\n", why.c_str()); std::exit(1); }
        if (raw && v3 && d.symbol != (woa ? "vj_ds41_raw_woa" : "vj_ds41_raw_wob")) {
            std::fprintf(stderr, "%s did not bind the requested raw candidate: %s\n", s.name, d.symbol.c_str());
            std::exit(2);
        }
        HIP(hipModuleLoad(&mod, (dir + "/" + d.object).c_str()));
        hipFunction_t fn;
        HIP(hipModuleGetFunction(&fn, mod, d.symbol.c_str()));
        size_t n = d.args.size();
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, d.args.data(), HIP_LAUNCH_PARAM_BUFFER_SIZE, &n, HIP_LAUNCH_PARAM_END};
        auto launch = [&] { HIP(hipModuleLaunchKernel(fn, d.grid_x/d.wg_x, d.grid_y, 1, d.wg_x, 1, 1, 0, nullptr, nullptr, extra)); };
        HIP(hipMemset(y, 0xff, rows * 4)); launch();
        HIP(hipMemcpy(output.data(), y, rows * 4, hipMemcpyDeviceToHost));
        for (float f : output) if (!std::isfinite(f)) std::exit(2);
        if (!v3) ref = output;
        else if (std::memcmp(ref.data(), output.data(), rows * 4)) {
            std::fprintf(stderr, "%s parity failure\n", s.name); std::exit(2);
        }
        float ms = 0; unsigned iters = 0;
        while (ms < 125) {
            HIP(hipEventRecord(start, nullptr));
            for (int i = 0; i < 64; ++i) launch();
            HIP(hipEventRecord(stop, nullptr)); HIP(hipEventSynchronize(stop));
            float dt; HIP(hipEventElapsedTime(&dt, start, stop)); ms += dt; iters += 64;
        }
        const double us = ms * 1000.0 / iters;
        if (!v3) base_us = us;
        std::printf("%s %s %s %.2f us %.1f GB/s %.3fx\n", s.name, !v3 ? "base" : raw ? "raw" : "v3",
                    d.symbol.c_str(), us, double(bytes)*iters/ms/1e6, base_us/us);
        HIP(hipModuleUnload(mod));
    }
    HIP(hipEventDestroy(start)); HIP(hipEventDestroy(stop));
    HIP(hipFree(w)); HIP(hipFree(x)); HIP(hipFree(y));
}
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    HIP(hipSetDevice(0));
    setenv("VJ_DS41_OLORA_W4_V2", "1", 1);
    const char* env = std::getenv("VJ_DS41_RAW_650GBS");
    if (env && !std::strcmp(env, "1")) {
        // Only label real raw comparisons; the 8192-col replicated shape and
        // unrelated QKV/engram sites intentionally use the baseline kernels.
        for (Shape s : {Shape{"wo_a_strip",352,4096,8,0,false}, {"wo_a_group",1024,4096,3,0,false},
                        {"wo_a_group4",1024,4096,4,0,false}, {"wo_b_strip",5120,2816,0,0,true},
                        {"wo_b_group",5120,3072,0,0,true}, {"wo_b_group4",5120,4096,0,0,true}}) run(argv[1], s);
        return 0;
    }
    for (Shape s : {Shape{"wo_a",1024,4096,4,0,false}, {"wo_a_strip",352,4096,8,0,false},
                    {"wo_b",5120,8192,0,0,true}, {"wo_b_strip",5120,2816,0,0,true},
                    {"wq_b",32768,1280,0,0,false}, {"wq_b_shard",11264,1280,0,0,false}, {"engram_kv_w4",25600,6144,0,2,true},
                    {"engram_kv_q8",25600,6144,0,1,true}}) run(argv[1], s);
}
