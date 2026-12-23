// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only, device 0. Argmax is local (no simulated peer latency).
#include "core/ds41_dspark_markov.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ds = vjdsparkstraight;
namespace v2 = vjdsparkv2;
#define HIP(call) do { auto err = (call); if (err != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err)); std::exit(2); } } while (0)
struct Buffer {
    void* p;
    explicit Buffer(size_t bytes) { HIP(hipMalloc(&p, bytes)); }
    ~Buffer() { HIP(hipFree(p)); }
    uint64_t va() const { return uintptr_t(p); }
    template<class T> void upload(const std::vector<T>& src, unsigned off = 0) {
        HIP(hipMemcpy(static_cast<char*>(p)+off, src.data(), src.size()*sizeof(T), hipMemcpyHostToDevice));
    }
};
struct Launch {
    hipFunction_t f;
    unsigned x, y;
    void* arg;
    size_t bytes;
    template<class T> Launch(hipModule_t mod, const char* symbol, T& a, unsigned nx, unsigned ny = 1)
        : x(nx), y(ny), arg(&a), bytes(sizeof a) { HIP(hipModuleGetFunction(&f, mod, symbol)); }
    void run() {
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, arg, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
        HIP(hipModuleLaunchKernel(f, x, y, 1, 256, 1, 1, 0, nullptr, nullptr, extra));
    }
};
int main(int argc, char** argv) {
    HIP(hipSetDevice(0));
    const std::string dir = argc > 1 ? argv[1] : VJ_HSACO_DIR;
    hipModule_t woa, straight, head, ultra;
    HIP(hipModuleLoad(&woa, (dir+"/vj_dspark_woa.hsaco").c_str()));
    HIP(hipModuleLoad(&straight, (dir+"/"+ds::kObject).c_str()));
    HIP(hipModuleLoad(&head, (dir+"/vj_ds41_dspark.hsaco").c_str()));
    HIP(hipModuleLoad(&ultra, (dir+"/"+v2::kObject).c_str()));
    hipEvent_t start, stop;
    HIP(hipEventCreate(&start)); HIP(hipEventCreate(&stop));
    // The expanded draft replicates attention, even when the backbone is sharded.
    constexpr unsigned rows = 10944, k = 256, groups = 8, rank = 1024, dg = 4096;
    Buffer y(5*32768*4), x(5*groups*dg*4), scratch(5*groups*dg/32*40), w(24<<20), xs(5*2048);
    auto compare = [&](const char* name, unsigned m, unsigned count, std::vector<Launch> base,
                       std::vector<Launch> improved, unsigned token = ~0u) {
        std::vector<unsigned> ref(count), out(count);
        float us[2];
        for (int v : {0, 1}) {
            auto run = [&] { for (auto& op : v ? improved : base) op.run(); };
            HIP(hipMemset(y.p, 255, count*4));
            run();
            HIP(hipEventRecord(start));
            constexpr unsigned reps = 24;
            for (unsigned j = 0; j < reps; ++j) run();
            HIP(hipEventRecord(stop)); HIP(hipEventSynchronize(stop));
            HIP(hipEventElapsedTime(&us[v], start, stop)); us[v] *= 1000.f/reps;
            HIP(hipMemcpy((v ? out : ref).data(), y.p, count*4, hipMemcpyDeviceToHost));
        }
        for (unsigned i = 0; i < count; ++i) {
            float z; std::memcpy(&z, &out[i], 4);
            if (ref[i] != out[i] || (token == ~0u ? !std::isfinite(z) : out[i] != token)) {
                std::fprintf(stderr, "%s M%u [%u]: %08x vs %08x\n", name, m, i, ref[i], out[i]);
                std::exit(1);
            }
        }
        std::printf("%s M%u exact baseline %.2f us ULTRA_V2 %.2f us %.2fx\n", name, m, us[0], us[1], us[0]/us[1]);
    };
    unsigned state = 17;
    auto rng = [&] { state = state*1664525u+1013904223u; return state; };
    auto weights = [&](unsigned n) {
        std::vector<unsigned> codes(n/8);
        std::vector<uint16_t> scales(n/32);
        for (auto& c : codes) c = rng();
        for (auto& s : scales) s = 0x2000+(rng()>>21);
        w.upload(codes); w.upload(scales, n/2);
    };
    std::vector<float> raw(5*groups*dg), scale(5*512);
    for (auto& u : raw) u = (int(rng()>>8)-8388608)*1.e-7f;
    for (auto& s : scale) s = float(1+(rng()>>24))/32768;
    x.upload(raw); xs.upload(scale);
    weights(groups*rank*dg);
    for (unsigned m : {5u, 3u}) {
        VjDsparkWoa a{};
        a.queries = m; a.dg = dg; a.rows = rank; a.weights = w.va();
        auto p = a, b = a;
        for (unsigned t = 0; t < m; ++t) {
            a.x[t] = p.x[t] = x.va()+t*groups*dg*4;
            p.y[t] = b.x[t] = scratch.va()+t*groups*dg/32*40;
            a.y[t] = b.y[t] = y.va()+t*groups*rank*4;
        }
        compare("woa_w4", m, m*groups*rank, {{woa,"vj_dspark_woa_w4",a,rank/4,groups}},
                {{ultra,"vj_dspark_woa_prep_v2",p,m*dg/256,groups}, {ultra,"vj_dspark_woa_w4_v2",b,rank/4,groups}});
    }
    for (unsigned n : {32768u,5120u}) {
        const unsigned cols = n == 5120 ? 8192 : 1280;
        weights(n*cols);
        for (unsigned m : {5u,3u}) {
            ds::DenseArgs a{};
            a.w = w.va(); a.ws = w.va()+n*cols/2; a.rows = n; a.cols = cols; a.m = m; a.format = ds::W4A4;
            for (unsigned t = 0; t < m; ++t) a.row[t] = {x.va()+4096*t,xs.va()+2048*t,y.va()+n*4*t};
            compare(n == 5120 ? "tile_w4a4_ob" : "tile_w4a4_qb",m,n*m,{{straight,"vj_dspark_tile_w4a4",a,n/8}},
                    {{ultra,"vj_dspark_tile_w4a4_v2",a,n/8}});
        }
    }
    std::vector<float> mat(rows*k);
    Buffer compact(rows*k*2);
    for (bool bf : {true,false}) {
        for (auto& z : mat) z = (int(rng()>>28)-8)*(bf ? 0.125f : 1025.f/32768.f);
        w.upload(mat);
        std::vector<uint8_t> bytes(mat.size()*4);
        std::memcpy(bytes.data(),mat.data(),bytes.size());
        auto fmt = v2::pack_markov(bytes);
        if (fmt != (bf ? ds::BF16 : v2::kQ8Exact)) return 3;
        compact.upload(bytes);
        ds::F32Args a{};
        a.w = w.va(); a.x = x.va(); a.y = y.va(); a.rows = rows; a.cols = k; a.format = ds::Wave64; a.gemv_groups = rows/4;
        auto b = a; b.w = compact.va(); b.format = fmt;
        compare(bf ? "markov_bias_bf16" : "markov_bias_q8",1,rows,{{straight,"vj_dspark_f32",a,rows/4}},
                {{ultra,"vj_dspark_markov_v2",b,rows/4}});
    }
    std::vector<unsigned> map(rows);
    for (unsigned i = 0; i < rows; ++i) map[i] = 3*(rows-i);
    std::vector<float> bias(rows,0.f);
    raw[17] = raw[rows-1] = 100.f;
    x.upload(raw); w.upload(bias); compact.upload(map);
    vjds41spec::HeadArgs h{};
    h.x = x.va(); h.w = w.va(); h.ws = compact.va(); h.rows = rows; h.tp_n = 1; h.out_next = y.va(); h.part = scratch.va();
    compare("argmax_local",1,1,{{head,"vj_dspark_argmax",h,1}},
            {{ultra,"vj_dspark_argpart_v2",h,v2::kParts},{ultra,"vj_dspark_argmax_v2",h,1}},map.back());
    HIP(hipEventDestroy(start)); HIP(hipEventDestroy(stop));
    for (auto mod : {woa,straight,head,ultra}) HIP(hipModuleUnload(mod));
}
