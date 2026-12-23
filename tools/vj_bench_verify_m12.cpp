// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only, under a Card-0 lease. Two seconds of timed rotations;
// module load, initialization, all-image parity and readback are excluded.
#include "ops/kernels/vj_ds41_verify_m12.hpp"
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace s = vjsol;
namespace v = vjverify;
namespace sp = vjds41split;
namespace b = vjburst;
using Bytes = std::vector<unsigned char>;
constexpr unsigned D = 5120, K = 768, E = 18, N = 10240, C = 1280;
constexpr unsigned images = 20, moe_images = 4, dense_images = 8;
constexpr unsigned gu_row = D / 32 * 14, sh_row = D / 32 * 18, dn_row = K / 32 * 14, sh_dn = K / 32 * 18;
constexpr unsigned plane = E * K * gu_row, gu_bytes = 2 * (plane + K * sh_row);
constexpr unsigned dn_bytes = E * D * dn_row + D * sh_dn, dense_bytes = N * C / 32 * 18, hc_bytes = 24 * 16 * D;
static_assert(dense_images * dense_bytes > (32u << 20) && images * hc_bytes > (32u << 20) &&
              moe_images * dn_bytes > (32u << 20) && moe_images * gu_bytes > (32u << 20));
std::string dir;
std::mt19937 rng(47);
void check(hipError_t e) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
    std::exit(2);
}
void require(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr, "%s\n", msg); std::exit(1); }
}
struct Buffer {
    void* p{};
    size_t n;
    explicit Buffer(size_t bytes) : n(bytes) { check(hipMalloc(&p, bytes)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(hipFree(p)); }
    operator uint64_t() const { return reinterpret_cast<uintptr_t>(p); }
    void fill(int v) { check(hipMemset(p, v, n)); }
    template<class T> void put(const std::vector<T>& x, size_t off = 0) {
        require(off + x.size() * sizeof(T) <= n, "upload overrun");
        check(hipMemcpy(static_cast<char*>(p) + off, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    void random(float scale) {
        std::vector<float> x(n / 4);
        for (auto& f : x) f = (int(rng() >> 16) - 32768) * (scale / 32768.f);
        put(x);
    }
    Bytes read() const {
        Bytes x(n);
        check(hipMemcpy(x.data(), p, n, hipMemcpyDeviceToHost));
        return x;
    }
};
struct Module {
    hipModule_t m{};
    explicit Module(const char* file) { check(hipModuleLoad(&m, (dir + file).c_str())); }
    ~Module() { check(hipModuleUnload(m)); }
    hipFunction_t get(const char* name) {
        hipFunction_t fn;
        check(hipModuleGetFunction(&fn, m, name));
        return fn;
    }
};
template<class T> void launch(hipFunction_t fn, unsigned gx, unsigned gy, unsigned wg, T& args) {
    size_t n = sizeof(T);
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &n, HIP_LAUNCH_PARAM_END};
    check(hipModuleLaunchKernel(fn, gx, gy, 1, wg, 1, 1, 0, nullptr, nullptr, extra));
}
void weights(Buffer& w, unsigned off, unsigned rows, unsigned blocks, bool shared) {
    const unsigned stride = blocks * (shared ? 18 : 14) / 4;
    std::vector<unsigned> data(rows * stride);
    for (auto& x : data) x = rng();
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned j = 0; j < blocks / 2; ++j)
            data[(r + 1) * stride - blocks / 2 + j] = (shared ? 0x24002400u : 0x42002400u) + rng() % 1024;
    w.put(data, off);
}
void finite(const Bytes& data, size_t off, size_t count) {
    bool nonzero = false;
    for (size_t j = 0; j < count; ++j) {
        float f;
        std::memcpy(&f, data.data() + off + 4 * j, 4);
        require(std::isfinite(f), "nonfinite or missing output");
        nonzero |= f != 0;
    }
    require(nonzero, "empty output");
}
} // namespace
int main(int argc, char** argv) {
    dir = std::string(argc > 1 ? argv[1] : VJ_HSACO_DIR) + "/";
    check(hipSetDevice(0));
    Module dense(s::objects[0]), gu("vj_ds41_verify_gu_m6_compact.hsaco"), down(s::objects[1]), hc(s::objects[2]);
    Module wide_d(b::objects[0]), wide_g(b::objects[1]), wide_n(b::objects[2]), wide_h(b::objects[3]);
    hipFunction_t dense_fn[] = {dense.get(s::dense[1][0]), wide_d.get(b::dense[0])};
    hipFunction_t prep_fn[] = {gu.get(v::compact::prep(6)), wide_g.get(b::prep)};
    hipFunction_t gu_fn[] = {gu.get(v::compact::gu(6, false)), wide_g.get(b::gu)};
    hipFunction_t down_fn[] = {down.get(s::down), wide_n.get(b::down)}, combine = down.get(s::combine);
    hipFunction_t hc_fn[] = {hc.get(s::hc), wide_h.get(b::hc)};
    Buffer dw(dense_images * dense_bytes), gw(gu_bytes * moe_images), nw(dn_bytes * moe_images), hw(hc_bytes * images);
    for (unsigned i = 0; i < dense_images; ++i) {
        std::vector<unsigned> data(dense_bytes / 4);
        for (unsigned j = 0; j < data.size(); ++j) data[j] = j < N * C / 8 ? rng() : 0x24002400u + rng() % 512;
        dw.put(data, i * dense_bytes);
    }
    for (unsigned i = 0; i < moe_images; ++i) {
        weights(gw, i * gu_bytes, 2 * E * K, D / 32, false);
        weights(gw, i * gu_bytes + 2 * plane, 2 * K, D / 32, true);
        weights(nw, i * dn_bytes, E * D, K / 32, false);
        weights(nw, i * dn_bytes + E * D * dn_row, D, K / 32, true);
    }
    hw.random(.01f);
    Buffer x(12 * C / 2), xs(12 * C / 4), h(12 * 4 * D * 4), scale(12), base(96), pre(12 * 16), norm(D * 4);
    Buffer ids(72 * 4), route(72 * 4), status(4), arrivals(48), scratch(sizeof(sp::ScratchRows<12>));
    Buffer partial(s::down_bytes(12)), gu_scratch(s::down_bytes(12));
    constexpr unsigned codes = 7 * K, meta = codes / 8, hc_stride = 96 + 4 * D;
    Buffer y(12 * N * 4), q(12 * codes), sc(12 * meta), sum(12 * meta), out(12 * hc_stride);
    std::vector<int> experts(72);
    std::vector<float> prob(72);
    for (unsigned i = 0; i < 72; ++i) { experts[i] = i % E; prob[i] = 0.5f / (i % 6 + 1); }
    experts[64] = experts[63]; experts[67] = -1; prob[70] = 0;
    ids.put(experts); route.put(prob);
    x.random(1); xs.random(.01f); h.random(1); scale.random(1); base.random(.1f); pre.random(1); norm.random(1);
    status.fill(0); arrivals.fill(0); scratch.fill(0);
    // Dense runs independently. GU feeds down, whose ordered FP32 result
    // is checked before the separate HC boundary (no BAR0 on Card 0).
    auto run = [&](unsigned wide, unsigned image) {
        const unsigned m = wide ? 12 : 6, i = image % moe_images;
        for (unsigned t = 0; t < 12; t += m) {
            uint64_t w = dw + image % dense_images * dense_bytes;
            auto d = s::single({w, w + N * C / 2, x + t * C / 2, xs + t * C / 4, y + t * N * 4,
                                N, C, 0, 0, m, C / 2, C / 4, N * 4});
            launch(dense_fn[wide], s::grid(d), 1, s::threads, d);
            v::v3::GuArgs g{};
            g.scratch = gu_scratch;
            auto& a = g.gu;
            a.gate_img = gw + i * gu_bytes; a.up_img = a.gate_img + plane;
            a.sh_gate_img = a.up_img + plane; a.sh_up_img = a.sh_gate_img + K * sh_row;
            a.expert_stride = K * gu_row; a.q3_stride = gu_row; a.w4_stride = sh_row;
            a.xq = h + t * D * 4; a.idx = ids + t * 24; a.w = route + t * 24;
            a.eaq = q + t * codes; a.eas = sc + t * meta; a.easum = sum + t * meta;
            a.status = status; a.M = m; a.dim = D; a.inter = K; a.experts = E;
            a.swiglu_limit = 10; a.flags = v::kVerifyGuInputFp32;
            launch(prep_fn[wide], v::v3::gu_prep_grid(m), 1, 256, g);
            launch(gu_fn[wide], s::workers, 1, 256, g);
            uint64_t n = nw + i * dn_bytes;
            v::downv3::Args z{n, D * dn_row, n + E * D * dn_row, a.eaq, a.eas, a.easum, a.idx, a.w,
                              status, partial + s::down_bytes(t), m, E, 0, 0, 0, 0, 0};
            launch(down_fn[wide], s::workers, 1, 256, z);
            launch(combine, s::combine_grid(m), 1, s::combine_threads, z);
            sp::CombinedArgs c{{h + t * D * 16, hw + image * hc_bytes, scale, base, pre + t * 16, norm,
                                out + 16 * t, out + 12 * 16 + 16 * t, out + 12 * 32 + 64 * t,
                                out + 12 * 96 + t * D * 4, 0, 0, 0, 0, status, scratch, 1e-6f, 1e-20f, m, 1}, arrivals};
            launch(hc_fn[wide], sp::kMixBlocks, m, sp::kHcThreads, c);
        }
    };
    auto healthy = [&] { require(status.read() == Bytes(4) && arrivals.read() == Bytes(48), "status or arrival failure"); };
    for (unsigned i = 0; i < images; ++i) {
        std::vector<Bytes> ref;
        for (unsigned wide : {0u, 1u}) {
            for (auto buf : {&y, &q, &sc, &sum, &partial, &out}) buf->fill(wide ? 0xcd : 0xff);
            run(wide, i);
            auto p = partial.read();
            if (!wide) std::memmove(p.data() + 6 * D * 4, p.data() + s::down_bytes(6), 6 * D * 4);
            p.resize(12 * D * 4);
            std::vector<Bytes> got{y.read(), q.read(), sc.read(), sum.read(), p, out.read()};
            healthy();
            finite(got[0], 0, 12 * N); finite(p, 0, 12 * D); finite(got[5], 12 * 96, 12 * D);
            if (!wide) ref = std::move(got);
            else for (unsigned j = 0; j < got.size(); ++j) if (ref[j] != got[j]) {
                auto mismatch = std::mismatch(ref[j].begin(), ref[j].end(), got[j].begin());
                std::fprintf(stderr, "image=%u output=%u byte=%zu differs\n", i, j, size_t(mismatch.first - ref[j].begin()));
                return 1;
            }
        }
    }
    hipEvent_t start, stop;
    check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    double elapsed[2]{};
    unsigned calls[2]{};
    for (unsigned round = 0; elapsed[0] < 1000 || elapsed[1] < 1000; ++round) {
        for (unsigned arm : {0u, 1u}) {
            unsigned wide = arm ^ (round & 1);
            if (elapsed[wide] >= 1000) continue;
            check(hipEventRecord(start));
            for (unsigned i = 0; i < images; ++i) run(wide, i);
            check(hipEventRecord(stop)); check(hipEventSynchronize(stop));
            float ms;
            check(hipEventElapsedTime(&ms, start, stop)); require(ms > 0, "empty interval");
            elapsed[wide] += ms; calls[wide] += images;
        }
    }
    healthy(); check(hipEventDestroy(start)); check(hipEventDestroy(stop));
    const double old = elapsed[0] * 1000 / calls[0], burst = elapsed[1] * 1000 / calls[1];
    std::printf("dense+gu+down+hc U=%u parity=exact 2xM6=%.2fus M12=%.2fus speedup=%.3fx\n", E, old, burst, old / burst);
}
