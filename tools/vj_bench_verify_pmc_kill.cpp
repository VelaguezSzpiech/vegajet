// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only, under a Card-0 lease. Two seconds of timed kernels;
// initialization, all-image byte comparisons and readback are excluded.
#include "ops/kernels/vj_ds41_verify_pmc.hpp"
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
namespace sp = vjds41split;
namespace v = vjverify;
namespace s = vjsol;
namespace b = vjburst;
using Bytes = std::vector<unsigned char>;
constexpr unsigned D = 5120, K = 768, E = 18, moe_images = 4, hc_images = 20, prep_images = 144;
constexpr unsigned gu_row = D / 32 * 14, sh_row = D / 32 * 18, dn_row = K / 32 * 14, sh_dn = K / 32 * 18;
constexpr unsigned plane = E * K * gu_row, gu_bytes = 2 * (plane + K * sh_row), dn_bytes = E * D * dn_row + D * sh_dn;
constexpr unsigned hc_bytes = 24 * 16 * D, x_bytes = 12 * D * 4, cold = 32u << 20;
static_assert(moe_images * gu_bytes > cold && moe_images * dn_bytes > cold && hc_images * hc_bytes > cold &&
              prep_images * x_bytes > cold);
std::string dir;
std::mt19937 rng(5102);
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}
void check(hipError_t err) {
    if (err != hipSuccess) require(false, hipGetErrorString(err));
}
struct Buffer {
    void* p{};
    size_t size;
    explicit Buffer(size_t n) : size(n) { check(hipMalloc(&p, n)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(hipFree(p)); }
    operator uint64_t() const { return reinterpret_cast<uintptr_t>(p); }
    void fill(int value) { check(hipMemset(p, value, size)); }
    template <class T> void put(const std::vector<T>& x, unsigned off = 0) {
        require(off + x.size() * sizeof(T) <= size, "upload overrun");
        check(hipMemcpy(static_cast<char*>(p) + off, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    void random(float scale) {
        std::vector<float> x(size / 4);
        for (auto& f : x)
            f = (int(rng() >> 16) - 32768) * (scale / 32768.f);
        put(x);
    }
    Bytes read() const {
        Bytes x(size);
        check(hipMemcpy(x.data(), p, size, hipMemcpyDeviceToHost));
        return x;
    }
};
void weights(Buffer& w, unsigned off, unsigned rows, unsigned blocks, bool shared) {
    unsigned stride = blocks * (shared ? 18 : 14) / 4;
    std::vector<unsigned> data(rows * stride);
    for (auto& x : data)
        x = rng();
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned j = 0; j < blocks / 2; ++j)
            data[(r + 1) * stride - blocks / 2 + j] =
                (shared ? 0x24002400u : 0x42002400u) + rng() % 1024 + (rng() % 512 << 16);
    w.put(data, off);
}
struct Module {
    hipModule_t mod{};
    explicit Module(const char* path) { check(hipModuleLoad(&mod, (dir + path).c_str())); }
    ~Module() { check(hipModuleUnload(mod)); }
    hipFunction_t get(const char* name) {
        hipFunction_t f;
        check(hipModuleGetFunction(&f, mod, name));
        return f;
    }
};
template <class T> void launch(hipFunction_t f, unsigned gx, unsigned gy, T a) {
    size_t n = sizeof a;
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &n, HIP_LAUNCH_PARAM_END};
    check(hipModuleLaunchKernel(f, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, extra));
}
void compare(const char* name, unsigned m, unsigned image, const Bytes& ref, const Bytes& got) {
    auto diff = std::mismatch(ref.begin(), ref.end(), got.begin(), got.end());
    if (diff.first == ref.end() && diff.second == got.end()) return;
    std::fprintf(stderr, "%s M=%u image=%u mismatch at byte %zu\n", name, m, image, size_t(diff.first - ref.begin()));
    std::exit(1);
}
void finite(const Bytes& data, size_t count) {
    bool live = false;
    for (size_t j = 0; j < count; ++j) {
        float x;
        std::memcpy(&x, data.data() + j * 4, 4);
        require(std::isfinite(x), "nonfinite or missing output");
        live |= x != 0;
    }
    require(live, "empty output");
}
template <class Run> void bench(const char* name, unsigned m, unsigned images, Run run) {
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    double elapsed[2]{};
    unsigned calls[2]{};
    constexpr double budget = 1000. / 7;
    for (unsigned round = 0; elapsed[0] < budget || elapsed[1] < budget; ++round) {
        for (unsigned side : {0u, 1u}) {
            unsigned arm = side ^ (round & 1);
            if (elapsed[arm] >= budget) continue;
            check(hipEventRecord(start));
            for (unsigned i = 0; i < images; ++i)
                run(arm, i);
            check(hipEventRecord(stop));
            check(hipEventSynchronize(stop));
            float ms;
            check(hipEventElapsedTime(&ms, start, stop));
            require(ms > 0, "empty interval");
            elapsed[arm] += ms;
            calls[arm] += images;
        }
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    double a = elapsed[0] * 1000 / calls[0], b = elapsed[1] * 1000 / calls[1];
    std::printf("%s_m%u parity=exact images=%u baseline=%.2fus pmc=%.2fus speedup=%.3fx\n", name, m, images, a, b,
                a / b);
}
} // namespace

int main(int argc, char** argv) {
    dir = std::string(argc > 1 ? argv[1] : VJ_HSACO_DIR) + "/";
    check(hipSetDevice(0));
    Buffer gw(gu_bytes * moe_images), nw(dn_bytes * moe_images), hw(hc_bytes * hc_images), x(x_bytes * prep_images);
    for (unsigned i = 0; i < moe_images; ++i) {
        weights(gw, i * gu_bytes, 2 * E * K, D / 32, false);
        weights(gw, i * gu_bytes + 2 * plane, 2 * K, D / 32, true);
        weights(nw, i * dn_bytes, E * D, K / 32, false);
        weights(nw, i * dn_bytes + E * D * dn_row, D, K / 32, true);
    }
    Buffer h(12 * D * 16), scale(12), base(96), pre(12 * 16), norm(D * 4), status(4), arrivals(48);
    x.random(1);
    h.random(1);
    hw.random(.01f);
    scale.random(1);
    base.random(.1f);
    pre.random(1);
    norm.random(1);
    status.fill(0);
    arrivals.fill(0);
    auto healthy = [&] {
        require(status.read() == Bytes(4) && arrivals.read() == Bytes(48), "status or arrivals failure");
    };
    for (unsigned m : {4u, 6u, 12u}) {
        const bool wide = m > 6;
        Module gu(wide     ? b::objects[1]
                  : m == 4 ? "vj_ds41_verify_gu_m4_compact.hsaco"
                           : "vj_ds41_verify_gu_m6_compact.hsaco");
        Module down(wide ? b::objects[2] : s::objects[1]), hc(wide ? b::objects[3] : s::objects[2]);
        Module pg(vjpmc::objects[wide     ? 4
                                 : m == 4 ? 0
                                          : 1]),
            pd(vjpmc::objects[wide ? 5 : 2]), ph(vjpmc::objects[wide ? 6 : 3]);
        hipFunction_t prep_fn[] = {gu.get(wide ? b::prep : v::compact::prep(m)), wide ? pg.get(vjpmc::prep) : nullptr};
        hipFunction_t gu_fn[] = {gu.get(wide ? b::gu : v::compact::gu(m, false)), pg.get(vjpmc::gu(m))};
        hipFunction_t dn_fn[] = {down.get(wide ? b::down : s::down), pd.get(vjpmc::down(m))};
        hipFunction_t hc_fn[] = {hc.get(wide ? b::hc : s::hc), ph.get(vjpmc::hc(m))};
        hipFunction_t pre_fn[] = {hc.get(wide ? b::pre : s::pre), ph.get(vjpmc::pre(m))};
        Buffer ids(m * 24), route(m * 24), gs(wide ? 192 * 1024 : sizeof(v::v3::GuScratch));
        Buffer q(m * 7 * K), sc(q.size / 8), sum(sc.size), partial(s::down_bytes(m)),
            scratch(sizeof(sp::ScratchRows<12>));
        Buffer out(m * (96 + D * 4)), bf(m * D * 2), q8(m * D), qs(m * D / 8), q1(m * D / 32 * 36);
        scratch.fill(0);
        std::vector<int> experts(m * 6);
        std::vector<float> prob(m * 6);
        for (unsigned j = 0; j < m * 6; ++j) {
            experts[j] = j % E;
            prob[j] = .5f / (1 + j % 6);
        }
        if (wide) {
            experts[64] = experts[63];
            experts[67] = -1;
            prob[70] = 0;
        }
        ids.put(experts);
        route.put(prob);
        v::v3::GuArgs g{};
        g.scratch = gs;
        auto& a = g.gu;
        a.expert_stride = K * gu_row;
        a.q3_stride = gu_row;
        a.w4_stride = sh_row;
        a.idx = ids;
        a.w = route;
        a.eaq = q;
        a.eas = sc;
        a.easum = sum;
        a.status = status;
        a.M = m;
        a.dim = D;
        a.inter = K;
        a.experts = E;
        a.swiglu_limit = 10;
        a.flags = v::kVerifyGuInputFp32;
        auto setup = [&](unsigned i) {
            a.gate_img = gw + i % moe_images * gu_bytes;
            a.up_img = a.gate_img + plane;
            a.sh_gate_img = a.up_img + plane;
            a.sh_up_img = a.sh_gate_img + K * sh_row;
            a.xq = x + i * x_bytes;
        };
        auto prepare = [&](unsigned arm, unsigned i) {
            setup(i);
            launch(prep_fn[wide ? arm : 0], v::v3::gu_prep_grid(m), 1, g);
        };
        auto project = [&](unsigned arm, unsigned i) {
            setup(i);
            launch(gu_fn[arm], s::workers, 1, g);
        };
        auto reduce = [&](unsigned arm, unsigned i) {
            uint64_t n = nw + i * dn_bytes;
            v::downv3::Args z{n, D * dn_row, n + E * D * dn_row, q, sc, sum, ids, route, status, partial, m, E, 0, 0, 0,
                              0, 0};
            launch(dn_fn[arm], s::workers, 1, z);
        };
        auto mix = [&](unsigned arm, unsigned i, bool before = false, bool extra_outputs = false) {
            sp::CombinedArgs c{{h,
                                hw + i * hc_bytes,
                                scale,
                                base,
                                pre,
                                norm,
                                out,
                                out + m * 16,
                                out + m * 32,
                                out + m * 96,
                                bf,
                                q8,
                                qs,
                                q1,
                                status,
                                scratch,
                                1e-6f,
                                1e-20f,
                                m,
                                1},
                               arrivals};
            // Time the same FP32-only boundary as vj_bench_verify_m12;
            // additionally check BF16, Q8 and Q8_1 during preflight.
            if (!extra_outputs) c.hc.ybf16 = c.hc.yq8 = c.hc.yq8s = c.hc.yq1 = 0;
            const unsigned blocks = arm ? (m <= 6u ? sp::kPmcBlocks : sp::kSuperBlocks) : sp::kMixBlocks;
            launch(before ? pre_fn[arm] : hc_fn[arm], blocks, m <= 6u && arm ? sp::pmc_grid_y(m) : m, c);
        };
        for (unsigned i = 0; i < (wide ? prep_images : moe_images); ++i) {
            // Scratch padding is not written. Initialize it identically;
            // poison public outputs differently to catch missing stores.
            gs.fill(0);
            prepare(0, i);
            auto ref = gs.read();
            gs.fill(0);
            prepare(1, i);
            compare("prep", m, i, ref, gs.read());
        }
        for (unsigned trial = 0; trial <= moe_images; ++trial) {
            unsigned i = trial % moe_images;
            if (trial == moe_images) {
                // Force a singleton in the last slot plus inactive slots,
                // duplicates and one expert owned by every token.
                std::vector<int> sparse(m * 6, -1);
                for (unsigned j = 0; j < m; ++j)
                    sparse[j * 6] = sparse[j * 6 + 1] = 0;
                sparse.back() = 1;
                ids.put(sparse);
            }
            std::vector<Bytes> ref;
            for (unsigned arm : {0u, 1u}) {
                for (auto p : {&q, &sc, &sum, &partial})
                    p->fill(arm ? 0xcd : 0xff);
                prepare(arm, i);
                project(arm, i);
                reduce(arm, i);
                std::vector<Bytes> got{q.read(), sc.read(), sum.read(), partial.read()};
                finite(got[1], sc.size / 4);
                finite(got[3], partial.size / 4);
                if (!arm)
                    ref = std::move(got);
                else
                    for (unsigned j = 0; j < got.size(); ++j)
                        compare(j == 3 ? "down" : "gu", m, i, ref[j], got[j]);
                healthy();
            }
        }
        ids.put(experts);
        for (unsigned i = 0; i < hc_images; ++i)
            for (bool before : {false, true})
                for (bool extra : {false, true}) {
                    std::vector<Bytes> ref;
                    for (unsigned arm : {0u, 1u}) {
                        for (auto p : {&out, &bf, &q8, &qs, &q1})
                            p->fill(arm ? 0xcd : 0xff);
                        mix(arm, i, before, extra);
                        std::vector<Bytes> got{out.read()};
                        if (extra)
                            for (auto p : {&bf, &q8, &qs, &q1})
                                got.push_back(p->read());
                        finite(got[0], out.size / 4);
                        if (!arm)
                            ref = std::move(got);
                        else
                            for (unsigned j = 0; j < got.size(); ++j)
                                compare(before ? "pre" : "hc", m, i, ref[j], got[j]);
                        healthy();
                    }
                }
        if (m == 4) {
            std::puts("M4 parity=exact");
            continue;
        }
        if (wide) bench("gu_prep", m, prep_images, prepare);
        prepare(0, 0); // frozen activation; only weight images rotate in the GU/down trials
        bench("gu", m, moe_images, project);
        bench("down", m, moe_images, reduce);
        bench("hc", m, hc_images, mix);
        healthy();
    }
}
