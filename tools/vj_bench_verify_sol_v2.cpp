// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only, under a Card-0 lease. No model or peer mappings required.
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "ops/kernels/vj_ds41_verify_dense_v4.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include <hip/hip_runtime_api.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
namespace sp = vjds41split;
namespace d = vjdensev4;
namespace dn = vjverify::downv3;
namespace s = vjsol;
constexpr unsigned D = dn::kDim;
std::string dir;
void check(hipError_t err) {
    if (err == hipSuccess) return;
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(err));
    std::exit(2);
}
void require(bool ok, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "SOL benchmark: %s\n", why);
    std::exit(1);
}
struct Buffer {
    void* ptr{};
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n) { check(hipMalloc(&ptr, n)); }
    ~Buffer() { check(hipFree(ptr)); }
    Buffer(const Buffer&) = delete;
    operator uint64_t() const { return reinterpret_cast<uintptr_t>(ptr); }
    void fill(int v) { check(hipMemset(ptr, v, bytes)); }
    template <class T> void put(const std::vector<T>& src) {
        require(sizeof(T) * src.size() <= bytes, "upload overrun");
        check(hipMemcpy(ptr, src.data(), sizeof(T) * src.size(), hipMemcpyHostToDevice));
    }
    std::vector<unsigned char> read(size_t n) const {
        require(n <= bytes, "download overrun");
        std::vector<unsigned char> dst(n);
        check(hipMemcpy(dst.data(), ptr, n, hipMemcpyDeviceToHost));
        return dst;
    }
    void zero_check(size_t n) const {
        for (auto v : read(n))
            require(!v, "sticky status or arrival counter did not reset");
    }
};
struct Module {
    hipModule_t mod{};
    explicit Module(const char* object) { check(hipModuleLoad(&mod, (dir + object).c_str())); }
    ~Module() { check(hipModuleUnload(mod)); }
    hipFunction_t get(const char* name) {
        hipFunction_t fn;
        check(hipModuleGetFunction(&fn, mod, name));
        return fn;
    }
};
template <class T> void launch(hipFunction_t fn, unsigned blocks, unsigned y, unsigned threads, T& args) {
    size_t n = sizeof(T);
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &n, HIP_LAUNCH_PARAM_END};
    check(hipModuleLaunchKernel(fn, blocks, y, 1, threads, 1, 1, 0, nullptr, nullptr, extra));
}
unsigned random_word() {
    static unsigned state = 441;
    state = state * 1664525u + 1013904223u;
    return state;
}
void floats(Buffer& b, float scale) {
    std::vector<float> x(b.bytes / 4);
    for (auto& f : x)
        f = float(int(random_word() >> 16) - 32768) * scale / 32768;
    b.put(x);
}
// Alternate short full rotations. The ~2s budget is aggregate event time
// (two widths x six cases x two arms), not setup or parity I/O.
constexpr float budget_ms = 2000.f / (2 * 6 * 2);
template <class Run, class Verify>
void compare(const char* name, unsigned m, unsigned images, size_t bytes, Buffer& out, size_t len, Run run,
             Verify verify) {
    require(images >= 4 && images * bytes > (32u << 20), "rotation fits in 32 MiB");
    for (unsigned i = 0; i < images; ++i) {
        std::vector<unsigned char> ref;
        for (int v = 0; v < 2; ++v) {
            out.fill(v ? 0xcd : 0xff);
            run(v, i);
            auto got = out.read(len);
            verify();
            if (!v) {
                bool nonzero = false;
                for (unsigned j = 0; j < len / 4 && j < m * 4; ++j) {
                    float val;
                    std::memcpy(&val, got.data() + 4 * j, 4);
                    require(std::isfinite(val), "nonfinite baseline");
                    nonzero |= val != 0;
                }
                require(nonzero, "empty baseline");
                ref = std::move(got);
            } else if (ref != got) {
                size_t j = 0;
                while (ref[j] == got[j])
                    ++j;
                std::fprintf(stderr, "%s M=%u image=%u mismatch at byte %zu: %02x vs %02x\n", name, m, i, j, ref[j],
                             got[j]);
                std::exit(1);
            }
        }
    }
    if (m != 4 && m != 6) return;
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    float elapsed[2]{};
    unsigned calls[2]{};
    for (unsigned round = 0; elapsed[0] < budget_ms || elapsed[1] < budget_ms; ++round) {
        for (unsigned arm = 0; arm < 2; ++arm) {
            unsigned v = arm ^ (round & 1);
            if (elapsed[v] >= budget_ms) continue;
            check(hipEventRecord(start));
            for (unsigned i = 0; i < images * 4; ++i)
                run(v, i % images);
            check(hipEventRecord(stop));
            check(hipEventSynchronize(stop));
            float ms;
            check(hipEventElapsedTime(&ms, start, stop));
            require(ms > 0, "empty event interval");
            elapsed[v] += ms;
            calls[v] += 4 * images;
        }
    }
    verify();
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    double old = 1000. * elapsed[0] / calls[0], sol = 1000. * elapsed[1] / calls[1];
    std::printf(
        "%s M=%u images=%u parity=exact baseline=%.3fus SOL=%.3fus speedup=%.3fx logical_weights=%.1f/%.1f GB/s\n",
        name, m, images, old, sol, old / sol, bytes / (1000 * old), bytes / (1000 * sol));
}
void dense(unsigned fmt, bool prep = false) {
    const bool four = fmt == d::kW4A4;
    const unsigned n = prep ? 5120 : four ? 10240 : 1280, second = four ? 0 : 576;
    const unsigned k = prep ? 2816 : four ? 1280 : 5120, rows = n + second;
    unsigned width = fmt == d::kQ8 ? k : k / 2, codes = rows * width, scales = rows * k / 16, images = 8;
    Buffer w(images * codes), ws(images * scales), x(6 * k * 4), xs(6 * k / 4), out(6 * rows * 4), tmp(s::quant_bytes);
    std::vector<unsigned> words(w.bytes / 4);
    for (auto& i : words)
        i = random_word();
    w.put(words);
    std::vector<uint16_t> half(ws.bytes / 2);
    for (auto& i : half)
        i = 0x2000 + (random_word() >> 20);
    ws.put(half);
    if (prep)
        floats(x, 1);
    else {
        words.resize(x.bytes / 4);
        x.put(words);
        floats(xs, 0.01f);
    }
    Module baseline(d::kObject), sol(s::objects[0]);
    auto quant = sol.get(s::prep);
    for (unsigned m = 2; m <= 6; ++m) {
        auto old = baseline.get(four ? d::symbol(m, fmt) : d::dual_symbol(m));
        auto next = sol.get(s::dense[m > 4][fmt]);
        auto run = [&](bool v, unsigned i) {
            d::Args a{w + i * codes,
                      ws + i * scales,
                      x,
                      prep ? 0 : uint64_t(xs),
                      out,
                      n,
                      k,
                      fmt,
                      unsigned(prep),
                      m,
                      prep ? 4 * k : four ? k / 2 : k,
                      prep ? 0u : four ? k / 4 : k / 8,
                      rows * 4};
            auto du = s::single(a);
            if (!four) {
                du.w_b = a.w + n * width;
                du.ws_b = a.ws + n * k / 16;
                du.y_b = a.y + n * 4;
                du.rows_b = second;
                du.y_b_tok_bytes = rows * 4;
            }
            if (v) {
                if (prep) {
                    auto q = s::prepare(du, tmp);
                    const auto g = s::quant_grid(q);
                    launch(quant, g.x, g.y, s::quant_threads, q);
                }
                launch(next, s::grid(du), 1, s::threads, du);
            } else if (four)
                launch(old, d::grid(n), 1, d::threads(n), a);
            else
                launch(old, d::dual_grid(n, second), 1, d::threads(rows), du);
        };
        compare(prep            ? "dense_v5 W4A4+prep"
                : four          ? "dense_v5 W4A4 prequant"
                : fmt == d::kQ8 ? "dense_v5 dual Q8"
                                : "dense_v5 dual W4A8",
                m, images, codes + scales, out, m * rows * 4, run, [] {});
    }
}
void down() {
    constexpr unsigned E = 20, Q3 = 336, W4 = 432, images = 4, plane = E * D * Q3, bytes = plane + D * W4,
                       blocks = 6 * 7 * 24;
    Buffer weights(bytes * images), x(blocks * 32), sc(blocks * 4), sm(blocks * 4), idx(36 * 4), route(36 * 4),
        out(s::down_bytes(6)), status(4);
    std::vector<unsigned> data(weights.bytes / 4);
    for (auto& i : data)
        i = random_word();
    for (unsigned i = 0; i < images; ++i) {
        auto base = data.data() + i * (bytes / 4);
        for (unsigned r = 0; r < E * D; ++r)
            for (unsigned b = 0; b < 12; ++b)
                base[(r * Q3 + 288) / 4 + b] = 0x42002400 + (random_word() >> 23);
        for (unsigned r = 0; r < D; ++r)
            for (unsigned b = 0; b < 12; ++b)
                base[(plane + r * W4 + 384) / 4 + b] = 0x26002400 + (random_word() >> 23);
    }
    weights.put(data);
    std::vector<int8_t> codes(x.bytes);
    std::vector<int> sums(blocks), ids(36);
    std::vector<float> rw(36);
    for (unsigned i = 0; i < x.bytes; ++i) {
        codes[i] = int8_t(random_word() >> 24);
        sums[i / 32] += codes[i];
    }
    for (unsigned i = 0; i < 36; ++i) {
        ids[i] = i % E;
        rw[i] = 0.5f / (i % 6 + 1);
    }
    ids[21] = ids[20];
    ids[22] = -1;
    rw[23] = 0;
    x.put(codes);
    sm.put(sums);
    floats(sc, 0.02f);
    idx.put(ids);
    route.put(rw);
    status.fill(0);
    Module sol(s::objects[1]);
    auto next = sol.get(s::down), combine = sol.get(s::combine);
    for (unsigned m = 2; m <= 6; ++m) {
        Module baseline(dn::kObjects[m > 4]);
        auto old = baseline.get(m > 4 ? dn::kM6Symbol : dn::kM4Symbol);
        auto run = [&](bool v, unsigned i) {
            dn::Args a{weights + i * bytes,
                       D * Q3,
                       weights + i * bytes + plane,
                       x,
                       sc,
                       sm,
                       idx,
                       route,
                       status,
                       out,
                       m,
                       E,
                       0,
                       2,
                       0,
                       0,
                       0};
            if (!v)
                launch(old, dn::kGrid, 1, dn::kThreads, a);
            else {
                launch(next, s::workers, 1, dn::kThreads, a);
                launch(combine, s::combine_grid(a.M), 1, s::combine_threads, a);
            }
        };
        compare("down_v5 + combine", m, images, bytes, out, dn::partial_bytes(m), run, [&] { status.zero_check(4); });
    }
}
void hc() {
    constexpr unsigned images = 20, bytes = 24 * D * 16;
    Buffer w(images * bytes), h(6 * D * 16), scale(12), base(96), pre(6 * 16), norm(D * 4),
        scratch(sizeof(sp::Scratch)), status(4), arrivals(24), out(6 * (96 + D * 7 + D / 8 + D / 32 * 36));
    floats(w, 0.01f);
    floats(h, 1);
    floats(scale, 1);
    floats(base, 0.1f);
    floats(pre, 1);
    floats(norm, 1);
    scratch.fill(0);
    status.fill(0);
    arrivals.fill(0);
    Module mix(sp::kObjects[1]), collapse(sp::kObjects[2]), sol(s::objects[2]);
    auto a = mix.get(sp::kMixKernel), b = collapse.get(sp::kCollapseKernel), next = sol.get(s::hc);
    for (unsigned m = 2; m <= 6; ++m) {
        uint64_t p = out;
        auto take = [&](unsigned size) {
            uint64_t start = p;
            p += m * size;
            return start;
        };
        sp::HcArgs args{h,        w,        scale,       base,        pre,     norm,        take(16),
                        take(16), take(64), take(D * 4), take(D * 2), take(D), take(D / 8), take(D / 32 * 36),
                        status,   scratch,  1e-6f,       1e-20f,      m,       15};
        auto run = [&](bool v, unsigned i) {
            args.hc_fn = w + i * bytes;
            args.norm_w = i % 2 ? uint64_t(norm) : 0;
            if (v) {
                sp::CombinedArgs q{args, arrivals};
                launch(next, sp::kMixBlocks, args.M, sp::kHcThreads, q);
            } else {
                launch(a, sp::kMixBlocks, args.M, sp::kHcThreads, args);
                launch(b, sp::kOutBlocks, args.M, sp::kHcThreads, args);
            }
        };
        compare("hc_collapse_v2", m, images, bytes, out, p - out, run, [&] {
            status.zero_check(4);
            arrivals.zero_check(m * 4);
        });
    }
}
} // namespace
int main(int argc, char** argv) {
    dir = std::string(argc > 1 ? argv[1] : VJ_HSACO_DIR) + "/";
    check(hipSetDevice(0));
    dense(d::kW4A4, true);
    dense(d::kW4A4);
    dense(d::kQ8);
    dense(d::kW4A8);
    down();
    hc();
    std::puts("All images exact M=2..6");
}
