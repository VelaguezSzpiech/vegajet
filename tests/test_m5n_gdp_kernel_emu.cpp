// SPDX-License-Identifier: AGPL-3.0-only
// Runs the GDP device source (ops/kernels/vj_m5n_gdp.hip) on the CPU: every workgroup is 256 ucontext
// fibers, __syncthreads and __shfl_xor are rendezvous points. Catches indexing, ordering and ABI errors
// against core/m5n_gdp_reference.hpp without a GPU. It does not prove anything about the compiled code.
#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#define VJ_M5N_GDP_CPU_EMU 1
#define __restrict__
#define VJ_GDP_DEV inline
#define VJ_GDP_KERNEL static
#define VJ_GDP_SHARED static

namespace emu {
struct Idx { uint32_t x, y, z; };
constexpr uint32_t kThreads = 256;
Idx g_block, g_thread;
ucontext_t g_sched, g_ctx[kThreads];
uint32_t g_cur;
uint64_t g_barrier[kThreads], g_shfl[kThreads];
float g_slot[2][kThreads];
bool g_done[kThreads];
std::function<void()> g_body;

void yield() { swapcontext(&g_ctx[g_cur], &g_sched); }
void rendezvous(uint64_t* count, uint32_t first, uint32_t n) {
    const uint64_t mine = ++count[g_cur];
    for (;;) {
        bool all = true;
        for (uint32_t i = first; i < first + n; ++i) all &= count[i] >= mine;
        if (all) return;
        yield();
    }
}
void entry() {
    g_body();
    g_done[g_cur] = true;
    swapcontext(&g_ctx[g_cur], &g_sched);
}
void run_group(const std::function<void()>& body) {
    static std::vector<char> stacks(size_t(kThreads) * 65536);
    g_body = body;
    for (uint32_t i = 0; i < kThreads; ++i) {
        getcontext(&g_ctx[i]);
        g_ctx[i].uc_stack.ss_sp = &stacks[size_t(i) * 65536];
        g_ctx[i].uc_stack.ss_size = 65536;
        g_ctx[i].uc_link = &g_sched;
        makecontext(&g_ctx[i], entry, 0);
        g_done[i] = false;
        g_barrier[i] = g_shfl[i] = 0;
    }
    for (bool left = true; left;) {
        left = false;
        for (uint32_t i = 0; i < kThreads; ++i) {
            if (g_done[i]) continue;
            left = true;
            g_cur = i;
            g_thread = {i, 0, 0};
            swapcontext(&g_sched, &g_ctx[i]);
        }
    }
}
}  // namespace emu

#define threadIdx emu::g_thread
#define blockIdx emu::g_block
struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline void __syncthreads() { emu::rendezvous(emu::g_barrier, 0, emu::kThreads); }
inline float __shfl_xor(float v, int mask, int) {
    const uint32_t me = emu::g_cur, wave = me & ~63u;
    const uint32_t phase = emu::g_shfl[me] & 1u;
    emu::g_slot[phase][me] = v;
    emu::rendezvous(emu::g_shfl, wave, 64);
    return emu::g_slot[phase][me ^ uint32_t(mask)];
}
inline float fmaf(float a, float b, float c, int) = delete;
inline float __expf(float v) { return std::exp(v); }
inline float rsqrtf(float v) { return 1.0f / std::sqrt(v); }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

#include "ops/kernels/vj_m5n_gdp.hip"
#include "tests/m5n_gdp_fixture.hpp"

using namespace m5n_fixture;
using vegajet::m5n::GdpKA;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static void launch(void (*kernel)(GdpKA), const GdpKA& a, uint32_t gx, uint32_t gy) {
    for (uint32_t y = 0; y < gy; ++y)
        for (uint32_t x = 0; x < gx; ++x) {
            emu::g_block = {x, y, 0};
            emu::run_group([&] { kernel(a); });
        }
}

static float max_rel(const float* got, const float* want, size_t n) {
    float worst = 0.0f, scale = 0.0f;
    for (size_t i = 0; i < n; ++i) scale = std::max(scale, std::fabs(want[i]));
    for (size_t i = 0; i < n; ++i) {
        CHECK(std::isfinite(got[i]));
        worst = std::max(worst, std::fabs(got[i] - want[i]));
    }
    return worst / std::max(scale, 1e-30f);
}

int main() {
    const uint32_t nh = 2, dim = 1024, T = 37;
    Fixture f(nh, dim, T, 3);
    std::vector<float> want(size_t(T) * nh * kV), got(want.size(), NAN);
    GdpState ref(nh);
    gdp_reference(f.w, ref, f.proj.data(), f.proj_stride, f.x.data(), 0, T, want.data());

    // NaN-filled rings: a fresh sequence must not read them.
    std::vector<float> conv(ref.conv_ring.size(), NAN), s(ref.s_ring.size(), NAN);
    std::vector<float> rec(size_t(T) * nh * vegajet::m5n::kGdpRecElems, NAN);
    GdpKA a{};
    auto u64 = [](const void* p) { return reinterpret_cast<uint64_t>(p); };
    a.w_decay = u64(f.w.w_decay.data());
    a.w_decay_d = u64(f.w.w_decay_d.data());
    a.w_beta = u64(f.w.w_beta.data());
    a.w_beta_d = u64(f.w.w_beta_d.data());
    a.dt_bias = u64(f.w.dt_bias.data());
    a.neg_exp_a = u64(f.w.neg_exp_a.data());
    a.conv_w = u64(f.w.conv_w.data());
    a.conv_ring = u64(conv.data());
    a.s_ring = u64(s.data());
    a.o_norm = u64(f.w.o_norm.data());
    a.rec = u64(rec.data());
    a.nh = nh;
    a.dim = dim;
    a.proj_stride = f.proj_stride;
    a.x_stride = dim;
    a.out_stride = nh * kV;
    auto at = [&](uint32_t pos, uint32_t m) {
        a.pos = pos;
        a.m = m;
        a.proj = u64(&f.proj[size_t(pos) * f.proj_stride]);
        a.x = u64(&f.x[size_t(pos) * dim]);
        a.out = u64(&got[size_t(pos) * nh * kV]);
    };

    // chunk of 21 (> one LDS tile), then steps of 1,1,4,5, then another chunk
    at(0, 21);
    launch(vj_m5n_gdp_prep, a, nh, 21);
    launch(vj_m5n_gdp_recur, a, nh, 1);
    launch(vj_m5n_gdp_finish, a, nh, 21);
    uint32_t pos = 21;
    for (uint32_t m : {1u, 1u, 4u, 5u}) {
        at(pos, m);
        launch(vj_m5n_gdp_step, a, nh, 1);
        pos += m;
    }
    at(pos, T - pos);
    launch(vj_m5n_gdp_prep, a, nh, T - pos);
    launch(vj_m5n_gdp_recur, a, nh, 1);
    launch(vj_m5n_gdp_finish, a, nh, T - pos);
    const float e1 = max_rel(got.data(), want.data(), want.size());
    std::printf("chunk+step max rel err %.3g\n", e1);
    CHECK(e1 < 2e-5f);
    const float e2 = max_rel(&s[size_t(T % kRing) * nh * kStateElems], &ref.s_ring[size_t(T % kRing) * nh * kStateElems],
                             size_t(nh) * kStateElems);
    std::printf("final state max rel err %.3g\n", e2);
    CHECK(e2 < 2e-5f);

    // rollback: verify 4 wrong tokens at position 33 after accepting 2 of them, then continue
    at(0, 1);
    for (pos = 0; pos < 24; ++pos) { at(pos, 1); launch(vj_m5n_gdp_step, a, nh, 1); }
    std::vector<float> bad(f.proj.begin() + 24 * f.proj_stride, f.proj.begin() + 28 * f.proj_stride);
    for (size_t i = 2 * f.proj_stride; i < bad.size(); ++i) bad[i] = -bad[i];
    at(24, 4);
    a.proj = u64(bad.data());
    launch(vj_m5n_gdp_step, a, nh, 1);
    at(26, 5);
    launch(vj_m5n_gdp_step, a, nh, 1);
    const float e3 = max_rel(&got[26 * nh * kV], &want[26 * nh * kV], 5 * nh * kV);
    std::printf("rollback max rel err %.3g\n", e3);
    CHECK(e3 < 2e-5f);
    // the same rollback through the chunked path (m <= 5 keeps every intermediate state)
    auto chunk = [&](uint32_t p, uint32_t m) {
        at(p, m);
        launch(vj_m5n_gdp_prep, a, nh, m);
        launch(vj_m5n_gdp_recur, a, nh, 1);
        launch(vj_m5n_gdp_finish, a, nh, m);
    };
    chunk(0, 24);
    at(24, 4);
    a.proj = u64(bad.data());
    launch(vj_m5n_gdp_prep, a, nh, 4);
    launch(vj_m5n_gdp_recur, a, nh, 1);
    launch(vj_m5n_gdp_finish, a, nh, 4);
    std::fill(got.begin(), got.end(), NAN);
    chunk(26, 4);
    chunk(30, 5);
    const float e4 = max_rel(&got[26 * nh * kV], &want[26 * nh * kV], 9 * nh * kV);
    std::printf("chunked verify rollback max rel err %.3g\n", e4);
    CHECK(e4 < 2e-5f);
    // 4-way split step (M = 1, 1, 4, 5, 5...): out lacks the per-head RMSNorm, applied here.
    std::fill(conv.begin(), conv.end(), NAN);
    std::fill(s.begin(), s.end(), NAN);
    std::fill(got.begin(), got.end(), NAN);
    const uint32_t sizes[] = {1u, 1u, 4u, 5u, 5u};
    for (uint32_t i = 0, p = 0; p < T; ++i) {
        const uint32_t m = std::min(sizes[std::min(i, 4u)], T - p);
        at(p, m);
        launch(vj_m5n_gdp_step4, a, nh, 4);
        p += m;
    }
    for (size_t h = 0; h < size_t(T) * nh; ++h) {
        float* row = &got[h * kV];
        float ss = 0.0f;
        for (uint32_t j = 0; j < kV; ++j) ss += row[j] * row[j];
        const float inv = 1.0f / std::sqrt(ss / kV + 1e-5f);
        for (uint32_t j = 0; j < kV; ++j) row[j] *= inv * f.w.o_norm[(h % nh) * kV + j];
    }
    const float e5 = max_rel(got.data(), want.data(), want.size());
    std::printf("split step max rel err %.3g\n", e5);
    CHECK(e5 < 2e-5f);
    CHECK(max_rel(&s[size_t(T % kRing) * nh * kStateElems], &ref.s_ring[size_t(T % kRing) * nh * kStateElems],
                  size_t(nh) * kStateElems) < 2e-5f);
    std::printf("m5n_gdp_kernel_emu: PASS\n");
    return 0;
}
