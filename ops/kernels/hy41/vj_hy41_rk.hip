// SPDX-License-Identifier: AGPL-3.0-only
// k rows in one launch, the small kernels of a pass (core/hy41_rk.hpp): the bodies of vj_hy41_step.hip, vj_hy41_site.hip, vj_hy41_engram.hip and the choice of
// vj_hy41_head_screen.hip, included, not copied. Group (row, g) does what group g of the one-row launch of that row does.
//   -DVJ_RK_STEP, -DVJ_RK_SITE, -DVJ_RK_ENGRAM, -DVJ_RK_HEAD: one module each, because the files share names. Flags as for the one-row objects, or bits differ: -ffp-contract=off only for
// VJ_RK_STEP and VJ_RK_ENGRAM (therock 7.12), without it VJ_RK_SITE and VJ_RK_HEAD (ROCm 6.4.1).
#define VJ_HY_NO_ENTRY
#if defined(VJ_RK_SITE) || defined(VJ_RK_HEAD)
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#elif defined(HY41_EMU)
#include "tests/hy41_emu.hpp"
#else
#include <hip/hip_runtime.h>
#endif
#include "core/hy41_rk.hpp"
struct RkIdx { uint32_t x, y; };
#ifdef HY41_EMU
#define RK_ARGS(T, a) const T& rk_k = a
static inline uint32_t rk_who() { return blockIdx.x; }
static inline RkIdx rk_group() { return {blockIdx.y, 0u}; }
#else
#define RK_ARGS(T, a) const auto& rk_k = *reinterpret_cast<const T*>(__builtin_amdgcn_kernarg_segment_ptr())
static __device__ __forceinline__ uint32_t rk_who() { return blockIdx.x; }
static __device__ __forceinline__ RkIdx rk_group() { return {blockIdx.y, 0u}; }
#endif
#define RK_K(name, threads, KA, body) extern "C" __global__ __launch_bounds__(threads) __attribute__((amdgpu_num_vgpr(64))) void name(vegajet::hy41::RkKA<KA> args) { \
    RK_ARGS(vegajet::hy41::RkKA<KA>, args); body(rk_row(rk_k, rk_who())); }
#define blockIdx rk_group()
#ifdef VJ_RK_STEP
#include "ops/kernels/hy41/vj_hy41_step.hip"
#endif
#ifdef VJ_RK_SITE
#include "ops/kernels/hy41/vj_hy41_site.hip"
#endif
#ifdef VJ_RK_ENGRAM
#include "ops/kernels/hy41/vj_hy41_engram.hip"
#endif
#ifdef VJ_RK_HEAD
#include "ops/kernels/hy41/vj_hy41_head_screen.hip"
#endif
#undef blockIdx
#ifdef VJ_RK_STEP
RK_K(vj_hy41_rk_hc_site, 1024, HcSiteKA, vj_hy41_hc_site)
RK_K(vj_hy41_rk_engram_rows, 256, EngramKA, vj_hy41_engram_rows)
RK_K(vj_hy41_rk_act, 256, ActKA, vj_hy41_act)
RK_K(vj_hy41_rk_begin, 1024, BeginKA, vj_hy41_begin)
RK_K(vj_hy41_rk_argmax, 1024, ArgmaxKA, vj_hy41_argmax)
RK_K(vj_hy41_rk_copy, 256, CopyKA, vj_hy41_copy)
#endif
#ifdef VJ_RK_SITE
// The distances of a site are fixed (site_row_args, checked by the host): computed addresses for a whole SiteKA cost 24 vector registers.
// By value, not RK_ARGS: through the pointer the compiler spills.
extern "C" __global__ __launch_bounds__(kSiteThreads) __attribute__((amdgpu_num_vgpr(64))) void vj_hy41_rk_site(vegajet::hy41::RkKA<SiteKA> args) { vj_hy41_site(args.a); }
#endif
#ifdef VJ_RK_ENGRAM
RK_K(vj_hy41_rk_engram, 1024, EngramKA, vj_hy41_engram_parallel)
#endif
#ifdef VJ_RK_HEAD
RK_K(vj_hy41_rk_pick, 64, HeadArgs, vj_hy41_head_pick)
#include "ops/kernels/hy41/vj_hy41_rows_q8s.hiph"
namespace {
template <class P> __device__ __forceinline__ uint4 four_at(P p) { uint4 c; __builtin_memcpy(&c, p, 16); return c; }
// 64 columns without a scale: d of every row runs on through all records of the wave, as in rec64. Loads as in record() of vj_hy41_rows_q8s.hiph.
template <uint32_t K, uint32_t C, class F>
__device__ __forceinline__ void screen_rec(const Q& rec, Two<K, C>& x, q8s::C<float> xp, bool more, float (&d)[K], F next) {
    constexpr uint32_t N = 64u / C;
    const uint4 q[4] = {rec.q[0], rec.q[1], rec.q[2], rec.q[3]};
    UN for (uint32_t c = 0; c < N; ++c) {
        const uint32_t col = c * C, p = col / 16u;
        auto& cur = x.b[c & 1u];
        settle(cur.r);
        const Buf<K, C> use = cur;
        x.b[(c & 1u) ^ 1u] = ask<K, C, kHeadCols>(c + 1u < N || more ? xp + col + C : xp);
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t i = 0; i < C; i += 4u) {
            const uint32_t w[4] = {q[p].x, q[p].y, q[p].z, q[p].w};
            float a[K][4];
            UN for (uint32_t r = 0; r < K; ++r) UN for (uint32_t j = 0; j < 4u; ++j) a[r][j] = use.r[r][i + j];
            dot4k<true, K>(w[(col + i) % 16u / 4u], a, d);
        }
        __builtin_amdgcn_sched_barrier(0);
        if ((col + C) % 16u == 0u) next(p);
        __builtin_amdgcn_sched_barrier(0);
    }
}
template <uint32_t K> __device__ __forceinline__ void screen_rows(const RkKA<HeadArgs>& k) {
    constexpr uint32_t W = 8u, N = kHeadRecs / W, C = K <= 2u ? 16u : 8u;
    __shared__ float part[W * 64u * K];
    const HeadArgs& a = k.a;
    if (a.abi != kHeadAbi || k.rows != K || k.step[kRkHeadX] != kHeadCols * 4u) return;
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), t = q8s::uniform(blockIdx.x);
    const uint64_t tile = a.q + uint64_t(t) * kHeadTile;
    uint64_t w = tile + wave * (N * kHeadRec);
    q8s::C<float> xp = q8s::cp(a.x + wave * (N * 256u));
    float d[K];
    UN for (uint32_t r = 0; r < K; ++r) d[r] = 0.f;
    Two<K, C> xs;
    xs.b[0] = ask<K, C, kHeadCols>(xp);
    __builtin_amdgcn_sched_barrier(0);
    Q p = rec_at(w);
#pragma nounroll
    for (uint32_t n = N; n > 1u; --n) {
        screen_rec<K, C>(p, xs, xp, true, d, [&](uint32_t s) { p.q[s] = step_at(w + kHeadRec, s); });
        w += kHeadRec;
        xp += 64;
    }
    screen_rec<K, C>(p, xs, xp, false, d, [](uint32_t) {});
    UN for (uint32_t r = 0; r < K; ++r) part[(r * W + wave) * 64u + lane] = d[r];
    __syncthreads();
    if (wave >= K) return;                                                  // wave r ends row r exactly as wave 0 of the one-row screen does
    const uint32_t at = wave * W * 64u + lane;
    const auto se = simd::gp<const float>(tile + kHeadRecs * kHeadRec);
    const float s = se[lane], e = se[64u + lane];
    float v = part[at];
    UN for (uint32_t j = 1u; j < W; ++j) v += part[at + j * 64u];
    const auto x = simd::gp<const float>(a.x + wave * (kHeadCols * 4u));
    float n = 0.f;
#pragma unroll 4
    for (uint32_t j = 0u; j < kHeadCols; j += 256u) {
        const uint4 c = four_at(x + j + lane * 4u);
        const float f[4] = {simd::flt(c.x), simd::flt(c.y), simd::flt(c.z), simd::flt(c.w)};
        n = fmaf(f[0], f[0], n), n = fmaf(f[1], f[1], n), n = fmaf(f[2], f[2], n), n = fmaf(f[3], f[3], n);
    }
    n = sqrtf(sum64(n)) * kHeadNormUp;
    const bool real = e >= 0.f, safe = n >= 1.e-10f && n <= 1.e10f;
    v = safe ? v * s : 0.f;
    n = safe ? n * e : INFINITY;
    simd::gp<float>(a.hi + uint64_t(k.step[kRkHeadHi]) * wave)[t * 64u + lane] = real ? v + n : -INFINITY;
    float lo = real ? v - n : -INFINITY;
    UN for (int i = 1; i < 64; i *= 2) lo = fmaxf(lo, __shfl_xor(lo, i, 64));
    if (lane == 0u) simd::gp<float>(a.thr + uint64_t(k.step[kRkHeadThr]) * wave)[t] = lo;
}
}  // namespace
#define RK_SCREEN(K) extern "C" __global__ __launch_bounds__(512, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_hy41_rk_screen_k##K(RkKA<HeadArgs> args) { \
    RK_ARGS(RkKA<HeadArgs>, args); screen_rows<K>(rk_k); }
RK_SCREEN(2)
RK_SCREEN(3)
RK_SCREEN(4)
#endif
