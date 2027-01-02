// SPDX-License-Identifier: AGPL-3.0-only
// Switch @trips2 (core/hy41_trips_step.hpp), the one that needs vj_hy41_lin.hip. Same arguments, groups, operations and order of operations as the kernel without _t.
//   lin_qk_t   the groups that only make the last quarter of q read no k_b (their repeat was thrown away), all arguments in one trip
// Compile with -ffp-contract=off.
#define VJ_HY_NO_ENTRY
#include "ops/kernels/hy41/vj_hy41_lin.hip"
namespace {
#ifdef HY41_EMU
template <class... T> inline void asked(T...) {}
#else
template <class T> __device__ __forceinline__ void asked1(T v) { asm volatile("" : : "s"(v)); }
template <class... T> __device__ __forceinline__ void asked(T... v) { (asked1(v), ...); }
#endif
__device__ __forceinline__ void lin_last_quarter(const LinQkKA& a, uint32_t h, float* part) {
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    const uint64_t w = a.q_b + ((uint64_t(h) * 4u + 3u) * 16u + wave * 2u) * kQ8sRec;
    const auto xp = q8s::cp(a.qd + uint64_t(wave) * 512u);
    q8s::X32 x = q8s::load_x32(xp);
    __builtin_amdgcn_sched_barrier(0);
    q8s::Rec r0 = q8s::load_rec(w), r1 = q8s::load_rec(w + kQ8sRec);
    float cs[2];
    { const auto c = gp<const float>(a.rope) + (lane & ~1u); cs[0] = c[0], cs[1] = c[1]; }
    __builtin_amdgcn_sched_barrier(0);
    const float s = wave ? 0.f : lin_scale(a.qd);
    __builtin_amdgcn_sched_barrier(0);
    float v = q8s::record(r0, x, xp, true, 0.f, [](uint32_t) {});
    v = q8s::record(r1, x, xp + 64, false, v, [](uint32_t) {});
    part[wave * 64u + lane] = v;
    __syncthreads();
    if (wave != 0u) return;
    float q = part[lane];
    UN for (uint32_t j = 1u; j < 8u; ++j) q += part[j * 64u + lane];
    q *= s;
    const float o = flip<1>(q);
    (gp<float>(a.part) + uint64_t(h) * kLinRow)[3u * kKvRank + lane] = lane & 1u ? q * cs[0] + o * cs[1] : q * cs[0] - o * cs[1];
}
}  // namespace
extern "C" __global__ __launch_bounds__(512, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_hy41_lin_qk_t(LinQkKA in) {
    const LinQkKA a = in;
    asked(a.q_b, a.k_b, a.qd, a.part, a.rope, a.nh);
    __shared__ float part[512];
    const uint32_t g = q8s::uniform(blockIdx.x);
#ifdef VJ_HY41_ROTARY_FIRST
    // Dispatch the shorter rotary tiles first. Keep three uniform tests so
    // LLVM emits scalar branches before each role's workgroup barrier.
    if (g < a.nh) lin_last_quarter(a, g, part);
    __builtin_amdgcn_sched_barrier(0);
    // Unsigned subtraction excludes all rotary tiles, including group 0.
#ifdef VJ_HY41_REVERSE_PRODUCTS
    // Reflect the 3*nh complete tiles only, leaving the cache row last.
    if (g - a.nh < 3u * a.nh) lin_product(a, (4u * a.nh - 1u - g) / 3u, (4u * a.nh - 1u - g) % 3u, part);
#else
    if (g - a.nh < 3u * a.nh) lin_product(a, (g - a.nh) / 3u, (g - a.nh) % 3u, part);
#endif
    __builtin_amdgcn_sched_barrier(0);
    if (g == 4u * a.nh) lin_row(a, part);
#else
    if (g < 3u * a.nh) lin_product(a, g / 3u, g % 3u, part);
    else if (g < 4u * a.nh) lin_last_quarter(a, g - 3u * a.nh, part);
    else if (g == 4u * a.nh) lin_row(a, part);
#endif
}
