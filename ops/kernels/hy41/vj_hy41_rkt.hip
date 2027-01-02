// SPDX-License-Identifier: AGPL-3.0-only
// @ktrips: the kernels of @trips and @gate1 for k rows in one launch. The bodies are those of vj_hy41_trips.hip and vj_hy41_engram_gate1.hip, included, not copied.
// Same arguments and grid (x = rows, y = groups of the one-row launch) as the kernels they stand for (vj_hy41_rk_*, vj_hy41_rm_val, vj_hy41_rm_in4): group (row, g)
// does what group g of the one-row launch of that row does. No group waits for another one of this card. Compile with -ffp-contract=off.
#define VJ_HY_NO_ENTRY
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_rk.hpp"
#include "core/hy41_rm.hpp"
struct RktIdx { uint32_t x, y; };
static __device__ __forceinline__ uint32_t rkt_who() { return vegajet::hy41::q8s::uniform(blockIdx.x); }
static __device__ __forceinline__ RktIdx rkt_group() { return {blockIdx.y, 0u}; }
#define blockIdx rkt_group()
#define VJ_TRIPS_ROWS
#define TRIPS_SAME(v) vegajet::hy41::q8s::first_lane(v)      // a scalar decides whether the group leaves
#define TRIPS_K(threads, vgpr) static __device__ __forceinline__ void
#include "ops/kernels/hy41/vj_hy41_trips.hip"
#include "ops/kernels/hy41/vj_hy41_engram_gate1.hip"
#undef blockIdx
#define RKT(name, threads, vgpr, KA, body) extern "C" __global__ __launch_bounds__(threads, 1) __attribute__((amdgpu_num_vgpr(vgpr))) void name(KA args) { \
    const KA k = args; body(rk_row(k, rkt_who())); }
#define RMT(name, threads, vgpr, KA, body) extern "C" __global__ __launch_bounds__(threads, 1) __attribute__((amdgpu_num_vgpr(vgpr))) void name(KA args) { \
    const KA k = args; body(rm_row(k, rkt_who())); }
RKT(vj_hy41_rkt_close, 1024, 64, RkKA<HcSiteKA>, vj_hy41_close_t)
RKT(vj_hy41_rkt_engram, 1024, 64, RkKA<EngramKA>, vj_hy41_engram_parallel_g)
RKT(vj_hy41_rkt_engram_rows, 256, 128, RkKA<EngramKA>, vj_hy41_engram_rows_t)
RKT(vj_hy41_rkt_argmax, 1024, 64, RkKA<ArgmaxKA>, vj_hy41_argmax_t)
RMT(vj_hy41_rmt_val, 256, 48, RmValKA, vj_hy41_q8s_val_t)
// vj_hy41_lin_in4_t written out: an index into the arguments of one row of several would put them on the stack.
extern "C" __global__ __launch_bounds__(256, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_hy41_rmt_in4(RmInKA args) {
    const RmInKA k = args;
    const Q8sInKA& a = k.a.in;
    asked(a.x, k.a.d, k.a.qd, a.nseg, a.w[0], a.w[1], a.w[2], a.y[0], a.y[1], a.y[2], a.wg_end[0], a.wg_end[1], a.wg_end[2]);
    asked(k.x, k.qd, k.y[0], k.y[1], k.y[2]);
    __shared__ float part[256];
    const uint32_t row = rkt_who() * 64u, g = q8s::uniform(blockIdx.y), e0 = a.wg_end[0], e1 = a.wg_end[1], e2 = a.wg_end[2];
    const bool s1 = g >= e0, s2 = g >= e1;
    const uint32_t seg = (s1 ? 1u : 0u) + (s2 ? 1u : 0u);
    if (q8s::uniform(uint32_t(g >= e2) | uint32_t(seg >= a.nseg) | uint32_t(a.nseg > 3u))) return;
    const auto of = [&](auto x, auto y, auto z) { return s2 ? z : s1 ? y : x; };
    const uint64_t w = of(a.w[0], a.w[1], a.w[2]), y = of(a.y[0], a.y[1], a.y[2]) + uint64_t(of(k.y[0], k.y[1], k.y[2])) * row, x = a.x + uint64_t(k.x) * row, qd = k.a.qd + uint64_t(k.qd) * row;
    const uint32_t t = g - of(0u, e0, e1), lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), first = wave * 12u;
    const float d = lane_load(s1 ? a.x : k.a.d + uint64_t(t) * 256u);      // other segments: a repeat, unused
    __builtin_amdgcn_sched_barrier(0);
    part[wave * 64u + lane] = q8s::rows64(w + (uint64_t(t) * 48u + first) * kQ8sRec, x + uint64_t(first * 64u) * 4u, 12u);
    __syncthreads();
    if (wave != 0u) return;
    float s = part[lane];
    UN for (uint32_t j = 1u; j < 4u; ++j) s += part[j * 64u + lane];
    gp<float>(y)[t * 64u + lane] = s;
    if (s1) return;
    gp<float>(qd)[t * 64u + lane] = s * d;
    const float ss = wsum(s * s);
    if (lane == 0u) gp<float>(qd)[kQRank + t] = ss;
}
