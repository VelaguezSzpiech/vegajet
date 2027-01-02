// SPDX-License-Identifier: AGPL-3.0-only
// vj_hy41_lin_in4 (q_a, kv_a, index_k and what q_a leaves for lin_qk; same arguments, same bits) with 4 * VJ_LIN_S waves a group instead of 4.
// There are only 25 to 27 tiles a launch, so more than half of the card is idle, and a wave there goes down 12 records with two in flight: 12.7 us for 5.4 us
// of bytes (simulated). Here VJ_LIN_S waves share those 12 records. The sum over 12 records is a chain of multiply-adds, so a later wave keeps its products
// and scales in registers and adds them behind the sum of the wave before it: same operations, same order. Nobody waits outside the group.
// Compile with -ffp-contract=off.
#ifndef VJ_LIN_S
#define VJ_LIN_S 2u          // 2: 9.3 us, 3: 9.6, 4: 9.5 (window layers, simulated)
#endif
#ifndef VJ_LIN_FLY
#define VJ_LIN_FLY 2u        // records in flight a wave; 3 is slower: 9.8 us
#endif
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 52
#endif
#ifndef VJ_HY_NAME
#define VJ_HY_NAME vj_hy41_lin_in4_w8
#endif
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_lin.hpp"
#ifndef HY41_EMU
#include "ops/kernels/vj_ds41_lane_dpp.hiph"
#endif
#define UN _Pragma("unroll")
using namespace vegajet::hy41;
using simd::gp;
namespace {
constexpr uint32_t kChains = 4u, kLinN = 12u / VJ_LIN_S, kFly = VJ_LIN_FLY < kLinN ? VJ_LIN_FLY : kLinN;
static_assert(kLinN * VJ_LIN_S == 12u);
struct Sums { float d[2u * kLinN]; uint32_t s[kLinN]; };             // products of the half records and their two scales
// q8s::record without the scales: both half sums stay
template <class F> __device__ __forceinline__ void half_sums(const q8s::Rec& r, q8s::X32& x, q8s::C<float> xp, bool more_x, float& d0, float& d1, F next) {
    const uint4 q0 = r.q[0], q1 = r.q[1], q2 = r.q[2], q3 = r.q[3];
    float d = q8s::dot16(q0, x.a, 0.f);
    __builtin_amdgcn_sched_barrier(0);
    const q8s::X32 y = q8s::load_x32(xp + 32);
    next(0u);
    __builtin_amdgcn_sched_barrier(0);
    d0 = q8s::dot16(q1, x.b, d);
    __builtin_amdgcn_sched_barrier(0);
    next(1u);
    __builtin_amdgcn_sched_barrier(0);
    d = q8s::dot16(q2, y.a, 0.f);
    __builtin_amdgcn_sched_barrier(0);
    x = q8s::load_x32(more_x ? xp + 64 : xp);
    next(2u);
    __builtin_amdgcn_sched_barrier(0);
    d1 = q8s::dot16(q3, y.b, d);
    __builtin_amdgcn_sched_barrier(0);
    next(3u);
    next(4u);
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ Sums sums_of(uint64_t w, uint64_t x) {
    const auto xp = q8s::cp(x);
    q8s::X32 xs = q8s::load_x32(xp);
    __builtin_amdgcn_sched_barrier(0);
    q8s::Rec r[kFly];
    UN for (uint32_t i = 0; i < kFly; ++i) r[i] = q8s::load_rec(w + i * kQ8sRec);
    __builtin_amdgcn_sched_barrier(0);
    Sums o;
    UN for (uint32_t i = 0; i < kLinN; ++i) {
        o.s[i] = r[i % kFly].s;
        half_sums(r[i % kFly], xs, xp + 64u * i, i + 1u < kLinN, o.d[2u * i], o.d[2u * i + 1u], [&](uint32_t p) { if (i + kFly < kLinN) q8s::refill(r[i % kFly], w + (i + kFly) * kQ8sRec, p); });
    }
    return o;
}
// flip and wsum of vj_hy41_beside.hip, the same order of additions
#ifdef HY41_EMU
template <unsigned X> inline float flip(float v) { return __shfl_xor(v, X, 64); }
#else
template <unsigned X> __device__ __forceinline__ float flip(float v) { return vjlane::xr<X>(v); }
#endif
__device__ __forceinline__ float wave_sum(float v) { v += flip<1>(v); v += flip<2>(v); v += flip<4>(v); v += flip<8>(v); v += flip<16>(v); return v + flip<32>(v); }
}  // namespace
extern "C" __global__ __launch_bounds__(kChains * VJ_LIN_S * 64, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR))) void VJ_HY_NAME(LinInKA k) {
#pragma clang fp contract(off)
    __shared__ float part[kChains * 64u];
    const Q8sInKA& a = k.in;
    const uint32_t g = q8s::uniform(blockIdx.x);
    const uint32_t seg = (g >= a.wg_end[0] ? 1u : 0u) + (g >= a.wg_end[1] ? 1u : 0u) + (g >= a.wg_end[2] ? 1u : 0u);
    if (seg >= a.nseg || g >= a.wg_end[seg]) return;
    const uint32_t t = g - (seg == 0u ? 0u : a.wg_end[seg - 1u]);
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), chain = wave / VJ_LIN_S, turn = wave % VJ_LIN_S, first = wave * kLinN;
    const Sums z = sums_of(a.w[seg] + (uint64_t(t) * 48u + first) * kQ8sRec, a.x + uint64_t(first * 64u) * 4u);
    UN for (uint32_t s = 0; s < VJ_LIN_S; ++s) {
        if (turn == s) {
            float v = s == 0u ? 0.f : part[chain * 64u + lane];
            UN for (uint32_t i = 0; i < kLinN; ++i) v = q8s::scaled(z.d[2u * i], z.s[i], 0u, v), v = q8s::scaled(z.d[2u * i + 1u], z.s[i], 1u, v);
            part[chain * 64u + lane] = v;
        }
        __syncthreads();
    }
    if (wave != 0u) return;
    float s = part[lane];
    UN for (uint32_t j = 1u; j < kChains; ++j) s += part[j * 64u + lane];
    gp<float>(a.y[seg])[t * 64u + lane] = s;
    if (seg != 0u) return;
    gp<float>(k.qd)[t * 64u + lane] = s * gp<const float>(k.d)[t * 64u + lane];
    const float ss = wave_sum(s * s);
    if (lane == 0u) gp<float>(k.qd)[kQRank + t] = ss;
}
