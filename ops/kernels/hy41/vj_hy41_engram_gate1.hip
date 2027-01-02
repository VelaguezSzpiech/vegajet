// SPDX-License-Identifier: AGPL-3.0-only
// Form @gate1 on top of @trips (core/hy41_trips_step.hpp): vj_hy41_engram_parallel_t with each of the four gates worked out once instead of in all
// 1024 lanes. Same arguments, group, operations and order of operations, so the same bits. Compile with -ffp-contract=off.
#ifndef VJ_TRIPS_ROWS                       // included by vj_hy41_rkt.hip behind vj_hy41_trips.hip, which has the same helpers
#define TRIPS_K(threads, vgpr) extern "C" __global__ __launch_bounds__(threads, 1) __attribute__((amdgpu_num_vgpr(vgpr))) void
#define VJ_HY_NO_ENTRY
#include "ops/kernels/hy41/vj_hy41_lin.hip"
#include "ops/kernels/hy41/vj_hy41_q8s_attn_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
namespace {
#ifdef HY41_EMU
template <class... T> inline void asked(T...) {}
#else
// The values lie in registers here: every load that makes them has been sent before.
template <class T> __device__ __forceinline__ void asked1(T v) { asm volatile("" : : "s"(v)); }
template <class... T> __device__ __forceinline__ void asked(T... v) { (asked1(v), ...); }
#endif
__device__ __forceinline__ float lane_load(uint64_t base) {      // base in scalar registers, one load of the whole wave
    float v;
    __builtin_memcpy(&v, gp<const uint8_t>(base) + ((threadIdx.x & 63u) << 2), 4);
    return v;
}
}  // namespace
#endif
TRIPS_K(1024, 64) vj_hy41_engram_parallel_g(EngramKA in) {
    const EngramKA a = in;
    asked(a.kv, a.kv_b, a.gate, a.scale, a.gamma, a.streams);
    __shared__ float part[16][13], total[13], gate[4], norm;
    const uint32_t t = threadIdx.x, w = q8s::uniform(t >> 6);
    const uint64_t own = uint64_t(w) * 256u;
    const auto at = [&](uint64_t base, uint32_t c, uint32_t i) { return lane_load(base + own + uint64_t(c * kDim + i * 1024u) * 4u); };
    float k[5][3], b[5][3], x[4][3], gw[4][3];
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) k[c][i] = at(a.kv, c, i);
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) b[c][i] = at(a.kv_b, c, i);
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) x[c][i] = at(a.streams, c, i);
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) gw[c][i] = at(a.gate, c, i);
    __builtin_amdgcn_sched_barrier(0);
    UN for (uint32_t c = 0; c < 4u; ++c) {
        float sk = 0, sx = 0, dot = 0;
        UN for (uint32_t i = 0; i < 3u; ++i) {
            const float q = k[c][i] + b[c][i], v = x[c][i];
            sk += q * q; sx += v * v; dot += v * q * gw[c][i];
        }
        sk = wsum(sk); sx = wsum(sx); dot = wsum(dot);
        if (!(t & 63u)) part[w][3u * c] = sk, part[w][3u * c + 1u] = sx, part[w][3u * c + 2u] = dot;
    }
    __builtin_amdgcn_sched_barrier(0);
    float gm[3], sc[4][3], val[3], sv = 0;
    UN for (uint32_t i = 0; i < 3u; ++i) k[4][i] = at(a.kv, 4u, i), b[4][i] = at(a.kv_b, 4u, i);
    UN for (uint32_t i = 0; i < 3u; ++i) gm[i] = at(a.gamma, 0u, i);
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) sc[c][i] = at(a.scale, c, i);
    __builtin_amdgcn_sched_barrier(0);
    UN for (uint32_t i = 0; i < 3u; ++i) val[i] = k[4][i] + b[4][i], sv += val[i] * val[i];
    sv = wsum(sv);
    if (!(t & 63u)) part[w][12] = sv;
    __syncthreads();
    if (w == 0u) {                                            // the gates once, one a lane, instead of all four in every lane of all waves
        float s = 0;
        const uint32_t n = t < 13u ? t : 0u, c = t & 3u;
        UN for (uint32_t i = 0; i < 16u; ++i) s += part[i][n];
        if (t < 13u) total[t] = s;
#ifdef HY41_EMU
        __syncthreads();
#else
        asm volatile("s_waitcnt lgkmcnt(0)" : : : "memory");      // one wave: its reads of group memory come after its writes
#endif
        const float ik = rsqrtf(total[3u * c] / float(kDim) + kEngramEps);
        const float d = total[3u * c + 2u] * ik * rsqrtf(total[3u * c + 1u] / float(kDim) + kEngramEps) * rsqrtf(float(kDim));
        const float r = sqrtf(fmaxf(fabsf(d), 1e-6f)), o = 1.f / (1.f + expf(d < 0.f ? r : -r));
        const float iv = rsqrtf(total[12] / float(kDim) + kEngramEps);
        if (t < 4u) gate[t] = o;
        if (t == 0u) norm = iv;
    }
    __syncthreads();
    const float inv = norm, g[4] = {gate[0], gate[1], gate[2], gate[3]};
    const auto y = gp<float>(a.streams);
    UN for (uint32_t i = 0; i < 3u; ++i) {
        const float s = val[i] * inv * gm[i];
        UN for (uint32_t c = 0; c < 4u; ++c) y[c * kDim + i * 1024u + t] = x[c][i] + s * (g[c] + sc[c][i]);
    }
}
