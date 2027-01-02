// SPDX-License-Identifier: AGPL-3.0-only
// The three launches of core/hy41_lin.hpp. Compile with -ffp-contract=off.
#define VJ_HY_LIN
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_lin.hpp"
#include "ops/kernels/hy41/vj_hy41_beside.hip"
namespace {
#ifdef HY41_EMU
inline float lin_rsqrt(float x) { return 1.0f / sqrtf(x); }
#else
__device__ __forceinline__ float lin_rsqrt(float x) { return rsqrtf(x); }
#endif
__device__ __forceinline__ uint64_t lin_cell(uint32_t pos, uint32_t d, uint32_t sparse) { return sparse ? sparse_at(pos, d) : uint64_t(pos % kWindowRing) * kKvRow + d; }

struct LinAlone { __device__ __forceinline__ uint64_t x() const { return 0; } __device__ __forceinline__ uint64_t qd() const { return 0; } __device__ __forceinline__ uint64_t y(uint32_t) const { return 0; } };
template <class Row = LinAlone> __device__ __forceinline__ void lin_in(const LinInKA& k, float* part, const Row& row = {}) {      // row: distances of this row (core/hy41_rm.hpp)
    const Q8sInKA& a = k.in;
    const uint32_t g = q8s::uniform(blockIdx.x);
    const uint32_t seg = (g >= a.wg_end[0] ? 1u : 0u) + (g >= a.wg_end[1] ? 1u : 0u) + (g >= a.wg_end[2] ? 1u : 0u);
    if (seg >= a.nseg || g >= a.wg_end[seg]) return;
    const uint32_t t = g - (seg == 0u ? 0u : a.wg_end[seg - 1u]);
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), first = wave * 12u;
    const float v = q8s::rows64(a.w[seg] + (uint64_t(t) * 48u + first) * kQ8sRec, a.x + row.x() + uint64_t(first * 64u) * 4u, 12u);
    part[wave * 64u + lane] = v;
    __syncthreads();
    if (wave != 0u) return;
    float s = part[lane];
    UN for (uint32_t j = 1u; j < 4u; ++j) s += part[j * 64u + lane];
    gp<float>(a.y[seg] + row.y(seg))[t * 64u + lane] = s;
    if (seg != 0u) return;
    gp<float>(k.qd + row.qd())[t * 64u + lane] = s * gp<const float>(k.d)[t * 64u + lane];
    const float ss = wsum(s * s);
    if (lane == 0u) gp<float>(k.qd + row.qd())[kQRank + t] = ss;
}

// s as in vj_hy41_query_norm: the 16 sums added in the same order
__device__ __forceinline__ float lin_scale(uint64_t qd) {
    const q8s::X16 p = q8s::load_x(q8s::cp(qd) + kQRank);
    float s = 0.0f;
    UN for (uint32_t w = 0; w < 16u; ++w) s += p[w];
    return lin_rsqrt(s / float(kQRank) + kRmsEps);
}

__device__ __forceinline__ void lin_product(const LinQkKA& a, uint32_t h, uint32_t t, float* part) {
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    const uint64_t w = a.q_b + ((uint64_t(h) * 4u + t) * 16u + wave * 2u) * kQ8sRec;
    const uint64_t kw = a.k_b + ((uint64_t(h) * 8u + wave) * 3u + (t < 3u ? t : 0u)) * kQ8sRec;
    const auto xp = q8s::cp(a.qd + uint64_t(wave) * 512u);
    q8s::X32 x = q8s::load_x32(xp);
    __builtin_amdgcn_sched_barrier(0);
    q8s::Rec r0 = q8s::load_rec(w), r1 = q8s::load_rec(w + kQ8sRec);
    __builtin_amdgcn_sched_barrier(0);
    const float s = lin_scale(a.qd);              // while the weights are on their way
    __builtin_amdgcn_sched_barrier(0);
    // the 64 columns of k_b come into the registers of the first record while the second one is worked on (t = 3: a repeat, unused)
    float v = q8s::record(r0, x, xp, true, 0.f, [&](uint32_t p) { q8s::refill(r0, kw, p); });
    v = q8s::record(r1, x, xp + 64, false, v, [](uint32_t) {});
    part[wave * 64u + lane] = v;
    __syncthreads();
    if (t == 3u && wave != 0u) return;
    float q = part[lane];
    UN for (uint32_t j = 1u; j < 8u; ++j) q += part[j * 64u + lane];
    q *= s;
    const auto out = gp<float>(a.part) + uint64_t(h) * kLinRow;
    if (t == 3u) {
        const auto cs = gp<const float>(a.rope) + (lane & ~1u);
        const float o = flip<1>(q);
        out[3u * kKvRank + lane] = lane & 1u ? q * cs[0] + o * cs[1] : q * cs[0] - o * cs[1];
        return;
    }
    v = 0.f;
    UN for (uint32_t half = 0; half < 2u; ++half) {
        float d = 0.f;
        UN for (uint32_t p = half * 2u; p < half * 2u + 2u; ++p) {
            const uint32_t b[4] = {r0.q[p].x, r0.q[p].y, r0.q[p].z, r0.q[p].w};
            UN for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t c = p * 16u + i * 4u;
                d = q8s::dot4s(b[i], lane_of(q, c), lane_of(q, c + 1u), lane_of(q, c + 2u), lane_of(q, c + 3u), d);
            }
        }
        v = q8s::scaled(d, r0.s, half, v);
    }
    out[t * kKvRank + wave * 64u + lane] = v;
}

// The rest of vj_hy41_query_norm: cache row and, if asked for, qr
__device__ __forceinline__ void lin_row(const LinQkKA& a, float* part) {
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6;
    if (a.qr) {
        const float s = lin_scale(a.qd);
        UN for (uint32_t i = t; i < kQRank; i += 512u) gp<float>(a.qr)[i] = gp<const float>(a.qa)[i] * s * gp<const float>(a.qa_norm)[i];
    }
    if (!a.cache) return;
    const auto kv = gp<const float>(a.kv);
    const auto cache = gp<uint16_t>(a.cache);
    const float l = kv[t], ss = wsum(l * l);
    if (lane == 0u) part[wave] = ss;
    __syncthreads();
    float s = 0.0f;
    UN for (uint32_t w = 0; w < 8u; ++w) s += part[w];
    cache[lin_cell(a.pos, t, a.sparse)] = f2h(l * lin_rsqrt(s / float(kKvRank) + kRmsEps) * gp<const float>(a.kv_norm)[t]);
    if (t >= kRot) return;
    const auto cs = gp<const float>(a.rope) + (t & ~1u);
    const float x = kv[kKvRank + (t & ~1u)], y = kv[kKvRank + (t | 1u)];
    cache[lin_cell(a.pos, kKvRank + t, a.sparse)] = f2h(t & 1u ? y * cs[0] + x * cs[1] : x * cs[0] - y * cs[1]);
}
}  // namespace

#ifndef VJ_HY_NO_ENTRY
extern "C" __global__ __launch_bounds__(256, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_hy41_lin_in4(LinInKA a) {
    __shared__ float part[256];
    lin_in(a, part);
}
extern "C" __global__ __launch_bounds__(512, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_hy41_lin_qk(LinQkKA a) {
    __shared__ float part[512];
    const uint32_t g = q8s::uniform(blockIdx.x);
    if (g < 3u * a.nh) lin_product(a, g / 3u, g % 3u, part);              // groups with k_b first, then the shorter ones
    else if (g < 4u * a.nh) lin_product(a, g - 3u * a.nh, 3u, part);
    else if (g == 4u * a.nh) lin_row(a, part);
}
#endif
