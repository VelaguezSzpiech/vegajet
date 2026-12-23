// SPDX-License-Identifier: AGPL-3.0-only
// Wire owners use SOL's bounded H handoff, never a router spin loop.
// The split control leaves exactly the same H/mix work in the receive packet.
#define VJ_RAW_MEGA
#define VJ_SOL_MEGA
#define VJ_WOB_RECV
#define VJ_HC_BOUNDARY_MEGA
#define VJ_HC_BOUNDARY_V3
#include "vj_ds41_raw_wob_ar_overlap.hpp"
#include "vj_ds41_raw_sol.hpp"
#include "vj_ds41_fused_math.hpp"
namespace { __device__ __forceinline__ float warp32_sum(float x); }
#include "vj_ds41_router_super.hip"

namespace {
using Route = vjds41super::Args;
using namespace vjwob;
#if defined(VJ_WOB_T59)
static_assert(vjsol::kRoute == route && vjsol::kMegaMix == mix && tiles == 59);
#elif defined(VJ_WOB_T64)
static_assert(vjsol::kMegaMix == mix && tiles == 64 && route == 63);
#else
static_assert(vjsol::kRoute == route && vjsol::kMegaMix == mix && vjsol::kTiles == tiles);
#endif

__device__ __forceinline__ float4 normalize4(GPtr<const float> staged, uint64_t gamma, float inv, unsigned i) {
    float4 v = reinterpret_cast<GPtr<const float4>>(staged)[i];
#if defined(__HIP_DEVICE_COMPILE__)
    // Issue the gamma load alongside the staged load even when gamma == 0 (the
    // staged address is a valid harmless substitute) so both VMEM requests are in
    // flight before the first multiply's wait.
    const uint64_t gp = gamma ? gamma : reinterpret_cast<uint64_t>(staged);
    const float4 g = reinterpret_cast<GPtr<const float4>>(gp)[i];
#else
    const float4 g = gamma ? reinterpret_cast<GPtr<const float4>>(gamma)[i] : v;
#endif
    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
    if (gamma) {
        v.x *= g.x; v.y *= g.y; v.z *= g.z; v.w *= g.w;
    }
    return v;
}

// Two waves per expert. Both 32-lane bands fetch a full dot8, but the
// second MUST follow the first in the same accumulator (not split-K).
// Recombine the two waves at exactly SOL's first XOR-32 addition.
template<bool Standalone>
__device__ __forceinline__ void route272(const Route& a, unsigned group, GPtr<const float> staged,
                                         uint64_t gamma, float inv) {
#ifndef VJ_WOB_T64
    constexpr unsigned rows_per_wg = Standalone ? 2 : 4;
#endif
    constexpr unsigned strip = 256; // float4s, two ordered dot8s per logical lane
    const unsigned tid = threadIdx.x, lane = tid & 63, logical = logical_lane(tid);
#if defined(VJ_WOB_T64)
    const unsigned row_base = route_row0(group), nrows = route_rows(group), local_row = tid / 128;
    const bool active = local_row < nrows;
#else
    const unsigned row_base = group * rows_per_wg, nrows = rows_per_wg, local_row = tid / 128;
    const bool active = true;
#endif
    const unsigned row = row_base + local_row;
#ifdef VJ_HC_FN_BF16
    const auto w = vjgc<U4>(a.w) + hc_offset24(row, dim / 8) + logical + (lane & 32) * 2;
#elif defined(VJ_WOB_T59)
    const auto w = vjgc<U4>(a.w) + wob_offset24(row, dim / 8) + logical + (lane & 32) * 2;
#else
    const auto w = vjgc<U4>(a.w) + row * (dim / 8) + logical + (lane & 32) * 2;
#endif
    __shared__ float4 x[strip];
#if defined(VJ_WOB_T64)
    __shared__ float parts[3 * 64];
#else
    __shared__ float parts[rows_per_wg * 64];
#endif
    float acc = 0;
    U4 pending = __builtin_nontemporal_load(w);
    #pragma nounroll
    for (unsigned base = 0; base < dim / 4; base += strip) {
        const U4 v = pending;
        if (tid < strip) {
            const unsigned i = base + tid;
            if constexpr (Standalone) x[tid] = ld_f4_nt(staged, i);
            else {
                const float4 y = normalize4(staged, gamma, inv, i);
                x[tid] = y;
                if (!group) vjg<float4>(a.x)[i] = y;
            }
        }
        __syncthreads();
        // Issue after the LDS fill barrier, before consuming this strip.
        if (base + strip < dim / 4) pending = __builtin_nontemporal_load(w + (base + strip) / 2);
        const U4 next{xor32(v.x, lane), xor32(v.y, lane), xor32(v.z, lane), xor32(v.w, lane)};
        if (active && lane < 32) {
            const unsigned j = 2 * logical;
            acc = dot8(v, x[j], x[j + 1], acc);
            acc = dot8(next, x[j + 128], x[j + 129], acc);
        }
        __syncthreads();
    }
    if (active && lane < 32) parts[local_row * 64 + logical] = acc;
    __syncthreads();
    const auto logits = vjg<float>(a.logits);
    if (tid < nrows * 32) {
        const unsigned p = tid / 32 * 64 + (tid & 31);
        float dot = parts[p] + parts[p + 32];
        dot = add_peer<16>(dot);
        dot = add_peer<8>(dot);
        dot = add_peer<4>(dot);
        dot = add_peer<2>(dot);
        dot = add_peer<1>(dot);
        if (!(tid & 31)) __builtin_nontemporal_store(dot, logits + row_base + tid / 32);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid >= 64) return;
    auto count = vjg<unsigned>(a.count);
    unsigned n = 0;
    if (!lane) n = __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#if defined(VJ_WOB_T64)
    if (__builtin_amdgcn_readfirstlane(n) != route - 1u) return;
#else
    if (__builtin_amdgcn_readfirstlane(n) != experts / rows_per_wg - 1) return;
#endif
    select6(a, logits, lane);
    if (!lane) __hip_atomic_store(count, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

template<bool Split>
__device__ __forceinline__ void recv_route(const Route& a, unsigned group, GPtr<const float> staged,
                                           uint64_t gamma, float inv) {
    if constexpr (Split) {
        // Disjoint stores; each WG computed the same ordered RMS tree.
        static_assert(dim % (4 * 256) == 0);
        const unsigned i = group * 256 + threadIdx.x;
        vjg<float4>(a.x)[i] = normalize4(staged, gamma, inv, i);
#ifdef VJ_RAGGED_SOL
    } else raw_route(a, group, staged, gamma, inv);
#else
    } else route272<false>(a, group, staged, gamma, inv);
#endif
}
} // namespace
#include "vj_ds41_hc_boundary_fused.hip"

#if defined(VJ_WOB_MEGA_FUSED)
// Entry point supplied by the fused translation unit.
#elif !defined(VJ_WOB_SPLIT_CONTROL)
extern "C" __global__ __launch_bounds__(512, 6) void vj_ds41_raw_mega_recv(vjwob::Recv a) {
    raw_boundary<false>(a.router, a.reserved, a.hc);
}
#else // Separate benchmark-only object; no split dispatch in the live plan.
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_raw_ar_hc_recv(vjwob::Recv a) {
    raw_boundary<true>(a.router, a.reserved, a.hc);
}
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_raw_router_272(vjwob::Recv a) {
    const DrainOnExit drain;
    if (!a.hc.status || !a.router || gridDim.x != vjwob::experts / 2 || blockDim.x != 256) return;
    __shared__ unsigned bad;
    if (!threadIdx.x) bad = vjf::ld_u32<true>(vjgc<unsigned>(a.hc.status)) & 3u;
    __syncthreads();
    if (bad) return;
    route272<true>(*vjgc<Route>(a.router), blockIdx.x, vjgc<float>(a.hc.y), 0, 1.f);
}
#endif
