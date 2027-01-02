// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, first launch of the MoE half: shared gate/up, routed_down and router of one row in one launch, then the choice of the 16
// experts by the last group that finishes router rows. The products are lane kexp's kernel, included here. Arguments: core/hy41_ffn_abi.hpp.
#define VJ_HY_FMTS 7  // the router is F32 or BF16
#ifndef VJ_HY_NB
#define VJ_HY_NB 12
#endif
#ifndef VJ_HY_NAME
#define VJ_HY_NAME vj_hy41_ffn_in
#endif
#define VJ_HY_LDS_MORE 80
#ifdef VJ_SPLIT_LOG
#define VJ_HY_ARGS vegajet::hy41::FfnInLogKA
#define VJ_HY_HEAD(args) const uint64_t vj_begin = now()
#define VJ_HY_TAIL(args, segment, thread, lds) log_tail(args, segment, thread, lds, vj_begin)
#else
#define VJ_HY_ARGS vegajet::hy41::FfnInKA
#define VJ_HY_TAIL(args, segment, thread, lds) if ((segment) + 1u == (args).nseg) router_tail(args, thread, lds)
#endif
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#ifdef HY41_EMU
#include "tests/hy41_emu_amd.hpp"
#endif
#include "core/hy41_ffn_abi.hpp"
#ifdef VJ_SPLIT_LOG
#include "core/hy41_split_abi.hpp"
#endif
#include "ops/kernels/hy41/vj_hy41_choice.hiph"

namespace {
using namespace vegajet::hy41;
// lds: at least 1104 floats that nobody needs any more.
#ifdef VJ_SPLIT_LOG
__device__ __forceinline__ uint64_t now() {
#ifdef HY41_EMU
    return 1ull;
#else
    return __builtin_amdgcn_s_memrealtime();
#endif
}
__device__ __forceinline__ void router_tail(const FfnInKA& a, uint32_t t, float* lds, uint64_t log) {
#else
__device__ __forceinline__ void router_tail(const FfnInKA& a, uint32_t t, float* lds) {
#endif
    if (a.router_groups == 0u) return;                    // balanced split: vj_hy41_pick chooses
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");    // this wave's logits have reached the L2
    __syncthreads();
    uint32_t* flag = reinterpret_cast<uint32_t*>(lds);
    if (t == 0u) {
#ifdef HY41_EMU
        const uint32_t before = atomicAdd(tp<uint32_t>(a.done), 1u);
#else
        const uint32_t before = __hip_atomic_fetch_add(reinterpret_cast<uint32_t*>(a.done), 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#endif
        flag[0] = before + 1u == a.router_groups;
    }
    __syncthreads();
#if defined(VJ_HY_WHOLE_GROUP) && !defined(HY41_EMU)
    if (__builtin_amdgcn_readfirstlane(uint32_t(t >= 64u) | uint32_t(flag[0] == 0u))) return;      // a wave leaves as a whole: t / 64 is the wave, the flag one word of the group
#else
    if (t >= 64u || flag[0] == 0u) return;
#endif
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    __syncthreads();
    if (t == 0u) *tp<uint32_t>(a.done) = 0u;
    const auto* logits = tp<const float>(a.s[a.nseg - 1u].y);
#ifdef VJ_SPLIT_LOG
    if (t == 0u) tp<uint64_t>(log)[kSplitRLogPick] = now();
#endif
    choose16(t, lds, [&](uint32_t e) { return logits[e]; }, a);
#ifdef VJ_SPLIT_LOG
    if (t == 0u) tp<uint64_t>(log)[kSplitRLogPick + 2u] = now();
#endif
}
#ifdef VJ_SPLIT_LOG
__device__ __forceinline__ void log_tail(const FfnInLogKA& k, uint32_t segment, uint32_t t, float* lds, uint64_t begin) {
    if (t == 0u) { auto* o = tp<uint64_t>(k.log) + blockIdx.x; o[0] = begin, o[kSplitRLogSent] = now(); }        // the rows of this group are written
    if (segment + 1u == k.a.nseg) router_tail(k.a, t, lds, k.log);
}
#endif
}  // namespace
#include "ops/kernels/hy41/vj_hy41_q8_row1.hip"
