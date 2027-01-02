// SPDX-License-Identifier: AGPL-3.0-only
// The q8s product "out" of an attention half with the mixing site behind it in one launch. 48 groups of 64 rows compute exactly what
// vj_hy41_q8s_one_l8 / _l16 compute; the group that finishes the last of the six row blocks of a site tile goes on as mixer, all others leave.
// No producer waits for anything. Only the eight mixers wait: for the cells of the other cards and for each other, 0.2 s at most, with a status.
// -DVJ_HY_Q8S_SITE=8|16 waves per group, -DVJ_HY_NAME=...
#define VJ_HY_OUT_SITE 1
#define VJ_HY_SITE4 1
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#ifdef HY41_EMU
#include "tests/hy41_emu_amd.hpp"
#endif
#include "core/hy41_out_site_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
namespace vegajet::hy41 {
static __device__ __forceinline__ bool q8s_site_publish(const Q8sSiteKA& a,float* part) {
    constexpr uint32_t W=VJ_HY_Q8S_SITE;
    static_assert(W*64u<=kSiteThreads*(kSiteSums+1u));
    const uint32_t g=q8s::uniform(blockIdx.x), t=q8s_site_rows(g);
    const uint32_t lane=threadIdx.x&63u, wave=q8s::uniform(threadIdx.x>>6);
    const uint32_t q=a.recs/W, rem=a.recs%W, first=q8s_first(wave,q,rem);
    const float v=q8s::rows64(a.w+(uint64_t(t)*a.recs+first)*kQ8sRec, a.x+uint64_t(first*64u)*4u, q8s_count(wave,q,rem));
    part[wave*64u+lane]=v;
    __syncthreads();
    if(wave==0u){
        float s=part[lane];
#pragma unroll
        for(uint32_t j=1u;j<W;++j)s+=part[j*64u+lane];
        simd::gp<float>(a.site.s.partial)[t*64u+lane]=s;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
    __syncthreads();
    if(threadIdx.x==0u){
        auto count=simd::gp<uint32_t>(a.counters)+g/kQ8sSiteTile;
#ifdef HY41_EMU
        const uint32_t prior=atomicAdd(count,1u);
#else
        const uint32_t prior=__hip_atomic_fetch_add(count,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
#endif
        part[0]=prior==kQ8sSiteTile-1u ? 1.f : 0.f;
        if(prior==kQ8sSiteTile-1u)*count=0u;
    }
    __syncthreads();
#ifdef HY41_EMU
    if(part[0]==0.f)return false;
#else
    if(q8s::uniform(simd::bits(part[0]))==0u)return false;      // a whole wave leaves or stays
#endif
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    __syncthreads();
    return true;
}
}
#include "ops/kernels/hy41/vj_hy41_site.hip"
