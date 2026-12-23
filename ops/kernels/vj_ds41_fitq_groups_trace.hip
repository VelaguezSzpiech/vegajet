// SPDX-License-Identifier: AGPL-3.0-only
// Bench only: vj_ds41_fitq_groups plus a copy of the router ids to a per-layer record.
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_verify.hpp"
using namespace fitq_hdr;
using namespace fitq_verify;
struct TracePrep { Prep a; uint64_t trace; };
extern "C" __global__ __launch_bounds__(128)
void vj_ds41_fitq_groups_trace(TracePrep q) {
    const Prep a=q.a;
    U p=threadIdx.x;
    __shared__ U ids[72];
    bool active=p<a.m*slots && a.m<=max_m && a.ids && a.groups;
    if (active) { ids[p]=ptr<const U>(a.ids)[p]; if (q.trace) ptr<U>(q.trace)[p]=ids[p]; }
    __syncthreads();
    if (active) classify(ids,p,a.m,a.experts,ptr<Group>(a.groups)+p);
    __builtin_amdgcn_s_waitcnt(0);
}
