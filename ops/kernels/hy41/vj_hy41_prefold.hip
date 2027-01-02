// SPDX-License-Identifier: AGPL-3.0-only
// First groups read only the pre-site state. Remaining groups do the original
// projection. The queue barrier before the next site publishes both results.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "core/hy41_prefold_abi.hpp"
namespace vegajet::hy41 {
__device__ __forceinline__ void prefold_one(const PrefoldKA& a,unsigned r) {
    using namespace simd;
    if(r>=kPrefoldRows)return;
    const unsigned m=r/kCells,c=r%kCells;
    float sa=0.f, q[3];
#pragma unroll
    for(unsigned i=0;i<3;++i){
        const unsigned j=c+i*kCells;
        const WideQ v=gp<const WideQ>(a.fn)[m*kDim+j];
        const float coef[4]={flt(v.x),flt(v.y),flt(v.z),flt(v.w)};
        q[i]=0.f;
#pragma unroll
        for(unsigned s=0;s<4;++s){
            sa+=coef[s]*gp<const float>(a.streams)[s*kDim+j];
            q[i]+=coef[s]*gp<const float>(a.post)[s];
        }
    }
    const WideQ out={bits(sa),bits(q[0]),bits(q[1]),bits(q[2])};
    gp<WideQ>(a.workspace)[r]=out;
}
}
#define VJ_HY_PREFOLD_PRODUCT 1
#define VJ_HY_ARGS vegajet::hy41::PrefoldKA
#define VJ_HY_TAIL(args,segment,thread,lds)
#include "ops/kernels/hy41/vj_hy41_q8_row1.hip"
