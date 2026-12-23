// SPDX-License-Identifier: AGPL-3.0-only
// IQ1_S only. Same half-wave ordering as M1, two independent token dots
// per weight. Down still reads six ordinary slots in the original order.
#ifndef VJ_PREFILL_CPU
#include <hip/hip_runtime.h>
#define PAIR_FN __device__ __forceinline__
#define PAIR_GLOBAL __attribute__((address_space(1)))
#else
#include <cmath>
#define PAIR_FN inline
#define PAIR_GLOBAL
#endif
#include "core/ggml_iq_tables.hpp"
#include "ops/kernels/vj_ds41_iq1m_prefill_pair.hpp"
using namespace vegajet::ds41_iq1m_abi;
namespace {
struct Table {
    uint16_t code[2048]{};
    constexpr Table() {
        for (unsigned i=0;i<2048;i++) for (unsigned j=0;j<16;j+=2)
            code[i]|=(((vegajet::ggml_tables::iq1s_grid_u16[i]>>j)-1u)&3u)<<j;
    }
};
inline constexpr Table trits{};
struct alignas(16) Values { float v[8]; };
struct Weights { unsigned code; float scale,delta; };
struct PairDot { float a,b; };
template<class T> PAIR_FN T PAIR_GLOBAL* global(uint64_t p) {return reinterpret_cast<T PAIR_GLOBAL*>(p);}
PAIR_FN Weights decode(const uint16_t PAIR_GLOBAL* p,unsigned t,const uint16_t* lut) {
#ifdef VJ_PREFILL_CPU
    unsigned h=p[17+t/4], pair=p[1+t/2], scale=p[0];
#else
    unsigned w=p[t<25?t:0],base=threadIdx.x&32;
    unsigned h=__builtin_amdgcn_ds_bpermute(4*(base+17+t/4),w);
    unsigned pair=__builtin_amdgcn_ds_bpermute(4*(base+1+t/2),w);
    unsigned scale=__builtin_amdgcn_ds_bpermute(4*base,w);
#endif
    unsigned i=((pair>>(8*(t&1)))&255)|(((h>>(3*(t&3)))&7)<<8);
    float d=float(__builtin_bit_cast(_Float16,uint16_t(scale)));
    return {lut[i],d*float(1+2*((h>>12)&7)),(h&32768)?-.125f:.125f};
}
PAIR_FN float trit(unsigned code,unsigned j) {return float(int32_t(code<<(30-2*j))>>30);}
PAIR_FN PairDot consume(Weights w,Values a,Values b,PairDot prior,bool two) {
    float dot=0,s=0,dot2=0,s2=0;
    #pragma unroll
    for (unsigned j=0;j<8;j++) {
        float c=trit(w.code,j);
        dot=fmaf(c,a.v[j],dot); s+=a.v[j];
        if (two) {dot2=fmaf(c,b.v[j],dot2); s2+=b.v[j];}
    }
    return {fmaf(w.scale,fmaf(w.delta,s,dot),prior.a),
            two?fmaf(w.scale,fmaf(w.delta,s2,dot2),prior.b):0.f};
}
#ifndef VJ_PREFILL_CPU
PAIR_FN float reduce(float x) {
    #pragma unroll
    for (unsigned j=16;j;j>>=1) x+=__shfl_xor(x,j);
    return x;
}
PAIR_FN void finish(float PAIR_GLOBAL* dst,float gate,float up,float c,unsigned t) {
    gate=reduce(gate); up=reduce(up);
    if (!t) {
        if (c>0) {gate=fminf(c,gate); up=fmaxf(-c,fminf(c,up));}
        *dst=(gate*(1.f/(1.f+__expf(-gate))))*up;
    }
}
#endif
} // namespace
#ifndef VJ_PREFILL_CPU
extern "C" __global__ __launch_bounds__(256,4)
void vj_ds41_iq1m_prefill_pair(PrefillPairArgs a) {
    unsigned task=blockIdx.y;
    if (a.abi!=kAbiMagic || task>=a.n_tasks) return;
    PrefillPair job;
    __builtin_memcpy(&job,global<const PrefillPair>(a.tasks)+task,sizeof job);
    unsigned i=job.first,j=job.second;
    if (i>=a.n_slots || j>=a.n_slots) return;
    const auto* sd=global<const IqSlotDesc>(a.slots)+i;
    const unsigned tid=threadIdx.x, t=tid&31, base=blockIdx.x*8;
    if (base>=sd->inter) return;
    __shared__ uint16_t lut[2048];
    __builtin_memcpy(lut+8*tid,trits.code+8*tid,16);
    const auto* x=global<const Values>(a.x);
    const unsigned even=base+2*__builtin_amdgcn_readfirstlane(tid>>6);
    const unsigned odd=(tid>>5)&1, row=even+odd;
    const auto* g=global<const uint16_t>(sd->gate_ptr)+even*500;
    const auto* u=global<const uint16_t>(sd->up_ptr)+even*500;
    PairDot gate{},up{};
    __syncthreads();
    #pragma nounroll
    for (unsigned block=0;block<20;block++) {
        unsigned offset=32*block+t;
        Values first,second{};
        __builtin_memcpy(&first,x+640*(i/6)+offset,sizeof first);
        if (i!=j) __builtin_memcpy(&second,x+640*(j/6)+offset,sizeof second);
        unsigned at=(odd?500:0)+block*25;
        auto wg=decode(g+at,t,lut),wu=decode(u+at,t,lut);
        gate=consume(wg,first,second,gate,i!=j);
        up=consume(wu,first,second,up,i!=j);
    }
    auto* out=global<float>(a.ea)+row;
    finish(out+1024*i,gate.a,up.a,a.clamp,t);
    if (i!=j) finish(out+1024*j,gate.b,up.b,a.clamp,t);
}
#endif
#undef PAIR_FN
#undef PAIR_GLOBAL
