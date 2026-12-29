// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/q4/q4_dev.hiph"
#include "ops/kernels/q4/q4_hc_batch.hpp"
#include "ops/kernels/q4/q4_abi_mix.hpp"
using namespace vegajet::q4;
#ifdef Q4_MIX_HC_PROBE
// Isolated probe only; use the existing template's 8+8 slots, last one
// masked for T=15. Do not instantiate it in the runtime module.
extern "C" __global__ __launch_bounds__(1024) void vj_q4_mix_down15(HcDownQuarterKA a) { hc_down_quarter<8>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_mix_up15(HcUpRowsKA a) { hc_up_rows<8>(a); }
#else

// The old 64 chunks are visited in order. Within each chunk the four
// residues mod 4 are scanned in order, and rows within a residue ascend.
// Redistribute this logical sequence (including padding) to 60*16 waves
// without changing which equal maximum wins, even across a new boundary.
__device__ __forceinline__ uint4 mix_expand(uint32_t a, uint32_t b, uint32_t h) {
    auto center=[](uint32_t x,uint32_t y) {
        return (((x&0x0f0f0f0fu)|(y&0x30303030u))+0x60606060u)^0x80808080u;
    };
    return uint4{center(a,h<<4),center(a>>4,h<<2),center(b,h),center(b>>4,h>>2)};
}

// Place chat m at index m xor lane within each complete power-of-two
// subrange. At distance B the lane's own value then always occupies the
// even register and its peer's the odd register. Avoid selecting both on
// every vocab row. For 15 chats the incomplete suffix uses the old fold.
template<uint32_t TM>
__device__ __forceinline__ uint32_t mix_chat(uint32_t m, uint32_t lane) {
    const uint32_t mask = TM==16 ? 15 : m<8 ? 7 : m<12 ? 3 : m<14 ? 1 : 0;
    return m^(lane&mask);
}
template<uint32_t TM,uint32_t B>
__device__ __forceinline__ void mix_fold(float* v, uint32_t lane) {
#pragma unroll
    for(uint32_t j=0;j<8/B;++j) {
        const bool flip = (j+1)*2*B>TM && (lane&B);
        const float own=flip ? v[2*j+1] : v[2*j];
        const float peer=flip ? v[2*j] : v[2*j+1];
        v[j]=own+vjred::lane_xor<B>(peer);
    }
}

template<uint32_t TM>
__device__ __forceinline__ void mix_head(const LmHeadQ6KKA& a) {
    __shared__ uint4 x[TM][2][64];
    __shared__ float d[TM][64], max1[TM][16], max2[TM][16];
    __shared__ uint32_t ids[TM][16];
    const uint32_t t=threadIdx.x, wave=Q4_UNIFORM(t>>6), lane=t&63u;
    const uint32_t base=blockIdx.y*TM, count=a.M-base<TM ? a.M-base : TM;
    const auto* xq=reinterpret_cast<const uint4*>(VJ_GLOBAL_PTR(const int8_t,a.xq))+base*128u;
    const auto* xd=VJ_GLOBAL_PTR(const float,a.xd)+base*64u;
#pragma unroll
    for(uint32_t i=0;i<2;++i) {
        const uint32_t j=t+i*1024u, m=j>>7;
        const uint32_t l=(j>>1)&63u;
        if(m<TM) x[mix_chat<TM>(m,l)][j&1u][l]=xq[m<count ? j : j&127u];
    }
    if(wave<TM) d[mix_chat<TM>(wave,lane)][lane]=xd[wave<count ? t : lane];
    __syncthreads();
    const Srd sq=make_srd(VJ_GLOBAL_PTR(const void,a.wq),a.voc_local*1024u);
    const Srd sh=make_srd(VJ_GLOBAL_PTR(const void,a.wh),a.voc_local*512u);
    const Srd sd=make_srd(VJ_GLOBAL_PTR(const void,a.wd),a.voc_local*256u);
    const uint32_t chunk=(a.voc_local+63u)/64u, run=(chunk+3u)/4u;
    const uint32_t span=(256u*run+959u)/960u, begin=(blockIdx.x*16u+wave)*span;
    const uint32_t end=begin+span<256u*run ? begin+span : 256u*run;
    float best=-3.40282347e+38f, second=best;
    uint32_t idx=0;
#pragma unroll 1
    for(uint32_t pos=begin;pos<end;) {
        const uint32_t stripe=pos/run, start=(stripe>>2)*chunk;
        const uint32_t low=start+(stripe&3u)+4u*(pos-stripe*run);
        pos=(stripe+1u)*run<end ? (stripe+1u)*run : end;
        const uint32_t limit=start+chunk<a.voc_local ? start+chunk : a.voc_local;
        const uint32_t stop=start+(stripe&3u)+4u*(pos-stripe*run);
#pragma unroll 1
        for(uint32_t r=low;r<stop && r<limit;r+=4) {
            const uint4 l=buf_ld<uint4,3>(sq,lane*16u,r*1024u);
            const uint2 h=buf_ld<uint2,3>(sh,lane*8u,r*512u);
            const uint32_t dm=buf_ld<uint32_t,3>(sd,lane*4u,r*256u);
            Q4_SCHED_BARRIER();
            const uint4 lo=mix_expand(l.x,l.y,h.x), hi=mix_expand(l.z,l.w,h.y);
            const float a0=f16_bits_to_f32(uint16_t(dm)), a1=f16_bits_to_f32(uint16_t(dm>>16));
            float v[16]{};
#pragma unroll
            for(uint32_t u=0;u<TM;++u) {
                const float f=d[u][lane];
                const float p=(a1*f)*float(dot16_q8_i32(hi,x[u][1][lane]));
                Q4_SCHED_BARRIER();
                v[u]=fmaf(a0*f,float(dot16_q8_i32(lo,x[u][0][lane])),p);
                Q4_SCHED_BARRIER();
            }
            mix_fold<TM,1>(v,lane);
            mix_fold<TM,2>(v,lane);
            mix_fold<TM,4>(v,lane);
            mix_fold<TM,8>(v,lane);
            v[0]+=vjred::lane_xor<16>(v[0]);
            v[0]+=vjred::lane_xor<32>(v[0]);
            // Decode-only (no logits buffer). Only lanes below count publish.
            if(v[0]>best) { second=best; best=v[0]; idx=r+a.voc_offset; }
            else if(v[0]>second) second=v[0];
        }
    }
    if(lane<count) { max1[lane][wave]=best; max2[lane][wave]=second; ids[lane][wave]=idx; }
    __syncthreads();
    if(t<count) {
        float first=max1[t][0], next=max2[t][0];
        uint32_t id=ids[t][0];
#pragma unroll 4
        for(uint32_t i=1;i<16;++i) {
            if(max1[t][i]>first) { next=fmaxf(first,max2[t][i]); first=max1[t][i]; id=ids[t][i]; }
            else next=fmaxf(next,max1[t][i]);
        }
        const uint32_t p=(base+t)*60u+blockIdx.x;
        VJ_GLOBAL_PTR(float,a.part_val1)[p]=first;
        VJ_GLOBAL_PTR(float,a.part_val2)[p]=next;
        VJ_GLOBAL_PTR(uint32_t,a.part_idx1)[p]=id;
    }
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_mix_head16(LmHeadQ6KKA a) { mix_head<16>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_mix_head15(LmHeadQ6KKA a) { mix_head<15>(a); }
#endif

// One stream per four waves. Store adjacent activation halves side by side,
// permuting the chat slots so the even register always stays on this lane.
// Output waves read four streams contiguously, in the original FMA order.
template<uint32_t Mode,bool Chain>
__device__ __forceinline__ void mix_stream(const HcUpRowsKA& a) {
    constexpr uint32_t N=Mode==8 ? 8 : 10;
    __shared__ uint4 x[N][16];
    __shared__ float d[N][8], gates[N][4][32];
    const uint32_t t=threadIdx.x, g=t&7u, s=Q4_UNIFORM(t>>8), j=(t>>3)&31u;
    // Mixed 30-row grid: 16 sets of 3 x 10 and 48 sets of 4 x 8 = 240
    // groups, two rounds on 60 units with two groups per unit.
    const uint32_t b=blockIdx.x;
    const bool wide=Mode==10 || (Mode==0 && b<48);
    const uint32_t first=Mode ? b*N : wide ? (b%3u)*10u : (b&3u)*8u;
    const uint32_t block=Mode ? blockIdx.y : wide ? b/3u : 16u+(b-48u)/4u;
    const uint32_t col=block*32u;
    const Srd sr=make_srd(VJ_GLOBAL_PTR(const void,a.xn),a.M*8192u*4u);
    const Srd sw=make_srd(VJ_GLOBAL_PTR(const void,a.wq),8192u*256u);
    const uint32_t index=(s*2048u+col+j)*8u+g;
    const uint4 w0=buf_ld<uint4,3>(sw,index*32u), w1=buf_ld<uint4,3>(sw,index*32u+16u);
    const uint16_t scale=buf_ld<uint16_t,3>(make_srd(VJ_GLOBAL_PTR(const void,a.wd),8192u*16u),index*2u);
    if(t<N*16) {
        const uint32_t i=t>>4, l=(t>>1)&7u, m=first+i<a.M?first+i:first;
        x[i^(l&(i<8?7u:1u))][l+((t&1u)<<3)]=buf_ld<uint4>(make_srd(VJ_GLOBAL_PTR(const void,a.lo_xq),a.M*256u),m*256u+(t&15u)*16u);
    }
    if(t<N*8) {
        const uint32_t i=t>>3, m=first+i<a.M?first+i:first;
        d[i^(g&(i<8?7u:1u))][g]=VJ_GLOBAL_PTR(const float,a.lo_xd)[m*8u+g];
    }
    __syncthreads();
    auto group=[&]<uint32_t Count>(uint32_t off) {
        float dot[Count/2];
#pragma unroll
        for(uint32_t i=0;i<Count;++i) {
            int32_t sum=dot16_q8_i32(w0,x[off+i][g]);
            const uint4 y=x[off+i][8+g];
            if constexpr(Chain) {
                sum=sdot4(w1.x,y.x,sum); sum=sdot4(w1.y,y.y,sum);
                sum=sdot4(w1.z,y.z,sum); sum=sdot4(w1.w,y.w,sum);
            } else sum+=dot16_q8_i32(w1,y);
            const float p=(f16_bits_to_f32(scale)*d[off+i][g])*float(sum);
            if(i&1u) dot[i>>1]+=vjred::lane_xor<1>(p);
            else dot[i>>1]=p;
            Q4_SCHED_BARRIER();
        }
        if constexpr(Count==8) {
            dot[0]+=vjred::lane_xor<2>(dot[1]);
            dot[2]+=vjred::lane_xor<2>(dot[3]);
            dot[0]+=vjred::lane_xor<4>(dot[2]);
        } else {
            dot[0]+=vjred::lane_xor<2>(dot[0]);
            dot[0]+=vjred::lane_xor<4>(dot[0]);
        }
        uint32_t local=t;
#ifndef Q4_EMU
        asm("" : "+v"(local));
#endif
        const uint32_t r=off+(local&7u), pos=((local>>3)&31u)^((local&7u)*4u);
        if(g<Count) gates[r][s][pos]=sigmoid_dev(dot[0]);
    };
    if(wide) group.template operator()<2>(8);
    group.template operator()<8>(0);
    Q4_SCHED_BARRIER();
    uint32_t writer=t;
#ifndef Q4_EMU
    asm("" : "+v"(writer));
#endif
    const uint32_t u=writer>>5, k=writer&31u, m=first+u;
    const bool active=u<(wide?10u:8u) && m<a.M;
    float res[4]{};
    if(active) {
#pragma unroll
        for(uint32_t h=0;h<4;++h) res[h]=buf_ld<float>(sr,(m*8192u+col+k)*4u,h*8192u);
    }
    __syncthreads();
    if(u>=(wide?10u:8u)) return;
    float v=0.f;
#pragma unroll
    for(uint32_t h=0;h<4;++h) v=fmaf(res[h],gates[u][h][k^((u&7u)*4u)],v);
    v*=.25f;
    const uint32_t idx=m*2048u+col+k;
    if(active) VJ_GLOBAL_PTR(float,a.out_f32)[idx]=v;
    quant32_halfwave(v,active ? VJ_GLOBAL_PTR(int8_t,a.out_xq)+idx : nullptr,
        active && !k ? VJ_GLOBAL_PTR(float,a.out_xd)+(idx>>5) : nullptr,
        active && !k ? VJ_GLOBAL_PTR(int32_t,a.out_xs)+(idx>>5) : nullptr);
}
#define MIX_STREAM(N) \
extern "C" __global__ __launch_bounds__(1024) void vj_q4_mix_late##N(HcUpRowsKA a) {mix_stream<N,false>(a);} \
extern "C" __global__ __launch_bounds__(1024) void vj_q4_mix_chain##N(HcUpRowsKA a) {mix_stream<N,true>(a);}
MIX_STREAM(8)
MIX_STREAM(10)
MIX_STREAM(0)
#undef MIX_STREAM

#ifndef Q4_MIX_HC_PROBE
// Four resident expert rows per team. Use each activation vector four
// times, then fold those four dots together, preserving the original
// 256-lane dot order. The last team handles the scalar gate only.
template<uint32_t Tile>
__device__ __forceinline__ void mix_router_four(const RouterLogitsKA& a) {
    __shared__ float part[Tile][4][4];
    const uint32_t t=threadIdx.x, first=blockIdx.y*Tile, e=blockIdx.x*4u;
    const bool gate=e==a.n_experts;
    const Srd sw=make_srd(VJ_GLOBAL_PTR(const void,gate?a.w_sh_gate:a.w_router),gate?8192u:a.n_experts*8192u);
    const Srd sx=make_srd(VJ_GLOBAL_PTR(const void,a.x),a.M*8192u);
    float4 w[4],u[4];
#pragma unroll
    for(uint32_t j=0;j<4;++j) {
        const uint32_t offset=gate?0u:(e+j)*8192u;
        w[j]=buf_ld<float4>(sw,t*16u,offset);
        u[j]=buf_ld<float4>(sw,t*16u,offset+4096u);
    }
    Q4_SCHED_BARRIER();
    const uint32_t count=a.M-first<Tile?a.M-first:Tile;
    float4 x=buf_ld<float4>(sx,t*16u,first*8192u), y=buf_ld<float4>(sx,t*16u,first*8192u+4096u);
#pragma unroll 1
    for(uint32_t i=0;i<count;++i) {
        float dot[4];
#pragma unroll
        for(uint32_t j=0;j<4;++j)
            dot[j]=fmaf(w[j].x,x.x,fmaf(w[j].y,x.y,fmaf(w[j].z,x.z,w[j].w*x.w)));
        Q4_SCHED_BARRIER();
        const uint32_t next=i+1<count ? first+i+1 : first;
        x=buf_ld<float4>(sx,t*16u,next*8192u);
        Q4_SCHED_BARRIER();
#pragma unroll
        for(uint32_t j=0;j<4;++j)
            dot[j]=fmaf(u[j].x,y.x,fmaf(u[j].y,y.y,fmaf(u[j].z,y.z,fmaf(u[j].w,y.w,dot[j]))));
        Q4_SCHED_BARRIER();
        y=buf_ld<float4>(sx,t*16u,next*8192u+4096u);
        Q4_SCHED_BARRIER();
        uint32_t local=t;
#ifdef Q4_EMU
        vjred::sum<4>(dot,64u,local&63u);
#else
        asm("" : "+v"(local));
        vjred::sum<4>(dot,16u,local&63u);
        dot[0]+=__builtin_bit_cast(float,__builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int,dot[0]),0x401F));
        dot[0]+=__builtin_bit_cast(float,__builtin_amdgcn_ds_bpermute(int(((local&63u)^32u)*4u),__builtin_bit_cast(int,dot[0])));
#endif
        if((local&63u)<4u) part[i][local&3u][local>>6]=dot[0];
    }
    __syncthreads();
    const uint32_t m=t>>2, j=t&3u;
    if(m<count && (!gate || j==0)) {
        const float* p=part[m][j];
        const float z=p[0]+p[1]+p[2]+p[3];
        if(gate) VJ_GLOBAL_PTR(float,a.sh_gate)[first+m]=sigmoid_dev(z);
        else VJ_GLOBAL_PTR(float,a.logits)[(first+m)*a.n_experts+e+j]=z;
    }
}
#define MIX_FOUR(T) extern "C" __global__ __launch_bounds__(256) void vj_q4_mix_four##T(RouterLogitsKA a) {mix_router_four<T>(a);}
MIX_FOUR(8)
MIX_FOUR(16)
MIX_FOUR(32)
#ifdef Q4_MIX_PRODUCT_SWEEP
MIX_FOUR(4)
#endif
#undef MIX_FOUR

// Keep one accumulator per chat; each wave produces a full output channel.
// A stripe is the low or high half of the same eight inputs used by m4.
template<uint32_t TM,uint32_t W,uint32_t Pack=1,uint32_t Layout=0>
__device__ __forceinline__ void mix_bf_rows(const GemvKKA& a) {
    __shared__ float4 lds[TM][64];
    const uint32_t t=threadIdx.x, wave=Q4_UNIFORM(t>>6), lane=t&63u;
    const uint32_t r=blockIdx.x*W+wave, first=blockIdx.y*TM;
    const Srd sw=make_srd(VJ_GLOBAL_PTR(const void,a.wq),a.rows*4096u);
    const Srd sx=make_srd(VJ_GLOBAL_PTR(const void,a.xq),a.M*8192u);
    float acc[TM]{};
#pragma unroll 1
    for(uint32_t stripe=0;stripe<8;++stripe) {
        const uint32_t off=(stripe>>1)*1024u+(stripe&1u)*8u;
        const uint2 b=buf_ld<uint2,3>(sw,lane*16u,r*4096u+off);
        float4 v[TM/W];
#pragma unroll
        for(uint32_t i=0;i<TM/W;++i) {
            const uint32_t chat=first+wave+i*W;
            const uint32_t m=chat<a.M?chat:first;
            if constexpr(Layout==2) v[i]=buf_ld<float4>(sx,lane*16u,(m*8u+stripe)*1024u);
            else if constexpr(Layout==3) v[i]=buf_ld<float4>(sx,lane*16u,(stripe*a.M+m)*1024u);
            else v[i]=buf_ld<float4>(sx,lane*32u,m*8192u+2*off);
        }
        Q4_SCHED_BARRIER();
        if(stripe) __syncthreads();
#pragma unroll
        for(uint32_t i=0;i<TM/W;++i) lds[(wave+i*W)^(lane&15u)][lane]=v[i];
        __syncthreads();
        const float w0=bf16_bits_to_f32(uint16_t(b.x)), w1=bf16_bits_to_f32(uint16_t(b.x>>16));
        const float w2=bf16_bits_to_f32(uint16_t(b.y)), w3=bf16_bits_to_f32(uint16_t(b.y>>16));
#pragma unroll
        for(uint32_t i=0;i<TM;i+=Pack) {
            float4 a[Pack];
#pragma unroll
            for(uint32_t j=0;j<Pack;++j) a[j]=lds[i+j][lane];
            Q4_SCHED_BARRIER();
#pragma unroll
            for(uint32_t j=0;j<Pack;++j) {
                float z=fmaf(w0,a[j].x,acc[i+j]);
                z=fmaf(w1,a[j].y,z); z=fmaf(w2,a[j].z,z);
                acc[i+j]=fmaf(w3,a[j].w,z);
            }
            Q4_SCHED_BARRIER();
        }
    }
#pragma unroll
    for(uint32_t i=0;i<TM;i+=16) {
        float* v=acc+i;
        mix_fold<16,1>(v,lane); mix_fold<16,2>(v,lane);
        mix_fold<16,4>(v,lane); mix_fold<16,8>(v,lane);
        v[0]+=vjred::lane_xor<16>(v[0]); v[0]+=vjred::lane_xor<32>(v[0]);
        if(lane<16 && first+i+lane<a.M) VJ_GLOBAL_PTR(float,a.y)[(first+i+lane)*a.y_stride+r]=v[0];
    }
}
#define MIX_BF_ROWS(TM,W) extern "C" __global__ __launch_bounds__(W*64) void vj_q4_mix_bf##TM##_##W(GemvKKA a) {mix_bf_rows<TM,W>(a);}
MIX_BF_ROWS(16,16)
MIX_BF_ROWS(32,16)
#ifdef Q4_MIX_PRODUCT_SWEEP
MIX_BF_ROWS(16,8)
#endif
#undef MIX_BF_ROWS

// CPU-writable embeddings live in uncached VRAM. Move them once before
// all the output groups read the same input; do not change lane ownership.
template<uint32_t Layout>
__device__ __forceinline__ void mix_stage_ple(PleStageKA a) {
    const uint32_t t=threadIdx.x, m=blockIdx.y, k=blockIdx.x;
    const uint32_t src=m*512u+k*128u+t, stripe=k*2u+(t&1u);
    const uint32_t dst=Layout==1?src:((Layout==2?m*8u+stripe:stripe*a.M+m)*64u+(t>>1));
    const auto* x=reinterpret_cast<const uint4*>(VJ_GLOBAL_PTR(const float,a.src));
    auto* y=reinterpret_cast<uint4*>(VJ_GLOBAL_PTR(float,a.dst));
    y[dst]=x[src];
}
#define MIX_PLE(L) extern "C" __global__ __launch_bounds__(128) void vj_q4_ple_stage##L(PleStageKA a) {mix_stage_ple<L>(a);}
MIX_PLE(1)
MIX_PLE(2)
MIX_PLE(3)
#undef MIX_PLE
extern "C" __global__ __launch_bounds__(1024) void vj_q4_ple_rows2(GemvKKA a) {mix_bf_rows<16,16,1,2>(a);}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_ple_rows3(GemvKKA a) {mix_bf_rows<16,16,1,3>(a);}
#ifdef Q4_MIX_PRODUCT_SWEEP
#define MIX_PACK(W,P) extern "C" __global__ __launch_bounds__(W*64) void vj_q4_mix_pack##W##_##P(GemvKKA a) {mix_bf_rows<16,W,P>(a);}
MIX_PACK(8,2)
MIX_PACK(8,4)
MIX_PACK(16,2)
MIX_PACK(16,4)
#undef MIX_PACK
#endif
#endif

// Eight waves, each serving two stream rows with the same activation.
// Output ownership stays one halfwave per chat to preserve quantization.
template<uint32_t Offset,uint32_t Config>
__device__ __forceinline__ float mix_swap(float v) {
#ifndef Q4_EMU
    if constexpr(Config&2u) {
        auto perm=[]<int D>(float x){return __builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(__builtin_bit_cast(int,x),D,15,15,true));};
        if constexpr(Offset==1) return perm.template operator()<0xb1>(v);
        if constexpr(Offset==2) return perm.template operator()<0x4e>(v);
        return perm.template operator()<0x141>(perm.template operator()<0x1b>(v));
    }
#endif
    return vjred::lane_xor<Offset>(v);
}
template<uint32_t Mode,uint32_t Config>
__device__ __forceinline__ void mix_twins(const HcUpRowsKA& a) {
    constexpr bool Split=Config&4u;
    constexpr uint32_t N=Mode==8?8:10;
    __shared__ uint4 x[N][16];
    __shared__ float d[N][8], gates[N][4][32];
    const uint32_t t=threadIdx.x, g=t&7u, s=Q4_UNIFORM(t>>8), j=(t>>3)&31u;
    const uint32_t b=blockIdx.x;
    const bool wide=Mode==10 || (Mode==0 && b<48);
    const uint32_t first=Mode ? b*N : wide ? (b%3u)*10u : (b&3u)*8u;
    const uint32_t block=Mode ? blockIdx.y : wide ? b/3u : 16u+(b-48u)/4u;
    const uint32_t col=block*32u;
    const Srd sr=make_srd(VJ_GLOBAL_PTR(const void,a.xn),a.M*8192u*4u);
    const Srd sw=make_srd(VJ_GLOBAL_PTR(const void,a.wq),8192u*256u);
    const Srd sd=make_srd(VJ_GLOBAL_PTR(const void,a.wd),8192u*16u);
    const uint32_t index=(s*2048u+col+j)*8u+g;
    uint4 w0[2],w1[2];uint16_t scale[2];
#pragma unroll
    for(uint32_t c=0;c<2;++c) {
        const uint32_t r=index+((c^(g>>2))<<15);
        w0[c]=buf_ld<uint4,3>(sw,r*32u);
        w1[c]=buf_ld<uint4,3>(sw,r*32u+16u);
        scale[c]=buf_ld<uint16_t,3>(sd,r*2u);
    }
    uint4 q{};float f=0;
    if(t<N*16) {
        const uint32_t i=t>>4,m=first+i<a.M?first+i:first;
        q=buf_ld<uint4>(make_srd(VJ_GLOBAL_PTR(const void,a.lo_xq),a.M*256u),m*256u+(t&15u)*16u);
    }
    if(t<N*8) {
        const uint32_t i=t>>3,m=first+i<a.M?first+i:first;
        f=VJ_GLOBAL_PTR(const float,a.lo_xd)[m*8u+g];
    }
    Q4_SCHED_BARRIER();
    if(t<N*16) {
        const uint32_t i=t>>4,l=(t>>1)&7u;
        x[i^(l&(i<8?3u:1u))][l+((t&1u)<<3)]=q;
    }
    if(t<N*8) {
        const uint32_t i=t>>3;
        d[i^(g&(i<8?3u:1u))][g]=f;
    }
    __syncthreads();
    auto group=[&]<uint32_t Count>(uint32_t off) {
        float dot[2][Count/2];
#pragma unroll
        for(uint32_t i=0;i<Count;++i) {
            // Do not issue both rows' next LDS vectors before releasing
            // the previous ones. Otherwise the compiler keeps 55 VGPR.
            uint32_t lg=g;
#ifndef Q4_EMU
            if(i) asm("" : "+v"(lg) : "v"(dot[0][(i-1)>>1]), "v"(dot[1][(i-1)>>1]));
#endif
            int32_t lo[2]; const uint4 x0=x[off+i][lg];
#pragma unroll
            for(uint32_t c=0;c<2;++c) lo[c]=dot16_q8_i32(w0[c],x0);
            if constexpr(Split) Q4_SCHED_BARRIER();
            const uint4 x1=x[off+i][lg+8]; const float sc=d[off+i][lg];
#pragma unroll
            for(uint32_t c=0;c<2;++c) {
                int32_t p=lo[c];
                if constexpr(Config&1u) {
                    p=sdot4(w1[c].x,x1.x,p); p=sdot4(w1[c].y,x1.y,p);
                    p=sdot4(w1[c].z,x1.z,p); p=sdot4(w1[c].w,x1.w,p);
                } else p+=dot16_q8_i32(w1[c],x1);
                const float v=(f16_bits_to_f32(scale[c])*sc)*float(p);
                if(i&1u) dot[c][i>>1]+=mix_swap<1,Config>(v);
                else dot[c][i>>1]=v;
            }
            Q4_SCHED_BARRIER();
        }
        uint32_t local=t;
#ifndef Q4_EMU
        asm("" : "+v"(local));
#endif
        const uint32_t r=off+(local&3u), pos=((local>>3)&31u)^((r&7u)*4u);
#pragma unroll
        for(uint32_t c=0;c<2;++c) {
            if constexpr(Count==4) dot[c][0]+=mix_swap<2,Config>(dot[c][1]);
            else dot[c][0]+=mix_swap<2,Config>(dot[c][0]);
        }
        const float total=dot[0][0]+mix_swap<4,Config>(dot[1][0]);
        if((local&3u)<Count) gates[r][s+((local&4u)>>1)][pos]=sigmoid_dev(total);
        Q4_SCHED_BARRIER();
    };
    if(wide) group.template operator()<2>(8);
    group.template operator()<4>(0);
    group.template operator()<4>(4);
    Q4_SCHED_BARRIER();
    uint32_t writer=t;
#ifndef Q4_EMU
    asm("" : "+v"(writer));
#endif
    const uint32_t u=writer>>5,k=writer&31u,m=first+u;
    const bool active=u<(wide?10u:8u) && m<a.M;
    float res[4]{};
    if(active) {
#pragma unroll
        for(uint32_t h=0;h<4;++h) res[h]=buf_ld<float>(sr,(m*8192u+col+k)*4u,h*8192u);
    }
    __syncthreads();
    if(u>=(wide?10u:8u)) return;
    float v=0;
#pragma unroll
    for(uint32_t h=0;h<4;++h) v=fmaf(res[h],gates[u][h][k^((u&7u)*4u)],v);
    v*=.25f;
    const uint32_t idx=m*2048u+col+k;
    if(active) VJ_GLOBAL_PTR(float,a.out_f32)[idx]=v;
    quant32_halfwave(v,active?VJ_GLOBAL_PTR(int8_t,a.out_xq)+idx:nullptr,
        active&&!k?VJ_GLOBAL_PTR(float,a.out_xd)+(idx>>5):nullptr,
        active&&!k?VJ_GLOBAL_PTR(int32_t,a.out_xs)+(idx>>5):nullptr);
}
#define MIX_TWINS(M,S) extern "C" __global__ __launch_bounds__(512) void vj_q4_hc_twins##M##_##S(HcUpRowsKA a) {mix_twins<M,S>(a);}
#ifdef Q4_MIX_TWINS_SWEEP
#define MIX_FOUR_CONFIGS(M) MIX_TWINS(M,0) MIX_TWINS(M,1) MIX_TWINS(M,2) MIX_TWINS(M,3)
MIX_FOUR_CONFIGS(0)
MIX_FOUR_CONFIGS(8)
MIX_FOUR_CONFIGS(10)
MIX_TWINS(0,4)
MIX_TWINS(0,5)
MIX_TWINS(0,6)
MIX_TWINS(0,7)
#undef MIX_FOUR_CONFIGS
#else
MIX_TWINS(0,3)
MIX_TWINS(8,3)
MIX_TWINS(10,3)
#endif
#undef MIX_TWINS

// Swizzle the activation slots (and the duplicated scales) at staging
// time, so that each reduction keeps the even register without a select.
// Output and scratch follow hc_down_quarter, including the last-WG fence.
template<uint32_t N>
__device__ __forceinline__ void mix_quarters(const HcDownQuarterKA& a) {
    __shared__ uint4 q[N][128];
    __shared__ float d[N][128];
    __shared__ uint32_t last;
    const uint32_t t=threadIdx.x, l=t&63u, first=blockIdx.x*N;
    const uint32_t block=blockIdx.y>>2, set=block>>1, quarter=blockIdx.y&3u;
    const uint32_t row=block*16u+Q4_UNIFORM(t>>6), safe=row<a.rows?row:0;
    const Srd sw=make_srd(VJ_GLOBAL_PTR(const void,a.wq),a.rows*8192);
    const Srd sd=make_srd(VJ_GLOBAL_PTR(const void,a.wd),a.rows*512);
    const Srd sx=make_srd(VJ_GLOBAL_PTR(const void,a.xq),a.M*8192);
    const Srd ss=make_srd(VJ_GLOBAL_PTR(const void,a.xd),a.M*1024);
    const uint32_t off=safe*8192+quarter*2048, soff=safe*512+quarter*128;
    const uint4 w0=buf_ld<uint4,3>(sw,l*16,off);
    const uint4 w1=buf_ld<uint4,3>(sw,l*16+1024,off);
    const uint16_t s0=buf_ld<uint16_t,3>(sd,l&~1u,soff);
    const uint16_t s1=buf_ld<uint16_t,3>(sd,(l&~1u)+64,soff);
    const uint32_t i=t>>7, k=t&127u;
    const uint32_t m=first+i<a.M?first+i:first;
    const uint4 x0=buf_ld<uint4>(sx,m*8192+k*16,quarter*2048);
    const float f0=buf_ld<float>(ss,m*1024+(k>>1)*4,quarter*256);
    uint4 x8{}; float f8=0;
    if(N==10 && i<2) {
        const uint32_t n=first+i+8<a.M?first+i+8:first;
        x8=buf_ld<uint4>(sx,n*8192+k*16,quarter*2048);
        f8=buf_ld<float>(ss,n*1024+(k>>1)*4,quarter*256);
    }
    Q4_SCHED_BARRIER();
    auto store=[&](uint32_t r,uint4 x,float s) {
        const uint32_t z=r^(k&(r<8?7u:1u));
        q[z][k]=x; d[z][k]=s;
    };
    store(i,x0,f0);
    if(N==10 && i<2) store(i+8,x8,f8);
    __syncthreads();
    float* part=VJ_GLOBAL_PTR(float,a.part);
    auto reduce=[&]<uint32_t Count>(uint32_t base) {
        float dot[Count/2];
#pragma unroll
        for(uint32_t p=0;p<Count;++p) {
            const uint32_t r=base+p;
            const float scale=f16_bits_to_f32(s0)*d[r][l];
            const int z=dot16_q8_i32(w0,q[r][l]);
            const uint4 y=q[r][64+l];
            float v=fmaf(scale,float(z),0.f);
            v=fmaf(f16_bits_to_f32(s1)*d[r][64+l],float(dot16_q8_i32(w1,y)),v);
            if(p&1u) dot[p>>1]+=vjred::lane_xor<1>(v);
            else dot[p>>1]=v;
            Q4_SCHED_BARRIER();
        }
        if constexpr(Count==8) {
            dot[0]+=vjred::lane_xor<2>(dot[1]); dot[2]+=vjred::lane_xor<2>(dot[3]);
            dot[0]+=vjred::lane_xor<4>(dot[2]);
        } else {
            dot[0]+=vjred::lane_xor<2>(dot[0]); dot[0]+=vjred::lane_xor<4>(dot[0]);
        }
        dot[0]+=vjred::lane_xor<8>(dot[0]);
#ifdef Q4_EMU
        dot[0]+=vjred::lane_xor<16>(dot[0]); dot[0]+=vjred::lane_xor<32>(dot[0]);
#else
        dot[0]+=__builtin_bit_cast(float,__builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int,dot[0]),0x401F));
        dot[0]+=__builtin_bit_cast(float,__builtin_amdgcn_ds_bpermute(int((l^32)*4),__builtin_bit_cast(int,dot[0])));
#endif
        const uint32_t chat=first+base+l;
        if(l<Count && chat<a.M) part[(chat*4u+quarter)*260u+row]=dot[0];
    };
    if(row<a.rows) {
        if constexpr(N==10) reduce.template operator()<2>(8);
        reduce.template operator()<8>(0);
    }
#ifndef Q4_EMU
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
#endif
    if(t>=N*32) return;
    __syncthreads();
    if(!t) {
        uint32_t* cnt=VJ_GLOBAL_PTR(uint32_t,a.done)+blockIdx.x*kHcDownSets+set;
#ifdef Q4_EMU
        const uint32_t done=++*cnt;
#else
        const uint32_t done=__atomic_fetch_add(cnt,1u,__ATOMIC_ACQ_REL)+1u;
#endif
        last=done==(set<8?8u:4u);
        if(last) *cnt=0;
    }
    __syncthreads();
    if(!last) return;
    const uint32_t chat=first+(t>>5), j=t&31u, out=set*32+j;
    const bool active=chat<a.M && out<a.rows;
    float p[4]{};
    if(active) {
#pragma unroll
        for(uint32_t h=0;h<4;++h) {
            const float* ptr=part+(chat*4+h)*260+out;
#ifdef Q4_EMU
            p[h]=*ptr;
#else
            p[h]=__builtin_bit_cast(float,__atomic_load_n(reinterpret_cast<const uint32_t*>(ptr),__ATOMIC_RELAXED));
#endif
        }
    }
    const float v=(p[0]+p[1]+p[2]+p[3])*.25f;
    if(set<8) quant32_halfwave(silu_dev(v),active?VJ_GLOBAL_PTR(int8_t,a.lo_xq)+chat*256+out:nullptr,
        active&&!j?VJ_GLOBAL_PTR(float,a.lo_xd)+chat*8+set:nullptr,nullptr);
    else if(active && a.inject) VJ_GLOBAL_PTR(float,a.inject)[chat*4+j]=2.f*sigmoid_dev(v);
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_mixdown8(HcDownQuarterKA a) {mix_quarters<8>(a);}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_mixdown10(HcDownQuarterKA a) {mix_quarters<10>(a);}
