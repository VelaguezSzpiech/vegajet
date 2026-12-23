// SPDX-License-Identifier: AGPL-3.0-only
// M1 32x128 query. Each octet keeps one whole key in registers through
// all 32 heads. Preserve the lane8 dot, XOR tree and serial head order.
#include "vj_ds41_csa_common.hpp"
#include "vj_ds41_iq1m_radix.hpp"
using vegajet::iqradix::Args;

namespace {
// After xor1 and xor2 every lane of a quad carries the same sum.
// Hence the other quad's mirrored lane works in place of xor4. The
// gfx906 DPP source must not have been written in the prior two slots;
// LLVM cannot insert these separations inside a single asm block.
__device__ __forceinline__ float octet_sum(float x) {
    asm("s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2]\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1]\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_half_mirror"
        : "+v"(x));
    return x;
}
__device__ __forceinline__ unsigned key_at(Args a,unsigned p,unsigned i) {
    if (!p) return vj_csa::float_key(a.score[i]);
    if (i==(a.n-1)/8) return 0xff800000u;
    float best=vj_csa::neg_inf_f();
#pragma unroll
    for (unsigned j=0;j<8;j++) {
        float x=a.score[8*i+j];
        if (x>best) best=x;
    }
    return vj_csa::float_key(best);
}
}

// Pass boundaries are ordered kernel launches. No grid-wide polling.
extern "C" __global__ __launch_bounds__(256) void vj_ds41_iq1m_hist(Args a) {
    __shared__ unsigned bins[4][256];
    unsigned p=blockIdx.y,g=blockIdx.x,t=threadIdx.x;
    if (g>=a.groups(p)) return;
    auto& w=a.work[p];
    unsigned prefix=a.shift==24?0:w.threshold[1+a.shift/8];
    unsigned mask=~(0xffffffffu>>(24-a.shift));
    for (unsigned i=0;i<4;i++) bins[i][t]=0;
    __syncthreads();
    unsigned len=a.stripe(p), start=g*len;
    for (unsigned j=t;j<len && start+j<a.size(p);j+=256) {
        unsigned k=key_at(a,p,start+j);
        if ((k&mask)==prefix) atomicAdd(&bins[t/64][(k>>a.shift)&255],1u);
    }
    __syncthreads();
    w.hist[g][t]=bins[0][t]+bins[1][t]+bins[2][t]+bins[3][t];
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256) void vj_ds41_iq1m_digit(Args a) {
    __shared__ unsigned totals[4];
    const unsigned p=blockIdx.y,t=threadIdx.x,lane=t%64,wave=t/64,digit=255-t;
    auto& w=a.work[p];
    const unsigned pass=a.shift/8;
    unsigned need=pass==3?a.target(p):w.need[pass+1], prefix=pass==3?0:w.threshold[pass+1];
    unsigned count=0;
#pragma unroll 8
    for (unsigned g=0;g<a.groups(p);g++) count+=w.hist[g][digit];
    unsigned sum=count;
#pragma unroll
    for (unsigned i=1;i<64;i*=2) {
        unsigned x=__shfl_up(sum,i,64);
        if (lane>=i) sum+=x;
    }
    if (lane==63) totals[wave]=sum;
    __syncthreads();
#pragma unroll
    for (unsigned i=0;i<3;i++) if (i<wave) sum+=totals[i];
    if (sum>=need && sum-count<need) {
        w.threshold[pass]=prefix|(digit<<a.shift);
        w.need[pass]=need-(sum-count);
    }
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256) void vj_ds41_iq1m_count(Args a) {
    unsigned p=blockIdx.y,g=blockIdx.x,t=threadIdx.x;
    if (g>=a.groups(p)) return;
    auto& w=a.work[p];
    unsigned len=a.stripe(p), start=g*len, gt=0,eq=0;
    for (unsigned j=t;j<len && start+j<a.size(p);j+=256) {
        unsigned k=key_at(a,p,start+j);
        gt+=k>w.threshold[0];
        eq+=k==w.threshold[0];
    }
    // At most 4096 elements per stripe, so the two 16-bit counts
    // cannot carry into each other.
    __shared__ unsigned partial[4];
    unsigned pair=(gt<<16)|eq;
    for (unsigned i=32;i;i/=2) pair+=__shfl_xor(pair,i,64);
    if (!(t%64)) partial[t/64]=pair;
    __syncthreads();
    if (!t) {
        unsigned total=partial[0]+partial[1]+partial[2]+partial[3];
        w.greater[g]=total>>16;
        w.equal[g]=total&65535;
    }
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256) void vj_ds41_iq1m_emit(Args a) {
    unsigned p=blockIdx.y,g=blockIdx.x,t=threadIdx.x,lane=t%64,wave=t/64;
    if (g>=a.groups(p)) return;
    auto& w=a.work[p];
    unsigned gt=0,eq=0;
    // Each wave obtains the same exclusive stripe offsets independently.
    for (unsigned j=lane;j<g;j+=64) { gt+=w.greater[j]; eq+=w.equal[j]; }
    for (unsigned i=32;i;i/=2) {
        gt+=__shfl_xor(gt,i,64);
        eq+=__shfl_xor(eq,i,64);
    }
    __shared__ unsigned counts[4];
    unsigned len=a.stripe(p), start=g*len;
    for (unsigned j=0;j<len;j+=256) {
        unsigned id=start+j+t;
        bool valid=id<a.size(p);
        unsigned k=valid?key_at(a,p,id):0;
        bool above=valid && k>w.threshold[0], tie=valid && k==w.threshold[0];
        uint64_t high=__ballot(above), same=__ballot(tie), lower=(1ull<<lane)-1;
        if (!lane) counts[wave]=(__popcll(high)<<16)|__popcll(same);
        __syncthreads();
        unsigned prev=0,total=0;
#pragma unroll
        for (unsigned i=0;i<4;i++) {
            if (i<wave) prev+=counts[i];
            total+=counts[i];
        }
        __syncthreads();
        unsigned higher=gt+(prev>>16)+__popcll(high&lower);
        unsigned equal=eq+(prev&65535)+__popcll(same&lower);
        bool take=above || (tie && equal<w.need[0]);
        unsigned slot=higher+(equal<w.need[0]?equal:w.need[0]);
        if (p && valid) {
            a.block(id,k,take,slot);
        } else if (!p && take) {
            if (slot<512) a.ids[slot]=id;
        }
        gt+=total>>16;
        eq+=total&65535;
    }
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256,6) void vj_ds41_iq1m_wave_score(
    const float* __restrict__ q, const uint32_t* __restrict__ keys,
    const float* __restrict__ weight, float* __restrict__ out, uint32_t n) {
    __shared__ float tile[2048];
    const unsigned tid=threadIdx.x, lane=tid&7, row=32*blockIdx.x+tid/8;
    // Tail lanes must still populate both query stripes. Use the first
    // key of this group for padding; never store the duplicate scores.
    if (32*blockIdx.x>=n) return;
    const uint32_t* key=keys+17*(row<n ? row : 32*blockIdx.x);
    // All lanes, including padded octets, publish their coefficient
    // before scoring. The low half of each wave serves both halves.
    const unsigned coefficients=vj_csa::f2u(weight[tid&31]);
    const unsigned scales=key[16];
    float k[16];
#pragma unroll
    for (unsigned j=0;j<16;j++) {
        float scale=vj_csa::e8m0_dec(uint8_t(scales>>(8*(j/4))));
        k[j]=vj_csa::e2m1_dec_lut((key[j]>>(4*lane))&15)*scale;
    }
    float sum=0;
#pragma nounroll
    for (unsigned stripe=0;stripe<2;stripe++) {
        if (stripe) __syncthreads(); // release the first 16 heads
#pragma unroll
        for (unsigned j=0;j<2;j++) {
            // Two contiguous four-float reads per lane instead of eight
            // independent addresses live beside the decoded key.
            const unsigned i=1024*j+4*tid;
            float v[4];
            __builtin_memcpy(v,q+2048*stripe+i,sizeof(v));
#pragma unroll
            for (unsigned d=0;d<4;d++)
                tile[(i&~31u)+4*((i+d)&7)+(i%32)/8]=v[d];
        }
        __syncthreads();
#pragma unroll 1
        for (unsigned h=0;h<16;h++) {
            float dot=0;
#pragma unroll
            for (unsigned j=0;j<16;j++)
                dot=fmaf(tile[128*h+32*(j/4)+4*lane+j%4],k[j],dot);
            dot=octet_sum(dot);
            // Compile with contraction off: round the term before adding.
            const auto bits=__builtin_amdgcn_readlane(coefficients,16*stripe+h);
            sum+=fmaf(dot>0?dot:0,vj_csa::u2f(bits),0.0f);
        }
    }
    if (!lane && row<n) out[row]=sum*(1.0f/64);
    __builtin_amdgcn_s_waitcnt(0);
}
