// SPDX-License-Identifier: AGPL-3.0-only
// Q_A RMS and KV RMS -> adjacent tail RoPE -> exact E4M3/UE8M0 window.
// Host provides the same sin/cos table as the scalar path. No BF16 staging.
#include "vj_ds41_iq1m_prepare.hpp"
#include "vj_ds41_csa_common.hpp"
namespace vjiqprep {
VJ_CSA_HD float inverse(double ss,unsigned n,float eps) {
    // Match the reference's float conversion before eps, sqrt and reciprocal.
    const float mean=float(ss/double(n))+eps;
    const float root=float(__builtin_sqrt(double(mean)));
    return float(1.0/double(root));
}
VJ_CSA_HD void rotate(float& x,float& y,float c,float s) {
    const float a=x*c-y*s;
    y=x*s+y*c;
    x=a;
}
VJ_CSA_HD uint8_t scale(float mx,float& s) {
    return vj_csa::e8m0_ceil_byte(fmaxf(mx,1.e-4f)*(1.f/448.f),&s);
}
VJ_CSA_HD uint8_t encode(float x,float s) {
    return vj_csa::e4m3_enc(x/s); // e4m3_enc saturates at +/-448
}
#ifndef VJ_DS41_CSA_CPU_EMU
__device__ __forceinline__ float rms(double sum,double* partial,unsigned n,float eps) {
    const unsigned i=threadIdx.x;
    #pragma unroll
    for (unsigned d=32;d;d>>=1) sum+=__shfl_xor(sum,d);
    if (!(i&63)) partial[i>>6]=sum;
    __syncthreads();
    return inverse((partial[0]+partial[1])+(partial[2]+partial[3]),n,eps);
}
#endif
} // namespace vjiqprep
#ifndef VJ_DS41_CSA_CPU_EMU
extern "C" __global__ __launch_bounds__(256,6)
void vj_ds41_iq1m_prepare(vjiqprep::Args a) {
    using namespace vjiqprep;
    __shared__ double partial[4];
    const unsigned i=threadIdx.x;
    const auto raw=reinterpret_cast<csa_gcf32*>(a.raw);
    if (!blockIdx.x) {
        const auto w=reinterpret_cast<csa_gcf32*>(a.qa_weight);
        auto out=reinterpret_cast<csa_gf32*>(a.out);
        double sum=0;
        float x[5];
        #pragma unroll
        for (unsigned j=0;j<5;++j) {
            x[j]=raw[i+j*256];
            sum+=double(x[j])*x[j];
        }
        const float inv=rms(sum,partial,1280,a.eps);
        #pragma unroll
        for (unsigned j=0;j<5;++j) out[i+j*256]=(x[j]*inv)*w[i+j*256];
    } else {
        const auto w=reinterpret_cast<csa_gcf32*>(a.kv_weight);
        auto out=reinterpret_cast<csa_gu8*>(a.out+5120);
        float x=raw[1280+2*i],y=raw[1281+2*i];
        const float inv=rms(double(x)*x+double(y)*y,partial,512,a.eps);
        x=(x*inv)*w[2*i];
        y=(y*inv)*w[2*i+1];
        if (i>=224) {
            const auto cs=reinterpret_cast<csa_gcf32*>(a.cs)+2*(i-224);
            rotate(x,y,cs[0],cs[1]);
        }
        float mx=fmaxf(fabsf(x),fabsf(y));
        #pragma unroll
        for (unsigned d=8;d;d>>=1) mx=fmaxf(mx,__shfl_xor(mx,d));
        float s;
        const uint8_t sc=scale(mx,s);
        if (!(i&15)) out[512+(i>>4)]=sc;
        out[2*i]=encode(x,s);
        out[2*i+1]=encode(y,s);
    }
}
#endif
