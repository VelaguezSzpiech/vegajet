// SPDX-License-Identifier: AGPL-3.0-only
// M1 only. Producer queues have already completed SYSTEM release barriers.
// Rank zero owns stream and coefficients. No peer polls or resident waves.
#include <stdint.h>
#ifndef VJ_IQ_POST_CPU
#include <hip/hip_runtime.h>
#define POST_GLOBAL __attribute__((address_space(1)))
#define POST_FN __device__ __forceinline__
#else
#define POST_GLOBAL
#define POST_FN inline
#endif
namespace vjiqpost {
struct Args { uint64_t mail,stream,post,status; };
static_assert(sizeof(Args)==32);
constexpr unsigned dim=5120, stride=5248; // padded 5120 floats and optional CSA status
POST_FN void lane(Args a,unsigned d) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const volatile float POST_GLOBAL* m=reinterpret_cast<const volatile float POST_GLOBAL*>(a.mail);
    float POST_GLOBAL* x=reinterpret_cast<float POST_GLOBAL*>(a.stream)+d;
#ifdef VJ_IQ_POST_INLINE
    // Both HC layouts start post at a 16-byte boundary. Load post
    // together, leaving comb columns streamed to bound the live set.
    using Quad = float __attribute__((ext_vector_type(4)));
    const auto* q=reinterpret_cast<const Quad POST_GLOBAL*>(a.post);
    const Quad p=q[0];
    const auto* c=reinterpret_cast<const float POST_GLOBAL*>(a.post)+4;
#else
    const float POST_GLOBAL* p=reinterpret_cast<const float POST_GLOBAL*>(a.post);
    const auto* c=p+4;
#endif
    const float f=(m[d]+m[stride+d])+m[2*stride+d];
    const float r0=x[0],r1=x[dim],r2=x[2*dim],r3=x[3*dim];
#ifndef VJ_IQ_POST_CPU
#pragma unroll
#endif
    for(unsigned k=0;k<4;k++)
        x[dim*k]=p[k]*f+(((c[k]*r0+c[4+k]*r1)+c[8+k]*r2)+c[12+k]*r3);
    if (!d && a.status) {
        const volatile uint32_t POST_GLOBAL* s=reinterpret_cast<const volatile uint32_t POST_GLOBAL*>(a.mail)+dim;
        *reinterpret_cast<uint32_t POST_GLOBAL*>(a.status)=s[0]|s[stride]|s[2*stride];
    }
}
// HC collapse uses two rounded products and two FMAs (hs42 ISA).
// Workitem d alone reads/writes all four stream elements in column d.
POST_FN float gather(Args a,unsigned d,float p0,float p1,float p2,float p3) {
    lane(a,d);
    const float POST_GLOBAL* x=reinterpret_cast<const float POST_GLOBAL*>(a.stream)+d;
    return __builtin_fmaf(p0,x[0],p1*x[dim])+__builtin_fmaf(p2,x[2*dim],p3*x[3*dim]);
}
}
#if !defined(VJ_IQ_POST_CPU) && !defined(VJ_IQ_POST_INLINE)
extern "C" __global__ __launch_bounds__(256,6) void vj_ds41_iq1m_peer_post(vjiqpost::Args a) {
    vjiqpost::lane(a,blockIdx.x*256+threadIdx.x);
}
#endif
#undef POST_GLOBAL
#undef POST_FN
