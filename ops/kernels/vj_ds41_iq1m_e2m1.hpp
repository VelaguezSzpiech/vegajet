// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Four independent E2M1 nibbles at the bottoms of four bytes. Every
// E2M1 value (including -0) has an all-zero low binary16 byte.
namespace iq_e2 {
#ifdef VJ_DS41_CSA_CPU_EMU
inline unsigned perm(unsigned hi,unsigned lo,unsigned sel) {
    unsigned y=0;
    for (unsigned j=0;j<32;j+=8) {
        unsigned b=(sel>>j)&255;
        y|=(((b<4?lo:hi)>>(8*(b&3)))&255)<<j;
    }
    return y;
}
#define IQ_E2_INLINE inline
#else
#define IQ_E2_INLINE __device__ __forceinline__
IQ_E2_INLINE unsigned perm(unsigned hi,unsigned lo,unsigned sel) {
    return __builtin_amdgcn_perm(hi,lo,sel);
}
#endif
IQ_E2_INLINE unsigned halves(unsigned x) {
    const unsigned mag=perm(0x46444240u,0x3e3c3800u,x&0x07070707u);
    return mag | ((x<<4)&0x80808080u);
}
IQ_E2_INLINE void decode(unsigned w,float scale,float* out) {
    const unsigned even=halves(w), odd=halves(w>>4);
    #pragma unroll
    for (unsigned j=0;j<4;j++) {
        const unsigned p=perm(odd,even,0x04000000u+j*0x01000100u);
        const unsigned h=p&0xff00ff00u;
        out[2*j]=float(__builtin_bit_cast(_Float16,(unsigned short)h))*scale;
        out[2*j+1]=float(__builtin_bit_cast(_Float16,(unsigned short)(h>>16)))*scale;
    }
}
#undef IQ_E2_INLINE
}
