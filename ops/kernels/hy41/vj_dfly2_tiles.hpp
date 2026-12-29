// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace vegajet::b6 {
// W11 engine_f3 expert jobs. GU grid (4*M,I/64), Down (M,5120/64),
// 256 threads. All pointers rank-local. I in {640,768,896}, M=6.
// First 3*M jobs are selected, remaining M shared. Quantized activations
// signed int8 with one float scale per 32 consecutive elements.
struct Gu {
    uint64_t experts,shared1,scale1,shared3,scale3,ids,xq,xs,eq,es;
    uint32_t inter,rows;
};
struct Down {
    uint64_t experts,shared2,scale2,ids,weights,eq,es,output;
    uint32_t inter,rows;
};
static_assert(sizeof(Gu)==88 && sizeof(Down)==72);
#ifdef __HIP_DEVICE_COMPILE__
#define VJ_TILE __device__ __forceinline__
VJ_TILE uint32_t perm(uint32_t hi,uint32_t lo,uint32_t c) { return __builtin_amdgcn_perm(hi,lo,c); }
#else
#define VJ_TILE inline
VJ_TILE uint32_t perm(uint32_t hi,uint32_t lo,uint32_t c) {
    uint64_t table=(uint64_t(hi)<<32)|lo;
    uint32_t v=0;
    for (unsigned j=0;j<32;j+=8) v|=uint32_t((table>>(8*((c>>j)&7)))&255)<<j;
    return v;
}
#endif
VJ_TILE uint32_t q2(uint32_t w,unsigned j) {
    return perm(0,0x0301fffdu,(w>>(2*j))&0x03030303u);
}
VJ_TILE uint32_t half_scale(unsigned e) {
    return e<2 ? (0x00200000u<<e) : ((e-1)<<23);
}
VJ_TILE uint32_t fp4(uint32_t w,unsigned j) {
    uint32_t c=w>>(4*j);
    uint32_t mag=perm(0x0c080604u,0x03020100u,c&0x07070707u);
    uint32_t sign=(c>>3)&0x01010101u;
    uint32_t neg=(0x80808080u-sign)&0x7f7f7f7fu;
    return ((mag|0x80808080u)-((mag&neg)<<1))^0x80808080u;
}
#undef VJ_TILE
} // namespace vegajet::b6
