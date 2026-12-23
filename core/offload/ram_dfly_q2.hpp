// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace vegajet::ram::dfly {
// Draft experts ONLY. Tencent E2M1 nibbles (low first), E8M0 per 32.
// Output: four 16-element words, then one binary16 step per 64 in a
// separate plane. Byte j in a word holds columns j,j+4,j+8,j+12.
// dot4 lanes can extract four signed levels with a shift, mask and bias.
inline bool decode32(const uint8_t* src, uint8_t exponent, float* out) {
    constexpr float mag[]={0,.5f,1,1.5f,2,3,4,6};
    if (exponent==255) return false;
    float scale=std::ldexp(1.f,int(exponent)-127);
    for (unsigned i=0;i<32;i++) {
        unsigned c=(src[i/2]>>(4*(i%2)))&15;
        out[i]=(c&8 ? -scale : scale)*mag[c&7];
    }
    return true;
}
inline bool pack(const uint8_t* src,const uint8_t* exp,size_t n,uint32_t* words,_Float16* scales) {
    if (!src || !exp || !words || !scales || !n || n%64) return false;
    for (size_t g=0;g<n/64;g++) {
        float x[64];
        if (!decode32(src+32*g,exp[2*g],x) || !decode32(src+32*g+16,exp[2*g+1],x+32)) return false;
        float energy=0;
        for (auto v:x) energy+=v*v;
        if (!std::isfinite(energy)) return false;
        float step=std::sqrt(energy/256.f);
        // Lloyd updates for a symmetric, equally spaced four-level codebook.
        for (int it=0;it<4;it++) {
            float dot=0, norm=0;
            for (float v:x) {
                float level=std::fabs(v)>2*step ? 3.f : 1.f;
                dot+=std::fabs(v)*level;
                norm+=level*level;
            }
            step=dot/norm;
        }
        if (step>65504) return false;
        scales[g]=_Float16(step);
        step=float(scales[g]);
        for (unsigned j=0;j<4;j++) {
            uint32_t w=0;
            for (unsigned i=0;i<16;i++) {
                float v=x[16*j+i];
                // Alternate exact zeros rather than adding a DC component.
                bool neg=v<0 || (v==0 && (i&1));
                unsigned hi=std::fabs(v)>2*step;
                w|=(neg ? 1-hi : 2+hi)<<(8*(i%4)+2*(i/4));
            }
            words[4*g+j]=w;
        }
    }
    return true;
}
inline float unpack(const uint32_t* words,const _Float16* scales,size_t i) {
    unsigned code=(words[i/16]>>(8*(i%4)+2*((i/4)%4)))&3;
    return float(int(code)*2-3)*float(scales[i/64]);
}
} // namespace vegajet::ram::dfly
