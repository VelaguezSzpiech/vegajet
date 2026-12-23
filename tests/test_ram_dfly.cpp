// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_dfly_q2.hpp"
#include <cassert>
#include <vector>
using namespace vegajet::ram::dfly;
// CPU-only bridge for comparison with w11's independent PyTorch reference.
extern "C" bool test_draft(const uint8_t* src,const uint8_t* exp,size_t n,float* dst,bool q2) {
    if (!n || n%64) return false;
    if (!q2) {
        for (size_t j=0;j<n/32;j++) if (!decode32(src+16*j,exp[j],dst+32*j)) return false;
        return true;
    }
    std::vector<uint32_t> words(n/16);
    std::vector<_Float16> scales(n/64);
    if (!pack(src,exp,n,words.data(),scales.data())) return false;
    for (size_t j=0;j<n;j++) dst[j]=unpack(words.data(),scales.data(),j);
    return true;
}
int main() {
    uint8_t codes[32], exp[]={127,127};
    for (auto& c:codes) c=0xd2; // +1, -3
    uint32_t words[4]; _Float16 step;
    assert(pack(codes,exp,64,words,&step) && step==1);
    for (auto w:words) assert(w==0x00aa00aa);
    for (size_t j=0;j<64;j++) assert(unpack(words,&step,j)==(j%2 ? -3 : 1));
    assert(!pack(codes,exp,63,words,&step));
    exp[1]=255;
    assert(!pack(codes,exp,64,words,&step));
}
