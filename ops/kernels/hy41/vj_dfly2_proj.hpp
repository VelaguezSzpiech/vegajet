// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace vegajet::b6 {
// W11 Q8 dense tiles. Each block of 256 threads computes 64 output
// coordinates across M=1 or 6. Input group width K, row stride xstride;
// for wo_a each group of 1024 outputs moves one group in the input.
struct Proj {
    uint64_t codes,scales,xq,xs,y,yq,ys;
    uint32_t cols,xstride,ystride,group,add,pad;
    bool ready(unsigned rows) const {
        return codes && scales && xq && xs && !(codes%16) && !((scales|xq|xs|y|yq|ys)%4) &&
               rows && !(rows%64) && rows<=32768 && cols && !(cols%256) && cols<=10240 &&
               (group==0 || (group==1024 && rows%1024==0)) && xstride>=(group?rows/group:1)*cols &&
               xstride<=32768 && xstride%32==0 && ystride>=rows && ystride<=32768 && ystride%32==0 &&
               ((y && !yq && !ys && add<=1) || (!y && yq && ys && !add));
    }
};
static_assert(sizeof(Proj)==80);
} // namespace vegajet::b6
