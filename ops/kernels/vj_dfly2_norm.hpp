// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace vegajet::b6 {
// FP32 inputs. QKV: first rows WGs normalize 1280 Q elements to Q8,
// next rows WGs normalize/rotate 512 KV elements and publish phase.
// Pair: concat separately normalized hidden and decoded embedding, Q8.
// Final: RMS into y. qkv y and phase always point to slot zero.
struct Norm {
    enum : unsigned { qkv,pair,final_rms };
    uint64_t x,w,x2,w2,q,s,y,freq,phase;
    uint32_t mode,rows,stride,pos,slot,pad;
    unsigned groups() const { return mode==final_rms?rows:2*rows; }
    bool ready() const {
        if (!x || !w || (rows!=6 && rows!=1) || (x|w|x2|w2|q|s|y|freq|phase)%4) return false;
        if (mode==final_rms) return y && stride==5120;
        if (!q || !s || !w2) return false;
        if (mode==pair) return rows==1 && x2 && stride==5120;
        return mode==qkv && y && phase && freq && pos && pos<=1048576-6 && slot<=6-rows &&
               ((rows==1 && stride==1856) || (rows==6 && stride==1792));
    }
};
static_assert(sizeof(Norm)==96);
} // namespace vegajet::b6
