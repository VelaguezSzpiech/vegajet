// SPDX-License-Identifier: AGPL-3.0-only
// Exercise both phases of the real trace formatter, including guard checks.
#include "tools/hy41_determinism.hpp"
#include <cassert>
#include <numeric>
using namespace vegajet::hy41;

struct Buffers {
    uint64_t raw[kLayers]{},keys[kLayers]{},screen[kLayers]{};
    uint64_t sparse[kLayers]{},window[kLayers]{},packed[kLayers]{};
};

int main() {
    setenv("HY41_TRACE_COMMITTED","2",1);
    const std::vector<uint32_t> ids(2633, 44u);
    diagnostic::Trace trace("ask-detail",ids,true);
    assert(trace.details && trace.active);
    const uint32_t words[]{42,40322,80577};
    const float values[]{2,2,1};
    trace.begin(ids,262144,1,8,false,0,"miss","off");
    constexpr uint32_t p = 2632;
    Buffers b{};
    for (uint32_t l = 0; l < kLayers; ++l) {
        b.raw[l] = b.keys[l] = b.screen[l] = 4;
        b.window[l] = b.packed[l] = 4;
    }
    uint32_t picks[kTopPools];
    std::iota(picks,picks+kTopPools,0u);
    picks[kTopPools-1] = p/kPool;
    auto read = [&](uint32_t c, void* dst, uint64_t va, uint64_t n) {
        assert(c < kCards);
        if (va == 8) {
            assert(n == sizeof picks);
            memcpy(dst,picks,n);
        } else {
            const uint32_t key = key_row((p + 1)/kPool-1);
            assert((n == kCacheRowBytes && va == 4 + p%kWindowRing*kCacheRowBytes) ||
                   (n == 512 && va == 4 + p%kRawRing*512) ||
                   (n == 512 && va == 4 + key*512) ||
                   (n == kScreenBytes && va == 4 + key*kScreenBytes) ||
                   (n == far::record(far::kFar8) && va == 4 + (p/kPool-far::kFirstPool)*n));
            memset(dst,int(c),n);
        }
        return true;
    };
    for (const char* phase : {"reader","verify"}) {
        assert(trace.row(phase[0]=='v', p+1, 42,values,words));
        for (uint32_t c = 0; c < kCards; ++c) {
            assert(trace.tile(phase,p,c,b,b.packed,far::kFar8,read));
            assert(trace.selection(phase,p,c,8,read));
        }
    }
    picks[100] = 42;
    assert(!trace.selection("verify",p,0,8,read));
    picks[100] = 100;
    picks[kTopPools-1]++;
    assert(!trace.selection("verify",p,0,8,read));
    assert(!trace.selection("verify",p,0,0,read));
    assert(trace.end(1,"length",0,0));
}
