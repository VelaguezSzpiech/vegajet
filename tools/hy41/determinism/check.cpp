// SPDX-License-Identifier: AGPL-3.0-only
#include "tools/hy41_determinism.hpp"
#include <algorithm>
#include <cassert>
#include <limits>
using namespace vegajet::hy41;

int main() {
    // All lengths, both supported allocations and the intermediate Q6 format.
    uint64_t checked = 0;
    for (uint32_t fmt : {far::kFar5, far::kFar6, far::kFar8}) {
        for (uint32_t n = 1; n <= kMaxContext; ++n) {
            const auto v = diagnostic::padded_span(n, fmt);
            const uint32_t first = ((n-1)/64u)*64u;
            const uint32_t boundary = first + 64u;
            if (n <= kTopPositions || boundary == n) {
                assert(v.bytes == 0 && v.offset == 0);
            } else {
                const auto stride = far::record(fmt);
                // No retained prefix bytes and no records outside this tile.
                assert(v.offset >= far::packed_bytes(first, fmt));
                assert(v.offset + v.bytes == far::packed_bytes(boundary, fmt));
                assert(v.offset % 4 == 0 && v.bytes % 4 == 0 && v.bytes <= 16u*stride);
                for (uint32_t m=first; m < boundary; m+=kPool) {
                    const auto off = far::packed_bytes(m, fmt);
                    const bool touched = off >= v.offset && off < v.offset + v.bytes;
                    assert(touched == (m + kPool > n));
                }
            }
            ++checked;
        }
    }
    fprintf(stderr, "PASS %llu padding range checks\n", (unsigned long long)checked);
    const std::vector<uint32_t> input(2633, 44u);
    setenv("HY41_TRACE_COMMITTED","1",1);
    diagnostic::Trace trace("ask-test",input,true);
    trace.begin(input,262144,2,8,false,0,"miss","off");
    const uint32_t words[] = {42,40322,80577};
    float values[] = {2,2,1};
    assert(trace.row(false,2633,42,values,words));
    assert(!trace.row(true,2633,40322,values,words));  // greedy ties prefer lower rank
    assert(trace.row(true,2633,42,values,words));
    assert(!trace.row(true,2633,42,values,words));    // duplicate commit
    values[2]=std::numeric_limits<float>::quiet_NaN();
    assert(!trace.row(true,2634,42,values,words));
    values[2]=3;
    assert(trace.row(true,2634,80577,values,words));
    assert(!trace.end(3,"length",0,0));
    assert(trace.end(2,"length",0,0));
    unsetenv("HY41_TRACE_COMMITTED");
    assert(!diagnostic::Trace("disabled",input,true).active);
}
