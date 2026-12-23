// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace vegajet::b6 {
// W11: X[6][4][5120], col[6][5120], z[6][24]. Pre also prepares
// normalized col for attention/FFN and optionally the FP32 router input.
struct Pre {
    uint64_t x,col,fn,norm,z,q,s,router;
};
// partial must be the completed target-engine TP3 sum in rank order.
struct Post {
    uint64_t x,col,z,scale,base,partial;
};
static_assert(sizeof(Pre)==64 && sizeof(Post)==48);
} // namespace vegajet::b6
