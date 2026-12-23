// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vj_ds41_fitq_verify.hpp"
namespace fitq_verify {
// Walk token masks once. Before the first occurrence there are no stores;
// duplicate slots (including within-token duplicates) leave owner[] untouched.
template<class In, class Out>
#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
void router_group(In ids, U p, U m, U experts, Out g) {
    const U id = ids[p];
    g->id = id;
    U n = 0;
    if (id < experts) {
        for (U t = 0; t < m; ++t) {
            U mask = 0;
#pragma unroll
            for (U j = 0; j < slots; ++j)
                if (ids[t * slots + j] == id) mask |= 1u << j;
            if (!mask) continue;
            if (!n && t * slots + __builtin_ctz(mask) != p) break;
            g->owner[n++] = (t << 8) | mask;
        }
    }
    g->count = n;
}
}
