// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_step.hpp"
#include "core/hy41_slice.hpp"
#include <cstring>
namespace vegajet::hy41 {
// Replaces exactly the plain attend dispatch for one row, preserving the original
// cache, qh, selection and lat. Barrier before each dispatch and before values.
// Return 0 on an invalid arm (fatal), 1 for direct output or 2 for tile + fold.
inline unsigned slice_step(const Launch& x, uint64_t tmp, size_t capacity, Launch (&pair)[2]) {
    if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_attend") || x.gy != 1 || x.block != 256 || x.bytes != sizeof(AttendKA)) return 0;
    AttendKA a;
    std::memcpy(&a,x.ka,sizeof a);
    SliceKA b;
    if (x.gx != a.nh || !slice_plan(a,tmp,capacity,b)) return 0;
    static_assert(sizeof b <= sizeof x.ka);
    pair[0] = {"vj_hy41_slice",a.nh*b.tiles,1,1024,sizeof b,x.layer,x.what,{}};
    std::memcpy(pair[0].ka,&b,sizeof b);
    if (b.tiles == 1) return 1;
    pair[1] = {"vj_hy41_slice_fold",a.nh,1,512,sizeof b,x.layer,x.what,{}};
    std::memcpy(pair[1].ka,&b,sizeof b);
    return 2;
}
} // namespace vegajet::hy41
