// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
#if defined(__HIPCC__)
#define VJ_RADIX_HD __host__ __device__
#else
#define VJ_RADIX_HD
#endif
namespace vegajet::iqradix {
struct Workspace {
    uint32_t hist[256][256];
    uint32_t greater[256],equal[256];
    uint32_t threshold[4],need[4]; // separate each pass's reads and writes
};
// One problem for rows, one optional problem for 8-row maxima. The
// candidate mask is only an OUTPUT: layer 20 itself uses all rows.
struct Args {
    const float* score;
    int32_t* ids;
    uint8_t* mask;
    Workspace* work;
    uint32_t n,shift;
    VJ_RADIX_HD unsigned size(unsigned p) const { return p ? (n+7)/8 : n; }
    VJ_RADIX_HD unsigned stripe(unsigned p) const { return 256*((size(p)+65535)/65536); }
    VJ_RADIX_HD unsigned groups(unsigned p) const { return (size(p)+stripe(p)-1)/stripe(p); }
    VJ_RADIX_HD unsigned target(unsigned p) const { return p ? 2048 : 512; }
    // Emit only: reuse the digit shift word and aligned mask allocation.
    // The final (forced) block carries the total in its inclusive prefix.
    static constexpr unsigned emit_list=1;
    VJ_RADIX_HD void block(unsigned id,unsigned k,bool take,unsigned slot) const {
        if (shift==emit_list) {
            auto* list=reinterpret_cast<uint32_t*>(mask);
            if (take && slot<2048) list[slot]=id;
            if (id==size(1)-1)
                list[2048]=work[1].threshold[0]==0x007fffffu ? 0 : slot+unsigned(take);
        } else {
            for (unsigned z=0;z<8 && 8*id+z<n;z++) mask[8*id+z]=take && k!=0x007fffffu;
        }
    }
};
static_assert(sizeof(Args)==40);
static_assert(32768+2*sizeof(Workspace)<=36*5120*4);
} // namespace vegajet::iqradix
#undef VJ_RADIX_HD
