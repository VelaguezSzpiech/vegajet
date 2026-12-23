// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_dfly_image.hpp"
#include "ops/kernels/vj_dfly2_tiles.hpp"

namespace vegajet::ram::dfly {
// Two adjacent packets per rank. Emit between W11's on-device top-three
// router and the TP push/post. No CPU readback or SDMA dependency here.
struct Jobs {
    b6::Gu gu{};
    b6::Down down{};
    bool valid(unsigned n) const {
        if (gu.rows!=6 || down.rows!=6 || gu.inter!=n || down.inter!=n ||
            gu.experts!=down.experts || gu.ids!=down.ids || gu.eq!=down.eq || gu.es!=down.es) return false;
        if (gu.experts%16) return false;
        for (auto v:{gu.experts,gu.shared1,gu.scale1,gu.shared3,gu.scale3,gu.ids,gu.xq,gu.xs,
                     gu.eq,gu.es,down.shared2,down.scale2,down.weights,down.output}) if (!v || v%4) return false;
        return true;
    }
};

template<class Device>
bool stage_moe(Device& dev,const std::array<Jobs,3>& jobs,unsigned layer,bool fp4) {
    if (layer>=3 || dev.devices().size()!=3 || dev.drain_requested()) return false;
    const char* gu=fp4?"vj_dfly2_fp4_gu":"vj_dfly2_q2_gu";
    const char* dn=fp4?"vj_dfly2_fp4_down":"vj_dfly2_q2_down";
    for (unsigned r=0;r<3;r++) if (!jobs[r].valid(inter[layer][r]) || !dev.get_kernel(r,gu) || !dev.get_kernel(r,dn)) return false;
    for (unsigned r=0;r<3;r++) {
        const auto& j=jobs[r];
        // KFD grid sizes are work items, not HIP block counts.
        if (!dev.enqueue_kernel(r,*dev.get_kernel(r,gu),24*256,j.gu.inter/64,1,256,1,1,&j.gu,sizeof j.gu,true) ||
            !dev.enqueue_kernel(r,*dev.get_kernel(r,dn),6*256,hidden/64,1,256,1,1,&j.down,sizeof j.down,true)) return false;
    }
    return true; // Caller owns submission, drain and all error teardown.
}
} // namespace vegajet::ram::dfly
