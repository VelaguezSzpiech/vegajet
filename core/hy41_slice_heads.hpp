// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_step.hpp"
#include "core/hy41_q8_plan.hpp"
#include <cstring>
namespace vegajet::hy41 {
// Plain, one-row launch only; replace before dense_fast. A false result for
// q_b, k_b or values is a refused arm, not a request for a silent fallback.
inline bool slice_head(Launch& x) {
    if (!x.what || !x.kernel || x.gy!=1) return false;
    if (!std::strcmp(x.what,"q_b")) {
        DenseKA d{};
        if (std::strcmp(x.kernel,"vj_hy41_dense") || x.bytes!=sizeof d) return false;
        std::memcpy(&d,x.ka,sizeof d);
        if (d.M!=1 || d.flags || d.fmt!=kQ8_0 || d.cols!=1024 || !d.rows || d.rows%256 || d.rows>32*256 || !d.w || !d.x || !d.y) return false;
        Q8Args q{}; unsigned n=0;
        if (!q8_plan({{d.rows,1,kQ8Store,kFmtQ8,d.w,d.x,d.y}},4,480,q,n) || n!=480) return false;
        static_assert(sizeof q<=sizeof x.ka);
        x.kernel="vj_hy41_q8_row1_nb8"; x.block=128; x.gx=n; x.bytes=sizeof q;
        std::memcpy(x.ka,&q,sizeof q);
    } else if (!std::strcmp(x.what,"k_b")) {
        AbsorbKA a{};
        if (std::strcmp(x.kernel,"vj_hy41_absorb") || x.bytes!=sizeof a || x.block!=1024) return false;
        std::memcpy(&a,x.ka,sizeof a);
        if (!a.q || !a.k_b || !a.rope || !a.qh || !a.nh || a.nh>32 || x.gx!=a.nh) return false;
        x.kernel="vj_hy41_q8_k8"; x.gx=a.nh*16; x.block=256;
    } else if (!std::strcmp(x.what,"values")) {
        ValuesKA a{};
        if (std::strcmp(x.kernel,"vj_hy41_values") || x.bytes!=sizeof a || x.block!=256) return false;
        std::memcpy(&a,x.ka,sizeof a);
        if (!a.lat || !a.v_b || !a.gate || !a.o || !a.nh || a.nh>32 || x.gx!=a.nh*64) return false;
        x.kernel="vj_hy41_q8_v16"; x.gx=a.nh*16;
    } else return false;
    return true;
}
} // namespace vegajet::hy41
