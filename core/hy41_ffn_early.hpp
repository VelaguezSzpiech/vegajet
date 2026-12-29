// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in replicated-input arm; no changes to shared, expert or control paths.
#pragma once
#include "core/hy41_ffn.hpp"
namespace vegajet::hy41 {
inline bool ffn_early_plan(Launch& x) {
    if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_ffn_in") || x.bytes!=sizeof(FfnInKA) ||
        x.block!=192 || x.gy!=1 || !x.layer || x.layer>=kLayers) return false;
    FfnInKA a{};
    std::memcpy(&a,x.ka,sizeof a);
    if (a.abi!=kQ8Abi || a.nseg!=3 || !a.done || !a.router_groups || !a.s[0].wg_end ||
        a.s[0].wg_end>=a.s[1].wg_end || a.s[1].wg_end>=a.s[2].wg_end ||
        a.s[2].wg_end!=x.gx || x.gx-a.s[1].wg_end!=a.router_groups || a.s[2].rows!=kExperts) return false;
    x.kernel="vj_hy41_ffn_early";
    return true;
}
}
