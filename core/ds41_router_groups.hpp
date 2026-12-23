// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_verify_router_onepass.hpp"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include <cstring>

namespace vjds41verifyonepass {
// A logits-only tile (pad=1) is never the route publisher.
inline bool publishes_routes(const Args& a) {
    return (a.pad == 0 || a.pad == 2) && a.n_experts >= kTopK && a.n_experts <= kMaxRows;
}

// Fold only adjacent packets, before recording the epoch patch and template.
// The checked FITQ binding remains the sole source of the rank's table VA.
template<class Dispatch, class Steps>
bool fold_groups(Dispatch& d, Steps& steps, uint64_t router, uint64_t prep, unsigned m) {
    if (!router || !prep || d.kernel_object != router || d.kernarg_bytes != sizeof(WideArgs) ||
        !d.barrier || d.system_collective || d.wg_x != kThreads || d.grid_y != 1 || steps.size() < 2 ||
        steps.front().kernel_object != prep || steps.front().args.size() != sizeof(fitq_verify::Prep)) return false;
    WideArgs w;
    fitq_verify::Prep p;
    std::memcpy(&w, d.kernarg, sizeof w);
    std::memcpy(&p, steps.front().args.data(), sizeof p);
    const auto& a = w.route;
    if (!publishes_routes(a) || w.groups_out || w.reserved || !p.groups || (p.groups & 3) ||
        !p.ids || p.ids != a.ids || a.slot_stride != 6 || !a.count || p.m != m || a.M != m ||
        m < 2 || m > 12 || a.n_experts != p.experts ||
        d.grid_x != kThreads * (a.pad ? m : (p.experts + 3) / 4)) return false;
    w.groups_out = p.groups;
    std::memcpy(d.kernarg, &w, sizeof w);
    steps.erase(steps.begin());
    steps.front().barrier = true;
    return true;
}
}
