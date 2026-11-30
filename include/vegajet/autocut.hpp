// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/planner.hpp"
#include "vegajet/offload.hpp"
namespace vegajet::cut {
// Explicitly estimate-only VJ-207 facade, identical solver for pack/fit/cut.
inline Plan estimate(const planning::ModelBudget& model, const HwProfile& hw,
                     const planning::Options& options = {}) {
    return planning::solve(model, hw, options);
}
} // namespace vegajet::cut
