// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/planner.hpp"
#include <future>
namespace vegajet::cut {
// Owning request/result buffers, FP32; one summed hidden-width output per request.
struct Request {
    uint32_t layer = 0;
    std::vector<uint32_t> experts;
    std::vector<float> hidden;
};
struct Result { status::Error error; std::vector<float> hidden; };
// VJ-208 async adapter contract; existing offload::ExpertExecutor remains synchronous.
// submit takes ownership; future completion releases resources. Backend outlives futures.
// Unsupported tiers must return status::ErrorCode::Unsupported, never silently fall back.
class OffloadBackend {
public:
    virtual ~OffloadBackend() = default;
    virtual std::future<Result> submit(Request request) = 0;
};
// Explicitly estimate-only VJ-207 facade, identical solver for pack/fit/cut.
inline Plan estimate(const planning::ModelBudget& model, const HwProfile& hw,
                     const planning::Options& options = {}) {
    return planning::solve(model, hw, options);
}
} // namespace vegajet::cut
