// SPDX-License-Identifier: AGPL-3.0-only
// Internal execution facade. Device-only users include core/kfd_device.hpp.
#pragma once
#include "core/kfd_device.hpp"
#include "ops/layer_plan.hpp"
#include "ops/op_desc.hpp"
#include <functional>

namespace vegajet::kfd {
struct OpDispatchSpec {
    const LoadedKernel* kernel = nullptr;
    uint32_t grid_x = 0, grid_y = 1, grid_z = 1;
    uint32_t block_x = 256, block_y = 1, block_z = 1;
    const void* kernargs = nullptr;
    size_t kernarg_bytes = 0;
    uint32_t dynamic_lds_bytes = 0;
    bool skip = false;
};

struct ExecuteStats {
    uint32_t ops_enqueued = 0;
    uint32_t ops_skipped = 0;
    uint32_t allreduce_ops = 0;
    uint32_t gpus_touched_mask = 0;
};

using OpBinderFn = std::function<bool(size_t gpu_idx, const ops::PlannedOp& pop, OpDispatchSpec& out, std::string* err)>;

class Runtime : public Device {
public:
    bool execute(const ops::OpGraph& graph, std::string* err);
    // Descriptor-driven executor consuming ops::StepPlan (from ops::build_step_plan): resolves per-op
    // kernel/grid/kernargs via `binder`, skips AllReduce cleanly when num_gpus() <= 1, enforces
    // private_segment_fixed_size == 0, respects barrier bits, and optionally submits + waits all touched GPUs.
    bool execute_plan(const ops::StepPlan& plan, const OpBinderFn& binder,
                      bool submit_and_wait = true, ExecuteStats* stats = nullptr, std::string* err = nullptr);

};
} // namespace vegajet::kfd
