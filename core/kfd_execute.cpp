// SPDX-License-Identifier: AGPL-3.0-only
// Engine-side plan execution; deliberately excluded from libvegajet_kfd.
#include "core/kfd_runtime.hpp"

namespace vegajet::kfd {
#ifdef VEGAJET_CPU_ONLY
bool Runtime::execute(const ops::OpGraph&, std::string* err) {
    if (err) *err = "op graphs cannot execute in a CPU-only build";
    return false;
}
bool Runtime::execute_plan(const ops::StepPlan&, const OpBinderFn&, bool, ExecuteStats*, std::string* err) {
    if (err) *err = "step plans cannot execute in a CPU-only build";
    return false;
}
#else
bool Runtime::execute(const ops::OpGraph& graph, std::string* err) {
    if (!open_) {
        if (err) *err = "Runtime is not open";
        return false;
    }
    const size_t ng = devices_.size();
    for (const auto& op : graph) {
        const char* sym = ops::kernel_symbol(op.kind);
        if (!sym || !sym[0]) {
            if (err) *err = "Missing kernel symbol for op " + std::string(ops::op_name(op.kind));
            return false;
        }
        if (op.kind == ops::OpKind::AllReduce) {
            if (ng <= 1) continue; // N == 1 cleanly bypasses AllReduce
            for (size_t g = 0; g < ng; ++g) {
                if ((op.gpu & (1u << g)) == 0u) continue;
                if (g >= kernels_.size()) {
                    if (err) *err = "AllReduce rank out of range";
                    return false;
                }
            }
        } else if (op.gpu >= ng) {
            if (err)
                *err =
                    "Op " + std::string(ops::op_name(op.kind)) + " targets invalid GPU rank " + std::to_string(op.gpu);
            return false;
        }
    }
    return true;
}

bool Runtime::execute_plan(const ops::StepPlan& plan, const OpBinderFn& binder, bool submit_and_wait,
                           ExecuteStats* stats, std::string* err) {
    if (!open_) {
        if (err) *err = "Runtime is not open";
        return false;
    }
    if (!binder) {
        if (err) *err = "Runtime::execute_plan requires a non-null OpBinderFn";
        return false;
    }
    ExecuteStats st{};
    const size_t ng = devices_.size();
    auto dispatch_one = [&](size_t g, const ops::PlannedOp& pop) -> bool {
        if (g >= ng) {
            if (err) *err = "StepPlan rank " + std::to_string(g) + " >= num_gpus (" + std::to_string(ng) + ")";
            return false;
        }
        OpDispatchSpec spec{};
        if (!binder(g, pop, spec, err)) return false;
        if (spec.skip) {
            ++st.ops_skipped;
            return true;
        }
        if (!spec.kernel || spec.grid_x == 0u) {
            if (err)
                *err = "OpBinder returned null kernel or zero grid_x for " + std::string(ops::op_name(pop.op.kind));
            return false;
        }
        if (spec.kernel->private_segment_fixed_size != 0u) {
            if (err) *err = "FATAL: refusing to dispatch spilled kernel '" + spec.kernel->name + "'";
            return false;
        }
        if (!enqueue_kernel(g, *spec.kernel, spec.grid_x, spec.grid_y, spec.grid_z, spec.block_x, spec.block_y,
                            spec.block_z, spec.kernargs, spec.kernarg_bytes, pop.barrier, spec.dynamic_lds_bytes)) {
            if (err) *err = "enqueue_kernel failed for " + spec.kernel->name;
            return false;
        }
        ++st.ops_enqueued;
        st.gpus_touched_mask |= (1u << g);
        return true;
    };

    for (const auto& pop : plan.ops) {
        if (pop.op.kind == ops::OpKind::AllReduce) {
            if (ng <= 1u) {
                ++st.ops_skipped;
                continue;
            }
            ++st.allreduce_ops;
            for (size_t g = 0; g < ng; ++g) {
                if ((pop.op.gpu & (1u << g)) == 0u) continue;
                if (!dispatch_one(g, pop)) return false;
            }
        } else {
            if (!dispatch_one(pop.op.gpu, pop)) return false;
        }
    }

    if (submit_and_wait) {
        for (size_t g = 0; g < ng; ++g) {
            if ((st.gpus_touched_mask & (1u << g)) == 0u) continue;
            if (!submit_batch(g)) {
                if (err) *err = "submit_batch failed on GPU " + std::to_string(g);
                return false;
            }
        }
        for (size_t g = 0; g < ng; ++g) {
            if ((st.gpus_touched_mask & (1u << g)) == 0u) continue;
            if (!wait_idle(g)) {
                if (err) *err = "wait_idle failed on GPU " + std::to_string(g);
                return false;
            }
        }
    }
    if (stats) *stats = st;
    return true;
}

#endif
} // namespace vegajet::kfd
