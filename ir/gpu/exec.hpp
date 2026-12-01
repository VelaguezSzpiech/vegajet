// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/gpu/bind.hpp"
#ifndef VEGAJET_CPU_ONLY
#include "core/kfd_runtime.hpp"
namespace universal::gpu {
// Single-rank synchronous executor. Caller loads the base and universal VM hsacos
// through Runtime::load_hsaco (resource gate), and exclusively owns this runtime
// and arena until destruction. The arena owns this fixed allocation: no per-run
// allocations, no rollback while work might still be in flight. Runtime outlives
// Executor. A failed transfer/dispatch poisons this instance; tear down/drain the
// runtime before reusing its arena. No silent CPU fallback and no state cache.
class Executor {
public:
    Executor(vegajet::kfd::Runtime&, size_t gpu, Program);
    CpuBindings run(const CpuBindings&);
    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;
private:
    vegajet::kfd::Runtime& runtime_;
    size_t gpu_;
    Program program_;
    uint64_t base_ = 0;
    bool poisoned_ = false;
};
} // namespace universal::gpu
#endif
