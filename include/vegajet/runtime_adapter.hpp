// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "vegajet/feature_registry.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace vegajet::runtime {

enum class HookStage {
    PreLoad = 0,
    Load = 1,
    Transport = 2,
    PostLoad = 3,
};

const char* stage_name(HookStage stage);

struct LoadPlanRequest {
    std::string model_path;
    std::string backend_name;
    uint32_t tp = 1;
    std::vector<std::string> requested_features;
};

struct HookValidationResult {
    bool ok = false;
    std::string diagnostic;
};

// Descriptor and capability/description callbacks for a feature runtime hook.
struct AdapterHook {
    std::string feature_id;
    HookStage stage = HookStage::PreLoad;
    bool is_stub = true;

    std::function<HookValidationResult(const LoadPlanRequest&,
                                       const vegajet::features::BackendDescriptor&)>
        validate_fn;

    std::function<std::string(const LoadPlanRequest&,
                              const vegajet::features::BackendDescriptor&)>
        describe_fn;

    HookValidationResult validate(const LoadPlanRequest& request,
                                  const vegajet::features::BackendDescriptor& backend) const;

    std::string describe(const LoadPlanRequest& request,
                         const vegajet::features::BackendDescriptor& backend) const;
};

struct ResolvedHookStep {
    std::string feature_id;
    std::string feature_name;
    HookStage stage = HookStage::PreLoad;
    vegajet::features::FeatureStatus status =
        vegajet::features::FeatureStatus::CodeCompleteUnwired;
    bool is_stub = true;
    std::string description;
};

struct RuntimeValidationResult {
    bool ok = false;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
};

struct ResolvedLoadPlan {
    bool ok = false;
    std::string model_path;
    uint32_t tp = 1;
    vegajet::features::BackendDescriptor backend;
    std::vector<ResolvedHookStep> steps;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
};

// Thin shared runtime seam connecting FeatureRegistry to load/transport/backend hooks.
class RuntimeAdapter {
public:
    enum class InitMode {
        Empty,
        Defaults,
    };

    // Process-wide adapter backed by FeatureRegistry::instance() with default stubs.
    static RuntimeAdapter& instance();

    // Construct an adapter backed by `registry` (caller must keep `registry` alive).
    explicit RuntimeAdapter(const vegajet::features::FeatureRegistry& registry,
                            InitMode mode = InitMode::Defaults);

    RuntimeAdapter(const RuntimeAdapter&) = delete;
    RuntimeAdapter& operator=(const RuntimeAdapter&) = delete;

    // Register or replace a hook keyed by `hook.feature_id` (case-insensitive).
    // Returns false if `hook.feature_id` is empty.
    bool register_hook(AdapterHook hook);

    // Lookup a registered hook by feature ID (case-insensitive).
    std::optional<AdapterHook> find_hook(const std::string& feature_id) const;

    // List all registered hooks in deterministic (stage, feature_id) order.
    std::vector<AdapterHook> list_hooks() const;

    // Validate a request against FeatureRegistry and registered hooks (fails closed).
    RuntimeValidationResult validate_request(const LoadPlanRequest& request) const;

    // Resolve an ordered load/transport execution plan (PreLoad -> Load -> Transport -> PostLoad).
    ResolvedLoadPlan resolve_plan(const LoadPlanRequest& request) const;

    // Deterministic JSON serialization of registered hooks.
    std::string to_json() const;

    // Deterministic JSON serialization of a resolved load plan.
    static std::string plan_to_json(const ResolvedLoadPlan& plan);

private:
    const vegajet::features::FeatureRegistry& registry_;
    mutable std::mutex mu_;
    std::vector<AdapterHook> hooks_;
};

} // namespace vegajet::runtime
