// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/runtime_adapter.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

bool contains_substr(const std::vector<std::string>& items, const std::string& needle) {
    for (const auto& s : items) {
        if (s.find(needle) != std::string::npos) return true;
    }
    return false;
}

} // namespace

int main() {
    try {
        using namespace vegajet::features;
        using namespace vegajet::runtime;

        // 1. Canonical singleton pre-registers capability-checking stubs for all 6 unwired features.
        const RuntimeAdapter& canonical = RuntimeAdapter::instance();
        const std::vector<std::string> required_hooks = {
            "VJ-201", "VJ-304", "VJ-306", "VJ-309", "VJ-400", "VJ-402"
        };
        for (const auto& id : required_hooks) {
            const auto hook = canonical.find_hook(id);
            require(hook.has_value(), "default stub must be registered for all 6 unwired features");
            require(hook->feature_id == id, "hook feature_id matches");
            require(hook->is_stub, "default hook is marked as stub");
        }
        require(canonical.find_hook("vj-400").has_value(), "case-insensitive hook lookup");
        require(!canonical.find_hook("VJ-999").has_value(), "missing hook returns nullopt");

        // 2. Stage ordering and successful resolution on CPU backend.
        LoadPlanRequest req;
        req.model_path = "weights/sample_shard.vjpack";
        req.backend_name = "cpu";
        req.tp = 2;
        req.requested_features = {"VJ-306", "VJ-402", "VJ-201", "VJ-304", "VJ-400"};

        const ResolvedLoadPlan plan = canonical.resolve_plan(req);
        require(plan.ok, "plan resolves cleanly for valid cpu request");
        require(plan.errors.empty(), "no errors on valid plan");
        require(plan.backend.name == "cpu", "resolved backend is cpu");
        require(plan.steps.size() == 5, "all 5 requested features present in plan");
        require(plan.warnings.size() == 5, "stub warnings emitted for all 5 stub hooks");

        // Verify PreLoad -> Load -> Transport -> PostLoad ordering.
        require(plan.steps[0].feature_id == "VJ-304" && plan.steps[0].stage == HookStage::PreLoad,
                "VJ-304 scheduled in PreLoad");
        require(plan.steps[1].feature_id == "VJ-201" && plan.steps[1].stage == HookStage::Load,
                "VJ-201 scheduled in Load");
        require(plan.steps[2].feature_id == "VJ-400" && plan.steps[2].stage == HookStage::Load,
                "VJ-400 scheduled in Load");
        require(plan.steps[3].feature_id == "VJ-402" && plan.steps[3].stage == HookStage::Transport,
                "VJ-402 scheduled in Transport");
        require(plan.steps[4].feature_id == "VJ-306" && plan.steps[4].stage == HookStage::PostLoad,
                "VJ-306 scheduled in PostLoad");

        // 3. Fail-closed checks: blocked_hw, blocked_os, unknown feature, tp=0, missing model_path.
        {
            LoadPlanRequest blocked_hw_req{"weights/sample.vjpack", "cpu", 1, {"VJ-301"}};
            const auto res = canonical.validate_request(blocked_hw_req);
            require(!res.ok, "blocked_hw feature must fail closed");
            require(contains_substr(res.errors, "blocked_hw"), "blocked_hw diagnostic present");
        }
        {
            LoadPlanRequest blocked_os_req{"weights/sample.vjpack", "cpu", 1, {"VJ-310"}};
            const auto res = canonical.validate_request(blocked_os_req);
            require(!res.ok, "blocked_os feature must fail closed");
            require(contains_substr(res.errors, "blocked_os"), "blocked_os diagnostic present");
        }
        {
            LoadPlanRequest unknown_feat_req{"weights/sample.vjpack", "cpu", 1, {"VJ-9999"}};
            const auto res = canonical.resolve_plan(unknown_feat_req);
            require(!res.ok && res.steps.empty(), "unknown feature fails closed with empty steps");
            require(contains_substr(res.errors, "unknown feature"), "unknown feature diagnostic");
        }
        {
            LoadPlanRequest bad_tp_req{"weights/sample.vjpack", "cpu", 0, {"VJ-304"}};
            const auto res = canonical.validate_request(bad_tp_req);
            require(!res.ok, "tp=0 fails closed");
            require(contains_substr(res.errors, "tp=0"), "tp=0 diagnostic");
        }
        {
            LoadPlanRequest missing_path_req{"", "cpu", 1, {"VJ-201"}};
            const auto res = canonical.validate_request(missing_path_req);
            require(!res.ok, "VJ-201 with empty model_path fails closed");
            require(contains_substr(res.errors, "model_path"), "model_path diagnostic");
        }
        {
            LoadPlanRequest mismatched_vk_req{"weights/sample.vjpack", "cpu", 1, {"VJ-309"}};
            const auto res = canonical.validate_request(mismatched_vk_req);
            require(!res.ok, "VJ-309 on cpu backend fails closed");
            require(contains_substr(res.errors, "vulkan"), "VJ-309 backend mismatch diagnostic");
        }

        // 4. Isolated FeatureRegistry + RuntimeAdapter: unavailable backend, custom hook replacement,
        //    and Vulkan backend resolution when available.
        FeatureRegistry iso_reg(FeatureRegistry::InitMode::Defaults);
        iso_reg.register_backend({"vulkan", false, "no Vulkan ICD installed"});
        RuntimeAdapter iso_adapter(iso_reg, RuntimeAdapter::InitMode::Defaults);

        {
            LoadPlanRequest unavail_backend{"weights/sample.vjpack", "vulkan", 1, {"VJ-309"}};
            const auto res = iso_adapter.resolve_plan(unavail_backend);
            require(!res.ok && res.steps.empty(), "unavailable backend fails closed");
            require(contains_substr(res.errors, "unavailable"), "unavailable backend diagnostic");
        }

        // Enable vulkan in isolated registry and plug in a concrete non-stub hook for VJ-309.
        iso_reg.register_backend({"vulkan", true, "lavapipe test ICD"});
        require(iso_adapter.register_hook({
                    "VJ-309",
                    HookStage::PreLoad,
                    false,
                    [](const LoadPlanRequest&, const BackendDescriptor& b) {
                        return HookValidationResult{b.name == "vulkan", "requires vulkan"};
                    },
                    [](const LoadPlanRequest&, const BackendDescriptor& b) {
                        return std::string("concrete vulkan executor on ") + b.name;
                    },
                }),
                "replace VJ-309 stub with concrete hook");

        {
            LoadPlanRequest vk_req{"weights/sample.vjpack", "vulkan", 1, {"VJ-309", "VJ-200"}};
            const auto vk_plan = iso_adapter.resolve_plan(vk_req);
            require(vk_plan.ok, "concrete VJ-309 + wired VJ-200 resolves on available vulkan");
            require(vk_plan.warnings.empty(), "no stub warnings when concrete hook replaces stub");
            require(vk_plan.steps.size() == 2, "both VJ-309 and VJ-200 steps present");
            require(!vk_plan.steps[0].is_stub, "VJ-309 step is concrete");
            require(vk_plan.steps[0].description.find("concrete vulkan executor") != std::string::npos,
                    "concrete hook description preserved");
        }

        // 5. Empty adapter fails closed when unwired feature has no hook registered.
        RuntimeAdapter empty_adapter(iso_reg, RuntimeAdapter::InitMode::Empty);
        require(!empty_adapter.register_hook({"", HookStage::Load, true, {}, {}}),
                "empty feature_id hook rejected");
        {
            LoadPlanRequest no_hook_req{"weights/sample.vjpack", "cpu", 1, {"VJ-400"}};
            const auto res = empty_adapter.validate_request(no_hook_req);
            require(!res.ok, "unwired feature without hook fails closed");
            require(contains_substr(res.errors, "no runtime adapter hook"), "missing hook diagnostic");
        }

        // 6. JSON serialization checks.
        const std::string adapter_json = canonical.to_json();
        require(adapter_json.find("\"schema\":\"vegajet.runtime_adapter.v1\"") != std::string::npos,
                "adapter json schema");
        for (const auto& id : required_hooks) {
            require(adapter_json.find("\"" + id + "\"") != std::string::npos,
                    "adapter json lists all default hooks");
        }
        const std::string plan_json = RuntimeAdapter::plan_to_json(plan);
        require(plan_json.find("\"schema\":\"vegajet.load_plan.v1\"") != std::string::npos,
                "plan json schema");
        require(plan_json.find("\"ok\":true") != std::string::npos, "plan json ok=true");
        require(plan_json.find("\"stage\":\"transport\"") != std::string::npos, "plan json stage");

        std::cout << "PASS: runtime adapter hooks, fail-closed validation, stage ordering, and JSON\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
