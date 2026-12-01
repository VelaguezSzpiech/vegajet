// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/runtime_adapter.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace vegajet::runtime {
namespace {

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

HookStage default_stage_for_category(vegajet::features::FeatureCategory category) {
    switch (category) {
        case vegajet::features::FeatureCategory::Backend: return HookStage::PreLoad;
        case vegajet::features::FeatureCategory::Load: return HookStage::Load;
        case vegajet::features::FeatureCategory::Transport: return HookStage::Transport;
        case vegajet::features::FeatureCategory::Runtime: return HookStage::PostLoad;
    }
    return HookStage::PostLoad;
}

void sort_hooks(std::vector<AdapterHook>& hooks) {
    std::sort(hooks.begin(), hooks.end(), [](const AdapterHook& a, const AdapterHook& b) {
        const int sa = static_cast<int>(a.stage);
        const int sb = static_cast<int>(b.stage);
        if (sa != sb) return sa < sb;
        return a.feature_id < b.feature_id;
    });
}

void register_default_stubs(RuntimeAdapter& adapter) {
    // VJ-201: AutoPack v2 / vjpack placement load stub
    adapter.register_hook({
        "VJ-201",
        HookStage::Load,
        true,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor&) {
            if (req.model_path.empty()) {
                return HookValidationResult{
                    false, "VJ-201 requires a non-empty model_path for vjpack placement load"};
            }
            return HookValidationResult{true, ""};
        },
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            std::ostringstream os;
            os << "vjpack placement load stub (model=" << req.model_path
               << ", tp=" << req.tp << ", backend=" << backend.name << ")";
            return os.str();
        },
    });

    // VJ-304: VJQ3_DOT8 / VJQ2_DOT8 sub-4-bit autopack stub
    adapter.register_hook({
        "VJ-304",
        HookStage::PreLoad,
        true,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor&) {
            if (req.tp == 0) {
                return HookValidationResult{false, "VJ-304 requires tp >= 1"};
            }
            return HookValidationResult{true, ""};
        },
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            std::ostringstream os;
            os << "sub4 VJQ3_DOT8/VJQ2_DOT8 autopack stub (tp=" << req.tp
               << ", backend=" << backend.name << ")";
            return os.str();
        },
    });

    // VJ-306: Decayed hot-expert promoter stub
    adapter.register_hook({
        "VJ-306",
        HookStage::PostLoad,
        true,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor&) {
            if (req.tp == 0) {
                return HookValidationResult{false, "VJ-306 requires tp >= 1"};
            }
            return HookValidationResult{true, ""};
        },
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            std::ostringstream os;
            os << "hot-expert promoter stub (tp=" << req.tp
               << ", backend=" << backend.name << ")";
            return os.str();
        },
    });

    // VJ-309: Vulkan compute backend stub
    adapter.register_hook({
        "VJ-309",
        HookStage::PreLoad,
        true,
        [](const LoadPlanRequest&, const vegajet::features::BackendDescriptor& backend) {
            if (backend.name != "vulkan") {
                return HookValidationResult{
                    false,
                    "VJ-309 requires resolved backend 'vulkan' (resolved backend is '" +
                        backend.name + "')"};
            }
            return HookValidationResult{true, ""};
        },
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            std::ostringstream os;
            os << "vulkan compute backend stub (tp=" << req.tp
               << ", backend=" << backend.name << ")";
            return os.str();
        },
    });

    // VJ-400: Bounded streaming DDR offload loader stub
    adapter.register_hook({
        "VJ-400",
        HookStage::Load,
        true,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor&) {
            if (req.model_path.empty()) {
                return HookValidationResult{
                    false, "VJ-400 requires a non-empty model_path for streaming DDR offload"};
            }
            return HookValidationResult{true, ""};
        },
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            std::ostringstream os;
            os << "streaming DDR offload loader stub (model=" << req.model_path
               << ", tp=" << req.tp << ", backend=" << backend.name << ")";
            return os.str();
        },
    });

    // VJ-402: Disaggregated prefill/decode KV page shipping stub
    adapter.register_hook({
        "VJ-402",
        HookStage::Transport,
        true,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor&) {
            if (req.tp == 0) {
                return HookValidationResult{false, "VJ-402 requires tp >= 1"};
            }
            return HookValidationResult{true, ""};
        },
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            std::ostringstream os;
            os << "disaggregated KV page ship transport stub (tp=" << req.tp
               << ", backend=" << backend.name << ")";
            return os.str();
        },
    });
}

} // namespace

const char* stage_name(HookStage stage) {
    switch (stage) {
        case HookStage::PreLoad: return "pre_load";
        case HookStage::Load: return "load";
        case HookStage::Transport: return "transport";
        case HookStage::PostLoad: return "post_load";
    }
    return "pre_load";
}

HookValidationResult AdapterHook::validate(
    const LoadPlanRequest& request,
    const vegajet::features::BackendDescriptor& backend) const {
    if (!validate_fn) {
        return {true, ""};
    }
    return validate_fn(request, backend);
}

std::string AdapterHook::describe(
    const LoadPlanRequest& request,
    const vegajet::features::BackendDescriptor& backend) const {
    if (!describe_fn) {
        return feature_id + " (" + stage_name(stage) + ")";
    }
    return describe_fn(request, backend);
}

RuntimeAdapter& RuntimeAdapter::instance() {
    static RuntimeAdapter singleton(vegajet::features::FeatureRegistry::instance(),
                                    InitMode::Defaults);
    return singleton;
}

RuntimeAdapter::RuntimeAdapter(const vegajet::features::FeatureRegistry& registry, InitMode mode)
    : registry_(registry) {
    if (mode == InitMode::Defaults) {
        register_default_stubs(*this);
    }
}

bool RuntimeAdapter::register_hook(AdapterHook hook) {
    if (hook.feature_id.empty()) return false;
    const std::string key = to_lower_ascii(hook.feature_id);
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& existing : hooks_) {
        if (to_lower_ascii(existing.feature_id) == key) {
            existing = std::move(hook);
            sort_hooks(hooks_);
            return true;
        }
    }
    hooks_.push_back(std::move(hook));
    sort_hooks(hooks_);
    return true;
}

std::optional<AdapterHook> RuntimeAdapter::find_hook(const std::string& feature_id) const {
    if (feature_id.empty()) return std::nullopt;
    const std::string key = to_lower_ascii(feature_id);
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& h : hooks_) {
        if (to_lower_ascii(h.feature_id) == key) return h;
    }
    return std::nullopt;
}

std::vector<AdapterHook> RuntimeAdapter::list_hooks() const {
    std::lock_guard<std::mutex> lock(mu_);
    return hooks_;
}

RuntimeValidationResult RuntimeAdapter::validate_request(const LoadPlanRequest& request) const {
    const ResolvedLoadPlan plan = resolve_plan(request);
    return {plan.ok, plan.errors, plan.warnings};
}

ResolvedLoadPlan RuntimeAdapter::resolve_plan(const LoadPlanRequest& request) const {
    ResolvedLoadPlan plan;
    plan.model_path = request.model_path;
    plan.tp = request.tp;

    if (request.tp == 0) {
        plan.errors.push_back("invalid tensor-parallel degree tp=0 (must be >= 1)");
    }

    const auto backend_res = registry_.resolve_backend(request.backend_name);
    if (!backend_res.ok) {
        plan.errors.push_back(backend_res.error);
    } else {
        plan.backend = backend_res.backend;
    }

    std::unordered_set<std::string> seen;
    for (const auto& raw_id : request.requested_features) {
        if (raw_id.empty()) {
            plan.errors.push_back("requested feature ID must not be empty");
            continue;
        }
        const std::string norm = to_lower_ascii(raw_id);
        if (!seen.insert(norm).second) {
            continue;
        }

        const auto feat = registry_.find_feature(raw_id);
        if (!feat.has_value()) {
            plan.errors.push_back("unknown feature '" + raw_id +
                                  "' is not registered in FeatureRegistry");
            continue;
        }

        if (feat->status == vegajet::features::FeatureStatus::BlockedHw) {
            plan.errors.push_back("feature '" + feat->id + "' (" + feat->name +
                                  ") is blocked_hw: " + feat->summary);
            continue;
        }
        if (feat->status == vegajet::features::FeatureStatus::BlockedOs) {
            plan.errors.push_back("feature '" + feat->id + "' (" + feat->name +
                                  ") is blocked_os: " + feat->summary);
            continue;
        }

        const auto hook = find_hook(feat->id);
        if (!hook.has_value()) {
            if (feat->status == vegajet::features::FeatureStatus::Wired) {
                if (backend_res.ok) {
                    plan.steps.push_back({
                        feat->id,
                        feat->name,
                        default_stage_for_category(feat->category),
                        feat->status,
                        false,
                        feat->summary,
                    });
                }
            } else {
                plan.errors.push_back("feature '" + feat->id + "' (" + feat->name +
                                      ") has no runtime adapter hook registered");
            }
            continue;
        }

        if (backend_res.ok) {
            const auto check = hook->validate(request, backend_res.backend);
            if (!check.ok) {
                plan.errors.push_back("feature '" + feat->id + "' (" + feat->name +
                                      ") validation failed: " + check.diagnostic);
                continue;
            }
            if (hook->is_stub) {
                plan.warnings.push_back(
                    "feature '" + feat->id + "' (" + feat->name +
                    ") is bound to a capability-checking stub; concrete implementation not yet wired");
            }
            plan.steps.push_back({
                feat->id,
                feat->name,
                hook->stage,
                feat->status,
                hook->is_stub,
                hook->describe(request, backend_res.backend),
            });
        }
    }

    if (!plan.errors.empty()) {
        plan.ok = false;
        plan.steps.clear();
        return plan;
    }

    std::sort(plan.steps.begin(), plan.steps.end(),
              [](const ResolvedHookStep& a, const ResolvedHookStep& b) {
                  const int sa = static_cast<int>(a.stage);
                  const int sb = static_cast<int>(b.stage);
                  if (sa != sb) return sa < sb;
                  return a.feature_id < b.feature_id;
              });
    plan.ok = true;
    return plan;
}

std::string RuntimeAdapter::to_json() const {
    const auto hooks = list_hooks();
    std::ostringstream os;
    os << "{\"schema\":\"vegajet.runtime_adapter.v1\",\"hooks\":[";
    for (size_t i = 0; i < hooks.size(); ++i) {
        const auto& h = hooks[i];
        const auto feat = registry_.find_feature(h.feature_id);
        if (i) os << ',';
        os << "{\"feature_id\":\"" << json_escape(h.feature_id) << "\","
           << "\"stage\":\"" << stage_name(h.stage) << "\","
           << "\"is_stub\":" << (h.is_stub ? "true" : "false") << ","
           << "\"registered_in_feature_registry\":" << (feat.has_value() ? "true" : "false");
        if (feat.has_value()) {
            os << ",\"status\":\"" << vegajet::features::status_name(feat->status) << "\"";
        }
        os << "}";
    }
    os << "]}\n";
    return os.str();
}

std::string RuntimeAdapter::plan_to_json(const ResolvedLoadPlan& plan) {
    std::ostringstream os;
    os << "{\"schema\":\"vegajet.load_plan.v1\","
       << "\"ok\":" << (plan.ok ? "true" : "false") << ","
       << "\"model_path\":\"" << json_escape(plan.model_path) << "\","
       << "\"tp\":" << plan.tp << ","
       << "\"backend\":{\"name\":\"" << json_escape(plan.backend.name) << "\","
       << "\"available\":" << (plan.backend.available ? "true" : "false") << "},"
       << "\"steps\":[";
    for (size_t i = 0; i < plan.steps.size(); ++i) {
        const auto& s = plan.steps[i];
        if (i) os << ',';
        os << "{\"feature_id\":\"" << json_escape(s.feature_id) << "\","
           << "\"feature_name\":\"" << json_escape(s.feature_name) << "\","
           << "\"stage\":\"" << stage_name(s.stage) << "\","
           << "\"status\":\"" << vegajet::features::status_name(s.status) << "\","
           << "\"is_stub\":" << (s.is_stub ? "true" : "false") << ","
           << "\"description\":\"" << json_escape(s.description) << "\"}";
    }
    os << "],\"warnings\":[";
    for (size_t i = 0; i < plan.warnings.size(); ++i) {
        if (i) os << ',';
        os << "\"" << json_escape(plan.warnings[i]) << "\"";
    }
    os << "],\"errors\":[";
    for (size_t i = 0; i < plan.errors.size(); ++i) {
        if (i) os << ',';
        os << "\"" << json_escape(plan.errors[i]) << "\"";
    }
    os << "]}\n";
    return os.str();
}

} // namespace vegajet::runtime
