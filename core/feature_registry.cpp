// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/feature_registry.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <sstream>

#if defined(VEGAJET_VULKAN_DETECT)
#include "backends/vulkan/vk_backend.hpp"
#endif

namespace vegajet::features {
namespace {

// What `vegajet --backend vulkan` can actually reach: the VJ-309 backend is a kernel/IR oracle over
// host-visible buffers, not a model runner. Both forms below are wired in cli/bench.cpp.
constexpr const char* kVulkanScope = "vk-smoke|bench --op <gemv_f32|gemv_q8_0|gemv_q4|rmsnorm|swiglu|softmax>";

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

void populate_defaults(FeatureRegistry& reg) {
#if defined(VEGAJET_CPU_ONLY) && VEGAJET_CPU_ONLY
    const bool kfd_available = false;
    const std::string kfd_reason =
        "disabled in VEGAJET_CPU_ONLY build; configure with -DVEGAJET_CPU_ONLY=OFF for gfx906 KFD";
#else
    const bool kfd_available = true;
    const std::string kfd_reason = "bare-metal AMDGPU KFD/AQL runtime (gfx906)";
#endif

#if defined(VEGAJET_VULKAN) && VEGAJET_VULKAN
    const bool vk_available = true;
    const std::string vk_reason = "Vulkan compute backend (VJ-309) compiled with dlopen loader";
#else
    const bool vk_available = false;
    const std::string vk_reason =
        "disabled at configure time; rebuild with -DVEGAJET_VULKAN=ON (VJ-309)";
#endif

    reg.register_backend({"kfd", kfd_available, kfd_reason});
    reg.register_backend({"cpu", true, "host CPU reference, planner, and mock execution backend"});
    // The descriptor below is the compile-time default; detect_vulkan() replaces it with what this
    // machine actually loaded. No model runner executes on Vulkan yet (C309-6/-7), so the scope
    // names the two wired CLI forms.
    reg.register_backend({"vulkan", vk_available, vk_reason, std::string(kVulkanScope)});

    reg.register_feature({
        "VJ-200",
        "planner_headroom",
        FeatureCategory::Runtime,
        FeatureStatus::Wired,
        "plan",
        "CPU reference capacity planner with unified runtime VRAM headroom and shard alignment slack",
    });
    reg.register_feature({
        "VJ-201",
        "vjpack_placement",
        FeatureCategory::Load,
        FeatureStatus::CodeCompleteUnwired,
        "--write-pack",
        "AutoPack v2 per-tensor placement, streaming CPU materializer, and per-rank SHA-256 verification",
    });
    reg.register_feature({
        "VJ-301",
        "xgmi_fabric",
        FeatureCategory::Transport,
        FeatureStatus::BlockedHw,
        "--xgmi",
        "XGMI peer-to-peer collective fabric (blocked on physical XGMI bridge hardware)",
    });
    reg.register_feature({
        "VJ-304",
        "sub4_dot8_autopack",
        FeatureCategory::Runtime,
        FeatureStatus::CodeCompleteUnwired,
        "--sub4",
        "VJQ3_DOT8 / VJQ2_DOT8 sub-4-bit formats, AutoPack fallback, and quality/bandwidth gate",
    });
    reg.register_feature({
        "VJ-306",
        "hot_expert_promoter",
        FeatureCategory::Runtime,
        FeatureStatus::CodeCompleteUnwired,
        "--hot-promoter",
        "Decayed hot-expert promoter with hysteresis, budget enforcement, and leased ledger swaps",
    });
    reg.register_feature({
        "VJ-307",
        "gfx908_mfma",
        FeatureCategory::Backend,
        FeatureStatus::BlockedHw,
        "--arch gfx908",
        "MI100 gfx908 MFMA prefill path (blocked on MI100 hardware)",
    });
    reg.register_feature({
        "VJ-309",
        "vulkan_compute_backend",
        FeatureCategory::Backend,
        FeatureStatus::CodeCompleteUnwired,
        "--backend vulkan",
        "Vulkan compute backend and SPIR-V dense decoder IR executor (CPU/lavapipe verified, awaiting RADV/serve wiring)",
    });
    reg.register_feature({
        "VJ-310",
        "vulkan_windows_qual",
        FeatureCategory::Backend,
        FeatureStatus::BlockedOs,
        "--backend vulkan",
        "Windows-native Radeon VII Vulkan qualification (blocked on Windows host)",
    });
    reg.register_feature({
        "VJ-400",
        "streaming_ddr_offload",
        FeatureCategory::Load,
        FeatureStatus::CodeCompleteUnwired,
        "--stream-loader",
        "Bounded streaming row loader (mmap/io_uring/preadv), exact capacity planner, and DDR offload backend",
    });
    reg.register_feature({
        "VJ-402",
        "disaggregated_kv_ship",
        FeatureCategory::Transport,
        FeatureStatus::CodeCompleteUnwired,
        "--role prefill|decode",
        "Disaggregated prefill/decode role split and CRC-32C KV page shipping over framed transport",
    });
}

} // namespace

const char* category_name(FeatureCategory category) {
    switch (category) {
        case FeatureCategory::Load: return "load";
        case FeatureCategory::Transport: return "transport";
        case FeatureCategory::Backend: return "backend";
        case FeatureCategory::Runtime: return "runtime";
    }
    return "runtime";
}

const char* status_name(FeatureStatus status) {
    switch (status) {
        case FeatureStatus::Wired: return "wired";
        case FeatureStatus::CodeCompleteUnwired: return "code_complete_unwired";
        case FeatureStatus::BlockedHw: return "blocked_hw";
        case FeatureStatus::BlockedOs: return "blocked_os";
    }
    return "code_complete_unwired";
}

FeatureRegistry::FeatureRegistry(InitMode mode) {
    if (mode == InitMode::Defaults) {
        populate_defaults(*this);
    }
}

FeatureRegistry& FeatureRegistry::instance() {
    static FeatureRegistry singleton(InitMode::Defaults);
    return singleton;
}

bool FeatureRegistry::register_feature(FeatureDescriptor desc) {
    if (desc.id.empty()) return false;
    std::lock_guard<std::mutex> lock(mu_);
    const std::string key = to_lower_ascii(desc.id);
    for (auto& existing : features_) {
        if (to_lower_ascii(existing.id) == key) {
            existing = std::move(desc);
            return true;
        }
    }
    features_.push_back(std::move(desc));
    std::sort(features_.begin(), features_.end(),
              [](const FeatureDescriptor& a, const FeatureDescriptor& b) { return a.id < b.id; });
    return true;
}

bool FeatureRegistry::register_backend(BackendDescriptor desc) {
    if (desc.name.empty()) return false;
    desc.name = to_lower_ascii(desc.name);
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& existing : backends_) {
        if (existing.name == desc.name) {
            existing = std::move(desc);
            return true;
        }
    }
    backends_.push_back(std::move(desc));
    std::sort(backends_.begin(), backends_.end(),
              [](const BackendDescriptor& a, const BackendDescriptor& b) { return a.name < b.name; });
    return true;
}

std::vector<FeatureDescriptor> FeatureRegistry::list_features() const {
    std::lock_guard<std::mutex> lock(mu_);
    return features_;
}

std::optional<FeatureDescriptor> FeatureRegistry::find_feature(const std::string& id) const {
    if (id.empty()) return std::nullopt;
    const std::string key = to_lower_ascii(id);
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& f : features_) {
        if (to_lower_ascii(f.id) == key) return f;
    }
    return std::nullopt;
}

std::vector<BackendDescriptor> FeatureRegistry::list_backends() const {
    std::lock_guard<std::mutex> lock(mu_);
    return backends_;
}

bool FeatureRegistry::detect_vulkan() {
#if defined(VEGAJET_VULKAN_DETECT)
    // Backend::init() opens the loader, selects the device through VJ_VK_DEVICE and creates the
    // instance, device, queue and pipelines; it owns the environment so the one-shot backend is
    // destroyed before this returns. skippable() covers the loader/ICD/device/SPIR-V conditions a
    // test reports as skipped; a hard failure past that point is also unavailable here.
    bool ok = false;
    std::string reason;
    std::string device;
    {
        vj::vk::Backend probe;
        ok = probe.init();
        reason = probe.error();
        if (ok) {
            device = probe.caps().device_name;
        } else if (!probe.skippable()) {
            reason = "Vulkan init failed on the selected device: " + reason;
        }
    }
    if (ok) {
        std::string detail = "Vulkan compute backend (VJ-309): " + device + " via " +
                             (vj::vk::shaders_embedded() ? std::string("SPIR-V embedded (") +
                                                               vj::vk::shader_tool() + ")"
                                                         : std::string("no embedded SPIR-V"));
        register_backend({"vulkan", true, std::move(detail), std::string(kVulkanScope)});
        return true;
    }
    register_backend({"vulkan", false, std::move(reason), std::string(kVulkanScope)});
    return false;
#else
    // No VJ-309 code in this build: the compile-time descriptor is already the answer.
    const auto backends = list_backends();
    for (const auto& b : backends) {
        if (b.name == "vulkan") return b.available;
    }
    return false;
#endif
}

BackendResolution FeatureRegistry::resolve_backend(const std::string& requested) const {
    const std::string norm = to_lower_ascii(requested);
    std::lock_guard<std::mutex> lock(mu_);
    if (norm.empty() || norm == "auto") {
        static const char* kPriority[] = {"kfd", "vulkan", "cpu"};
        for (const char* preferred : kPriority) {
            for (const auto& b : backends_) {
                if (b.name == preferred && b.available) {
                    return {true, false, b, ""};
                }
            }
        }
        for (const auto& b : backends_) {
            if (b.available) return {true, false, b, ""};
        }
        return {false, false, {}, "no available compute backend registered"};
    }

    for (const auto& b : backends_) {
        if (b.name == norm) {
            if (b.available) {
                return {true, false, b, ""};
            }
            return {false, false, b,
                    "backend '" + b.name + "' is unavailable: " + b.reason};
        }
    }

    std::string known;
    for (size_t i = 0; i < backends_.size(); ++i) {
        if (i) known += "|";
        known += backends_[i].name;
    }
    return {false, true, {},
            "unknown backend '" + requested + "' (expected " + (known.empty() ? std::string("none") : known) + ")"};
}

std::string FeatureRegistry::to_json() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::ostringstream os;
    os << "{\"schema\":\"vegajet.features.v1\",\"backends\":[";
    for (size_t i = 0; i < backends_.size(); ++i) {
        const auto& b = backends_[i];
        if (i) os << ',';
        os << "{\"name\":\"" << json_escape(b.name) << "\","
           << "\"available\":" << (b.available ? "true" : "false") << ","
           << "\"reason\":\"" << json_escape(b.reason) << "\"}";
    }
    os << "],\"features\":[";
    for (size_t i = 0; i < features_.size(); ++i) {
        const auto& f = features_[i];
        if (i) os << ',';
        os << "{\"id\":\"" << json_escape(f.id) << "\","
           << "\"name\":\"" << json_escape(f.name) << "\","
           << "\"category\":\"" << category_name(f.category) << "\","
           << "\"status\":\"" << status_name(f.status) << "\","
           << "\"cli_flag\":\"" << json_escape(f.cli_flag) << "\","
           << "\"summary\":\"" << json_escape(f.summary) << "\"}";
    }
    os << "]}\n";
    return os.str();
}

std::string FeatureRegistry::format_text() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::ostringstream os;
    os << "Backends:\n";
    for (const auto& b : backends_) {
        os << "  " << b.name << "  [" << (b.available ? "available" : "unavailable") << "]  "
           << b.reason << '\n';
    }
    os << "\nFeatures:\n";
    for (const auto& f : features_) {
        os << "  " << f.id << "  " << f.name << "  [" << category_name(f.category) << " / "
           << status_name(f.status) << "]";
        if (!f.cli_flag.empty()) os << "  (" << f.cli_flag << ")";
        os << "\n    " << f.summary << '\n';
    }
    return os.str();
}

} // namespace vegajet::features
