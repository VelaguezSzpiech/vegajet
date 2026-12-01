// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace vegajet::features {

enum class FeatureCategory {
    Load,
    Transport,
    Backend,
    Runtime,
};

enum class FeatureStatus {
    Wired,
    CodeCompleteUnwired,
    BlockedHw,
    BlockedOs,
};

const char* category_name(FeatureCategory category);
const char* status_name(FeatureStatus status);

struct FeatureDescriptor {
    std::string id;
    std::string name;
    FeatureCategory category = FeatureCategory::Runtime;
    FeatureStatus status = FeatureStatus::CodeCompleteUnwired;
    std::string cli_flag;
    std::string summary;
};

struct BackendDescriptor {
    std::string name;
    bool available = false;
    std::string reason;
    // What `--backend <name>` reaches once resolved. "full" means the backend executes the model
    // runners; anything else lists the wired CLI forms (e.g. "vk-smoke|bench --op <gemv_f32|...>"),
    // so a path that is not wired can fail with what is supported.
    std::string scope = "full";
};

struct BackendResolution {
    bool ok = false;
    bool unknown_name = false;
    BackendDescriptor backend;
    std::string error;
};

// Single shared registry for VegaJet feature wiring state and compute backend selection.
class FeatureRegistry {
public:
    enum class InitMode {
        Empty,
        Defaults,
    };

    // Canonical process-wide singleton pre-populated with built-in backends and VJ-* features.
    static FeatureRegistry& instance();

    // Construct an empty registry (default, for isolated unit tests) or pre-populated with defaults.
    explicit FeatureRegistry(InitMode mode = InitMode::Empty);

    FeatureRegistry(const FeatureRegistry&) = delete;
    FeatureRegistry& operator=(const FeatureRegistry&) = delete;

    // Register or replace a feature descriptor keyed by `desc.id`. Returns false if `id` is empty.
    bool register_feature(FeatureDescriptor desc);

    // Register or replace a backend descriptor keyed by `desc.name`. Returns false if `name` is empty.
    bool register_backend(BackendDescriptor desc);

    // Detect the Vulkan backend on this machine and replace its descriptor: available only when the
    // VJ-309 lane is compiled in, the loader could be opened, a device passed VJ_VK_DEVICE selection
    // and no later init step failed. Safe to call on any build; the reason names the failing step.
    // Returns the registered availability.
    bool detect_vulkan();

    // Return all registered features in deterministic ID order.
    std::vector<FeatureDescriptor> list_features() const;

    // Lookup a feature by ID (case-insensitive).
    std::optional<FeatureDescriptor> find_feature(const std::string& id) const;

    // Return all registered backends in deterministic name order.
    std::vector<BackendDescriptor> list_backends() const;

    // Resolve a requested backend ("kfd", "cpu", "vulkan", or ""/"auto").
    // - "" or "auto": selects the highest-priority available backend (kfd > vulkan > cpu).
    // - Explicit name (case-insensitive): fails if unknown (`unknown_name=true`) or unavailable.
    BackendResolution resolve_backend(const std::string& requested) const;

    // Deterministic JSON serialization of backends and features.
    std::string to_json() const;

    // Human-readable table for `vegajet features`.
    std::string format_text() const;

private:
    mutable std::mutex mu_;
    std::vector<FeatureDescriptor> features_;
    std::vector<BackendDescriptor> backends_;
};

} // namespace vegajet::features
