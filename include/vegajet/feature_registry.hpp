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
