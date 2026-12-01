// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/feature_registry.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

} // namespace

int main() {
    try {
        using namespace vegajet::features;

        const FeatureRegistry& reg = FeatureRegistry::instance();

        // 1. All 6 unwired features must be pre-registered with accurate metadata.
        const std::vector<std::string> required_ids = {
            "VJ-201", "VJ-304", "VJ-306", "VJ-309", "VJ-400", "VJ-402"
        };
        for (const auto& id : required_ids) {
            const auto found = reg.find_feature(id);
            require(found.has_value(), "required VJ-* feature must exist");
            require(found->id == id, "feature id matches");
            require(!found->name.empty(), "feature name non-empty");
            require(!found->cli_flag.empty(), "feature cli_flag non-empty");
            require(!found->summary.empty(), "feature summary non-empty");
            require(found->status == FeatureStatus::CodeCompleteUnwired,
                    "unwired feature status matches");
        }

        // Case-insensitive lookup and missing-feature lookup.
        require(reg.find_feature("vj-201").has_value(), "case-insensitive feature lookup");
        require(!reg.find_feature("VJ-9999").has_value(), "unknown feature returns nullopt");
        require(!reg.find_feature("").has_value(), "empty id returns nullopt");

        // Verify expected categories on key features.
        require(reg.find_feature("VJ-201")->category == FeatureCategory::Load, "VJ-201 category load");
        require(reg.find_feature("VJ-400")->category == FeatureCategory::Load, "VJ-400 category load");
        require(reg.find_feature("VJ-402")->category == FeatureCategory::Transport, "VJ-402 category transport");
        require(reg.find_feature("VJ-309")->category == FeatureCategory::Backend, "VJ-309 category backend");
        require(reg.find_feature("VJ-304")->category == FeatureCategory::Runtime, "VJ-304 category runtime");
        require(reg.find_feature("VJ-306")->category == FeatureCategory::Runtime, "VJ-306 category runtime");

        // Verify hardware/OS blocked and wired entries exist.
        require(reg.find_feature("VJ-200")->status == FeatureStatus::Wired, "VJ-200 wired");
        require(reg.find_feature("VJ-301")->status == FeatureStatus::BlockedHw, "VJ-301 blocked_hw");
        require(reg.find_feature("VJ-310")->status == FeatureStatus::BlockedOs, "VJ-310 blocked_os");

        // 2. Known backends pre-registered: cpu, kfd, vulkan.
        const auto backends = reg.list_backends();
        require(backends.size() >= 3, "at least 3 backends registered");
        bool seen_cpu = false, seen_kfd = false, seen_vk = false;
        for (const auto& b : backends) {
            if (b.name == "cpu") seen_cpu = true;
            if (b.name == "kfd") seen_kfd = true;
            if (b.name == "vulkan") seen_vk = true;
            require(!b.reason.empty(), "backend reason non-empty");
        }
        require(seen_cpu && seen_kfd && seen_vk, "kfd, cpu, vulkan backends registered");

        // 3. Backend resolution.
        const auto cpu_res = reg.resolve_backend("cpu");
        require(cpu_res.ok && cpu_res.backend.name == "cpu", "cpu backend always resolves");
        const auto cpu_upper = reg.resolve_backend("CPU");
        require(cpu_upper.ok && cpu_upper.backend.name == "cpu", "backend resolution is case-insensitive");
        const auto auto_res = reg.resolve_backend("auto");
        require(auto_res.ok && !auto_res.backend.name.empty(), "auto backend resolves");
        const auto empty_res = reg.resolve_backend("");
        require(empty_res.ok && empty_res.backend.name == auto_res.backend.name,
                "empty backend resolves identically to auto");

        const auto unknown_res = reg.resolve_backend("nonexistent");
        require(!unknown_res.ok && unknown_res.unknown_name, "unknown backend rejected with unknown_name");
        require(unknown_res.error.find("unknown backend") != std::string::npos, "unknown backend error message");

        // 4. Isolated registry: registration, replacement, unavailability, and JSON escaping.
        FeatureRegistry iso;
        require(!iso.register_feature({"", "bad", FeatureCategory::Runtime, FeatureStatus::Wired, "", ""}),
                "empty feature id rejected");
        require(!iso.register_backend({"", true, "bad"}), "empty backend name rejected");

        require(iso.register_backend({"cpu", true, "host cpu"}), "register cpu");
        require(iso.register_backend({"vulkan", false, "no ICD"}), "register unavailable vulkan");
        const auto unavail = iso.resolve_backend("vulkan");
        require(!unavail.ok && !unavail.unknown_name, "unavailable backend flagged");
        require(unavail.error.find("unavailable") != std::string::npos, "unavailable error message");

        require(iso.register_feature({
            "VJ-TEST",
            "escape_check",
            FeatureCategory::Runtime,
            FeatureStatus::Wired,
            "--flag \"quoted\"",
            "line1\nline2\\slash",
        }), "register custom feature");

        const std::string iso_json = iso.to_json();
        require(iso_json.find("\"schema\":\"vegajet.features.v1\"") != std::string::npos, "json schema");
        require(iso_json.find("\\\"quoted\\\"") != std::string::npos, "json escapes quotes");
        require(iso_json.find("line1\\nline2\\\\slash") != std::string::npos, "json escapes newline and backslash");

        // 5. Canonical JSON and text serialization.
        const std::string json = reg.to_json();
        require(json.front() == '{' && json.find("\"backends\":[") != std::string::npos &&
                json.find("\"features\":[") != std::string::npos,
                "canonical json structure");
        for (const auto& id : required_ids) {
            require(json.find("\"" + id + "\"") != std::string::npos, "json contains all VJ-* ids");
        }
        const std::string text = reg.format_text();
        require(text.find("Backends:") != std::string::npos && text.find("Features:") != std::string::npos,
                "text output has sections");

        std::cout << "PASS: feature registry defaults, lookup, backend resolution, and JSON serialization\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
