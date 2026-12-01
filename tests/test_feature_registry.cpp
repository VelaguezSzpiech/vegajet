// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/feature_registry.hpp"

#include <cstdio>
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

        // Scope says what `--backend <name>` reaches: the model runners ("full") or the wired CLI
        // forms. Vulkan has no model runner yet (C309-6/-7), so it must name vk-smoke and bench --op.
        for (const auto& b : backends) {
            require(!b.scope.empty(), "backend scope non-empty");
            if (b.name == "kfd" || b.name == "cpu") require(b.scope == "full", "kfd/cpu scope is full");
        }
        const auto* vulkan_desc = [&]() -> const BackendDescriptor* {
            for (const auto& b : backends)
                if (b.name == "vulkan") return &b;
            return nullptr;
        }();
        require(vulkan_desc != nullptr, "vulkan backend descriptor present");
        require(vulkan_desc->scope.find("vk-smoke") != std::string::npos, "vulkan scope names vk-smoke");
        require(vulkan_desc->scope.find("bench --op <") != std::string::npos, "vulkan scope names bench --op");
        require(vulkan_desc->scope != "full", "vulkan scope is not full (no model runner yet)");

        // Runtime detection. A CPU-only build without the lane cannot be available; with the lane it
        // depends on this machine's loader/ICD/device, so the contract is only that detection is
        // monotonic with respect to the build, reasons the step, and keeps the scope.
#if !defined(VEGAJET_VULKAN) || !VEGAJET_VULKAN
        FeatureRegistry probe;
        probe.register_backend({"vulkan", false, "disabled at configure time; rebuild with -DVEGAJET_VULKAN=ON (VJ-309)",
                                "vk-smoke|bench --op <gemv_f32>"});
        require(!probe.detect_vulkan(), "vulkan unavailable when the lane is not built");
        const auto after = probe.resolve_backend("vulkan");
        require(!after.ok && !after.unknown_name, "unavailable vulkan does not resolve");
        require(after.error.find("VJ-309") != std::string::npos, "reason names the VJ-309 lane");
        require(after.backend.scope.find("vk-smoke") != std::string::npos, "detection keeps the scope");
#else
        // The lane is built but the machine decides: record what detection found and check it is
        // consistent with the registry rather than asserting a device exists.
        FeatureRegistry lane_probe;
        const bool detected = lane_probe.register_backend({"vulkan", true, "compiled with dlopen loader",
                                                              "vk-smoke|bench --op <gemv_f32>"}) &&
                              lane_probe.detect_vulkan();
        const auto detected_desc = lane_probe.resolve_backend("vulkan");
        require(detected ? detected_desc.ok : (!detected_desc.ok && !detected_desc.unknown_name),
                "detect_vulkan result matches what the registry then resolves");
        require(detected_desc.backend.scope.find("vk-smoke") != std::string::npos, "detection keeps the scope");
        std::printf("vulkan detection on this machine: %s (%s)\n",
                    detected ? "available" : "unavailable", detected_desc.backend.reason.c_str());
#endif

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