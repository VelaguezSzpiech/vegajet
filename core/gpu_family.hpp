// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hw_profile.hpp"
#include "vegajet/planner.hpp"
#include <string>
#include <vector>

namespace vegajet::gpu_family {
// Nominal SKU facts, not calibrated bandwidth, trained links or configured power.
// revision == -1: no validated revision-specific distinction (any byte revision).
struct Family {
    uint32_t device_id;
    int revision;
    const char* name;
    const char* gfx_target;
    uint32_t vram_gib, hbm_gbs, cu, pcie_gen;
    bool xgmi_capable, large_bar_expected;
    uint32_t default_power_cap_w;
};
const std::vector<Family>& families();
struct Card {
    hw::Gpu actual; // Only index, cu and exact vram_bytes are populated; no identifiers.
    CardCapabilities capabilities; // SKU/ISA only; measured capabilities remain unknown.
    const Family* family = nullptr; // Static table entry; nullptr means unknown.
    std::string message;
};
struct Detection {
    std::vector<Card> cards;
    std::vector<std::string> warnings;
};
// CPU read-only probe; root is a filesystem root, never a sysfs subdirectory.
// Numeric KFD node order; CPU nodes ignored. No device opens, clocks or links probed.
Detection detect(const std::string& root = "/");
// Versioned anonymized JSON; inventory is NOT a calibrated hw::Profile or TP group.
// `model` (optional) is echoed as "model" for the web UI's GET /vj/v1/rig; the CLI passes nothing.
std::string doctor_report_json(const std::string& root = "/", const std::string& model = {});
std::string qualification_report_json(const std::string& root = "/");
} // namespace vegajet::gpu_family
