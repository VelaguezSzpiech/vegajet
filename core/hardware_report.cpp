// SPDX-License-Identifier: AGPL-3.0-only
#include "core/gpu_family.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace vegajet::gpu_family {
namespace {
std::string quote(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c) << std::dec;
        else out << static_cast<char>(c);
    }
    out << '"';
    return out.str();
}
std::string report(const std::string& root, bool qualification, const std::string& model) {
    auto detection = detect(root);
    std::string kernel;
    std::ifstream input(std::filesystem::path(root) / "proc/sys/kernel/osrelease");
    if (!std::getline(input, kernel) || kernel.empty()) {
        kernel = "unknown";
        detection.warnings.push_back("Host kernel release unavailable");
    }
    std::ostringstream out;
    out << "{\"schema_version\":1";
    if (!model.empty()) out << ",\"model\":" << quote(model);
    out << ",\"host\":{\"kernel\":" << quote(kernel) << "},\"cards\":[";
    bool first = true;
    for (const auto& card : detection.cards) {
        if (!first) out << ',';
        first = false;
        out << "{\"family\":" << quote(card.capabilities.sku)
            << ",\"gfx_target\":" << quote(card.capabilities.isa)
            << ",\"cu\":" << card.actual.cu << ",\"vram_bytes\":" << card.actual.vram_bytes
            << ",\"nominal\":";
        if (const auto* f = card.family) {
            out << "{\"source\":\"SKU estimate, not measured\",\"vram_gib\":" << f->vram_gib
                << ",\"hbm_gbs\":" << f->hbm_gbs << ",\"cu\":" << f->cu
                << ",\"pcie_gen\":" << f->pcie_gen
                << ",\"xgmi_capable\":" << (f->xgmi_capable ? "true" : "false")
                << ",\"large_bar_expected\":" << (f->large_bar_expected ? "true" : "false")
                << ",\"default_power_cap_w\":" << f->default_power_cap_w << '}';
        } else out << "null";
        out << '}';
    }
    detection.warnings.push_back("Inventory only: no calibration, link, BAR aperture or qualification measurement");
    if (qualification) {
        std::error_code ec;
        const bool kfd = std::filesystem::exists(std::filesystem::path(root) / "dev/kfd", ec);
        const char* status = kfd && !ec ? "not-run" : "needs-rig";
        out << "],\"qualified\":false,\"gpu_steps\":[";
        const char* steps[] = {"parity", "soak-600s", "ecc-delta"};
        for (size_t i = 0; i < 3; ++i) {
            if (i) out << ',';
            out << "{\"name\":" << quote(steps[i]) << ",\"status\":" << quote(status) << '}';
        }
        detection.warnings.push_back("CPU qualification skeleton only; GPU execution is not implemented");
    }
    out << "],\"warnings\":[";
    for (size_t i = 0; i < detection.warnings.size(); ++i) {
        if (i) out << ',';
        out << quote(detection.warnings[i]);
    }
    out << "]}\n";
    return out.str();
}
} // namespace
std::string doctor_report_json(const std::string& root, const std::string& model) { return report(root, false, model); }
std::string qualification_report_json(const std::string& root) { return report(root, true, {}); }
} // namespace vegajet::gpu_family
