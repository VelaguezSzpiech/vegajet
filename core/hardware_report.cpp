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
std::string report(const std::string& root, const std::string& model) {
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
    for (size_t i = 0; i < detection.cards.size(); ++i) {
        if (i) out << ',';
        out << card_json(detection.cards[i]);
    }
    detection.warnings.push_back("Inventory only: no calibration, link, BAR aperture or qualification measurement");
    out << "],\"warnings\":[";
    for (size_t i = 0; i < detection.warnings.size(); ++i) {
        if (i) out << ',';
        out << quote(detection.warnings[i]);
    }
    out << "]}\n";
    return out.str();
}
} // namespace
// The one card object shared by `doctor --report` and the qualification report: inventory plus the nominal
// SKU estimate, labelled as an estimate. No identity, location or machine path is representable here.
std::string card_json(const Card& card) {
    std::ostringstream out;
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
    return out.str();
}
std::string doctor_report_json(const std::string& root, const std::string& model) { return report(root, model); }
} // namespace vegajet::gpu_family
