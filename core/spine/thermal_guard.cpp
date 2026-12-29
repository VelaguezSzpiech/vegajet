// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/thermal_guard.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace vegajet::spine {

namespace {

bool read_trimmed(const fs::path& p, std::string& out) {
    std::ifstream f(p);
    if (!f) return false;
    std::getline(f, out);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
        out.pop_back();
    }
    return !out.empty();
}

bool read_millicelsius(const fs::path& p, int& out_c) {
    std::string raw;
    if (!read_trimmed(p, raw)) return false;
    try {
        out_c = std::stoi(raw) / 1000;
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace

ThermalGuard::ThermalGuard(ThermalThresholds thresholds) : thresholds_(thresholds) {}

ThermalDecision ThermalGuard::evaluate(const std::vector<CardThermalSample>& samples) {
    ThermalDecision dec;
    if (samples.empty()) {
        dec.action = ThermalAction::kHardStop;
        dec.reason = "no GPU thermal samples available";
        return dec;
    }
    for (const auto& s : samples) {
        if (!s.sensor_ok) {
            dec.action = ThermalAction::kHardStop;
            dec.reason = "unreadable thermal sensor on " + s.pci_slot;
            return dec;
        }
        dec.max_junction_c = std::max(dec.max_junction_c, s.junction_c);
        dec.max_mem_c = std::max(dec.max_mem_c, s.mem_c);
        if (s.has_vrmem1) {
            dec.max_vrmem1_c = std::max(dec.max_vrmem1_c, s.vrmem1_c);
        }
    }

    // 1. Hard stop checks (fail-closed)
    if (dec.max_junction_c >= thresholds_.junction_stop_c ||
        dec.max_mem_c >= thresholds_.mem_stop_c ||
        dec.max_vrmem1_c >= thresholds_.vrmem1_stop_c) {
        paused_ = true;
        dec.action = ThermalAction::kHardStop;
        std::ostringstream oss;
        oss << "hard thermal stop: jct=" << dec.max_junction_c
            << "C mem=" << dec.max_mem_c
            << "C vrmem1=" << dec.max_vrmem1_c << "C";
        dec.reason = oss.str();
        return dec;
    }

    // 2. Soft pause hysteresis
    const bool trip_pause =
        dec.max_junction_c >= thresholds_.junction_pause_c ||
        dec.max_mem_c >= thresholds_.mem_pause_c ||
        dec.max_vrmem1_c >= thresholds_.vrmem1_pause_c;
    const bool all_cooled =
        dec.max_junction_c <= thresholds_.junction_resume_c &&
        dec.max_mem_c <= thresholds_.mem_resume_c &&
        dec.max_vrmem1_c <= thresholds_.vrmem1_resume_c;

    if (trip_pause) {
        paused_ = true;
    } else if (paused_ && all_cooled) {
        paused_ = false;
    }

    if (paused_) {
        dec.action = ThermalAction::kSoftPause;
        std::ostringstream oss;
        oss << "soft thermal pause: jct=" << dec.max_junction_c
            << "C mem=" << dec.max_mem_c
            << "C vrmem1=" << dec.max_vrmem1_c << "C";
        dec.reason = oss.str();
    } else {
        dec.action = ThermalAction::kContinue;
        dec.reason = "ok";
    }
    return dec;
}

std::vector<CardThermalSample> ThermalGuard::sample_sysfs(const std::string& amdgpu_driver_dir) {
    std::vector<CardThermalSample> out;
    std::error_code ec;
    if (!fs::is_directory(amdgpu_driver_dir, ec)) return out;

    std::vector<fs::path> cards;
    for (const auto& entry : fs::directory_iterator(amdgpu_driver_dir, ec)) {
        if (!entry.is_directory(ec)) continue;
        std::string dev_id;
        if (read_trimmed(entry.path() / "device", dev_id) &&
            (dev_id == "0x66a0" || dev_id == "0x66a1")) {
            cards.push_back(entry.path());
        }
    }
    std::sort(cards.begin(), cards.end());

    for (const auto& card : cards) {
        CardThermalSample sample;
        sample.pci_slot = card.filename().string();
        bool got_jct = false;
        bool got_mem = false;
        fs::path hwmon_root = card / "hwmon";
        if (fs::is_directory(hwmon_root, ec)) {
            for (const auto& hw : fs::directory_iterator(hwmon_root, ec)) {
                if (!hw.is_directory(ec)) continue;
                for (const auto& item : fs::directory_iterator(hw.path(), ec)) {
                    const std::string fname = item.path().filename().string();
                    if (fname.size() < 11 || fname.rfind("temp", 0) != 0 ||
                        fname.substr(fname.size() - 6) != "_label") {
                        continue;
                    }
                    std::string label;
                    if (!read_trimmed(item.path(), label)) continue;
                    std::string lower = label;
                    std::transform(lower.begin(), lower.end(), lower.begin(),
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    fs::path input_path = hw.path() / (fname.substr(0, fname.size() - 6) + "_input");
                    int val_c = 0;
                    if (!read_millicelsius(input_path, val_c)) continue;
                    if (lower == "junction") {
                        sample.junction_c = val_c;
                        got_jct = true;
                    } else if (lower == "mem") {
                        sample.mem_c = val_c;
                        got_mem = true;
                    } else if (lower == "vrmem1" || lower == "vrmem") {
                        sample.vrmem1_c = std::max(sample.vrmem1_c, val_c);
                        sample.has_vrmem1 = true;
                    }
                }
            }
        }
        sample.sensor_ok = got_jct && got_mem;
        out.push_back(std::move(sample));
    }
    return out;
}

}  // namespace vegajet::spine
