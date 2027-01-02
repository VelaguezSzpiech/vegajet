// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::spine {

enum class ThermalAction : uint8_t {
    kContinue = 0,
    kSoftPause = 1,
    kHardStop = 2,
};

struct ThermalThresholds {
    // Owner-approved active fleet baseline (2026-12-29):
    // Soft pause: 88/78 C junction, 71/64 C HBM, 122/116 raw VrMem1 (Card 48).
    // Independent owner watcher: raw 133. The campaign stops its own work
    // at 126. A raw reading is a device counter, not degrees Celsius.
    // Fleet junction and HBM hard stops are 95 C and 80 C.
    int junction_pause_c = 88;
    int junction_resume_c = 78;
    int mem_pause_c = 71;
    int mem_resume_c = 64;
    int vrmem1_pause_c = 122;
    int vrmem1_resume_c = 116;

    int junction_stop_c = 95;
    int mem_stop_c = 80;
    int vrmem1_stop_c = 126;
};

struct CardThermalSample {
    std::string pci_slot;
    int junction_c = 0;
    int mem_c = 0;
    int vrmem1_c = 0;     // 0 if sensor not exposed on this card
    bool has_vrmem1 = false;
    bool sensor_ok = true;
};

struct ThermalDecision {
    ThermalAction action = ThermalAction::kContinue;
    int max_junction_c = 0;
    int max_mem_c = 0;
    int max_vrmem1_c = 0;
    std::string reason;
};

class ThermalGuard {
public:
    explicit ThermalGuard(ThermalThresholds thresholds = {});

    // Pure evaluation (deterministic, testable without /sys hardware).
    ThermalDecision evaluate(const std::vector<CardThermalSample>& samples);

    // Reads live MI50 (0x66a0 / 0x66a1) hwmon sensors from sysfs.
    static std::vector<CardThermalSample> sample_sysfs(
        const std::string& amdgpu_driver_dir = "/sys/bus/pci/drivers/amdgpu");

    // A watcher emits "raw epoch" and "epoch uid=raw ...". When the watched
    // device disappears the scalar can keep updating from the other cards.
    // Always bind both records to the required UID and inventory.
    static bool bind_watcher(std::vector<CardThermalSample>& cards,
                             const std::vector<std::string>& ids,
                             const std::string& watched, const std::string& scalar,
                             const std::string& devices, int64_t now);

    bool is_paused() const { return paused_; }
    const ThermalThresholds& thresholds() const { return thresholds_; }

private:
    ThermalThresholds thresholds_;
    bool paused_ = false;
};

}  // namespace vegajet::spine
