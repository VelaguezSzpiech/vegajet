// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/thermal_guard.hpp"
#include <fstream>
#include <ctime>
using namespace vegajet::spine;

// The supervisor is single-threaded. A sensor failure terminates the job.
extern "C" int sample(const char* uid, const char* scalar, const char* devices, int* peaks) noexcept {
    try {
        static ThermalGuard guard([] {
            ThermalThresholds limits;
            // Aligned workstation baseline (2026-12-29):
            // Junction 88/78/95 C, HBM 71/64/75 C, Card 48 VrMem1 strictly locked at 122/116/126 raw.
            limits.junction_pause_c = 88;
            limits.junction_resume_c = 78;
            limits.junction_stop_c = 95;
            limits.mem_pause_c = 71;
            limits.mem_resume_c = 64;
            limits.mem_stop_c = 75;
            limits.vrmem1_pause_c = 131;
            limits.vrmem1_resume_c = 126;
            limits.vrmem1_stop_c = 133;
            return limits;
        }());
        auto cards = ThermalGuard::sample_sysfs();
        if (cards.size() != 3) return 2;
        std::vector<std::string> ids;
        for (auto& card : cards) {
            std::ifstream input("/sys/bus/pci/drivers/amdgpu/" + card.pci_slot + "/unique_id");
            std::string id;
            if (!(input >> id)) return 2;
            ids.push_back(id);
        }
        if (!ThermalGuard::bind_watcher(cards, ids, uid, scalar, devices, std::time(nullptr))) return 2;
        auto d = guard.evaluate(cards);
        peaks[0] = d.max_mem_c;
        peaks[1] = d.max_junction_c;
        peaks[2] = d.max_vrmem1_c;
        return static_cast<int>(d.action);
    } catch (...) {
        return 2;
    }
}
