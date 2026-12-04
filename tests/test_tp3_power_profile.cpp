// SPDX-License-Identifier: AGPL-3.0-only
// The per-card power ceiling must come from the rig's measured profile, not a hardcoded number:
// the MI50 x3 box runs 175 W caps, so a 150 W ceiling fails check_power on hardware that is fine.
// This locks the loader that adopts hw_profile.json and the conservative fallback when it is absent.
#include "core/hw_profile.hpp"
#include "core/tp3_plan.hpp"

#include <cstdio>
#include <fstream>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

// Same shape the rig writes into ~/.config/vegajet/hw_profile.json (schema 1, plus the legacy
// alias keys the roofline reader still uses). Caps deliberately differ per card.
const char* kProfileJson = R"json({
  "schema": 1,
  "arch": "gfx906",
  "source": "mock",
  "generated_at": "",
  "measured": true,
  "host_ram_gb": 67.289,
  "gpus": [
    {"index": 0, "id": "gpu0", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096, "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 839.772, "bw_hbm_gbs": 839.772, "power_cap_w": 175, "eta": 0.55, "p2p": [{"kind": "none"}, {"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}, {"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}]},
    {"index": 1, "id": "gpu1", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096, "mem_clock_mhz": 1000, "mclk_mhz": 1000, "sclk_ghz": 1.725, "bw_gbs": 745.105, "bw_hbm_gbs": 745.105, "power_cap_w": 150, "eta": 0.55, "p2p": [{"kind": "none"}, {"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}, {"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}]},
    {"index": 2, "id": "gpu2", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096, "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 841.528, "bw_hbm_gbs": 841.528, "power_cap_w": 175, "eta": 0.55, "p2p": [{"kind": "none"}, {"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}, {"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}]}
  ]
})json";

std::string write_profile(const char* name) {
    const std::string path = std::string("./") + name;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << kProfileJson;
    f.close();
    return path;
}

void test_default_ceiling_rejects_the_rig() {
    // The conservative default exists on purpose; it is what makes 175 W hardware look invalid.
    vegajet::tp3::Tp3Config cfg;
    cfg.power_cap_w = {175.0, 175.0, 175.0};
    const auto checks = vegajet::tp3::check_power(cfg);
    bool failed = false;
    for (const auto& c : checks) failed = failed || !c.ok;
    check(failed, "the 150 W default still flags 175 W caps (fallback is conservative, not silently loosened)");
}

void test_loader_adopts_measured_caps() {
    const std::string path = write_profile("test_tp3_power_profile.tmp.json");
    vegajet::tp3::Tp3Config cfg;
    std::string err;
    const bool ok = vegajet::tp3::load_power_caps_from_profile(&cfg, &err, path);
    check(ok, "profile caps load", err);
    if (!ok) return;
    check(cfg.power_cap_w[0] == 175.0, "gpu0 cap from the profile", std::to_string(cfg.power_cap_w[0]));
    check(cfg.power_cap_w[1] == 150.0, "gpu1 cap from the profile", std::to_string(cfg.power_cap_w[1]));
    check(cfg.power_cap_w[2] == 175.0, "gpu2 cap from the profile", std::to_string(cfg.power_cap_w[2]));
    check(cfg.cap_ceiling_w == 175.0, "ceiling is the highest measured cap", std::to_string(cfg.cap_ceiling_w));
    const auto checks = vegajet::tp3::check_power(cfg);
    int bad = 0;
    for (const auto& c : checks) bad += c.ok ? 0 : 1;
    check(bad == 0, "check_power passes once the measured caps are adopted", std::to_string(bad) + " failing check(s)");
    std::remove(path.c_str());
}

void test_missing_profile_falls_back() {
    vegajet::tp3::Tp3Config cfg;
    const double before = cfg.cap_ceiling_w;
    std::string err;
    const bool ok = vegajet::tp3::load_power_caps_from_profile(&cfg, &err, "./does-not-exist.hw_profile.json");
    check(!ok, "a missing profile is reported, not guessed");
    check(cfg.cap_ceiling_w == before, "a failed load leaves the config untouched");
    check(!err.empty(), "a failed load explains itself");
}

} // namespace

int main() {
    test_default_ceiling_rejects_the_rig();
    test_loader_adopts_measured_caps();
    test_missing_profile_falls_back();
    if (failures != 0) {
        std::printf("test_tp3_power_profile: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_tp3_power_profile: all checks passed\n");
    return 0;
}
