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
    // The default ceiling (200 W, 3 cards on the 1200 W reference PSU) exists on purpose: caps above it look invalid.
    vegajet::tp3::Tp3Config cfg;
    cfg.power_cap_w = {210.0, 210.0, 210.0};
    const auto checks = vegajet::tp3::check_power(cfg);
    bool failed = false;
    for (const auto& c : checks) failed = failed || !c.ok;
    check(failed, "the 200 W default still flags 210 W caps (fallback is not silently loosened)");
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

// Builds a profile whose GPUs are the given (index, cap) pairs, for the loader's structural checks.
std::string write_pairs(const char* name, const std::vector<std::pair<unsigned, double>>& gpus) {
    const std::string path = std::string("./") + name;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << "{\"schema\":1,\"arch\":\"gfx906\",\"source\":\"mock\",\"generated_at\":\"\",\"measured\":true,\"gpus\":[";
    for (size_t i = 0; i < gpus.size(); ++i) {
        if (i) f << ",";
        char buf[384];
        // "p2p" must carry one entry per GPU in the profile, so it is built to the same length.
        std::string p2p;
        for (size_t j = 0; j < gpus.size(); ++j) {
            if (j) p2p += ",";
            p2p += j == i ? "{\"kind\":\"none\"}" : "{\"kind\":\"pcie\",\"gbs\":12.0,\"latency_us\":8.0}";
        }
        std::snprintf(buf, sizeof buf,
                      "{\"index\":%u,\"id\":\"gpu%u\",\"n_cu\":60,\"cu\":60,\"vram_bytes\":34359738368,"
                      "\"mem\":\"HBM2\",\"bus_bits\":4096,\"mem_clock_mhz\":1140,\"mclk_mhz\":1140,"
                      "\"sclk_ghz\":1.725,\"bw_gbs\":839.772,\"power_cap_w\":%.6f,\"eta\":0.55,\"p2p\":[%s]}",
                      gpus[i].first, gpus[i].first, gpus[i].second, p2p.c_str());
        f << buf;
    }
    f << "]}";
    f.close();
    return path;
}

// A TP=3 config needs exactly three GPUs. A short profile left the untouched slots at stale values while
// the ceiling came from the overwritten ones, so a load that reported success produced a config that
// failed its own power checks; a long one silently dropped cards.
void test_wrong_gpu_count_refuses() {
    for (const char* name : {"test_pow_one.tmp.json", "test_pow_four.tmp.json"}) {
        const bool one = std::string(name) == "test_pow_one.tmp.json";
        const std::string path = one ? write_pairs(name, {{0u, 120.0}})
                                     : write_pairs(name, {{0u, 150.0}, {1u, 150.0}, {2u, 150.0}, {3u, 150.0}});
        vegajet::tp3::Tp3Config cfg;
        std::string err;
        const bool ok = vegajet::tp3::load_power_caps_from_profile(&cfg, &err, path);
        check(!ok, one ? "a 1-GPU profile cannot describe a TP=3 config"
                       : "a 4-GPU profile cannot describe a TP=3 config",
              err);
        check(cfg.power_cap_w[0] == 200.0 && cfg.power_cap_w[1] == 200.0 && cfg.power_cap_w[2] == 200.0,
              "a refused GPU count leaves the caps untouched");
        std::remove(path.c_str());
    }
}

// Caps are matched by Gpu::index, never by array position, so a profile whose indices do not cover the
// planned slots is refused instead of moving one card's measurement onto another slot.
void test_caps_matched_by_index() {
    const std::string path = write_pairs("test_pow_gap.tmp.json", {{0u, 120.0}, {2u, 175.0}, {5u, 140.0}});
    vegajet::tp3::Tp3Config cfg;
    std::string err;
    check(!vegajet::tp3::load_power_caps_from_profile(&cfg, &err, path),
          "a profile whose GPU indices do not cover slots 0..2 is refused");
    check(err.find("index") != std::string::npos, "refusal names the missing index", err);
    std::remove(path.c_str());
}

// hw_profile accepts any finite cap, so an absurd value would be adopted and would disable the gate.
void test_absurd_cap_refuses() {
    const std::string path = write_pairs("test_pow_absurd.tmp.json", {{0u, 1e9}, {1u, 150.0}, {2u, 150.0}});
    vegajet::tp3::Tp3Config cfg;
    std::string err;
    check(!vegajet::tp3::load_power_caps_from_profile(&cfg, &err, path),
          "a 1e9 W cap is refused instead of disabling the power gate");
    check(err.find("plausibility") != std::string::npos, "refusal explains the plausibility bound", err);
    std::remove(path.c_str());
}

// A ceiling below the floor makes every value fail, so reporting success would be a lie.
void test_ceiling_below_floor_refuses() {
    const std::string path = write_pairs("test_pow_low.tmp.json", {{0u, 40.0}, {1u, 40.0}, {2u, 40.0}});
    vegajet::tp3::Tp3Config cfg;
    std::string err;
    check(!vegajet::tp3::load_power_caps_from_profile(&cfg, &err, path),
          "caps below the 50 W floor are refused rather than adopted into a config that cannot pass");
    check(err.find("floor") != std::string::npos, "refusal mentions the floor", err);
    std::remove(path.c_str());
}

} // namespace

int main() {
    test_default_ceiling_rejects_the_rig();
    test_loader_adopts_measured_caps();
    test_missing_profile_falls_back();
    test_wrong_gpu_count_refuses();
    test_caps_matched_by_index();
    test_absurd_cap_refuses();
    test_ceiling_below_floor_refuses();
    if (failures != 0) {
        std::printf("test_tp3_power_profile: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_tp3_power_profile: all checks passed\n");
    return 0;
}
