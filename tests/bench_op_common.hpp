// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/hsaco_gate.hpp"
#include "core/hsaco_isa_scan.hpp"
#include "core/hw_profile.hpp"
#include "core/json_lite.hpp"
#include "core/kfd_device.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace vjbench {
inline void check(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

template<class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    static_assert(std::is_arithmetic_v<T>);
    return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)));
}

struct Flags {
    bool oracle_ok = true, determinism_ok = true, staleness_ok = true, sync_ok = true, physics_ok = true;
    bool pass() const { return oracle_ok && determinism_ok && staleness_ok && sync_ok && physics_ok; }
    void combine(const Flags& f) {
        oracle_ok &= f.oracle_ok;
        determinism_ok &= f.determinism_ok;
        staleness_ok &= f.staleness_ok;
        sync_ok &= f.sync_ok;
        physics_ok &= f.physics_ok;
    }
};

template<class Poison, class Run, class Read, class Mutate, class Oracle, class Matches>
Flags verify_outputs(Poison poison, Run run, Read read, Mutate mutate, Oracle oracle, Matches matches) {
    auto sample = [&] { poison(); run(); return read(); };
    Flags flags;
    const auto expected = oracle(), first = sample();
    flags.oracle_ok = matches(first, expected);
    for (unsigned i = 0; i < 2; ++i) {
        auto next = sample();
        flags.oracle_ok &= matches(next, expected);
        flags.determinism_ok &= same_bits(first, next);
    }
    mutate(); // Never reallocates device inputs or outputs.
    const auto changed = sample(), expected_changed = oracle();
    flags.oracle_ok &= matches(changed, expected_changed);
    flags.staleness_ok = !same_bits(expected, expected_changed) && !same_bits(first, changed)
        && matches(changed, expected_changed);
    return flags;
}

template<class Poison, class Run, class Read, class Mutate, class Oracle, class Equal>
Flags verify(Poison poison, Run run, Read read, Mutate mutate, Oracle oracle, Equal equal) {
    return verify_outputs(poison, run, read, mutate, oracle, [&](const auto& observed, const auto& expected) {
        return !expected.empty() && std::equal(observed.begin(), observed.end(), expected.begin(), expected.end(), equal);
    });
}

inline double median(std::vector<double> samples) {
    check(!samples.empty(), "no timing samples");
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    return (samples[(n - 1) / 2] + samples[n / 2]) * 0.5;
}

template<class Poison, class Enqueue, class Sync, class Valid>
double measure(Poison poison, Enqueue enqueue, Sync sync, Valid valid, Flags& flags) {
    if (!flags.pass()) return 0;
    using Clock = std::chrono::steady_clock;
    auto sample = [&] {
        poison(); // Synchronous, deliberately outside the timed interval.
        const auto start = Clock::now();
        enqueue();
        sync();
        const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        flags.sync_ok &= std::isfinite(elapsed) && elapsed > 0 && valid();
        return elapsed;
    };
    std::vector<double> samples;
    for (unsigned i = 0; i < 7; ++i) samples.push_back(sample());
    const double center = median(samples);
    // Independently fence an idle queue before a fresh dispatch and verify the resulting writes.
    std::vector<double> fenced;
    for (unsigned i = 0; i < 3; ++i) { sync(); fenced.push_back(sample()); }
    const double cross_check = median(fenced);
    flags.sync_ok &= center > 0 && cross_check >= center / 5.0 && cross_check <= 5.0 * center;
    return center;
}

// Match calibration by hardware identity, not DRM index or the queue's logical rank.
inline double peak_gbs(const vegajet::kfd::DeviceInfo& gpu) {
    using namespace vegajet;
    const auto valid = [](double gbps) { return std::isfinite(gbps) && gbps > 0 && gbps <= 1600; };
    std::ifstream input(hw::default_path());
    const std::string raw{std::istreambuf_iterator<char>(input), {}};
    json::Value profile;
    if (json::parse(raw, profile)) {
        if (const auto* gpus = profile.get("gpus"); gpus && gpus->is_array()) {
            for (const auto& entry : gpus->arr) {
                const auto* id = entry.get("unique_id");
                const auto* bdf = entry.get("bdf");
                if (!gpu.unique_id || gpu.unique_id_hex.empty() || !id || !id->is_string() ||
                    id->str != gpu.unique_id_hex) {
                    if (gpu.bdf.empty() || !bdf || !bdf->is_string() || bdf->str != gpu.bdf) continue;
                }
                for (const char* key : {"bw_hbm_gbs", "bw_gbs"}) {
                    const auto* bw = entry.get(key);
                    if (bw && bw->is_number() && valid(bw->num)) return bw->num;
                }
            }
        }
    }
    // Missing calibration is not a new measurement. Use physical DDR bus throughput if known.
    const double bus = gpu.mclk_mhz * 2.0 * hw::kHbm2BusBits / 8000.0;
    return valid(bus) ? bus : 955.38;
}

struct Summary {
    struct Sample { std::string shape; double usec, bandwidth, efficiency; };
    Flags flags;
    std::vector<Sample> samples;
    uint32_t vgprs = 0;
    uint64_t text_bytes = 0;

    void sample(std::string shape, double usec, uint64_t memory_bytes, double peak) {
        if (!(usec > 0) || !std::isfinite(usec)) {
            samples.push_back({std::move(shape), 0, 0, 0}); // Correctness failure: not timed.
            return;
        }
        const double bw = memory_bytes / (usec * 1000.0);
        const double eff = 100.0 * bw / peak;
        flags.physics_ok &= std::isfinite(eff) && eff >= 0.0 && eff <= 105.0;
        samples.push_back({std::move(shape), usec, bw, eff});
    }

    int print(std::string_view op) const {
        const auto metric = [](double value) { return std::isfinite(value) ? std::to_string(value) : "null"; };
        const auto* representative = static_cast<const Sample*>(nullptr);
        std::vector<const Sample*> measured;
        std::cout << "{\"op\":\"" << op << "\",\"shapes\":[";
        for (const auto& s : samples) {
            if (s.usec > 0) measured.push_back(&s);
            std::cout << (&s == &samples.front() ? "" : ",") << s.shape.substr(0, s.shape.size() - 1)
                      << ",\"median_us\":" << (s.usec ? metric(s.usec) : "null")
                      << ",\"hbm_gbps\":" << (s.usec ? metric(s.bandwidth) : "null")
                      << ",\"eff_pct\":" << (s.usec ? metric(s.efficiency) : "null") << '}';
        }
        // Use the upper middle measured shape on ties/even counts; report its
        // other metrics instead of assembling a tuple from unrelated medians.
        std::stable_sort(measured.begin(), measured.end(), [](auto* a, auto* b) { return a->usec < b->usec; });
        if (!measured.empty()) representative = measured[measured.size() / 2];
        std::cout << "],\"median_us\":" << (representative ? metric(representative->usec) : "null")
                  << ",\"hbm_gbps\":" << (representative ? metric(representative->bandwidth) : "null")
                  << ",\"eff_pct\":" << (representative ? metric(representative->efficiency) : "null")
                  << ",\"vgprs\":" << vgprs << ",\"text_bytes\":" << text_bytes
                  << std::boolalpha << ",\"oracle_ok\":" << flags.oracle_ok << ",\"determinism_ok\":"
                  << flags.determinism_ok << ",\"staleness_ok\":" << flags.staleness_ok << ",\"sync_ok\":"
                  << flags.sync_ok << ",\"physics_ok\":" << flags.physics_ok << "}\n";
        return flags.pass() ? 0 : 2;
    }
};

inline std::string code_path(int argc, char** argv) {
    const char* permitted = std::getenv("VJ_ALLOW_GPU");
    check(permitted && std::string_view(permitted) == "1", "run GPU operator benches through vj_judge");
    check(argc == 2, "expected the built HSACO directory");
    return argv[1];
}

inline void load(vegajet::kfd::Device& dev, const std::string& path, size_t rank) {
    const auto gate = vegajet::gate::check_code_object_file(path);
    const auto isa = vegajet::isa::scan_code_object_file(path);
    check(gate.ok && gate.max_sgpr_spills == 0 && isa.ok && isa.mubuf_lds_dword == 0,
          "operator HSACO gate failed: " + path);
    std::string why;
    if (!dev.load_hsaco(rank, path, &why)) throw std::runtime_error(why);
}

inline const vegajet::kfd::LoadedKernel& kernel(vegajet::kfd::Device& dev, size_t rank, const std::string& path,
                                               const std::string& name, Summary& summary, uint32_t vgpr_limit = 64) {
    const auto* k = dev.get_kernel(rank, name);
    check(k && k->vgpr_count && k->vgpr_count <= vgpr_limit && !k->private_segment_fixed_size
          && !k->sgpr_spill_count && !k->vgpr_spill_count, "operator kernel metadata rejected: " + name);
    std::ifstream input(path, std::ios::binary);
    const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(input), {}};
    const auto sizes = vegajet::gate::elf_function_sizes(bytes.data(), bytes.size());
    const auto it = sizes.find(name);
    check(it != sizes.end() && it->second && it->second < vegajet::gate::kMaxCodeBytes,
          "operator kernel code size rejected: " + name);
    summary.text_bytes = std::max(summary.text_bytes, it->second);
    summary.vgprs = std::max(summary.vgprs, k->vgpr_count);
    return *k;
}

template<class T>
void put(vegajet::kfd::Device& dev, size_t rank, uint64_t addr, const std::vector<T>& data) {
    check(addr && dev.upload_to_vram(rank, addr, data.data(), data.size() * sizeof(T)), "GPU upload failed");
}

template<class T>
std::vector<T> get(vegajet::kfd::Device& dev, size_t rank, uint64_t addr, size_t count) {
    std::vector<T> data(count);
    check(addr && dev.download_from_vram(rank, data.data(), addr, data.size() * sizeof(T)), "GPU download failed");
    return data;
}
} // namespace vjbench
