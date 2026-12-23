// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_dspark_q2.hpp"
#include "core/vm_layer_program.hpp"
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

namespace vegajet::armor {
constexpr double kCapGiB = 30.2;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kCapBytes = 302 * kGiB / 10;
constexpr uint64_t kBo = 2ull << 20; // Device::prepare_compute rounds UP to this granule

inline bool freeze_override() {
    const char* s = std::getenv("VJ_I_ACCEPT_CARD48_FREEZE");
    return s && !std::strcmp(s, "1");
}

inline std::string arena_request(bool ds41, const char* value, double& gib) {
    gib = kCapGiB;
    if (value) {
        char* end = nullptr;
        gib = std::strtod(value, &end);
        if (end == value || *end || !std::isfinite(gib) || gib < 4 || gib > 31.6)
            return "invalid VEGAJET_VRAM_ARENA_GIB";
    }
    if (!ds41 && gib > kCapGiB) gib = kCapGiB; // preserve the generic runtime ceiling
    if (ds41 && gib > kCapGiB && !freeze_override())
        return "DS4.1 arena exceeds 30.2 GiB/rank (freeze hazard)";
    // Never round a legal request through the physical ceiling, even at exactly 30.2.
    if (ds41 && gib <= kCapGiB && gib * kGiB > (kCapBytes / kBo) * kBo)
        gib = double((kCapBytes / kBo) * kBo) / kGiB;
    return {};
}

inline bool slab_ok(uint64_t bytes) {
    return bytes && (bytes <= kCapBytes || freeze_override());
}

// Parse only the kernel's unsigned decimal kB records. Duplicate, truncated,
// overflowed or inaccessible fields cannot be taken as evidence of zero swap.
inline bool read_kb(std::istream& in, std::map<std::string, uint64_t*> fields) {
    std::string line;
    while (std::getline(in, line)) {
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        auto it = fields.find(line.substr(0, colon));
        if (it == fields.end()) continue;
        std::istringstream row(line.substr(colon + 1));
        std::string n, unit, extra;
        if (!it->second || !(row >> n >> unit) || unit != "kB" || row >> extra) return false;
        const auto last = n.data() + n.size();
        auto r = std::from_chars(n.data(), last, *it->second);
        if (r.ec != std::errc{} || r.ptr != last) return false;
        it->second = nullptr;
    }
    for (const auto& field : fields) if (field.second) return false;
    return in.eof() && !in.bad();
}

inline std::string host_check(std::istream& mem, std::istream& status) {
    uint64_t available = 0, total = 0, free = 0, swapped = 0;
    if (!read_kb(mem, {{"MemAvailable", &available}, {"SwapTotal", &total}, {"SwapFree", &free}}) ||
        !read_kb(status, {{"VmSwap", &swapped}}))
        return "DS4.1: cannot verify /proc/meminfo and /proc/self/status";
    if (available < 40ull * 1024 * 1024) return "DS4.1: MemAvailable below 40 GiB";
    if (total != free || swapped) return "DS4.1: require SwapTotal == SwapFree and VmSwap == 0";
    return {};
}

inline std::string check_plan(const vmplan::TokenPlan* plan) {
    if (ds41_dspark_q2::q2_experts_env_on())
        return "VJ_DS41_DSPARK_Q2_EXPERTS quarantined on KFD; no validated draft Q2 reader";
    if (!plan) return {};
    for (const auto& launch : plan->launches) {
        auto it = launch.attrs.find("dspark_q2_experts");
        if (it != launch.attrs.end() && it->second != 0)
            return "DSpark Q2 expert plan quarantined on KFD";
    }
    if (vmplan::is_ds41_plan(*plan) && plan->n_layers >= 40) {
        // A pre-W9 plan can still request the unbudgeted second MTP bank.
        if (plan->fast_prefill) for (const auto& l : plan->launches)
            if (l.attrs.count("mtp_stage") && l.attrs.count("fast_prefill_moe_q3"))
                return "DS4.1 40L FAST_PREFILL: unbudgeted MTP row-interleaved weights";
        std::ifstream mem("/proc/meminfo"), status("/proc/self/status");
        return host_check(mem, status);
    }
    return {};
}
} // namespace vegajet::armor
