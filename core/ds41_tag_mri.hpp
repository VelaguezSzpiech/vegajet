// SPDX-License-Identifier: AGPL-3.0-only
// Zero-sync hardware timestamp MRI (VJ_DS41_TAG_MRI=1): pure host aggregation/formatting math.
//
// gfx906 s_memrealtime() ticks at 25 MHz, so 1 tick = 0.04 us. A step with N dispatches is bracketed by N+1
// vj_kfd_stamp_realtime() dispatches in the SAME zero-sync AQL batch:
//   stamps[0]     before dispatch 0
//   stamps[i + 1] right after dispatch i
// so delta_i = stamps[i + 1] - stamps[i] belongs to label[i]. The table aggregates deltas by kernel symbol/tag
// and sorts by descending device time, then name, so the report is deterministic for tests and diagnostics.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace vegajet::ds41tagmri {

// The device stamp buffer is 16 KiB = 2048 uint64_t entries (N+1 <= 2048).
constexpr uint32_t kMaxStamps = 2048u;
// Verify can exceed one ring window (even before inserting stamps).
constexpr uint32_t kMaxVerifyStamps = 8192u;
// gfx906 s_memrealtime() frequency: 25 MHz -> 0.04 us per tick.
constexpr double kTicksPerUs = 0.04;
constexpr double kTicksPerMs = 40.0;  // 25000 ticks / ms

inline double ticks_to_us(uint64_t ticks) { return static_cast<double>(ticks) * kTicksPerUs; }
inline double ticks_to_ms(uint64_t ticks) { return static_cast<double>(ticks) * kTicksPerUs / 1000.0; }

struct TagGroup {
    std::string name;
    uint64_t count = 0;
    uint64_t ticks = 0;
};

struct TagAggregate {
    uint64_t total_ticks = 0;
    uint64_t sum_delta_ticks = 0;
    std::vector<TagGroup> groups;
};

// stamps has n + 1 entries (or more; only stamps[0..n] are read); labels has n entries.
// Non-monotonic intervals (corrupt/partial stamp) contribute 0 to deltas; total is the first-to-last span.
inline TagAggregate aggregate_stamps(const uint64_t* stamps, const std::string* labels, size_t n) {
    TagAggregate out;
    if (n == 0 || !stamps || !labels) return out;
    out.total_ticks = stamps[n] >= stamps[0] ? stamps[n] - stamps[0] : 0u;
    std::map<std::string, TagGroup> by_name;
    for (size_t i = 0; i < n; ++i) {
        const int64_t raw = static_cast<int64_t>(stamps[i + 1]) - static_cast<int64_t>(stamps[i]);
        const uint64_t delta = raw > 0 ? static_cast<uint64_t>(raw) : 0u;
        out.sum_delta_ticks += delta;
        TagGroup& g = by_name[labels[i]];
        g.name = labels[i];
        g.count += 1u;
        g.ticks += delta;
    }
    out.groups.reserve(by_name.size());
    for (auto& kv : by_name) out.groups.push_back(std::move(kv.second));
    std::sort(out.groups.begin(), out.groups.end(), [](const TagGroup& a, const TagGroup& b) {
        if (a.ticks != b.ticks) return a.ticks > b.ticks;
        return a.name < b.name;
    });
    return out;
}

// Each slice is bracketed separately, so rank waits and host resubmission between slices never
// get charged to a kernel. Rebase the sliced timestamps onto one accumulated GPU timeline.
inline bool join_verify_slices(const std::vector<uint64_t>& raw, size_t count, size_t slice,
                               std::vector<uint64_t>& elapsed) {
    if (!count || !slice || raw.size() != count + 1u + (count - 1u) / slice) return false;
    elapsed.assign(count + 1u, 0u);
    size_t i = 0;
    for (size_t off = 0; off < count; off += slice) {
        uint64_t prev = raw[i++];
        if (!prev) return false;
        for (size_t k = off; k < std::min(off + slice, count); ++k) {
            const uint64_t next = raw[i++];
            if (next < prev) return false;
            elapsed[k + 1u] = elapsed[k] + next - prev;
            prev = next;
        }
    }
    return true;
}

inline std::string format_tag_mri_line(uint32_t pos, const TagAggregate& agg,
                                       const char* prefix = "[vj-tag-mri] rank0 step") {
    char head[256];
    std::snprintf(head, sizeof head,
                  "%s pos=%u total=%.3fms (sum_deltas=%.3fms)",
                  prefix, pos, ticks_to_ms(agg.total_ticks), ticks_to_ms(agg.sum_delta_ticks));
    std::string line(head);
    const uint64_t denom = agg.total_ticks ? agg.total_ticks : agg.sum_delta_ticks;
    for (const auto& g : agg.groups) {
        const double us_total = ticks_to_us(g.ticks);
        const double us_call = g.count ? us_total / static_cast<double>(g.count) : 0.0;
        const double pct = denom ? (100.0 * static_cast<double>(g.ticks) / static_cast<double>(denom)) : 0.0;
        char item[512];
        std::snprintf(item, sizeof item, " | %s(%llux) = %.3fms (%.1f us/call, %.1f%%)",
                      g.name.c_str(), static_cast<unsigned long long>(g.count), ticks_to_ms(g.ticks),
                      us_call, pct);
        line += item;
    }
    return line;
}

}  // namespace vegajet::ds41tagmri
