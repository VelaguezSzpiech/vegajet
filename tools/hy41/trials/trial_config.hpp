// SPDX-License-Identifier: AGPL-3.0-only
// Default-off switchboard for the HY4.1 long-context CPU trial pack.
//
// Every candidate in this directory is inert unless its flag is explicitly set here.
// The default-constructed TrialFlags has all bits false. Nothing in this pack
// touches a device, the engine launcher, the model pack, or live state.
#pragma once
#include <cstdint>
#include <string_view>

namespace vegajet::hy41::trials {

enum class TrialId : uint32_t {
    D03 = 0, D04, D05, D06, D07, D08, D09, D10,
    R01, R02, R03, R04, R05, R06,
    P06, P07, P08, P09, P10,
    Count
};

constexpr std::string_view trial_name(TrialId id) {
    switch (id) {
        case TrialId::D03: return "D03";
        case TrialId::D04: return "D04";
        case TrialId::D05: return "D05";
        case TrialId::D06: return "D06";
        case TrialId::D07: return "D07";
        case TrialId::D08: return "D08";
        case TrialId::D09: return "D09";
        case TrialId::D10: return "D10";
        case TrialId::R01: return "R01";
        case TrialId::R02: return "R02";
        case TrialId::R03: return "R03";
        case TrialId::R04: return "R04";
        case TrialId::R05: return "R05";
        case TrialId::R06: return "R06";
        case TrialId::P06: return "P06";
        case TrialId::P07: return "P07";
        case TrialId::P08: return "P08";
        case TrialId::P09: return "P09";
        case TrialId::P10: return "P10";
        case TrialId::Count: return "COUNT";
    }
    return "UNKNOWN";
}

struct TrialFlags {
    bool d03 = false, d04 = false, d05 = false, d06 = false, d07 = false, d08 = false, d09 = false, d10 = false;
    bool r01 = false, r02 = false, r03 = false, r04 = false, r05 = false, r06 = false;
    bool p06 = false, p07 = false, p08 = false, p09 = false, p10 = false;

    constexpr bool enabled(TrialId id) const {
        switch (id) {
            case TrialId::D03: return d03; case TrialId::D04: return d04; case TrialId::D05: return d05; case TrialId::D06: return d06;
            case TrialId::D07: return d07; case TrialId::D08: return d08; case TrialId::D09: return d09; case TrialId::D10: return d10;
            case TrialId::R01: return r01; case TrialId::R02: return r02; case TrialId::R03: return r03; case TrialId::R04: return r04;
            case TrialId::R05: return r05; case TrialId::R06: return r06;
            case TrialId::P06: return p06; case TrialId::P07: return p07; case TrialId::P08: return p08; case TrialId::P09: return p09;
            case TrialId::P10: return p10;
            case TrialId::Count: return false;
        }
        return false;
    }
    void set(TrialId id, bool v) {
        switch (id) {
            case TrialId::D03: d03 = v; break; case TrialId::D04: d04 = v; break; case TrialId::D05: d05 = v; break; case TrialId::D06: d06 = v; break;
            case TrialId::D07: d07 = v; break; case TrialId::D08: d08 = v; break; case TrialId::D09: d09 = v; break; case TrialId::D10: d10 = v; break;
            case TrialId::R01: r01 = v; break; case TrialId::R02: r02 = v; break; case TrialId::R03: r03 = v; break; case TrialId::R04: r04 = v; break;
            case TrialId::R05: r05 = v; break; case TrialId::R06: r06 = v; break;
            case TrialId::P06: p06 = v; break; case TrialId::P07: p07 = v; break; case TrialId::P08: p08 = v; break; case TrialId::P09: p09 = v; break;
            case TrialId::P10: p10 = v; break;
            case TrialId::Count: break;
        }
    }
    constexpr bool any() const {
        for (uint32_t i = 0; i < uint32_t(TrialId::Count); ++i) if (enabled(TrialId(i))) return true;
        return false;
    }
};

static_assert(!TrialFlags{}.any(), "trial pack must be default-off");

// HY4.1 geometry shared by the CPU models (mirrors core/hy41_layout.hpp where useful,
// kept local so this trial pack only depends on the C++20 standard library).
constexpr uint32_t kCards = 3;
constexpr uint32_t kPool = 4;
constexpr uint32_t kLayers = 42;
constexpr uint32_t kTopPools = 512;
constexpr uint32_t kTopPositions = 2048;
constexpr uint32_t kMirrored = 190464;
constexpr uint32_t kDraftLayers = 5;
constexpr uint32_t kMaxDrafts = 7;
constexpr uint32_t kDraftBlock = 8;
constexpr uint32_t kLcRank = 128;
constexpr uint32_t kExpertTopK = 16;

}  // namespace vegajet::hy41::trials
