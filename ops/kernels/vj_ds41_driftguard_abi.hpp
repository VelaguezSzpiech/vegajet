// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

namespace ds41::driftguard {

inline constexpr uint32_t kProbeThreads = 256;
inline constexpr uint32_t kVjDs41DriftProbeKernargBytes = 40;
inline constexpr const char* kVjDs41DriftProbeSymbol = "vj_ds41_drift_probe";

// One response per vocabulary shard, relative to the same global max logit.
struct ShardProbe {
    float mass;
    uint32_t ahead;
    uint32_t winner_seen;
    uint32_t invalid;
};

struct alignas(8) ProbeArgs {
    uint64_t row;
    uint64_t out;
    uint32_t rows;
    uint32_t row0;
    uint32_t draft_id;
    uint32_t winner_id;
    float draft_logit;
    float winner_logit;
};
static_assert(sizeof(ShardProbe) == 16 && sizeof(ProbeArgs) == kVjDs41DriftProbeKernargBytes);

struct Probe {
    double p_d;
    double p_y;
    uint32_t rank;
};

}  // namespace ds41::driftguard
