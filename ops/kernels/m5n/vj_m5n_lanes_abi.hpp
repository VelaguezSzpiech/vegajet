// SPDX-License-Identifier: AGPL-3.0-only
// Kernel arguments of the steps that serve several independent chats ("lanes") at once. Host + device.
#pragma once
#include <stdint.h>

#include "ops/kernels/m5n/vj_m5n_gemv_m_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_stage_abi.hpp"

namespace vegajet::m5n {

#if (defined(M5N_WIDE20) || defined(M5N_WIDE30)) && !defined(M5N_TEN)
#error Wide row tables require M5N_TEN on both host and device
#endif
#if defined(M5N_WIDE20) && defined(M5N_WIDE30)
#error Select exactly one wide row table on both host and device
#endif
#if defined(M5N_WIDE30)
inline constexpr uint32_t kLaneMaxRows = 30, kLaneMaxLanes = 10;
#elif defined(M5N_WIDE20)
inline constexpr uint32_t kLaneMaxRows = 20, kLaneMaxLanes = 10;
#elif defined(M5N_TEN)
inline constexpr uint32_t kLaneMaxRows = 10, kLaneMaxLanes = 10;
#elif defined(M5N_COW)
inline constexpr uint32_t kLaneMaxRows = 8, kLaneMaxLanes = 10;
#else
inline constexpr uint32_t kLaneMaxRows = 8, kLaneMaxLanes = 8;
#endif

// Which chat and position each row of the step belongs to. The rows of one lane are consecutive and ascending in position
// (a "run"). KV and indexer-key caches hold lane_rows rows per lane, the GDP rings are allocated once per lane.
#ifdef M5N_LONG_SWARM
inline constexpr uint32_t kPositionBits = 20;
#else
inline constexpr uint32_t kPositionBits = 16;
#endif
inline constexpr uint32_t kPositionMask = (1u << kPositionBits) - 1;
// A draft needs two (score, id) pairs in the target's two-word result buffer.
inline constexpr uint32_t kDraftBatch = kLaneMaxRows == 30 ? kLaneMaxLanes : 4;
static_assert(2 * kDraftBatch <= kLaneMaxRows);
inline constexpr uint32_t kLaneRuns = kLaneMaxRows < kLaneMaxLanes ? kLaneMaxRows : kLaneMaxLanes;
struct LaneRows {
    uint32_t m, runs, lane_rows;
    uint32_t row[kLaneMaxRows];  // position | lane << kPositionBits
    uint32_t run[kLaneRuns];  // first row | rows << 8
};
struct LaneRow {  // host side
    uint32_t lane, pos;
    bool operator==(const LaneRow& o) const { return lane == o.lane && pos == o.pos; }
};
static_assert(sizeof(LaneRows) == 12 + 4 * (kLaneMaxRows + kLaneRuns));

// Stage1KA with s.gdp_wgs = runs * 4 nh; s.gdp and s.kv point at lane 0, their pos is unused.
struct Stage1LanesKA { Stage1KA s; LaneRows rows; };
// vj_m5n_stage1_lanes_split, 5..8 rows: two groups route four rows each. routed counts them over all launches (starts at 0,
// two per launch); the group that finds it odd is the last and plans the items.
struct Stage1SplitKA { Stage1LanesKA l; uint32_t* routed; };
struct Stage2LanesKA { Stage2FastKA s; LaneRows rows; };     // s.prep.ikey: lane 0
struct IdxPrepLanesKA { ::m5n::IdxPrepArgs a; LaneRows rows; };
struct IdxScoreLanesKA { ::m5n::IdxScoreArgs a; LaneRows rows; };    // grid as idx_score, for the longest row
struct IdxSelectLanesKA { ::m5n::IdxSelectArgs a; LaneRows rows; };
struct AttnChunkLanesKA { ::m5n::AttnChunkArgs a; LaneRows rows;
#ifdef M5N_V4
    const uint8_t* v4;
#endif
};  // a.nchunk: of the longest row
inline constexpr uint32_t kLaneChunkLds = 4 * 6 * 256 * 4;  // dynamic LDS of vj_m5n_attn_chunk_lanes, bytes
struct AttnMergeLanesKA { AttnMergeQ8KA a; LaneRows rows; };
static_assert(sizeof(Stage1SplitKA) <= 768 && sizeof(Stage2LanesKA) <= 768);  // 1024 with the implicit arguments

}  // namespace vegajet::m5n
