// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_m5n_gdp_abi.hpp"
namespace vegajet::m5n {
// Grid (nh,4,runs), 256 threads. Positions are absolute token counts.
// origin is the last ordinary prefill/step state. Start a new epoch on any
// externally restored prefix. One run per lane, 1..5 consecutive rows.
// count=0 drains the selected prefix into ring slot (origin+6)%8 without
// touching the history. Copy that slot to pos%8 before resuming stock GDP.
struct GdpReplayRun { uint32_t first, lane, pos, count, origin; };
struct GdpReplayKA { GdpKA g; GdpReplayRun runs[24]; };
static_assert(sizeof(GdpReplayKA) == 624);
}
