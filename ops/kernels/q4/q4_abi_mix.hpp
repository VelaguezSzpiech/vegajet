// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>
namespace vegajet::q4 {
// Source [M,2048] f32. Destination has the same size, with layout determined
// by the matching stage/product pair. Grid (4, M), block 128.
struct PleStageKA { uint64_t src, dst; uint32_t M, pad; };
}
