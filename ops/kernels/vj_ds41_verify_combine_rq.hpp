// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
namespace vjrq {
namespace sp = vjds41split;
struct Args { sp::ArArgs ar; sp::CombinedArgs pre; };
static_assert(sizeof(Args) == 280 && offsetof(Args, ar) == 0);
inline constexpr char symbol[] = "vj_ds41_verify_combine_rq";
inline constexpr char object[] = "vj_ds41_verify_combine_rq.hsaco";
// Last cache line of verify arrivals; router k_eff scratch starts at +32/+64.
inline constexpr unsigned counter_offset = 192, counter_bytes = 64;
inline constexpr unsigned stripes = 8, tiles_per = 5;
static_assert(stripes * tiles_per == sp::b::kTiles && stripes * sp::b::kTile == 1024);
}
