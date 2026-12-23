// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vj_ds41_spec_abi.hpp"

namespace vjwob {
constexpr unsigned dim = 5120;
#if defined(VJ_WOB_T59)
constexpr unsigned rows = 88, tiles = (dim + rows - 1) / rows;
#elif defined(VJ_WOB_T64)
constexpr unsigned rows = 80, tiles = dim / rows;  // 64 tiles fill all 60 CUs; 80 rows = 10 uint4 per tile
#else
constexpr unsigned rows = 128, tiles = dim / rows;
#endif
constexpr unsigned threads = 512, mix = 24, experts = 136;
#if defined(VJ_WOB_T64)
// 40 dedicated WGs + 23 non-winning mix helpers cover 63 router groups.
// 10 groups own 3 experts and 53 own 2 experts (30 + 106 = 136).
constexpr unsigned route = 63;
constexpr unsigned route_triples = experts - 2u * route;
#else
constexpr unsigned route = experts / 4;
#endif
constexpr unsigned dedicated = tiles > mix ? tiles - mix : 0u;
constexpr unsigned helpers = route > dedicated ? route - dedicated : 0u;
#if defined(VJ_WOB_T64)
static_assert(tiles == 64 && route == 63 && route_triples == 10 && helpers < mix &&
              route_triples * 3u + (route - route_triples) * 2u == experts);
#elif defined(VJ_WOB_T59)
static_assert(tiles == 59 && tiles <= 64 && helpers == 0 && mix + route == 58);
static_assert((tiles - 1) * rows == 5104 && rows % 8 == 0);
#else
static_assert(tiles == 40 && helpers < mix && route * threads / 64 == 272);
#endif

// The projection reads the existing per-token ArTile epoch word. Only
// Recv carries a by-value epoch mirror; this is ONE ordered collective.
struct alignas(16) Push {
    uint64_t w, ws, x, epoch_va, status;
    uint64_t rx[3], flag[3];
    uint32_t cols, me;
};
struct alignas(16) Recv {
    vjds41spec::HcBoundaryArgs hc;
    uint64_t router, reserved;
};
static_assert(sizeof(Push) == 96 && sizeof(Recv) == 272);

// Keep the receiver's epoch mirror at its original offset.
struct FusedArgs {
    Recv recv;
    Push push;
};
static_assert(sizeof(FusedArgs) == 368 && sizeof(FusedArgs) % 8 == 0);

#if defined(__HIP__) || defined(__HIPCC__)
#define VJ_WOB_HD __host__ __device__ inline
#else
#define VJ_WOB_HD inline
#endif
VJ_WOB_HD constexpr unsigned pair_row(unsigned tile, unsigned half, unsigned pass, unsigned wg) {
    return tile * rows + (pass * (wg / 32) + half) * 2;
}
VJ_WOB_HD constexpr unsigned vector_slot(unsigned epoch, unsigned me, unsigned tile, unsigned v) {
#if defined(VJ_WOB_T59)
    // The compact 5120-half slots have no room for the last 72 zeros.
    // Reserve six aligned tail slots beyond both ordinary banks.
    if (tile == tiles - 1) return 6 * (dim / 8) + ((epoch & 1u) * 3 + me) * (rows / 8) + v;
#endif
    return ((epoch & 1u) * 3 + me) * (dim / 8) + tile * (rows / 8) + v;
}
// The last mix arrival owns Sinkhorn. Only the smaller dedicated grids
// need early mix writers to join the router.
VJ_WOB_HD constexpr unsigned route_group(unsigned tile, unsigned arrival) {
#if defined(VJ_WOB_T59)
    (void)arrival;
    return tile >= mix ? tile - mix : route;
#else
    return tile >= mix ? tile - mix : dedicated + arrival;
#endif
}
VJ_WOB_HD constexpr unsigned logical_lane(unsigned tid) {
    return ((tid >> 1) & 32u) | (tid & 31u);
}
#if defined(VJ_WOB_T64)
VJ_WOB_HD constexpr unsigned route_row0(unsigned group) {
    return group < route_triples ? group * 3u : route_triples * 3u + (group - route_triples) * 2u;
}
VJ_WOB_HD constexpr unsigned route_rows(unsigned group) { return group < route_triples ? 3u : 2u; }
#endif
#undef VJ_WOB_HD
} // namespace vjwob
