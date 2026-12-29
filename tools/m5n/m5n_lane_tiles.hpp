// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/m5n/vj_m5n_gemv_m_abi.hpp"
namespace vegajet::m5n {
// Physical verification remains one wide grid of lanes. Independent GEMV
// products are tiled across existing 2..8-row kernels within that submission.
// Avoid the unsupported one-row tail (nine remaining becomes seven + two).
inline GemvSetFastKA lane_tile(const GemvSetFastKA& src, uint32_t first) {
    auto tile = src;
    const uint32_t left = src.m - first;
    tile.m = left == 9 ? 7 : left > 8 ? 8 : left;
    if (tile.gate_wgs) {
        auto& g = tile.gdp;
        g.x += uint64_t(first) * g.x_stride * 4;
        g.rec += uint64_t(first) * g.nh * 16;
        g.m = tile.m;
        tile.gate_wgs = g.nh * ((tile.m + 3) / 4);
    }
    if (tile.router_wgs) {
        tile.router.x += first * kMixDim;
        tile.router.y += first * tile.router.rows;
    }
    for (uint32_t j = 0; j < tile.nseg; ++j) {
        auto& seg = tile.seg[j];
        const uint32_t stride = seg.flags & kSegHNorm ? 4 * seg.cols :
                                seg.xd ? seg.cols : seg.cols + seg.cols / 8;
        seg.xq += first * stride;
        if (seg.xd) seg.xd += first * (seg.cols / 32);
        seg.y += first * seg.y_stride;
        if (seg.y_xq) seg.y_xq += first * seg.y_q_cols;
        if (seg.y_xd) seg.y_xd += first * (seg.y_q_cols / 32);
    }
    return tile;
}
}
