// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace vjhcv2 {
// Full 44-group grid computes y only; a subsequent 24-group grid
// without this bit must complete the coefficients before readback.
constexpr uint32_t kGather = 1u << 18; // collapse only: hc_fn=mail, hc_scale=read CSA status
constexpr uint32_t kIsland = 1u << 17; // FP32 5120, 49 groups
constexpr uint32_t kCollapseOnly = 1u << 16;
struct VjDs41HcPreV2Args {
    uint64_t x, hc_fn, hc_scale, hc_base, pre_in, norm_w;
    uint64_t pre, post, comb, y, ybf16, yq8, yq8s, yq1, status, scratch;
    uint32_t n, dim, iters, flags;
    float hc_eps, norm_eps;
};
static_assert(sizeof(VjDs41HcPreV2Args) == 152);
}
