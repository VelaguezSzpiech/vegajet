// SPDX-License-Identifier: AGPL-3.0-only
// Kernarg ABI of vj_gemv_q8_fused (ops/kernels/vj_gemv_q8_fused.hip): VJ_Q8_DP4A GEMV with the q8 activation
// quantization fused in (per workgroup, into dynamic LDS) and up to 4 weight matrices that share one input
// served by a single dispatch. Model-agnostic.
//
// Weights: planar VJ_Q8_DP4A rows (int8, `cols` bytes per row) + one f16 scale per 32 columns.
// Activations: fp32 rows of `cols` floats (stride x_stride floats), quantized exactly like ggml
// quantize_row_q8_0_ref (amax / 127, roundf, f16-rounded block scale) -> results are bit-identical to a
// separate quantize pass followed by the planar DP4A GEMV.
//
// Dense (ids == 0): m <= 4 tokens, y_s[t * y_stride_s + r] for every segment s.
// Expert (ids != 0): grid.y = slots; segment s rows are offset by ids[slot] * rows_s, the input row is
// slot / x_group (x_group 0 = slot), output y_s[slot * y_stride_s + r]; m must be 1.
// Grid: x = wg_end[nseg - 1] workgroups (segment s owns [wg_end[s-1], wg_end[s])), 256 threads,
// dynamic LDS = gemv_q8_fused_lds_bytes(m or 1, cols).
#pragma once
#include <cstdint>

namespace vegajet::ops {

struct GemvQ8FusedKA {
    uint64_t x, ids;
    uint64_t wq[4], wd[4], y[4];
    uint32_t rows[4], y_stride[4];
    uint32_t wg_end[4];
    uint32_t cols, x_stride, m, x_group;
    uint32_t nseg, rg, accumulate;
    float scale;
};
static_assert(sizeof(GemvQ8FusedKA) == 192, "GemvQ8FusedKA kernarg layout");

constexpr uint32_t kGemvQ8FusedMaxM = 4;
constexpr uint32_t kGemvCrelu2 = 2;  // output mode of vj_gemv_q8_fused_act

// lanes per row for a given K (multiple of 16 columns per lane-step)
inline constexpr uint32_t gemv_q8_fused_lanes(uint32_t cols) {
    return (cols / 16) >= 64 ? 64u : ((cols / 16) >= 32 ? 32u : 16u);
}
// rows handled by one workgroup per row-group iteration (4 waves)
inline constexpr uint32_t gemv_q8_fused_rows_per_group(uint32_t cols) { return 4u * (64u / gemv_q8_fused_lanes(cols)); }
inline constexpr uint32_t gemv_q8_fused_lds_bytes(uint32_t m, uint32_t cols) { return m * cols + m * (cols / 32) * 4; }

} // namespace vegajet::ops
