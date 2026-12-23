// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vj_ds41_verify_dense_v2.hpp"

namespace vjdensev3 {
// Same token-strided planes and by-value ABI as v2; only the row/K geometry changes.
using vjdensev2::Args;
using vjdensev2::kW4A4;
using vjdensev2::kW4A8;
using vjdensev2::kQ8;
using vjdensev2::kFuseQ;
using vjdensev2::kMaxCols;
using vjdensev2::compatible;
inline constexpr const char* kObject = "vj_ds41_verify_dense_v3.hsaco";
inline constexpr const char* kM4W4A4Symbol = "vj_verify_dense_v3_m4_w4a4";
inline constexpr const char* kM4Q8Symbol = "vj_verify_dense_v3_m4_q8";
inline constexpr const char* kM4W4A8Symbol = "vj_verify_dense_v3_m4_w4a8";
inline constexpr const char* kM6W4A4Symbol = "vj_verify_dense_v3_m6_w4a4";
inline constexpr const char* kM6Q8Symbol = "vj_verify_dense_v3_m6_q8";
inline constexpr const char* kM6W4A8Symbol = "vj_verify_dense_v3_m6_w4a8";
inline constexpr uint32_t kM4W4A4KernargBytes = 72, kM4Q8KernargBytes = 72, kM4W4A8KernargBytes = 72;
inline constexpr uint32_t kM6W4A4KernargBytes = 72, kM6Q8KernargBytes = 72, kM6W4A8KernargBytes = 72;
static_assert(sizeof(Args) == kM4W4A4KernargBytes && sizeof(Args) == kM4Q8KernargBytes &&
              sizeof(Args) == kM4W4A8KernargBytes && sizeof(Args) == kM6W4A4KernargBytes &&
              sizeof(Args) == kM6Q8KernargBytes && sizeof(Args) == kM6W4A8KernargBytes);

inline constexpr uint32_t kThreads = 64, kLanesPerRow = 8, kRowsPerWg = kThreads / kLanesPerRow;
static_assert(kRowsPerWg == vjdensev2::kRowsPerWg && kThreads <= vjdensev2::kThreads,
              "v2 compatibility grid bound must also cover v3");
using vjdensev2::grid;

constexpr const char* symbol(uint32_t M, uint32_t format) {
    if (M < 2 || M > 6 || format > kW4A8) return nullptr;
    if (M <= 4) return format == kW4A4 ? kM4W4A4Symbol : format == kQ8 ? kM4Q8Symbol : kM4W4A8Symbol;
    return format == kW4A4 ? kM6W4A4Symbol : format == kQ8 ? kM6Q8Symbol : kM6W4A8Symbol;
}

// Dual-output QKV verify entry (VJ_DS41_VERIFY_QKV_DUAL=1): one launch runs matrix A on
// blockIdx.x < grid(rows_a) and matrix B on grid(rows_a)..grid(rows_a)+grid(rows_b)-1 while
// sharing the same activation planes and the identical 8-lane/row weight-once staging.
struct alignas(8) DualArgs {
    uint64_t w_a, ws_a, w_b, ws_b;
    uint64_t x, xs;
    uint64_t y_a, y_b;
    uint32_t rows_a, rows_b, cols, format;
    uint32_t flags, M, x_tok_bytes, xs_tok_bytes;
    uint32_t y_a_tok_bytes, y_b_tok_bytes;
};
inline constexpr const char* kM4DualSymbol = "vj_verify_dense_v3_m4_dual";
inline constexpr const char* kM6DualSymbol = "vj_verify_dense_v3_m6_dual";
inline constexpr uint32_t kM4DualKernargBytes = 104, kM6DualKernargBytes = 104;
static_assert(sizeof(DualArgs) == kM4DualKernargBytes && sizeof(DualArgs) == kM6DualKernargBytes &&
              offsetof(DualArgs, y_a_tok_bytes) == 96 && offsetof(DualArgs, y_b_tok_bytes) == 100);

constexpr const char* dual_symbol(uint32_t M) {
    if (M < 2 || M > 6) return nullptr;
    return M <= 4 ? kM4DualSymbol : kM6DualSymbol;
}
constexpr uint32_t dual_grid(uint32_t rows_a, uint32_t rows_b) {
    return grid(rows_a) + grid(rows_b);
}
constexpr bool dual_compatible(const DualArgs& a, uint32_t max_m = 6) {
    if (a.M < 1 || a.M > max_m || (a.format != kQ8 && a.format != kW4A8)) return false;
    if (!a.rows_a || !a.rows_b) return false;
    if (grid(a.rows_a) > UINT32_MAX - grid(a.rows_b) ||
        grid(a.rows_a) + grid(a.rows_b) > UINT32_MAX / kThreads) return false;
    const Args aa{a.w_a, a.ws_a, a.x, a.xs, a.y_a, a.rows_a, a.cols, a.format, a.flags, a.M,
                  a.x_tok_bytes, a.xs_tok_bytes, a.y_a_tok_bytes};
    const Args bb{a.w_b, a.ws_b, a.x, a.xs, a.y_b, a.rows_b, a.cols, a.format, a.flags, a.M,
                  a.x_tok_bytes, a.xs_tok_bytes, a.y_b_tok_bytes};
    return compatible(aa, max_m) && compatible(bb, max_m);
}
} // namespace vjdensev3
