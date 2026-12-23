// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vj_ds41_verify_dense_v3.hpp"

namespace vjdensev4 {
// Same token-strided planes and by-value ABI as v2; only the row/K geometry changes.
using vjdensev2::Args;
using vjdensev2::kW4A4;
using vjdensev2::kW4A8;
using vjdensev2::kQ8;
using vjdensev2::kFuseQ;
using vjdensev2::kMaxCols;
using vjdensev2::compatible;
inline constexpr const char* kObject = "vj_ds41_verify_dense_v4.hsaco";
inline constexpr const char* kM4W4A4Symbol = "vj_verify_dense_v4_m4_w4a4";
inline constexpr const char* kM4Q8Symbol = "vj_verify_dense_v4_m4_q8";
inline constexpr const char* kM4W4A8Symbol = "vj_verify_dense_v4_m4_w4a8";
inline constexpr const char* kM6W4A4Symbol = "vj_verify_dense_v4_m6_w4a4";
inline constexpr const char* kM6Q8Symbol = "vj_verify_dense_v4_m6_q8";
inline constexpr const char* kM6W4A8Symbol = "vj_verify_dense_v4_m6_w4a8";
inline constexpr uint32_t kM4W4A4KernargBytes = 72, kM4Q8KernargBytes = 72, kM4W4A8KernargBytes = 72;
inline constexpr uint32_t kM6W4A4KernargBytes = 72, kM6Q8KernargBytes = 72, kM6W4A8KernargBytes = 72;
static_assert(sizeof(Args) == kM4W4A4KernargBytes && sizeof(Args) == kM4Q8KernargBytes &&
              sizeof(Args) == kM4W4A8KernargBytes && sizeof(Args) == kM6W4A4KernargBytes &&
              sizeof(Args) == kM6Q8KernargBytes && sizeof(Args) == kM6W4A8KernargBytes);

using vjdensev3::DualArgs;
using vjdensev3::dual_compatible;
// Use two waves when 32 rows/WG would give fewer than three WGs per
// CU on a 60-CU device. Dual sides share the width but round separately.
constexpr uint32_t threads(uint32_t rows) { return rows <= 179 * 32 ? 128 : 256; }
constexpr uint32_t groups(uint32_t rows, uint32_t nt) { return (rows - 1) / (nt / 8) + 1; }
constexpr uint32_t grid(uint32_t rows) { return groups(rows, threads(rows)); }
constexpr uint32_t dual_grid(uint32_t a, uint32_t b) {
    return groups(a, threads(a + b)) + groups(b, threads(a + b));
}
constexpr const char* symbol(uint32_t M, uint32_t format) {
    if (M < 2 || M > 6 || format > kW4A8) return nullptr;
    if (M <= 4) return format == kW4A4 ? kM4W4A4Symbol : format == kQ8 ? kM4Q8Symbol : kM4W4A8Symbol;
    return format == kW4A4 ? kM6W4A4Symbol : format == kQ8 ? kM6Q8Symbol : kM6W4A8Symbol;
}

inline constexpr const char* kM4DualSymbol = "vj_verify_dense_v4_m4_dual";
inline constexpr const char* kM6DualSymbol = "vj_verify_dense_v4_m6_dual";
inline constexpr uint32_t kM4DualKernargBytes = 104, kM6DualKernargBytes = 104;
static_assert(sizeof(DualArgs) == kM4DualKernargBytes && sizeof(DualArgs) == kM6DualKernargBytes &&
              offsetof(DualArgs, y_a_tok_bytes) == 96 && offsetof(DualArgs, y_b_tok_bytes) == 100);

constexpr const char* dual_symbol(uint32_t M) {
    if (M < 2 || M > 6) return nullptr;
    return M <= 4 ? kM4DualSymbol : kM6DualSymbol;
}
} // namespace vjdensev4
