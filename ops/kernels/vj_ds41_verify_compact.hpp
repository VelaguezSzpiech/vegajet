// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>
#include <cstddef>
namespace vjcompact {
inline constexpr char object[] = "vj_ds41_verify_compact.hsaco";
inline constexpr char combine[] = "vj_ds41_verify_combine_v5";
inline constexpr char combine_opt[] = "vj_ds41_verify_combine_v5_opt";
inline constexpr char tap[] = "vj_ds41_verify_main_tap";
struct Tap {
    uint64_t x, pre, y;
    uint32_t rows, dim, y_stride, pad;
};
static_assert(sizeof(Tap) == 40);

// M=7..12 fused compact-seed entries (VJ_DS41_VERIFY_COMPACT_SEED).  The
// scalar seed kernels carry a fixed 6-row pointer table (vj_dspark_straight_abi
// kMaxRows); the wide verifier instead passes the token-0 row base and the
// per-token byte stride of each verify-layout span.  Every kernel below runs
// the same arithmetic (and per-token accumulation order) as the scalar kernel.
inline constexpr char kSeedNorm12Symbol[] = "vj_ds41_verify_seed_norm12";
inline constexpr char kSeedQuant12Symbol[] = "vj_ds41_verify_seed_quant12";
inline constexpr char kSeedQ8Wave12Symbol[] = "vj_ds41_verify_seed_q8wave12";
inline constexpr char kSeedW4A812Symbol[] = "vj_ds41_verify_seed_w4a8_12";
struct alignas(8) SeedNorm12Args {
    uint64_t x, norm, y;
    uint32_t cols, m, mode, x_stride;
    uint32_t y_stride, pad;
    float eps;
    uint32_t pad2;
};
static_assert(sizeof(SeedNorm12Args) == 56 && offsetof(SeedNorm12Args, cols) == 24 &&
              offsetof(SeedNorm12Args, eps) == 48);
struct alignas(8) SeedQuant12Args {
    uint64_t x, q, scale;
    uint32_t cols, m, sub4, groups_per_row;
    uint32_t x_stride, q_stride, scale_stride, pad;
};
static_assert(sizeof(SeedQuant12Args) == 56 && offsetof(SeedQuant12Args, cols) == 24);
struct alignas(8) SeedDense12Args {
    uint64_t w, ws, x, xs, y;
    uint32_t rows, cols, m, pad;
    uint32_t x_stride, xs_stride, y_stride, pad2;
};
static_assert(sizeof(SeedDense12Args) == 72 && offsetof(SeedDense12Args, rows) == 40);
} // namespace vjcompact
