// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
#include "vj_ds41_verify_dense_v3.hpp"
#include "vj_ds41_verify_down_v3.hpp"

namespace vjsol {
using vjdensev3::Args;
using vjdensev3::DualArgs;
inline constexpr const char* objects[] = {"vj_ds41_verify_dense_v5.hsaco", "vj_ds41_verify_down_v5.hsaco",
                                          "vj_ds41_verify_hc_collapse_v2.hsaco"};
// VJ_DS41_VERIFY_M1_K0 and VJ_DS41_VERIFY_LEAN_M2: load each narrow object only when armed.
inline constexpr const char* kDenseM1Object = "vj_ds41_verify_dense_v5_m1.hsaco";
inline constexpr const char* dense_m1[3] = {
    "vj_verify_dense_v5_m1_w4a4", "vj_verify_dense_v5_m1_q8", "vj_verify_dense_v5_m1_w4a8"};
inline constexpr const char* kDenseM2Object = "vj_ds41_verify_dense_v5_m2.hsaco";
// VJ_DS41_VERIFY_DENSE_PAIR=1: prequantized Q8 and W4A8, same DualArgs.
inline constexpr const char* stream_objects[] = {"vj_ds41_verify_dense_pair_m4.hsaco",
    "vj_ds41_verify_dense_pair_m6.hsaco", "vj_ds41_verify_dense_pair_m12.hsaco"};
inline constexpr const char* stream_symbols[3][2] = {
    {"vj_verify_dense_pair_m4_q8", "vj_verify_dense_pair_m4_w4a8"},
    {"vj_verify_dense_pair_m6_q8", "vj_verify_dense_pair_m6_w4a8"},
    {"vj_verify_dense_pair_m12_q8", "vj_verify_dense_pair_m12_w4a8"}};
inline constexpr const char* prep = "vj_verify_dense_v5_quant";
inline constexpr const char* down = "vj_verify_down_v5";
inline constexpr const char* combine = "vj_verify_down_v5_combine";
inline constexpr const char* hc = "vj_verify_hc_collapse_v2";
inline constexpr const char* pre = "vj_verify_hc_pre_v2";
inline constexpr const char* dense[2][3] = {
    {"vj_verify_dense_v5_m4_w4a4", "vj_verify_dense_v5_m4_q8", "vj_verify_dense_v5_m4_w4a8"},
    {"vj_verify_dense_v5_m6_w4a4", "vj_verify_dense_v5_m6_q8", "vj_verify_dense_v5_m6_w4a8"}};
inline constexpr const char* dense_m2[3] = {
    "vj_verify_dense_v5_m2_w4a4", "vj_verify_dense_v5_m2_q8", "vj_verify_dense_v5_m2_w4a8"};
// VJ_DS41_VERIFY_DENSE_TILE_FUSE=1 (opt-in): v5 dense GEMVs with the raw-FP32 activation
// quantized in the per-work-group staging prologue (zero cross-wave wait), and a two-tile
// independent-dense merge kernel. Old entries stay as the kill-switch fallback.
inline constexpr const char* dense_fq[2][3] = {
    {"vj_verify_dense_v5_m4_w4a4_fq", "vj_verify_dense_v5_m4_q8_fq", "vj_verify_dense_v5_m4_w4a8_fq"},
    {"vj_verify_dense_v5_m6_w4a4_fq", "vj_verify_dense_v5_m6_q8_fq", "vj_verify_dense_v5_m6_w4a8_fq"}};
// Mixed-format unordered pairs (F0 < F1): [0]=w4a4+q8, [1]=w4a4+w4a8, [2]=q8+w4a8.
inline constexpr const char* dense_pair[2][3] = {
    {"vj_verify_dense_v5_m4_pair_w4a4_q8", "vj_verify_dense_v5_m4_pair_w4a4_w4a8",
     "vj_verify_dense_v5_m4_pair_q8_w4a8"},
    {"vj_verify_dense_v5_m6_pair_w4a4_q8", "vj_verify_dense_v5_m6_pair_w4a4_w4a8",
     "vj_verify_dense_v5_m6_pair_q8_w4a8"}};
// Three waves per group keep the M6 W4A8 two-bank stage above the
// six-wave/SIMD LDS threshold (eight resident groups need 55,296 bytes).
inline constexpr uint32_t workers = 240, threads = 192, rows = threads / 8;
inline constexpr uint32_t quant_bytes = 6 * vjdensev3::kMaxCols * 5 / 4;
constexpr uint32_t groups(uint32_t n) {
    return (n + rows - 1) / rows;
}
constexpr uint32_t grid(const DualArgs& a) {
    return groups(a.rows_a) + groups(a.rows_b);
}
// Independent eight-row packets from both projections can fill one WG.
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint32_t stream_grid(const DualArgs& a) {
    return ((a.rows_a + 7) / 8 + (a.rows_b + 7) / 8 + 2) / 3;
}
constexpr DualArgs single(const Args& a) {
    return {a.w,    a.ws,     0,       0,   a.x,           a.xs,           a.y,           0, a.rows, 0,
            a.cols, a.format, a.flags, a.M, a.x_tok_bytes, a.xs_tok_bytes, a.y_tok_bytes, 0};
}
// Raw FP32 is quantized once per block (not once per output tile). The prep
// packet reads the original Args and writes to the new DualArgs' x/xs.
struct Quant {
    uint64_t src, q, scale;
    uint32_t stride, cols, format, M;
};
// Two independent dense tiles in one launch (VJ_DS41_VERIFY_DENSE_TILE_FUSE=1).
// Each tile keeps the exact DualArgs layout at offset 0 and 104; the kernel routes
// blockIdx.x < grid(a) to tile a and the rest to tile b. Formats may differ.
struct alignas(16) Fuse2Args {
    DualArgs a, b;
};
static_assert(sizeof(Quant) == 40 && sizeof(DualArgs) == 104 && sizeof(Fuse2Args) == 208 &&
              offsetof(Fuse2Args, b) == sizeof(DualArgs) && sizeof(Fuse2Args) <= 288);
inline constexpr uint32_t quant_threads = 32, quant_cols = 256;
struct QuantGrid {
    uint32_t x, y; // workgroups, not workitems
};
constexpr QuantGrid quant_grid(const Quant& p) {
    return {p.cols / quant_cols, p.M};
}
constexpr Quant prepare(DualArgs& a, uint64_t scratch) {
    const bool four = a.format == vjdensev3::kW4A4;
    Quant p{a.x, scratch, scratch + a.M * (four ? a.cols / 2 : a.cols), a.x_tok_bytes, a.cols, a.format, a.M};
    a.x = p.q;
    a.xs = p.scale;
    a.flags = 0;
    a.x_tok_bytes = four ? a.cols / 2 : a.cols;
    a.xs_tok_bytes = a.cols / (four ? 4 : 8);
    return p;
}
constexpr uint64_t down_bytes(uint32_t M) {
    return vjverify::downv3::partial_bytes(M) * vjverify::downv3::kSlots;
}
inline constexpr uint32_t combine_threads = 64, combine_rows = 4 * combine_threads;
static_assert(vjverify::downv3::kDim % combine_rows == 0);
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint32_t combine_grid(uint32_t M) {
    return M * (vjverify::downv3::kDim / combine_rows);
}
#if defined(__HIPCC__)
#define VJ_SOL_HD __host__ __device__
#else
#define VJ_SOL_HD
#endif
VJ_SOL_HD constexpr uint32_t slot_offset(uint32_t M, uint32_t m, uint32_t s, uint32_t r) {
    return (s * M + m) * vjverify::downv3::kDim + r;
}
VJ_SOL_HD constexpr uint32_t task_expert(uint32_t task) {
    return task / vjverify::downv3::kGrid;
}
VJ_SOL_HD constexpr uint32_t task_row(uint32_t task) {
    return task % vjverify::downv3::kGrid * vjverify::downv3::kRows;
}
#undef VJ_SOL_HD
} // namespace vjsol
