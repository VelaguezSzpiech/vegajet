// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>

namespace vjdsparkstraight {
inline constexpr char kObject[] = "vj_dspark_straight.hsaco";
inline constexpr char kKind[] = "dspark_straight_op";
inline constexpr unsigned kMaxRows = 6;
inline constexpr unsigned kThreads = 256;
enum Kind : uint32_t { Dense = 1, Norm, Quant, F32, GateUp, Down };
enum DenseFormat : uint32_t { W4A4, W4A8, Q8Wave64, Q8Halfwave, Q8Workgroup, Q8Ffn };
enum F32Format : uint32_t { Serial, Wave64, Workgroup, BF16 };

struct DenseArgs {
    uint64_t w, ws;
    struct Row { uint64_t x, xs, y; } row[kMaxRows];
    uint32_t rows, cols, m, format;
};
// One item per workgroup for RMS; pure quant uses one workgroup per 8 blocks.
struct NormArgs {
    struct Row { uint64_t x, norm, y, q, scale; } row[kMaxRows];
    uint32_t cols, m, mode;  // 0 RMS-only, 1 RMS + VM Q8, 2 RMS + standalone Q8, 3 RMS + A4
    float eps;
};
struct NormGrid {
    struct Item { NormArgs::Row row; uint32_t cols, mode; float eps; uint32_t pad; } item[10];
};
static_assert(sizeof(NormGrid)==560);
struct QuantArgs {
    struct Row { uint64_t x, q, scale; } row[kMaxRows];
    uint32_t cols, m, sub4, groups_per_row;
};
// Optional quantizations of the same FFN input, in disjoint workgroups.
struct F32Args {
    uint64_t w, x, y, q4, sc4, q8, sc8;
    uint32_t rows, cols, format, gemv_groups;
};
struct ExpertPlane {
    uint64_t w, ws, expert_w_stride, expert_s_stride;
};
struct GateUpArgs {
    ExpertPlane gate, up;
    uint64_t shared_gate, shared_gate_s, shared_up, shared_up_s;
    uint64_t x, xs, ids, eq, es, sq, ss, status;
    uint32_t dim, inter, experts, top_k;
    float limit;
    uint32_t reserved;
};
struct DownArgs {
    ExpertPlane down;
    uint64_t shared_down, shared_down_s;
    uint64_t ids, weights, eq, es, sq, ss, y, status;
    uint32_t dim, inter, experts, top_k;
};
static_assert(sizeof(DenseArgs) == 176 && sizeof(NormArgs) == 256 && sizeof(QuantArgs) == 160);
static_assert(sizeof(F32Args) == 72 && sizeof(GateUpArgs) == 184 && sizeof(DownArgs) == 128);
}  // namespace vjdsparkstraight
