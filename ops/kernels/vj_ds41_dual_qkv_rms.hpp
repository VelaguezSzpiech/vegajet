// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace vjds41trunk_b {

// Fused dual-output trunk GEMV (wq_a + wkv): the two projections read the same int8 activation row
// and its per-32 scale vector, so one launch covers both. Work-groups 0..grid_a-1 run projection A
// (rows_a outputs at y_a); work-groups grid_a..grid_a+grid_b-1 run projection B (rows_b at y_b).
// Both weight planes have the same format selected by flags: 0 / kQ8 = VJ_Q8_DP4A (rows * cols bytes),
// kW4A8 = VJ_Q4_DOT8 nibble plane (rows * cols/2 bytes) + FP16 group-32 scale plane. The shared
// activation is the int8 Q8 image + fp32 per-32 scales for both formats (W4A8 uses the XOR-8 nibble dot).
struct alignas(16) TrunkGemvDualArgs {
    uint64_t w_a;      //   0 weight plane A: Q8 rows_a * cols B, W4A8 rows_a * cols/2 B
    uint64_t ws_a;     //   8 FP16 scales A: cols/32 per row
    uint64_t w_b;      //  16 weight plane B: Q8 rows_b * cols B, W4A8 rows_b * cols/2 B
    uint64_t ws_b;     //  24 FP16 scales B: cols/32 per row
    uint64_t x;        //  32 signed int8 activation codes [cols]
    uint64_t xs;       //  40 fp32 activation scales [cols/32]
    uint64_t y_a;      //  48 FP32 output A [rows_a]
    uint64_t y_b;      //  56 FP32 output B [rows_b]
    uint32_t rows_a;   //  64
    uint32_t rows_b;   //  68
    uint32_t cols;     //  72 multiple of 32, <= 8192
    uint32_t grid_a;   //  76 WGs assigned to projection A
    uint32_t grid_b;   //  80 WGs assigned to projection B
    uint32_t flags;    //  84 0 / kQ8 = Q8 weights, kW4A8 = W4A8 weights
    uint64_t reserved; //  88
};
static_assert(sizeof(TrunkGemvDualArgs) == 96, "TrunkGemvDualArgs ABI size");
static_assert(offsetof(TrunkGemvDualArgs, rows_a) == 64 && offsetof(TrunkGemvDualArgs, cols) == 72 &&
              offsetof(TrunkGemvDualArgs, grid_a) == 76 && offsetof(TrunkGemvDualArgs, grid_b) == 80 &&
              offsetof(TrunkGemvDualArgs, flags) == 84 && offsetof(TrunkGemvDualArgs, reserved) == 88,
              "TrunkGemvDualArgs field offsets");

// The shared input and FP32 GEMV destinations are in gemv. Each projection
// has its own arrival word on a separate cache line in this rank's scratch.
inline constexpr const char* kDualQkvRmsSymbol = "vj_ds41_dual_qkv_rms";
inline constexpr const char* kDualQkvRmsV2Symbol = "vj_ds41_dual_qkv_rms_v2";
inline constexpr const char* kDualQkvRmsV2Object = "vj_ds41_dual_qkv_rms_v2.hsaco";
constexpr uint32_t kDualQkvRmsKernargBytes = 160;
constexpr uint32_t kDualQkvRmsV2KernargBytes = 160;
constexpr uint32_t kDualRmsCounterStride = 128u;
constexpr uint32_t kDualRmsScratchBytes = 2u * kDualRmsCounterStride;
struct alignas(16) DualQkvRmsArgs {
    TrunkGemvDualArgs gemv;
    uint64_t q_gamma, kv_gamma;
    uint64_t qn, kvn, qq, qs;
    uint64_t counters;
    float eps;
    uint32_t q_mode;
};
static_assert(sizeof(DualQkvRmsArgs) == kDualQkvRmsKernargBytes && offsetof(DualQkvRmsArgs, counters) == 144 &&
              offsetof(DualQkvRmsArgs, q_mode) == 156);

inline constexpr uint32_t dual_rms_side(const TrunkGemvDualArgs& a, uint32_t wg) { return wg >= a.grid_a; }
inline constexpr bool dual_rms_last(uint32_t prev, uint32_t wgs) { return prev == wgs - 1u; }

}  // namespace vjds41trunk_b
