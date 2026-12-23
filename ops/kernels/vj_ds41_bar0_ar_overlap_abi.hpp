// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stddef.h>
#include <stdint.h>

// VJ_DS41_BAR0_AR_OVERLAP=1 (opt-in, default OFF): split-publish BAR0 AllReduce overlap.
// Shared by the host transform (core/ds41_bar0_ar_overlap.hpp) and the gfx906 object
// (ops/kernels/vj_ds41_verify_bar0_ar_overlap.hip).
//
// The wire layout ([bank][source][token][column] FP16), FP16 rounding, FP32 card-order reduce and
// the mHC epilogue are byte-identical to vjds41split::v5 (vj_ds41_verify_ar_post_v5): only the epoch
// flag publish and the peer-flag poll are split into two packets. The producer kernel pushes the
// FP16 payload and publishes its per-tile epoch as soon as each tile is complete; the separate
// consume kernel polls the three peer flags (wrap-safe, bounded timeout, sticky abort, acquire
// invalidate) and runs the unchanged v5 reduce + HC. The PCIe flight and peer skew therefore overlap
// the producer's own tail, the consume kernel launch and the packet fences instead of the serial
// spin-wait that sat inside the single AR packet.
namespace vjbar0ov {
inline constexpr uint32_t kTiles = 40u, kRows = 128u, kDim = 5120u, kMaxM = 12u;
inline constexpr uint32_t kCombineThreads = 1024u, kCombineGrid = kTiles * kCombineThreads;
inline constexpr uint32_t kPushThreads = 1024u;
inline constexpr uint32_t kConsumeThreads = 256u, kConsumeGrid = kTiles * kConsumeThreads;

inline constexpr const char* kObject = "vj_ds41_verify_bar0_ar_overlap.hsaco";
inline constexpr const char* kFitqCombineAr = "vj_ds41_fitq_w4_combine_ar";
inline constexpr const char* kTrunkMegaPostPush = "vj_ds41_verify_trunk_mega_post_push";
inline constexpr const char* kArConsume = "vj_ds41_verify_ar_consume";
inline constexpr const char* kSymbols[] = {kFitqCombineAr, kTrunkMegaPostPush, kArConsume};
inline constexpr uint32_t kSymbolKernargBytes[] = {160u, 232u, 128u};

// Push-fused vj_ds41_fitq_w4_combine (M=1..12 FitQ batch shared-down + 6-plane combine + FP16 wire
// push + per-tile epoch publish). Replaces K7DownArgs (256 B, only ar.out used by the combine) plus
// the push half of the following v5 ArArgs; the consume kernel keeps the exact original ArArgs.
struct alignas(16) CombineArArgs {
    uint64_t down_img, sh_down_img, eaq, eas, easum, idx, w, status;  // FitQ combine operands
    uint64_t out;                                                       // FP32 partial [M][5120] (old ar.out)
    uint64_t peer_rx[3], peer_flag[3];                                  // v5 wire buffers
    uint64_t rx, flag;                                                  // local receive / flag arrays
    uint32_t experts, M, me, epoch, reserved[2];
};
static_assert(sizeof(CombineArArgs) == 160u, "CombineArArgs size");
static_assert(offsetof(CombineArArgs, out) == 64u && offsetof(CombineArArgs, peer_rx) == 72u &&
              offsetof(CombineArArgs, peer_flag) == 96u && offsetof(CombineArArgs, rx) == 120u &&
              offsetof(CombineArArgs, flag) == 128u && offsetof(CombineArArgs, experts) == 136u &&
              offsetof(CombineArArgs, M) == 140u && offsetof(CombineArArgs, me) == 144u &&
              offsetof(CombineArArgs, epoch) == 148u, "CombineArArgs layout");
} // namespace vjbar0ov
