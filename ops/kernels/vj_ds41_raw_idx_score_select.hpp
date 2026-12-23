// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in VJ_DS41_RAW_IDX_FUSE=1 fused raw M=1 indexer scoring + selection
// (ops/kernels/vj_ds41_raw_idx_score_select.hip -> vj_ds41_raw_idx_score_select.hsaco).
//
// One 256-thread workgroup computes the cv visible indexer scores with the exact
// vj_ds41_idx_score per-head / per-head-order arithmetic and selects the top-512
// (or direct index pass-through when cv <= 512) into sel[] without a global score
// roundtrip. Optional flag bit 2 folds fp4_row_fast(mode 0) of the raw iq image
// into the same launch, and skips both when cv <= 512 and only the level-2 mask
// is consumed (the top-512 selection is then the identity regardless of scores).
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace vjrawidx {

inline constexpr char kObject[] = "vj_ds41_raw_idx_score_select.hsaco";
inline constexpr const char* kSymbol = "vj_ds41_raw_idx_score_select";
// VJ_DS41_IKEY_MXFP4=1 twin (same Args ABI, flags must carry kSelIkeyMx4): packed MXFP4 ikey rows.
inline constexpr char kObjectMx4[] = "vj_ds41_raw_idx_score_select_mx4.hsaco";
inline constexpr const char* kSymbolMx4 = "vj_ds41_raw_idx_score_select_mx4";
inline constexpr uint32_t kThreads = 256u;
inline constexpr uint32_t kGridWgs = 1u;
inline constexpr uint32_t kLdsScoreCap = 512u;  // 2 KB in-LDS scores
inline constexpr uint32_t kSelCap = 512u;
inline constexpr uint32_t kMaxHeads = 32u;      // one 8-lane head group per head across 4 waves
inline constexpr uint32_t kKernargBytes = 80;

// Matches vj_ds41_idx_select / idx_select_fast flag semantics; bit 2 is consumed
// only by this fused kernel and requests in-kernel fp4_row_fast(mode 0) of iq_raw.
inline constexpr uint32_t kSelBuildMask = 1u;
inline constexpr uint32_t kSelUseMask = 2u;
inline constexpr uint32_t kSelFuseFp4 = 4u;
// Bit 3 (VJ_DS41_IKEY_MXFP4=1): ikey rows are packed MXFP4 [dim/2 E2M1][dim/32 UE8M0] (68 B at dim 128)
// instead of fp32 [dim]; the decoded key values and the score arithmetic are bit-identical. Needs dim == 128.
inline constexpr uint32_t kSelIkeyMx4 = 8u;
inline constexpr uint32_t kIkeyMx4Dim = 128u;  // the _mx4 twin is specialised to the DS4.1 indexer width

struct alignas(16) Args {
    uint64_t iq;         // fp32 [heads][dim] quantised query image (input, or scratch when kSelFuseFp4)
    uint64_t ikey;       // fp32 [n_max][dim] key rows of the kv source layer (packed MXFP4 rows with kSelIkeyMx4)
    uint64_t iw;         // fp32 [heads] indexer head weights
    uint64_t score;      // fp32 [n_max] fallback score scratch (written only when n > 512)
    uint64_t sel;        // i32 [512] selected positions, ascending, -1 padded
    uint64_t cand_mask;  // u8 [n_max] candidate mask (build/use when flags bits 0/1)
    uint64_t iq_raw;     // raw fp32 [heads][dim] query image when kSelFuseFp4 is set
    uint32_t n;          // visible key rows (patched per token)
    uint32_t heads;      // 1..32
    uint32_t dim;        // % 32 == 0 when kSelFuseFp4 is set
    uint32_t flags;      // kSelBuildMask | kSelUseMask | kSelFuseFp4 | kSelIkeyMx4
    uint32_t block_size; // candidate block size (0 -> 8)
    uint32_t topk_blocks;// candidate topk blocks (0 -> 2048)
};
static_assert(sizeof(Args) == kKernargBytes, "RawIdxScoreSelectArgs ABI size");
static_assert(offsetof(Args, n) == 56 && offsetof(Args, iq_raw) == 48,
              "RawIdxScoreSelectArgs field offsets");

}  // namespace vjrawidx
