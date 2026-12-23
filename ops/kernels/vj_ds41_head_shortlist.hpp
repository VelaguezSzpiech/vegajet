// SPDX-License-Identifier: AGPL-3.0-only
// Fused FR-Spec dynamic-shortlist LM head + tropical Wave64 argmax/verify
// (opt-in VJ_DS41_LMHEAD_SHORTLIST_FAST=1, default OFF).
//
// The stock verify head (vj_ds41_head_batch_m4/m6/m12) and standalone head
// (vj_ds41_head) objects stay byte-identical and protected.  This header is the
// ABI of the opt-in replacement family:
//   vj_ds41_head_sl_m1   single-token fused RmsF32 -> Q8_1 LDS -> W4 dot ->
//                        local tropical argmax -> BAR0 TP fold (no logits write)
//   vj_ds41_head_sl_m4   multi-token M=1..4  (activation prep + shared W4 stream)
//   vj_ds41_head_sl_m6   multi-token M=1..6
//   vj_ds41_head_sl_m12  multi-token M=7..12 (wide grid, 4 WG/CU = 240 WGs)
//
// Both forms evaluate either the full local shard (row_ids == 0: contiguous
// rows [row0, row0+rows)) or only an active FR-Spec shortlist:
//   row_ids != 0 && n_rows > 0: n_rows local row indices row_ids[0..n_rows)
//   in the rank's resident W4 shard; global token id = row0 + row_ids[i].
// Only the active rows are streamed from HBM2.  The argmax is folded in the
// exact tropical (max, +) semiring with the global token id, so for finite
// logits it is exactly the full-vocab argmax restricted to the active set.
// Target verification is lossless: it always passes the full shard (row_ids=0).
// Draft speculation may pass a shortlist; misses are simply rejected by the
// full-vocabulary verifier, which is unchanged.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_head_batch.hpp"

namespace vjds41headsl {
inline constexpr uint32_t kMinM = 1, kMaxM = 12, kThreads = 256, kMaxWgs = 240;
inline constexpr uint32_t kMaxDim = 8192, kBarrierBytes = 128;
inline constexpr uint32_t kNextLogitOffset = 52;
inline constexpr uint32_t kFlagsRowIds = 1u;

using Pair = vjds41headbatch::Pair;
inline constexpr uint32_t kPeerPairBytes = vjds41headbatch::kPeerPairBytes;
inline constexpr uint32_t kActivationBlockBytes = vjds41headbatch::kActivationBlockBytes;
inline constexpr uint32_t kActivationBytes = vjds41headbatch::kActivationBytes;
inline constexpr uint32_t kPartialBytes = vjds41headbatch::kPartialBytes;

// Kernarg layout for the multi-token verify head (192 B).  The first 160 B are
// the stock vjds41spec::HeadArgs so epoch/status/peer fields and the host
// hand-off offset (HeadArgs::epoch = 148) are unchanged.
struct alignas(16) BatchArgs {
    vjds41spec::HeadArgs head;  // 0
    uint64_t activation;        // 160: pre-permuted Q8 activation rows [M]
    uint64_t row_ids;           // 168: optional u32[n_rows] local row ids
    uint32_t M;                 // 176: active token rows 1..12
    uint32_t out_stride;        // 180: batch output stride in bytes
    uint32_t n_rows;            // 184: active shortlist rows (0 = head.rows)
    uint32_t flags;             // 188: kFlagsRowIds
};
static_assert(sizeof(BatchArgs) == 192 && alignof(BatchArgs) == 16);
static_assert(offsetof(BatchArgs, activation) == 160 && offsetof(BatchArgs, row_ids) == 168 &&
              offsetof(BatchArgs, M) == 176 && offsetof(BatchArgs, out_stride) == 180 &&
              offsetof(BatchArgs, n_rows) == 184 && offsetof(BatchArgs, flags) == 188);
static_assert(offsetof(BatchArgs, head) == 0);

// Kernarg layout for the single-token fused head (192 B).
struct alignas(16) SingleArgs {
    vjds41spec::HeadArgs head;  // 0
    uint64_t row_ids;           // 160: optional u32[n_rows] local row ids
    uint32_t n_rows;            // 168: active shortlist rows (0 = head.rows)
    uint32_t flags;             // 172: unused (row_ids != 0 selects shortlist)
    uint32_t pad[4];            // 176..192
};
static_assert(sizeof(SingleArgs) == 192 && alignof(SingleArgs) == 16);
static_assert(offsetof(SingleArgs, row_ids) == 160 && offsetof(SingleArgs, n_rows) == 168 &&
              offsetof(SingleArgs, flags) == 172 && offsetof(SingleArgs, head) == 0);

inline constexpr const char* kM1Symbol = "vj_ds41_head_sl_m1";
inline constexpr const char* kM4Symbol = "vj_ds41_head_sl_m4";
inline constexpr const char* kM6Symbol = "vj_ds41_head_sl_m6";
inline constexpr const char* kM12Symbol = "vj_ds41_head_sl_m12";
inline constexpr const char* kM1Object = "vj_ds41_head_sl_m1.hsaco";
inline constexpr const char* kM4Object = "vj_ds41_head_sl_m4.hsaco";
inline constexpr const char* kM6Object = "vj_ds41_head_sl_m6.hsaco";
inline constexpr const char* kM12Object = "vj_ds41_head_sl_m12.hsaco";
inline constexpr uint32_t kKernargBytes = 192;
static_assert(kKernargBytes == sizeof(BatchArgs) && kKernargBytes == sizeof(SingleArgs));
static_assert(vjds41headbatch::kActivationBytes == 6u * (8192u / 32u) * 40u);
static_assert(vjds41headbatch::kPartialBytes == 6u * 240u * sizeof(Pair));
}  // namespace vjds41headsl
