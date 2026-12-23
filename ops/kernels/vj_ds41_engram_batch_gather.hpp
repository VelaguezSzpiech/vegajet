// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_engram_gather.hpp"
#include <cstddef>

namespace vegajet::engram_gather {
inline constexpr char kBatchSymbol[] = "vj_ds41_engram_batch_gather";
inline constexpr char kBatchObject[] = "vj_ds41_engram_batch_gather.hsaco";
inline constexpr uint32_t kFull = 5 * 5120, kPitch = 8544, kMaxM = 12;
inline constexpr uint32_t kTiles = (kPitch + kTile - 1) / kTile;
static_assert(kTiles == 34 && kTiles <= kMaxTiles);

// The GEMV's local pitch comes from the qualified verify span. In particular
// rank 1 may have only 8512 words. The wire always includes its 32 pad words.
struct alignas(16) BatchArgs {
    vmar::ArTileDesc ar;
    uint64_t status;
    uint32_t M, local_pitch;
};
inline constexpr uint32_t kBatchEpoch = offsetof(BatchArgs, ar) + offsetof(vmar::ArTileDesc, epoch);
static_assert(sizeof(BatchArgs) == 144 && kBatchEpoch == offsetof(Args, ar) + offsetof(vmar::ArTileDesc, epoch));

// Byte offset in [epoch & 1][source][token][word]. The tile (not token)
// selects the flag. All ranks use the actual M, not the arena capacity.
VJ_AR_HD uint64_t batch_offset(uint32_t epoch, uint32_t src, uint32_t M, uint32_t m) {
    return uint64_t((((epoch & 1u) * kRanks + src) * M + m) * kPitch) * sizeof(uint32_t);
}
} // namespace vegajet::engram_gather
