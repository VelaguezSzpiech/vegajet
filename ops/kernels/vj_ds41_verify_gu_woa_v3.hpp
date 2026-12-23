// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_ds41_verify_m.hip"
#include "vj_ds41_verify_m12.hpp"

namespace vjverify::v3 {

inline constexpr uint32_t kThreads = 256;
inline constexpr uint32_t kMaxM = 6;
inline constexpr uint32_t kGuBlocks = kVerifyDim / 32u;
inline constexpr uint32_t kGuPairs = kMaxM * kVerifyRouted;
inline constexpr uint32_t kWoARowsPerWG = 8;

// One cacheable, vector-loadable Q8 block. Codes are already in the consumer's
// stripe (Q3) or nibble (W4) order. Sum is unbiased for GU, times 8 for WoA.
struct alignas(16) Q8Block {
    uint8_t q[32];
    float scale;
    int32_t sum;
};
static_assert(sizeof(Q8Block) == 48 && offsetof(Q8Block, scale) == 32);

struct alignas(16) Slot {
    int32_t expert;
    uint32_t pairs[2];   // 3 tokens per word, 6 bits per token
    uint32_t pad;

    VJ_V_HD uint32_t mask(uint32_t token) const {
        return (pairs[token / 3u] >> (6u * (token % 3u))) & 63u;
    }
};

// Shared slot also carries the inactive/dropped routed bits for zero fill.
// A non-canonical routed candidate has expert == -1; no weights are read.
template <class Ids>
VJ_V_HD Slot make_slot(Ids ids, uint32_t np, uint32_t candidate) {
    const bool shared = candidate == np;
    const int32_t expert = shared ? 0 : ids[candidate];
    if (expert < 0) return Slot{-1, {}, 0};
    uint32_t lo = 0, hi = 0;
    for (uint32_t j = 0; j < np; ++j) {
        if (shared ? ids[j] < 0 : ids[j] == expert) {
            if (!shared && j < candidate) return Slot{-1, {}, 0};
            if (j < 18u) lo |= 1u << j;
            else hi |= 1u << (j - 18u);
        }
    }
    return Slot{expert, {lo, hi}, 0};
}

struct alignas(16) GuScratch {
    Slot slots[kGuPairs + 1];
    Q8Block x[2][kMaxM][kGuBlocks];
};
struct alignas(16) GuArgs {
    VerifyGuMArgs gu;    // keep the cached CoPrune patch offsets unchanged
    uint64_t scratch, pad;
};
inline constexpr const char* kGuM4Symbol = "vj_verify_gu_m4_v3";
inline constexpr const char* kGuM6Symbol = "vj_verify_gu_m6_v3";
inline constexpr const char* kGuPrepM4Symbol = "vj_verify_gu_prep_m4_v3";
inline constexpr const char* kGuPrepM6Symbol = "vj_verify_gu_prep_m6_v3";
inline constexpr uint32_t kGuM4KernargBytes = 192;
inline constexpr uint32_t kGuM6KernargBytes = 192;
inline constexpr uint32_t kGuPrepM4KernargBytes = 192;
inline constexpr uint32_t kGuPrepM6KernargBytes = 192;
static_assert(offsetof(GuArgs, gu) == 0 && offsetof(GuArgs, scratch) == 176 && sizeof(GuArgs) == kGuM4KernargBytes &&
              sizeof(GuArgs) == kGuM6KernargBytes && sizeof(GuArgs) == kGuPrepM4KernargBytes &&
              sizeof(GuArgs) == kGuPrepM6KernargBytes && sizeof(GuArgs) <= 288);

VJ_V_HD uint32_t gu_prep_grid(uint32_t M) { return 1u + M * (kGuBlocks / 8u); }

struct WoABaseArgs {
    uint64_t o, weights, out;
    uint32_t m, rows, dg, o_stride, out_stride, flags;
};
struct WoAArgs {
    WoABaseArgs base;
    uint64_t scratch;
};
inline constexpr const char* kWoASymbol = "vj_woa_w4_verify_v3";
inline constexpr const char* kWoAPrepSymbol = "vj_woa_w4_verify_prep_v3";
inline constexpr const char* kWoAV2M4Symbol = "vj_woa_w4_verify_v2_m4";
inline constexpr const char* kWoAV2M12Symbol = "vj_woa_w4_verify_v2_m12";
inline constexpr const char* kWoAV2M4Object = "vj_ds41_verify_woa_v2_m4.hsaco";
inline constexpr const char* kWoAV2M12Object = "vj_ds41_verify_woa_v2_m12.hsaco";
inline constexpr uint32_t kWoAKernargBytes = 56;
inline constexpr uint32_t kWoAPrepKernargBytes = 56;
inline constexpr uint32_t kWoAV2M4KernargBytes = 56;
inline constexpr uint32_t kWoAV2M12KernargBytes = 56;
static_assert(sizeof(WoABaseArgs) == 48 && offsetof(WoAArgs, scratch) == 48 &&
              sizeof(WoAArgs) == kWoAKernargBytes && sizeof(WoAArgs) == kWoAPrepKernargBytes && sizeof(WoAArgs) <= 288);

VJ_V_HD uint32_t woa_prep_grid(uint32_t nb, uint32_t M) { return (nb * M + 7u) / 8u; }
VJ_V_HD uint32_t woa_block(uint32_t group, uint32_t token, uint32_t b, uint32_t M, uint32_t nb) {
    return (group * M + token) * nb + b;
}
VJ_V_HD uint32_t woa_weight_block(uint32_t group, uint32_t row, uint32_t b, uint32_t rows, uint32_t nb) {
    return (group * rows + row) * nb + b;
}

} // namespace vjverify::v3

namespace vjburst {
struct Scratch {
    unsigned count;
    Group groups[pairs + 1];
    vjverify::v3::Q8Block x[2][width][vjverify::v3::kGuBlocks];
};
} // namespace vjburst
