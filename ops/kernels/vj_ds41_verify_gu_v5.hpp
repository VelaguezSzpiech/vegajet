// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"

namespace vjverify::v5 {
using v3::GuArgs;
inline constexpr const char* kGuM4Symbol = "vj_verify_gu_m4_v5";
inline constexpr const char* kGuM6Symbol = "vj_verify_gu_m6_v5";
inline constexpr uint32_t kGuM4KernargBytes = 192;
inline constexpr uint32_t kGuM6KernargBytes = 192;
static_assert(sizeof(GuArgs) == kGuM4KernargBytes && sizeof(GuArgs) == kGuM6KernargBytes);

// Only the shared expert owns every token regardless of its routed mask:
// its mask describes the inactive routed slots that need zero filling.
template <uint32_t MaxM>
VJ_V_HD uint32_t owner_bits(const v3::Slot& slot, bool shared, uint32_t M) {
    if (shared) return (1u << M) - 1u;
    uint32_t bits = 0;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t m = 0; m < MaxM; ++m)
        bits |= uint32_t(slot.mask(m) != 0u) << m;
    return bits & ((1u << M) - 1u);
}

// Compact the set in token order. An odd final pair broadcasts its only
// valid owner to both halves; only the lower half publishes its result.
template <uint32_t MaxM>
VJ_V_HD uint32_t pop_owner_pair(uint32_t& own) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t first = __ffs(own | (1u << MaxM)) - 1u;
    own &= own - 1u;
    const uint32_t second = own ? __ffs(own) - 1u : first;
#else
    const uint32_t first = __builtin_ctz(own | (1u << MaxM));
    own &= own - 1u;
    const uint32_t second = own ? __builtin_ctz(own) : first;
#endif
    own &= own - 1u;
    return first | (second << 4u);
}

VJ_V_HD uint32_t token_for_half(uint32_t pair, uint32_t lane) { return (pair >> ((lane & 32u) >> 3u)) & 15u; }
} // namespace vjverify::v5
