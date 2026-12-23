// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_verify_down_v3.hpp"

namespace vjverify::downv4 {
using Args = downv3::Args;
inline constexpr const char* kM4Symbol = "vj_verify_down_gemv_v4_m4";
inline constexpr const char* kM6Symbol = "vj_verify_down_gemv_v4_m6";
inline constexpr uint32_t kM4KernargBytes = 112, kM6KernargBytes = 112;
inline constexpr const char* kObjects[] = {"vj_ds41_verify_down_m4_v4.hsaco", "vj_ds41_verify_down_m6_v4.hsaco"};
static_assert(sizeof(Args) == kM4KernargBytes && sizeof(Args) == kM6KernargBytes);

#if defined(__HIP__) || defined(__HIPCC__)
#define VJ_D4_HD __host__ __device__
#else
#define VJ_D4_HD
#endif
VJ_D4_HD inline constexpr bool invalid_expert(int32_t id, float weight, bool selecting, uint32_t experts) {
    return id >= 0 && uint32_t(id) >= experts && (selecting || weight != 0.0f);
}
VJ_D4_HD inline constexpr unsigned next_bank(unsigned prev, unsigned owners) {
    // The alternate bank holds up to four owners; bank 0 holds MaxM.
    return prev == 0 && owners <= 4 ? 1 : 0;
}
#undef VJ_D4_HD
} // namespace vjverify::downv4
