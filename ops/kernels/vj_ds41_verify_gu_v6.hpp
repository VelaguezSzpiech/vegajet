// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_verify_gu_v5.hpp"

namespace vjverify::v6 {
using v3::GuArgs;
inline constexpr const char* kGuM4Symbol = "vj_verify_gu_m4_v6";
inline constexpr const char* kGuM6Symbol = "vj_verify_gu_m6_v6";
inline constexpr uint32_t kGuM4KernargBytes = 192;
inline constexpr uint32_t kGuM6KernargBytes = 192;
static_assert(sizeof(GuArgs) == kGuM4KernargBytes && sizeof(GuArgs) == kGuM6KernargBytes);
inline constexpr uint32_t kThreads = 1024;
VJ_V_HD uint32_t row(uint32_t tid) { return tid >> 5; }
VJ_V_HD uint32_t block(uint32_t tid, uint32_t tile) { return (tid & 31) + 32 * tile; }
} // namespace vjverify::v6
