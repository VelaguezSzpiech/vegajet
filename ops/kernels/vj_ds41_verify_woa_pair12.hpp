// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

namespace vjverify::pair12 {
inline constexpr const char* kSymbol = "vj_woa_w4_verify_pair12";
inline constexpr const char* kObject = "vj_ds41_verify_woa_pair12.hsaco";
inline constexpr const char* kEnv = "VJ_DS41_VERIFY_WOA_PAIR12";
inline constexpr uint32_t kKernargBytes = 56;
inline constexpr uint32_t kBlocks = 128, kTokens = 12, kPanel = 4;

// Eight waves share the same 12 KiB activation tile (v3: four waves).
inline constexpr uint32_t kThreads = 512, kRows = 16;
// v3 WoAArgs and Q8 scratch; no partial panel, K or row masks.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr bool shape_ok(uint32_t m, uint32_t rows, uint32_t dg) {
    return m == kTokens && rows && rows % kRows == 0 && dg == kBlocks * 32u;
}
} // namespace vjverify::pair12
