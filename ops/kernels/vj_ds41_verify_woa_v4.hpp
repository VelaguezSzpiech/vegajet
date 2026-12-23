// SPDX-License-Identifier: AGPL-3.0-only
// Host/device launch contract of vj_woa_w4_verify_v4 (ops/kernels/vj_ds41_verify_woa_v4.hip).
// Kernarg ABI and prep scratch are vjverify::v3::WoAArgs / Q8Block, unchanged (prep stays
// vj_woa_w4_verify_prep_v3). Only the launch shape differs from v3:
//   wg_x = kThreads (512), grid.x = wgs_per_group(rows, groups) * kThreads, grid.y = groups (as v3).
#pragma once
#include <stdint.h>

namespace vjverify::woa4 {
inline constexpr const char* kSymbol = "vj_woa_w4_verify_v4";
inline constexpr const char* kObject = "vj_ds41_verify_woa_v4.hsaco";
inline constexpr uint32_t kKernargBytes = 56;       // == sizeof(vjverify::v3::WoAArgs)
inline constexpr uint32_t kThreads = 512u;          // 8 waves
inline constexpr uint32_t kWaves = kThreads / 64u;
inline constexpr uint32_t kMaxM = 6u;
inline constexpr uint32_t kMaxNb = 128u;            // dg <= 4096
inline constexpr uint32_t kPlane = kMaxM * kMaxNb;  // 768 (token, block) LDS slots
inline constexpr uint32_t kLdsBytes = kPlane * (16u + 16u + 8u);  // 30,720 B -> 2 WGs per 64 KiB CU
inline constexpr uint32_t kWgSlots = 120u;          // 60 CUs x 2 co-resident WGs (MI50)
static_assert(2u * kLdsBytes <= 65536u, "two v4 work-groups must fit one CU");

// Shapes v4 accepts (the host keeps v3 otherwise). Same validity as v3 plus m <= 6 and dg <= 4096.
inline constexpr bool shape_ok(uint32_t m, uint32_t rows, uint32_t dg) {
    return m >= 2u && m <= kMaxM && rows && dg && !(dg & 31u) && dg / 32u <= kMaxNb && rows <= (1u << 20);
}
// Work-groups per group: enough for >= 1 row pair per wave, capped so all groups' WGs are co-resident.
inline constexpr uint32_t wgs_per_group(uint32_t rows, uint32_t groups) {
    const uint32_t pairs = (rows + 1u) / 2u;
    const uint32_t want = (pairs + kWaves - 1u) / kWaves;
    const uint32_t cap = groups && kWgSlots / groups ? kWgSlots / groups : 1u;
    return want == 0u ? 1u : (want < cap ? want : cap);
}
static_assert(wgs_per_group(1024u, 3u) == 40u && wgs_per_group(1u, 3u) == 1u, "live shape: 40 x 3 WGs");
}  // namespace vjverify::woa4
