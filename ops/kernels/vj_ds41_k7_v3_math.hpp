// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Include after the K7 codec helpers (vj_ds41_k7_moe.hip).
namespace vjds41k7v3 {
struct Pair { float a, b; };

template <bool W4>
VJ_AR_HD constexpr uint32_t code_offset(uint32_t b) {
    return b * (W4 ? 16u : 12u);
}
template <bool W4>
VJ_AR_HD uint32_t meta_offset(uint32_t nblk, uint32_t b) {
    return code_offset<W4>(nblk) + (W4 ? 2u * b : (b & ~1u) * 2u);
}

template <bool W4>
VJ_AR_HD float accum_dot(float acc, int32_t dot, uint32_t meta, float xs, int32_t sum) {
    using vegajet::ds41k7::k7_f16_to_f32;
    const float s = k7_f16_to_f32(static_cast<uint16_t>(meta)) * xs;
    if constexpr (W4) {
        return fmaf(s, static_cast<float>(dot - 8 * sum), acc);
    } else {
        const float zp = k7_f16_to_f32(static_cast<uint16_t>(meta >> 16));
        return fmaf(s, static_cast<float>(dot) - zp * static_cast<float>(sum), acc);
    }
}
}  // namespace vjds41k7v3
