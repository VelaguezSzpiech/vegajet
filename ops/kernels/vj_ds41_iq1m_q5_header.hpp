// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

namespace vegajet::ds41_iq1m_dense_abi {
struct alignas(16) Q5Header {
    uint32_t halves, scales, mins, extra;
};
struct Q5Factors { float scale, minimum; };
#ifdef __HIPCC__
__device__ __forceinline__
#else
inline
#endif
Q5Factors q5_factors(Q5Header h, uint32_t group) {
    // Groups i and i+4 share one byte column. The upper two bits of each
    // low-group field extend the high group's two nibbles to six bits.
    const unsigned shift = (group & 3u) * 8u;
    // Select masks and shifts from lane id only, before streaming blocks.
    const unsigned extra = group < 4 ? 0u : 15u;
    const unsigned base = 63u ^ extra;
    const unsigned start = shift + (group < 4 ? 0u : 2u);
    const unsigned sc = ((h.scales >> start) & base) | ((h.extra >> shift) & extra);
    const unsigned mn = ((h.mins >> start) & base) | ((h.extra >> (shift+4)) & extra);
    const auto d = static_cast<uint16_t>(h.halves);
    const auto dm = static_cast<uint16_t>(h.halves >> 16);
    return {float(__builtin_bit_cast(_Float16, d))*sc, float(__builtin_bit_cast(_Float16, dm))*mn};
}
} // namespace vegajet::ds41_iq1m_dense_abi
