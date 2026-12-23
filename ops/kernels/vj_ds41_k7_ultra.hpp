// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <stdint.h>

namespace vegajet::ds41k7 {

#if defined(__HIP__) || defined(__HIPCC__)
#define VJ_K7_CURSOR_HD __host__ __device__ __forceinline__
#else
#define VJ_K7_CURSOR_HD inline
#endif

// Keep LLVM from selecting a 24-bit multiply for a byte offset, even where it can prove the input is small.
VJ_K7_CURSOR_HD uint32_t ultra_triple(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r;
    asm("v_lshl_add_u32 %0, %1, 1, %1" : "=v"(r) : "v"(x));
    return r;
#else
    return x + (x << 1);
#endif
}

// Offsets for one lane's K stream. Both lane steps are even, so advancing Q3 metadata by 2*Step
// preserves the shared scale/zero-point for each pair of adjacent 32-element blocks.
template <bool Shared, uint32_t Step>
struct UltraCursor {
    uint32_t code, meta, lds;

    VJ_K7_CURSOR_HD UltraCursor(uint32_t row, uint32_t blocks, uint32_t lane, uint32_t lds_base)
        : code(row + (Shared ? lane << 4 : ultra_triple(lane) << 2)),
          meta(row + (Shared ? (blocks << 4) + (lane << 1) : (ultra_triple(blocks) << 2) + ((lane >> 1) << 2))),
          lds(lds_base + (ultra_triple(lane) << 4)) {}

    VJ_K7_CURSOR_HD void advance() {
        code += Step * (Shared ? 16u : 12u);
        meta += Step * 2u;
        lds += Step * 48u;
    }
};

// The full pairs are wave-uniform. In the remainder the lane may have zero, one or two blocks.
// Share the actual traversal with the offline parity test, not a second copy of the loop.
template <bool Shared, uint32_t Step, typename Pair, typename Single>
VJ_K7_CURSOR_HD void ultra_visit(uint32_t row, uint32_t blocks, uint32_t lane, uint32_t lds_base,
                                 Pair pair, Single single) {
    static_assert(Step >= 2u && (Step & (Step - 1u)) == 0u);
    UltraCursor<Shared, Step> p(row, blocks, lane, lds_base);
    const uint32_t paired = blocks & ~(2u * Step - 1u);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
    for (uint32_t b = 0u; b < paired; b += 2u * Step) {
        const auto first = p;
        p.advance();
        pair(first, p);
        p.advance();
    }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
    for (uint32_t b = paired + lane; b < blocks; b += Step) {
        single(p);
        p.advance();
    }
}

#undef VJ_K7_CURSOR_HD
}  // namespace vegajet::ds41k7
