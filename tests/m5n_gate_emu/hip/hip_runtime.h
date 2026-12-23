// SPDX-License-Identifier: AGPL-3.0-only
// Host stand-in for the HIP header: tools/m5n/emu.hpp plus what the merged-stage bodies use beyond it.
#pragma once
#include <cmath>
#include "tools/m5n/emu.hpp"
struct uint3 { uint32_t x, y, z; };
struct float4 { float x, y, z, w; };
inline uint3 make_uint3(uint32_t x, uint32_t y, uint32_t z) { return {x, y, z}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline float __uint_as_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
inline float rsqrtf(float v) { return 1.0f / sqrtf(v); }
inline float __expf(float v) { return expf(v); }
inline int emu_dpp(int v, int ctrl) {  // the DPP controls of vj_wave_reduce.hiph as lane ^ mask
    const uint32_t m = ctrl == 0xB1 ? 1u : ctrl == 0x4E ? 2u : ctrl == 0x1B ? 3u : ctrl == 0x141 ? 7u : ctrl == 0x140 ? 15u : 99u;
    if (m == 99u) abort();
    return __shfl_xor(v, m);
}
inline int emu_dot4(int a, int b, int c) {
    for (int i = 0; i < 4; ++i) c += int(int8_t(uint32_t(a) >> (8 * i))) * int(int8_t(uint32_t(b) >> (8 * i)));
    return c;
}
#define __builtin_amdgcn_mov_dpp(v, ctrl, r, b, i) emu_dpp(v, ctrl)
#define __builtin_amdgcn_sdot4(a, b, c, clamp) emu_dot4(a, b, c)
