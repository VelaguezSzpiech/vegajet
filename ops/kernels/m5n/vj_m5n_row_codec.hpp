// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#ifdef __HIP_DEVICE_COMPILE__
#define ROW_FN static __device__ __forceinline__
#else
#define ROW_FN static inline
#endif
namespace vegajet::m5n::row8 {
template <unsigned N> struct Layout {
    static_assert(N == 1024 || N == 256);
    static constexpr unsigned threads = N, width = 3 * N, stride = 8 * N, scale_offset = width, flag_offset = 2 * width;
    static_assert(scale_offset + 4 <= flag_offset && flag_offset + 4 <= stride);
};
ROW_FN float peak(float x) {
    // Limit to the finite FP16 domain. Poison the row on invalid input.
    return __builtin_fabsf(x) <= 65504.f ? __builtin_fabsf(x) : __builtin_inff();
}
ROW_FN int quant(float x, float inv) {
    return (int)__builtin_rintf(x * inv);
}
ROW_FN unsigned short pair16(int a, int b) {
    return (unsigned(a) & 255u) | ((unsigned(b) & 255u) << 8);
}
ROW_FN void unpack(unsigned short ab, signed char c, float scale, float* out) {
    out[0] = float((signed char)(ab & 255)) * scale;
    out[1] = float((signed char)(ab >> 8)) * scale;
    out[2] = float(c) * scale;
}
ROW_FN float ordered(unsigned me, float local, float lo, float hi) {
    return me == 0 ? (0.f + local + lo) + hi : me == 1 ? (0.f + lo + local) + hi : (0.f + lo + hi) + local;
}
} // namespace vegajet::m5n::row8
#undef ROW_FN
