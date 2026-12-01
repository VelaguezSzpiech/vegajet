// SPDX-License-Identifier: AGPL-3.0-only
// VJ-212: minimal FP16 surface for upstream clang. `__half` is clang's native _Float16
// (hardware cvt_f32_f16 / v_pk_* on gfx9), `__half2` is a 2-lane vector of it, so no
// ROCm header, software conversion table or device bitcode is required.
#pragma once

// Standalone-includable: pulls the runtime header for the vector types and the
// __device__/__forceinline__ macros when a kernel includes <hip/hip_fp16.h> first.
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

typedef _Float16 __half;
typedef _Float16 half;
typedef _Float16 __half_raw;
typedef _Float16 __half2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float __half2float(__half h) { return static_cast<float>(h); }
__device__ __forceinline__ __half __float2half(float f) { return static_cast<__half>(f); }
__device__ __forceinline__ __half __float2half_rn(float f) { return static_cast<__half>(f); }
__device__ __forceinline__ __half __ushort_as_half(uint16_t v) { return __builtin_bit_cast(__half, v); }
__device__ __forceinline__ uint16_t __half_as_ushort(__half h) { return __builtin_bit_cast(uint16_t, h); }

__device__ __forceinline__ __half2 __floats2half2_rn(float lo, float hi) {
    __half2 r;
    r[0] = static_cast<__half>(lo);
    r[1] = static_cast<__half>(hi);
    return r;
}
__device__ __forceinline__ __half2 __float22half2_rn(float2 f) { return __floats2half2_rn(f.x, f.y); }
__device__ __forceinline__ float2 __half22float2(__half2 h) {
    float2 r = {static_cast<float>(h[0]), static_cast<float>(h[1])};
    return r;
}
__device__ __forceinline__ __half2 __halves2half2(__half lo, __half hi) {
    __half2 r;
    r[0] = lo;
    r[1] = hi;
    return r;
}
__device__ __forceinline__ __half __low2half(__half2 h) { return h[0]; }
__device__ __forceinline__ __half __high2half(__half2 h) { return h[1]; }
__device__ __forceinline__ float __low2float(__half2 h) { return static_cast<float>(h[0]); }
__device__ __forceinline__ float __high2float(__half2 h) { return static_cast<float>(h[1]); }
__device__ __forceinline__ float2 __half2_to_float2(__half2 h) { return __half22float2(h); }

__device__ __forceinline__ __half __hadd(__half a, __half b) { return static_cast<__half>(a + b); }
__device__ __forceinline__ __half __hsub(__half a, __half b) { return static_cast<__half>(a - b); }
__device__ __forceinline__ __half __hmul(__half a, __half b) { return static_cast<__half>(a * b); }
__device__ __forceinline__ __half __hneg(__half a) { return static_cast<__half>(-a); }
__device__ __forceinline__ __half __habs(__half a) { return static_cast<__half>(a < static_cast<__half>(0) ? -a : a); }
__device__ __forceinline__ __half __hfma(__half a, __half b, __half c) {
    return static_cast<__half>(static_cast<float>(a) * static_cast<float>(b) + static_cast<float>(c));
}
__device__ __forceinline__ __half2 __hadd2(__half2 a, __half2 b) { return a + b; }
__device__ __forceinline__ __half2 __hsub2(__half2 a, __half2 b) { return a - b; }
__device__ __forceinline__ __half2 __hmul2(__half2 a, __half2 b) { return a * b; }
__device__ __forceinline__ __half2 __hfma2(__half2 a, __half2 b, __half2 c) { return a * b + c; }
__device__ __forceinline__ __half2 __hneg2(__half2 a) { return -a; }
