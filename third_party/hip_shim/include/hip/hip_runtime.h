// SPDX-License-Identifier: AGPL-3.0-only
// VJ-212: minimal device-side HIP surface for upstream clang (-x hip, no ROCm).
//
// This is NOT a HIP runtime. It declares only what the VegaJet kernels use: the
// builtin index/block variables, the vector types, wave primitives and the math
// entry points that map to AMDGPU hardware instructions. Everything here compiles
// with a stock llvm.org clang (>= 18) and `-nogpulib -nogpuinc`; no ROCm
// installation, hipcc or device bitcode is involved.
//
// Scope: device compilation only (`--cuda-device-only`). Host-side HIP API
// (hipMalloc, streams, launches) is deliberately absent: this shim exists to
// build and gate code objects, not to run them.
#pragma once

#include <stdint.h>
#include <stddef.h>

#if !defined(__HIP__)
#error "compile with clang -x hip --cuda-device-only"
#endif

// Defines __device__/__global__/__shared__ and pulls in clang's own HIP math/libdevice
// declarations (no ROCm files; this header ships inside the clang install).
#include <__clang_hip_runtime_wrapper.h>

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#define __noinline__ __attribute__((noinline))
#define __forceinline__ inline __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))
// Same mapping ROCm's <hip/amd_detail/amd_hip_runtime.h> uses for clang 21:
// max threads -> flat work-group size, min blocks/CU -> waves per EU.
#define __VJ_LB0(max_threads) __attribute__((amdgpu_flat_work_group_size(1, max_threads)))
#define __VJ_LB1(max_threads, min_blocks)                                                        \
    __attribute__((amdgpu_flat_work_group_size(1, max_threads),                                  \
                   amdgpu_waves_per_eu(min_blocks)))
#define __VJ_LB_SELECT(_1, _2, impl, ...) impl
#define __launch_bounds__(...) __VJ_LB_SELECT(__VA_ARGS__, __VJ_LB1, __VJ_LB0)(__VA_ARGS__)

typedef unsigned long long hipStream_t;  // opaque; kernels only pass pointers through

// ---- vector types (layout must match what the host adapters assume) --------------------------
#define __VJ_VEC2(T, name)                                                                       \
    typedef struct __attribute__((aligned(8))) name {                                            \
        T x, y;                                                                                  \
    } name
#define __VJ_VEC4(T, name)                                                                       \
    typedef struct __attribute__((aligned(16))) name {                                           \
        T x, y, z, w;                                                                            \
    } name

typedef struct __attribute__((aligned(4))) uint3 { unsigned x, y, z; } uint3;
typedef struct __attribute__((aligned(4))) int3 { int x, y, z; } int3;
typedef struct __attribute__((aligned(4))) float3 { float x, y, z; } float3;
__VJ_VEC2(unsigned, uint2);
__VJ_VEC2(int, int2);
__VJ_VEC2(float, float2);
__VJ_VEC4(unsigned, uint4);
__VJ_VEC4(int, int4);
__VJ_VEC4(float, float4);

typedef uint3 dim3;

__device__ __forceinline__ uint2 make_uint2(unsigned x, unsigned y) { uint2 r = {x, y}; return r; }
__device__ __forceinline__ uint3 make_uint3(unsigned x, unsigned y, unsigned z) { uint3 r = {x, y, z}; return r; }
__device__ __forceinline__ uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) {
    uint4 r = {x, y, z, w}; return r;
}
__device__ __forceinline__ int2 make_int2(int x, int y) { int2 r = {x, y}; return r; }
__device__ __forceinline__ float2 make_float2(float x, float y) { float2 r = {x, y}; return r; }
__device__ __forceinline__ float3 make_float3(float x, float y, float z) { float3 r = {x, y, z}; return r; }
__device__ __forceinline__ float4 make_float4(float x, float y, float z, float w) {
    float4 r = {x, y, z, w}; return r;
}

// ---- builtin index/block variables ----------------------------------------------------------
// Same mechanism clang uses for CUDA (__declspec(property) getters), but bound to the
// AMDGPU workitem/workgroup intrinsics. Only member access is supported, as in HIP.
struct __vj_builtin_uint3_t {
#define __VJ_BUILTIN(FIELD, INTRINSIC)                                                            \
    __declspec(property(get = __vj_fetch_##FIELD)) unsigned int FIELD;                             \
    static __attribute__((always_inline)) __attribute__((device)) unsigned int __vj_fetch_##FIELD( \
        void) {                                                                                    \
        return INTRINSIC;                                                                          \
    }
    __VJ_BUILTIN(x, __builtin_amdgcn_workitem_id_x())
    __VJ_BUILTIN(y, __builtin_amdgcn_workitem_id_y())
    __VJ_BUILTIN(z, __builtin_amdgcn_workitem_id_z())
#undef __VJ_BUILTIN
};

struct __vj_builtin_blockidx_t {
#define __VJ_BUILTIN(FIELD, INTRINSIC)                                                            \
    __declspec(property(get = __vj_fetch_##FIELD)) unsigned int FIELD;                             \
    static __attribute__((always_inline)) __attribute__((device)) unsigned int __vj_fetch_##FIELD( \
        void) {                                                                                    \
        return INTRINSIC;                                                                          \
    }
    __VJ_BUILTIN(x, __builtin_amdgcn_workgroup_id_x())
    __VJ_BUILTIN(y, __builtin_amdgcn_workgroup_id_y())
    __VJ_BUILTIN(z, __builtin_amdgcn_workgroup_id_z())
#undef __VJ_BUILTIN
};

struct __vj_builtin_blockdim_t {
#define __VJ_BUILTIN(FIELD, INTRINSIC)                                                            \
    __declspec(property(get = __vj_fetch_##FIELD)) unsigned int FIELD;                             \
    static __attribute__((always_inline)) __attribute__((device)) unsigned int __vj_fetch_##FIELD( \
        void) {                                                                                    \
        return INTRINSIC;                                                                          \
    }
    __VJ_BUILTIN(x, __builtin_amdgcn_workgroup_size_x())
    __VJ_BUILTIN(y, __builtin_amdgcn_workgroup_size_y())
    __VJ_BUILTIN(z, __builtin_amdgcn_workgroup_size_z())
#undef __VJ_BUILTIN
};

struct __vj_builtin_griddim_t {
#define __VJ_BUILTIN(FIELD, INTRINSIC)                                                            \
    __declspec(property(get = __vj_fetch_##FIELD)) unsigned int FIELD;                             \
    static __attribute__((always_inline)) __attribute__((device)) unsigned int __vj_fetch_##FIELD( \
        void) {                                                                                    \
        return INTRINSIC;                                                                          \
    }
    __VJ_BUILTIN(x, __builtin_amdgcn_grid_size_x())
    __VJ_BUILTIN(y, __builtin_amdgcn_grid_size_y())
    __VJ_BUILTIN(z, __builtin_amdgcn_grid_size_z())
#undef __VJ_BUILTIN
};

extern const __device__ __attribute__((device_builtin)) __vj_builtin_uint3_t threadIdx;
extern const __device__ __attribute__((device_builtin)) __vj_builtin_blockidx_t blockIdx;
extern const __device__ __attribute__((device_builtin)) __vj_builtin_blockdim_t blockDim;
extern const __device__ __attribute__((device_builtin)) __vj_builtin_griddim_t gridDim;
enum { warpSize = 64 };

// ---- wave and memory primitives --------------------------------------------------------------
// Faithful to ROCm's <hip/amd_detail/amd_device_functions.h>: a work-group barrier is
// release fence + s_barrier + acquire fence (the fence lowers to the waitcnt/wbinvl sequence
// that core/hsaco_gate.cpp also requires ahead of every s_barrier).
__device__ __forceinline__ void __syncthreads(void) {
    __builtin_amdgcn_fence(4 /*release*/, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(2 /*acquire*/, "workgroup");
}
__device__ __forceinline__ int __syncwarp(void) {
    __builtin_amdgcn_fence(4 /*release*/, "workgroup");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(2 /*acquire*/, "workgroup");
    return 0;
}
// Same scopes ROCm's <hip/amd_detail/amd_device_functions.h> uses. System scope must be the
// empty (default) scope string: gfx906 rejects the "system" topology on fences.
__device__ __forceinline__ void __threadfence(void) { __builtin_amdgcn_fence(5 /*seq_cst*/, "agent"); }
__device__ __forceinline__ void __threadfence_block(void) { __builtin_amdgcn_fence(5, "workgroup"); }
__device__ __forceinline__ void __threadfence_system(void) { __builtin_amdgcn_fence(5, ""); }

__device__ __forceinline__ unsigned __vj_lane_id(void) {
    return __builtin_amdgcn_mbcnt_hi(-1, __builtin_amdgcn_mbcnt_lo(-1, 0u));
}

__device__ __forceinline__ int __vj_bitcast_i32(float v) { return __builtin_bit_cast(int, v); }
__device__ __forceinline__ float __vj_bitcast_f32(int v) { return __builtin_bit_cast(float, v); }

// Width-limited shuffle: lanes are grouped in `width` (power of two) sized segments.
__device__ __forceinline__ int __vj_shfl_src(int lane, int src_lane, int width) {
    if (width >= 64) return src_lane & 63;
    return (lane & ~(width - 1)) | (src_lane & (width - 1));
}

template <typename T>
__device__ __forceinline__ T __shfl(T var, int srcLane, int width = 64) {
    static_assert(sizeof(T) == 4, "shim: only 32-bit values are shuffled");
    const int lane = static_cast<int>(__vj_lane_id());
    const int src = __vj_shfl_src(lane, srcLane, width);
    const int bits = __builtin_bit_cast(int, var);
    const int out = __builtin_amdgcn_ds_bpermute(src * 4, bits);
    return __builtin_bit_cast(T, out);
}

template <typename T>
__device__ __forceinline__ T __shfl_xor(T var, int laneMask, int width = 64) {
    static_assert(sizeof(T) == 4, "shim: only 32-bit values are shuffled");
    const int lane = static_cast<int>(__vj_lane_id());
    const int src = __vj_shfl_src(lane, lane ^ laneMask, width);
    const int bits = __builtin_bit_cast(int, var);
    const int out = __builtin_amdgcn_ds_bpermute(src * 4, bits);
    return __builtin_bit_cast(T, out);
}

template <typename T>
__device__ __forceinline__ T __shfl_down(T var, int delta, int width = 64) {
    static_assert(sizeof(T) == 4, "shim: only 32-bit values are shuffled");
    const int lane = static_cast<int>(__vj_lane_id());
    const int dst = lane + delta;
    if (delta <= 0 || dst >= ((lane & ~(width - 1)) + width)) return var;
    const int bits = __builtin_bit_cast(int, var);
    const int out = __builtin_amdgcn_ds_bpermute(dst * 4, bits);
    return __builtin_bit_cast(T, out);
}

template <typename T>
__device__ __forceinline__ T __shfl_up(T var, int delta, int width = 64) {
    static_assert(sizeof(T) == 4, "shim: only 32-bit values are shuffled");
    const int lane = static_cast<int>(__vj_lane_id());
    const int dst = lane - delta;
    if (delta <= 0 || dst < (lane & ~(width - 1))) return var;
    const int bits = __builtin_bit_cast(int, var);
    const int out = __builtin_amdgcn_ds_bpermute(dst * 4, bits);
    return __builtin_bit_cast(T, out);
}

__device__ __forceinline__ unsigned long long __ballot(int pred) {
    return __builtin_amdgcn_ballot_w64(pred);
}
__device__ __forceinline__ unsigned int __activemask(void) {
    return static_cast<unsigned int>(__builtin_amdgcn_ballot_w64(1));
}

__device__ __forceinline__ int __popc(unsigned int v) { return __builtin_popcount(v); }
__device__ __forceinline__ int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
__device__ __forceinline__ int __ffs(int v) { return __builtin_ffs(v); }
__device__ __forceinline__ int __ffsll(unsigned long long v) { return __builtin_ffsll(v); }
__device__ __forceinline__ int __clz(int v) { return v ? __builtin_clz(static_cast<unsigned>(v)) : 32; }
__device__ __forceinline__ unsigned int __umul24(unsigned int a, unsigned int b) { return a * b; }
__device__ __forceinline__ int __mul24(int a, int b) { return a * b; }
__device__ __forceinline__ int __sad(int a, int b, int c) {
    return a > b ? (a - b) + c : (b - a) + c;
}

// ---- bit reinterpretation and float<->int conversion ----------------------------------------
// Rounding conversions go through llvm.rint + v_cvt (two instructions); ROCm's device libs
// use the single v_cvt_i32_f32 rni form. Both are exact round-to-nearest-even conversions.
__device__ __forceinline__ int __float_as_int(float x) { return __builtin_bit_cast(int, x); }
__device__ __forceinline__ float __int_as_float(int x) { return __builtin_bit_cast(float, x); }
__device__ __forceinline__ unsigned int __float_as_uint(float x) {
    return __builtin_bit_cast(unsigned int, x);
}
__device__ __forceinline__ float __uint_as_float(unsigned int x) { return __builtin_bit_cast(float, x); }
__device__ __forceinline__ int __float2int_rn(float x) {
    return static_cast<int>(__builtin_rintf(x));
}
__device__ __forceinline__ int __float2int_rz(float x) { return static_cast<int>(x); }
__device__ __forceinline__ unsigned int __float2uint_rn(float x) {
    return static_cast<unsigned int>(__builtin_rintf(x));
}
__device__ __forceinline__ unsigned int __float2uint_rz(float x) { return static_cast<unsigned int>(x); }
__device__ __forceinline__ float __int2float_rn(int x) { return static_cast<float>(x); }
__device__ __forceinline__ float __uint2float_rn(unsigned int x) { return static_cast<float>(x); }
__device__ __forceinline__ long long __float2ll_rn(float x) {
    return static_cast<long long>(__builtin_rintf(x));
}
__device__ __forceinline__ float __ll2float_rn(long long x) { return static_cast<float>(x); }

// ---- atomics (global and shared pointers both lower to the matching AMDGPU atomic) -----------
__device__ __forceinline__ int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
__device__ __forceinline__ unsigned int atomicAdd(unsigned int* p, unsigned int v) {
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) {
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
__device__ __forceinline__ float atomicAdd(float* p, float v) {
    // gfx906 has no atomic-fadd-rtn instruction, so this is a CAS loop like ROCm's
    // device library. compare-exchange overwrites `assumed` with the observed value.
    unsigned int* bits = reinterpret_cast<unsigned int*>(p);
    unsigned int assumed = __atomic_load_n(bits, __ATOMIC_RELAXED);
    for (;;) {
        const unsigned int desired = __float_as_uint(__uint_as_float(assumed) + v);
        if (__atomic_compare_exchange_n(bits, &assumed, desired, false, __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED)) {
            return __uint_as_float(assumed);
        }
    }
}
__device__ __forceinline__ unsigned int atomicOr(unsigned int* p, unsigned int v) {
    return __atomic_fetch_or(p, v, __ATOMIC_RELAXED);
}
__device__ __forceinline__ int atomicExch(int* p, int v) { return __atomic_exchange_n(p, v, __ATOMIC_RELAXED); }
__device__ __forceinline__ unsigned int atomicExch(unsigned int* p, unsigned int v) {
    return __atomic_exchange_n(p, v, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicCAS(unsigned int* p, unsigned int cmp, unsigned int v) {
    __atomic_compare_exchange_n(p, &cmp, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return cmp;
}
__device__ __forceinline__ float __ldg(const float* p) { return *p; }
__device__ __forceinline__ int __ldg(const int* p) { return *p; }

// ---- math ----------------------------------------------------------------------------------
// clang's own HIP header (included above) maps ceil/floor/round/trunc/sqrt/fmin/fmax/fma
// straight to LLVM intrinsics, which the AMDGPU backend turns into single instructions.
// The few entry points it routes through OCML are provided here as definitions of the
// `__ocml_*` symbols with the same C linkage, using the matching hardware instruction:
//   __ocml_rsqrt_f32 / _2f16        -> v_rsq_f32 / v_pk_rsqrt_f16
//   __ocml_native_sin_f32, _cos_f32 -> v_sin_f32, v_cos_f32
//   __ocml_exp_f32, __ocml_log_f32  -> v_exp_f32, v_log_f32 (2^x / log2 form)
// ROCm's device bitcode implements the "native" variants with exactly these instructions;
// the accurate libm paths (expf for large |x|, logf near 1) differ by <= 2 ulp, which is
// why this build is a compile/resource gate and not a numerically qualified artifact.
#define __VJ_LOG2E 1.4426950408889634f
#define __VJ_LN2 0.6931471805599453f
extern "C" {
__device__ __attribute__((const)) float __ocml_rsqrt_f32(float x) { return __builtin_amdgcn_rsqf(x); }
__device__ __attribute__((const)) float __ocml_native_sin_f32(float x) { return __builtin_amdgcn_sinf(x); }
__device__ __attribute__((const)) float __ocml_native_cos_f32(float x) { return __builtin_amdgcn_cosf(x); }
__device__ __attribute__((const)) float __ocml_exp_f32(float x) { return __builtin_amdgcn_exp2f(x * __VJ_LOG2E); }
__device__ __attribute__((const)) float __ocml_log_f32(float x) { return __builtin_amdgcn_logf(x) * __VJ_LN2; }
// pow/tanh/log1p have no single instruction; these are the usual exp2/log2 compositions
// (the same ones ROCm's "native" fast-math paths take). Accuracy: pow ~1e-6 relative,
// tanh ~1e-6 absolute, log1p loses relative accuracy for tiny x.
__device__ __attribute__((const)) float __ocml_pow_f32(float x, float y) {
    return __builtin_amdgcn_exp2f(y * __builtin_amdgcn_logf(x));
}
__device__ __attribute__((const)) float __ocml_tanh_f32(float x) {
    const float t = __builtin_amdgcn_exp2f(-2.0f * __VJ_LOG2E * x);
    return (1.0f - t) / (1.0f + t);
}
__device__ __attribute__((const)) float __ocml_log1p_f32(float x) {
    return __builtin_amdgcn_logf(1.0f + x) * __VJ_LN2;
}
}

// ---- includes the kernels use --------------------------------------------------------------
#include <hip/hip_fp16.h>
