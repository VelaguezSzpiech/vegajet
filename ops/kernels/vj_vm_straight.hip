// SPDX-License-Identifier: AGPL-3.0-only
// Straight-line persistent gfx906 block super-kernels (vj_vm_gdn_straight, vj_vm_gqa_straight, vj_vm_moe_straight).
// Zero bytecode interpreter, zero mid-block buffer_wbinvl1 wipes (glc=1 coherent handoffs),
// 4-SGPR MUBUF dwordx4 weight streaming (LDS=0), fused HC (HcPost+HcNorm+Q8, hc_up+HcReduce+Q8/Sub4),
// and zero-HBM2-intermediate fused MoE (Gate+Up->SiLU*Up->Sub4 and Down+ShDown+Combine in registers).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "ops/kernels/vj_vm_straight_desc.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include "ops/kernels/vj_vm_router.hpp"
#include "ops/kernels/vj_vm_ar.hpp"

namespace {
using namespace vegajet::vm;
namespace vmm = vegajet::vmmath;
constexpr uint32_t kThreads = 256;

__device__ __forceinline__ float f16(uint16_t x) { return __half2float(__ushort_as_half(x)); }
__device__ __forceinline__ int32_t dot4(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ int32_t dot8(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ uint32_t s4x4_to_s8x4(uint32_t nib4) {
    const uint32_t lo = nib4 & 0x0F0F0F0Fu;
    const uint32_t s = lo & 0x08080808u;
    return lo | (((s << 4) - s) << 1);
}
__device__ __forceinline__ uint4 perm_x16_for_w4(uint4 x) {
    return make_uint4(
        __builtin_amdgcn_perm(x.y, x.x, 0x06040200u),
        __builtin_amdgcn_perm(x.y, x.x, 0x07050301u),
        __builtin_amdgcn_perm(x.w, x.z, 0x06040200u),
        __builtin_amdgcn_perm(x.w, x.z, 0x07050301u));
}
__device__ __forceinline__ int32_t dot32_w4_a8(uint4 wv, uint4 xa, uint4 xb) {
    int32_t dp = dot4(s4x4_to_s8x4(wv.x), xa.x);
    dp = dot4(s4x4_to_s8x4(wv.x >> 4), xa.y, dp);
    dp = dot4(s4x4_to_s8x4(wv.y), xa.z, dp);
    dp = dot4(s4x4_to_s8x4(wv.y >> 4), xa.w, dp);
    dp = dot4(s4x4_to_s8x4(wv.z), xb.x, dp);
    dp = dot4(s4x4_to_s8x4(wv.z >> 4), xb.y, dp);
    dp = dot4(s4x4_to_s8x4(wv.w), xb.z, dp);
    dp = dot4(s4x4_to_s8x4(wv.w >> 4), xb.w, dp);
    return dp;
}
template <int P> __device__ __forceinline__ float swz32(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), P));
}
__device__ __forceinline__ float warp32_sum(float x) {
    x += swz32<0x401F>(x); x += swz32<0x201F>(x);
    x += swz32<0x101F>(x); x += swz32<0x081F>(x);
    return x + swz32<0x041F>(x);
}
__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, swz32<0x401F>(x)); x = fmaxf(x, swz32<0x201F>(x));
    x = fmaxf(x, swz32<0x101F>(x)); x = fmaxf(x, swz32<0x081F>(x));
    return fmaxf(x, swz32<0x041F>(x));
}
__device__ __forceinline__ float wave64_max_dpp(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xF, 0xF, false)));
    const float m0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15));
    const float m1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 31));
    const float m2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 47));
    const float m3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}
__device__ __forceinline__ float wave_sum(float x) {
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xB1, 0xF, 0xF, true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4E, 0xF, 0xF, true));
    x += swz32<0x101F>(x);
    x += swz32<0x201F>(x);
    x += swz32<0x401F>(x);
    x += __shfl_xor(x, 32, 64);
    return x;
}

// 4-SGPR MUBUF SRD (untyped 32-bit offset, glc=1 slc=1 nontemporal streaming, LDS=0)
__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_srd(uint64_t va) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF, 0x00027000);
}
__device__ __forceinline__ uint4 mubuf_x4_nt(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 3));
}
__device__ __forceinline__ uint4 mubuf_x4_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 1));
}
__device__ __forceinline__ uint2 mubuf_x2_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff, soff, 1));
}
__device__ __forceinline__ uint32_t mubuf_u32_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, soff, 1);
}
__device__ __forceinline__ float mubuf_f32_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, soff, 1));
}
__device__ __forceinline__ float4 mubuf_f32x4_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 1));
}
__device__ __forceinline__ float4 mubuf_f32x4_nt(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 3));
}
__device__ __forceinline__ uint32_t fresh_tid() {
    uint32_t t = threadIdx.x;
    asm volatile("" : "+v"(t));
    return t;
}

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;

template <typename T>
__device__ __forceinline__ GPtr<T> as_gptr(uint64_t va) {
    return reinterpret_cast<GPtr<T>>(va);
}

__device__ __forceinline__ float ld_f32_glc(const float* p) {
    float v;
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ float ld_f32_glc_pipe(GPtr<const float> p) {
    float v;
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ float4 ld_f32x4_glc_pipe(GPtr<const float4> p) {
    float4 v;
    asm volatile("global_load_dwordx4 %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint2 ld_u32x2_glc_pipe(GPtr<const uint2> p) {
    uint2 v;
    asm volatile("global_load_dwordx2 %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_u32_glc(GPtr<const uint32_t> p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint16_t ld_u16_glc(GPtr<const uint16_t> p) {
    uint32_t v;
    asm volatile("global_load_ushort %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return static_cast<uint16_t>(v);
}

// L2-coherent grid barrier leaf (noinline leaf -> 0 B spill, saves ~3 KB .text per super-kernel!)
static __device__ __attribute__((noinline)) void bar_glc_leaf(uint64_t bar_base, uint32_t slot, uint32_t n_wgs, uint32_t sense, uint32_t* status) {
    GPtr<uint32_t> bar = as_gptr<uint32_t>(bar_base + static_cast<uint64_t>(slot) * 128ull);
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t arrived = __atomic_fetch_add(&bar[0], 1u, __ATOMIC_RELAXED) + 1u;
        if (arrived == n_wgs) {
            __atomic_store_n(&bar[0], 0u, __ATOMIC_RELAXED);
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            __atomic_store_n(&bar[16], sense, __ATOMIC_RELEASE);
        } else {
            bool done = false;
            #pragma nounroll
            for (uint32_t spin = 0u; spin < 5000000u; ++spin) {
                if (ld_u32_glc(&bar[16]) == sense) { done = true; break; }
                __builtin_amdgcn_s_sleep(1);
            }
            if (!done && status) atomicOr(status, 2u);
        }
    }
    __syncthreads();
}
__device__ __forceinline__ bool bar_glc(uint64_t bar_base, uint32_t slot, uint32_t n_wgs, uint32_t sense, uint32_t* status) {
    bar_glc_leaf(bar_base, slot, n_wgs, sense, status);
    return true;
}

// (bar_glc_subset permanently retired — full bar_glc is 100% race-free and faster!)

// Tile-local producer-consumer flags in sbar_va slots 2..9 (bar_base + 256..1279 = 256 uint32_t entries).
// L2-coherent glc=1, slc=0 (intra-GPU across 60 CUs sharing L2; zero HBM2 bypass or __threadfence/wbinvl1 overhead).
__device__ __forceinline__ void st_u32_glc(GPtr<uint32_t> p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ void st_f32_glc(GPtr<float> p, float v) {
    asm volatile("global_store_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ uint32_t tile_flag_tag(uint32_t tok_ep, uint32_t phase) {
    return (tok_ep << 4) | (phase & 0xFu);
}
__device__ __forceinline__ void tile_flag_post(uint64_t bar_base, uint32_t wg, uint32_t tag) {
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0u) {
        st_u32_glc(as_gptr<uint32_t>(bar_base) + 64u + wg, tag);
    }
}
__device__ __forceinline__ bool tile_flag_wait(GPtr<const uint32_t> flag_ptr, uint32_t expected_tag,
                                               uint32_t* status, bool inv_l1 = false) {
    __shared__ uint32_t s_to;
    if (threadIdx.x == 0u) {
        s_to = 0u;
        bool done = false;
        #pragma nounroll
        for (uint32_t spin = 0u; spin < 5000000u; ++spin) {
            if (static_cast<int32_t>(ld_u32_glc(flag_ptr) - expected_tag) >= 0) { done = true; break; }
            __builtin_amdgcn_s_sleep(1);
        }
        if (!done) {
            s_to = 1u;
            if (status) atomicOr(status, 2u);
        }
    }
    __syncthreads();
    if (s_to != 0u) return false;
    if (inv_l1) asm volatile("buffer_wbinvl1" ::: "memory");
    return true;
}
__device__ __forceinline__ uint32_t mod_nwg(uint32_t x, uint32_t nwg) {
    #pragma nounroll
    while (x >= nwg) x -= nwg;
    return x;
}
// Parallel multi-flag wait: each active thread polls tile_flags[idx] for its expected_tag (L2-hot glc=1, slc=0).
// All threads in the WG MUST call this. Set inv_l1=true only if subsequent reads bypass glc=1.
__device__ __forceinline__ void tile_flag_wait_par(uint64_t bar_base, uint32_t idx, bool active,
                                                   uint32_t expected_tag, uint32_t* status, bool inv_l1 = false) {
    if (active) {
        GPtr<const uint32_t> fp = as_gptr<const uint32_t>(bar_base) + 64u + idx;
        uint32_t spin = 0u;
        #pragma nounroll
        while (spin < 5000000u && static_cast<int32_t>(ld_u32_glc(fp) - expected_tag) < 0) {
            __builtin_amdgcn_s_sleep(1);
            ++spin;
        }
        if (spin == 5000000u && status) atomicOr(status, 2u);
    }
    __syncthreads();
    if (inv_l1) asm volatile("buffer_wbinvl1" ::: "memory");
}

// Coherent Q8 quantization of a 32-element half-wave into LDS (packed 32-bit stores, zero ds_write_b8!)
__device__ __forceinline__ void quant_q8_32(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                            int8_t* q, float* sc, uint32_t sub, float scale_mul = 1.0f) {
    const float mx = warp32_max(fabsf(v));
    const float d = mx * (1.0f / 127.0f) * scale_mul;
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))))));
    const uint32_t b1 = __shfl_down(b0, 1, 32);
    const uint32_t b2 = __shfl_down(b0, 2, 32);
    const uint32_t b3 = __shfl_down(b0, 3, 32);
    if ((sub & 3u) == 0u && col < cols) {
        reinterpret_cast<uint32_t*>(q)[col >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (sub == 0u) sc[blk] = d;
}

__device__ __forceinline__ void quant_q8_32_g(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                              GPtr<int8_t> q, GPtr<float> sc, uint32_t sub, float scale_mul = 1.0f) {
    const float mx = warp32_max(fabsf(v));
    const float d = mx * (1.0f / 127.0f) * scale_mul;
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))))));
    const uint32_t b1 = __shfl_down(b0, 1, 32);
    const uint32_t b2 = __shfl_down(b0, 2, 32);
    const uint32_t b3 = __shfl_down(b0, 3, 32);
    if ((sub & 3u) == 0u && col < cols) {
        reinterpret_cast<GPtr<uint32_t>>(q)[col >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (sub == 0u) sc[blk] = d;
}

__device__ __forceinline__ void quant_sub4_32(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                              uint8_t* q, float* sc, uint32_t sub) {
    const float mx = warp32_max(fabsf(v));
    const float d = mx * (1.0f / 7.0f);
    const float inv = mx > 0.0f ? (7.0f / mx) : 0.0f;
    const int32_t c = (col < cols) ? max(-7, min(7, __float2int_rn(v * inv))) : 0;
    const int32_t sum = static_cast<int32_t>(warp32_sum(static_cast<float>(c)));
    const uint32_t nib = static_cast<uint32_t>(c) & 0xfu;
    const uint32_t hi = __shfl_down(nib, 1, 32);
    if ((sub & 1u) == 0u) q[blk * 16u + (sub >> 1)] = static_cast<uint8_t>(nib | (hi << 4));
    if (sub == 0u) { sc[blk * 2u] = d; sc[blk * 2u + 1u] = d * static_cast<float>(sum); }
}

// 4-SGPR MUBUF Q8 GEMV: 2-row/WG mode with LDS x/xd preload + 2x contiguous prefetch
__device__ __forceinline__ void mubuf_gemv_q8_2r(uint64_t w_va, uint64_t s_va, uint64_t x_va, uint64_t xd_va,
                                                 uint64_t y_va, uint32_t rows, uint32_t cols,
                                                 uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/,
                                                 uint4* s_xq, float* s_xd) {
    const uint32_t tid = fresh_tid();
    if (wg * 2u >= rows) return;
    __shared__ float s_part[4];
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
    for (uint32_t t = tid; t < n16; t += kThreads) {
        const uint4 xv = mubuf_x4_glc(srd_x, t << 4);
#if VJ_DENSE_W4
        s_xq[t] = perm_x16_for_w4(xv);
#else
        s_xq[t] = xv;
#endif
    }
    for (uint32_t b = tid; b < nb; b += kThreads) s_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
    __syncthreads();
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(s_va);
    GPtr<float> y = as_gptr<float>(y_va);
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t half_w = wave >> 1, local_t = tid & 127u;  // 2 rows/WG, 128 threads/row
    for (uint32_t r_base = wg * 2u; r_base < rows; r_base += nwg * 2u) {
        const uint32_t r = r_base + half_w;
        float a = 0.0f;
        if (r < rows) {
            GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
#if VJ_DENSE_W4
            const uint32_t row_off = r * (cols >> 1);
            for (uint32_t b = local_t; b < nb; b += 128u) {
                const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 4));
                a = fmaf(static_cast<float>(dot32_w4_a8(w0, s_xq[b * 2u], s_xq[b * 2u + 1u])), f16(wdr[b]) * s_xd[b], a);
            }
#else
            const uint32_t row_off = r * cols;
            for (uint32_t t = local_t; t < n16; t += 256u) {
                const uint32_t t1 = t + 128u;
                const bool h1 = (t1 < n16);
                const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (t << 4));
                const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t b0 = t >> 1;
                const uint16_t wd0 = wdr[b0];
                const uint16_t wd1 = h1 ? wdr[t1 >> 1] : 0u;
                const uint4 x0 = s_xq[t];
                int32_t d0 = dot4(w0.x, x0.x);
                d0 = dot4(w0.y, x0.y, d0);
                d0 = dot4(w0.z, x0.z, d0);
                d0 = dot4(w0.w, x0.w, d0);
                a = fmaf(static_cast<float>(d0), f16(wd0) * s_xd[b0], a);
                if (h1) {
                    const uint32_t b1 = t1 >> 1;
                    const uint4 x1 = s_xq[t1];
                    int32_t d1 = dot4(w1.x, x1.x);
                    d1 = dot4(w1.y, x1.y, d1);
                    d1 = dot4(w1.z, x1.z, d1);
                    d1 = dot4(w1.w, x1.w, d1);
                    a = fmaf(static_cast<float>(d1), f16(wd1) * s_xd[b1], a);
                }
            }
#endif
            a = wave_sum(a);
        }
        if (lane == 0u) s_part[wave] = a;
        __syncthreads();
        if (tid < 2u && (r_base + tid) < rows) y[r_base + tid] = s_part[tid * 2u] + s_part[tid * 2u + 1u];
        __syncthreads();
    }
}

// 4-SGPR MUBUF Q8 GEMV: 1-WG/row small-row mode (e.g. ba 64x2048, k/v 512x2048)
__device__ __forceinline__ void mubuf_gemv_q8_1wg(uint64_t w_va, uint64_t s_va, uint64_t x_va, uint64_t xd_va,
                                                  uint64_t y_va, uint32_t rows, uint32_t cols,
                                                  uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/) {
    const uint32_t tid = fresh_tid();
    if (wg * 2u >= rows) return;
    __shared__ float s_part[4];
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(s_va);
    GPtr<float> y = as_gptr<float>(y_va);
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    for (uint32_t r = wg; r < rows; r += nwg) {
        GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
        float a = 0.0f;
#if VJ_DENSE_W4
        const uint32_t row_off = r * (cols >> 1);
        for (uint32_t b = tid; b < nb; b += kThreads) {
            const uint4 wv = mubuf_x4_nt(srd_w, row_off + (b << 4));
            const uint4 x0 = perm_x16_for_w4(mubuf_x4_glc(srd_x, b << 5));
            const uint4 x1 = perm_x16_for_w4(mubuf_x4_glc(srd_x, (b << 5) + 16u));
            const float xs = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
            a = fmaf(static_cast<float>(dot32_w4_a8(wv, x0, x1)), f16(wdr[b]) * xs, a);
        }
#else
        const uint32_t row_off = r * cols;
        for (uint32_t t = tid; t < n16; t += kThreads) {
            const uint4 wv = mubuf_x4_nt(srd_w, row_off + (t << 4));
            const uint4 xv = mubuf_x4_glc(srd_x, t << 4);
            const uint32_t b = t >> 1;
            const float xs = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
            int32_t d = dot4(wv.x, xv.x);
            d = dot4(wv.y, xv.y, d);
            d = dot4(wv.z, xv.z, d);
            d = dot4(wv.w, xv.w, d);
            a = fmaf(static_cast<float>(d), f16(wdr[b]) * xs, a);
        }
#endif
        a = wave_sum(a);
        if (lane == 0u) s_part[wave] = a;
        __syncthreads();
        if (tid == 0u) y[r] = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        __syncthreads();
    }
}

// 4-SGPR MUBUF Q8 GEMV: 8-row/WG streaming (100% contiguous 64B-aligned uint4 loads, 4x MLP, zero strided NT double-fetch!)
template <bool UseLds = false>
__device__ __forceinline__ void mubuf_gemv_q8_8r(uint64_t w_va, uint64_t s_va, uint64_t x_va, uint64_t xd_va,
                                                 uint64_t y_va, uint32_t rows, uint32_t cols,
                                                 uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/,
                                                 uint4* s_xq = nullptr, float* s_xd = nullptr,
                                                 bool reuse_lds = false, bool end_sync = true) {
    const uint32_t tid = fresh_tid();
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    if constexpr (UseLds) {
        if (!reuse_lds) {
            const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
            for (uint32_t t = tid; t < n16; t += kThreads) {
                const uint4 xv = mubuf_x4_glc(srd_x, t << 4);
#if VJ_DENSE_W4
                s_xq[t] = perm_x16_for_w4(xv);
#else
                s_xq[t] = xv;
#endif
            }
            for (uint32_t b = tid; b < nb; b += kThreads) s_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
            __syncthreads();
        }
    }
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(s_va);
    GPtr<float> y = as_gptr<float>(y_va);
    for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
        GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
        float a = 0.0f;
#if VJ_DENSE_W4
        const uint32_t row_off = r * (cols >> 1);
        for (uint32_t b = sub; b < nb; b += 32u) {
            const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 4));
            uint4 xa, xb; float xs0;
            if constexpr (UseLds) { xa = s_xq[b * 2u]; xb = s_xq[b * 2u + 1u]; xs0 = s_xd[b]; }
            else {
                xa = perm_x16_for_w4(mubuf_x4_glc(srd_x, b << 5));
                xb = perm_x16_for_w4(mubuf_x4_glc(srd_x, (b << 5) + 16u));
                xs0 = mubuf_f32_glc(make_srd(xd_va), b << 2);
            }
            a = fmaf(static_cast<float>(dot32_w4_a8(w0, xa, xb)), f16(wdr[b]) * xs0, a);
        }
#else
        const uint32_t row_off = r * cols;
        for (uint32_t t = sub; t < n16; t += 64u) {
            const uint32_t t1 = t + 32u;
            const bool h1 = (t1 < n16);
            const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (t << 4));
            const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t b0 = t >> 1, b1 = t1 >> 1;
            const uint16_t s0 = wdr[b0];
            const uint16_t s1 = h1 ? wdr[b1] : 0u;
            uint4 x0; float xs0;
            if constexpr (UseLds) { x0 = s_xq[t]; xs0 = s_xd[b0]; }
            else { x0 = mubuf_x4_glc(srd_x, t << 4); xs0 = mubuf_f32_glc(make_srd(xd_va), b0 << 2); }
            int32_t d0 = dot4(w0.x, x0.x); d0 = dot4(w0.y, x0.y, d0); d0 = dot4(w0.z, x0.z, d0); d0 = dot4(w0.w, x0.w, d0);
            a = fmaf(static_cast<float>(d0), f16(s0) * xs0, a);
            if (h1) {
                uint4 x1; float xs1;
                if constexpr (UseLds) { x1 = s_xq[t1]; xs1 = s_xd[b1]; }
                else { x1 = mubuf_x4_glc(srd_x, t1 << 4); xs1 = mubuf_f32_glc(make_srd(xd_va), b1 << 2); }
                int32_t d1 = dot4(w1.x, x1.x); d1 = dot4(w1.y, x1.y, d1); d1 = dot4(w1.z, x1.z, d1); d1 = dot4(w1.w, x1.w, d1);
                a = fmaf(static_cast<float>(d1), f16(s1) * xs1, a);
            }
        }
#endif
        a = warp32_sum(a);
        if (sub == 0u) y[r] = a;
    }
    if constexpr (UseLds) { if (end_sync) __syncthreads(); }
}

// 4-SGPR MUBUF Q8 GEMV: 8-row/WG (1 Warp32/row, 2x contiguous prefetch) + direct 16B u32x4 FP16 BAR0 peer push in epilogue!
__device__ __forceinline__ bool mubuf_gemv_q8_8r_ar(uint64_t w_va, uint64_t s_va, uint64_t x_va, uint64_t xd_va,
                                                    uint64_t y_va, uint32_t rows, uint32_t cols,
                                                    uint64_t ar_va, uint32_t epoch_ovr,
                                                    uint32_t wg, uint32_t nwg,
                                                    uint4* s_xq, float* s_xd) {
    const uint32_t tid = fresh_tid();
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    __shared__ vegajet::vmar::ArTileDesc ard;
    __shared__ float s_row8[8];
    bool direct_push = false;
    if (ar_va != 0ull) {
        if (tid < sizeof(vegajet::vmar::ArTileDesc) / 4u) {
            reinterpret_cast<uint32_t*>(&ard)[tid] = as_gptr<const uint32_t>(ar_va)[tid];
        }
    }
    {
        const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
        const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
        for (uint32_t t = tid; t < n16; t += kThreads) {
            const uint4 xv = mubuf_x4_glc(srd_x, t << 4);
#if VJ_DENSE_W4
            s_xq[t] = perm_x16_for_w4(xv);
#else
            s_xq[t] = xv;
#endif
        }
        for (uint32_t b = tid; b < nb; b += kThreads) s_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
        asm volatile("" ::: "memory");
    }
    __syncthreads();
    if (ar_va != 0ull) {
        if (tid == 0u && epoch_ovr) ard.epoch = epoch_ovr;
        __syncthreads();
        const uint32_t tiles = vegajet::vmar::ar_tiles(ard);
        const uint32_t row_stride = vegajet::vmar::ar_row_stride(ard);
        direct_push = ((ard.reserved[0] & vegajet::vmar::kArFlagFp16Wire) != 0u) &&
                      (ard.n > 1u) && (ard.n <= 4u) && (ard.rows == rows) && (tiles <= nwg) &&
                      ((ard.rows & 7u) == 0u) && ((ard.tile_rows & 7u) == 0u) && ((row_stride & 7u) == 0u);
    }
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    const uint32_t pairs_row = direct_push ? (vegajet::vmar::ar_row_stride(ard) >> 1) : 0u;
    const uint64_t bank_p = direct_push ? (static_cast<uint64_t>(ard.epoch & 1u) * ard.n * pairs_row) : 0ull;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(s_va);
    GPtr<float> y = as_gptr<float>(y_va);
    for (uint32_t r_base = wg * 8u; r_base < rows; r_base += nwg * 8u) {
        const uint32_t r = r_base + hw;
        float a = 0.0f;
        if (r < rows) {
            GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
#if VJ_DENSE_W4
            const uint32_t row_off = r * (cols >> 1);
            for (uint32_t b = sub; b < nb; b += 64u) {
                const uint32_t b1 = b + 32u;
                const bool h1 = (b1 < nb);
                const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 4));
                const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (b1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                const uint16_t s0 = wdr[b];
                const uint16_t s1 = h1 ? wdr[b1] : 0u;
                a = fmaf(static_cast<float>(dot32_w4_a8(w0, s_xq[b * 2u], s_xq[b * 2u + 1u])), f16(s0) * s_xd[b], a);
                if (h1) a = fmaf(static_cast<float>(dot32_w4_a8(w1, s_xq[b1 * 2u], s_xq[b1 * 2u + 1u])), f16(s1) * s_xd[b1], a);
            }
#else
            const uint32_t row_off = r * cols;
            for (uint32_t t = sub; t < n16; t += 64u) {
                const uint32_t t1 = t + 32u;
                const bool h1 = (t1 < n16);
                const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (t << 4));
                const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t b0 = t >> 1, b1 = t1 >> 1;
                const uint16_t s0 = wdr[b0];
                const uint16_t s1 = h1 ? wdr[b1] : 0u;
                const uint4 x0 = s_xq[t];
                int32_t d0 = dot4(w0.x, x0.x); d0 = dot4(w0.y, x0.y, d0); d0 = dot4(w0.z, x0.z, d0); d0 = dot4(w0.w, x0.w, d0);
                a = fmaf(static_cast<float>(d0), f16(s0) * s_xd[b0], a);
                if (h1) {
                    const uint4 x1 = s_xq[t1];
                    int32_t d1 = dot4(w1.x, x1.x); d1 = dot4(w1.y, x1.y, d1); d1 = dot4(w1.z, x1.z, d1); d1 = dot4(w1.w, x1.w, d1);
                    a = fmaf(static_cast<float>(d1), f16(s1) * s_xd[b1], a);
                }
            }
#endif
            a = warp32_sum(a);
            if (sub == 0u) {
                y[r] = a;
                s_row8[hw] = a;
            }
        }
        if (direct_push) {
            __syncthreads();
            if (tid == 0u) {
                const __half2 h0 = __float22half2_rn(make_float2(s_row8[0], s_row8[1]));
                const __half2 h1 = __float22half2_rn(make_float2(s_row8[2], s_row8[3]));
                const __half2 h2 = __float22half2_rn(make_float2(s_row8[4], s_row8[5]));
                const __half2 h3 = __float22half2_rn(make_float2(s_row8[6], s_row8[7]));
                const u32x4 pv = {
                    *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)
                };
                const uint32_t q_off = r_base >> 3;
                for (uint32_t c = 0u; c < ard.n; ++c) {
                    if (c == ard.me) continue;
                    GPtr<uint32_t> dst = as_gptr<uint32_t>(ard.peer_rx[c]) + bank_p + static_cast<uint64_t>(ard.me) * pairs_row;
                    __builtin_nontemporal_store(pv, reinterpret_cast<GPtr<u32x4>>(dst) + q_off);
                }
            }
            __syncthreads();
        }
    }
    return direct_push;
}

// 240-WG HC norm + Q8 using precomputed sum-of-squares ss_va[0..hc-1] (ALL 240 WGs active: 1 block-32/WG!).
// When ss_va == 0 (L0 or TP=1), computes ss[0..hc-1] into hc.li[0..hc-1] first (optional HcPost if mo_va != 0) + 1 bar_glc.
__device__ __forceinline__ bool hc_norm_q8_240wg(uint64_t hc_va, uint64_t mo_va, uint64_t prev_inj_va, uint64_t ss_va,
                                                 const HcSiteDesc& hc, float eps,
                                                 uint64_t bar_base, uint32_t bar_slot, uint32_t sense,
                                                 uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/, uint32_t* status) {
    const uint32_t tid = fresh_tid();
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t d = hc.d, nb = d >> 5;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t tot_blk = hc.hc * nb;
    uint32_t ss_tiles = (d + 255u) >> 8;  // matches ArTileDesc tile_rows=256 (8 tiles for d=2048)
    if (ss_va == 0ull) {
        ss_tiles = 1u;
        __shared__ float s_sum[4];
        const __amdgpu_buffer_rsrc_t srd_hc0 = make_srd(hc_va);
        const __amdgpu_buffer_rsrc_t srd_mo0 = make_srd(mo_va ? mo_va : hc_va);
        GPtr<float> hc_buf = as_gptr<float>(hc_va);
        GPtr<const float> inj = prev_inj_va ? as_gptr<const float>(prev_inj_va) : nullptr;
        for (uint32_t s = wg; s < hc.hc; s += nwg) {
            const float pw = (mo_va && inj)
                ? (2.0f / (1.0f + __expf(-ld_f32_glc_pipe(&inj[s]) * (1.0f / static_cast<float>(hc.hc)))))
                : ((mo_va && hc.hc == 1u) ? 1.0f : 0.0f);
            const uint32_t s_off = s * d;
            float ss = 0.0f;
            for (uint32_t c = tid; c < d; c += kThreads) {
                float x = mubuf_f32_glc(srd_hc0, (s_off + c) << 2);
                if (mo_va) {
                    x = fmaf(mubuf_f32_glc(srd_mo0, c << 2), pw, x);
                    hc_buf[s_off + c] = x;
                }
                ss = fmaf(x, x, ss);
            }
            ss = wave_sum(ss);
            if (lane == 0u) s_sum[wave] = ss;
            __syncthreads();
            if (tid == 0u) as_gptr<float>(hc.li)[s] = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
            __syncthreads();
        }
        if (!bar_glc(bar_base, bar_slot, nwg, sense + 8u, status)) return false;
        ss_va = hc.li;
    }
    if (hc.hc == 0u || hc.hc > 8u) { if (tid == 0u && status) atomicOr(status, 1u); return false; }
    __shared__ float s_inv[8];
    if (tid < hc.hc && tid < 8u) {
        GPtr<const float> sp = as_gptr<const float>(ss_va);
        float ss = 0.0f;
        if (ss_tiles > 1u) {
            for (uint32_t t = 0u; t < ss_tiles; ++t) ss += ld_f32_glc_pipe(&sp[tid * ss_tiles + t]);
        } else {
            ss = ld_f32_glc_pipe(&sp[tid]);
        }
        s_inv[tid] = rsqrtf(ss / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const __amdgpu_buffer_rsrc_t srd_hc = make_srd(hc_va);
    GPtr<const float> nw = as_gptr<const float>(hc.norm_w);
    GPtr<float> xn = as_gptr<float>(hc.xn);
    GPtr<int8_t> xq = as_gptr<int8_t>(hc.xq);
    GPtr<float> xd = as_gptr<float>(hc.xd);
    // 8-warp parallel block-32 norm + Q8 across all 256 threads/WG (eliminates 7/8-warp idle stall!)
    for (uint32_t gblk = wg * 8u + hw; gblk < tot_blk; gblk += nwg * 8u) {
        const uint32_t s = gblk / nb;
        const uint32_t b = gblk % nb;
        const uint32_t c = b * 32u + sub;
        const uint32_t idx = s * d + c;
        const float xv = mubuf_f32_glc(srd_hc, idx << 2);
        const float v = xv * s_inv[s] * nw[idx];
        xn[idx] = v;
        quant_q8_32_g(gblk, idx, hc.hc * d, v, xq, xd, sub);
    }
    return true;
}

// 240-WG Fused HC pre-mix stage C (8 channels/WG, 8 threads/stream = 128B bursts, 2x prefetch, 100% 256-thread occupancy!)
__device__ __forceinline__ void hc_up_reduce_f32_240wg(const HcSiteDesc& hc, uint64_t out_f32_va,
                                                       uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/) {
    const uint32_t tid = fresh_tid();
    __shared__ alignas(16) int8_t s_lq[512];
    __shared__ float s_ls[16];
    const uint32_t K = hc.hc_rank, nb_k = K >> 5, n16_k = K >> 4;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const __amdgpu_buffer_rsrc_t srd_li = make_srd(hc.li);
    for (uint32_t b = hw; b < nb_k; b += 8u) {
        const uint32_t c = b * 32u + sub;
        const float v = (c < K) ? vmm::hc_act_scale(mubuf_f32_glc(srd_li, c << 2), hc.hc) : 0.0f;
        quant_q8_32(b, c, K, v, s_lq, s_ls, sub);
    }
    __syncthreads();
#if VJ_DENSE_W4
    {
        uint4* s_lq4 = reinterpret_cast<uint4*>(s_lq);
        for (uint32_t i = tid; i < n16_k; i += kThreads) s_lq4[i] = perm_x16_for_w4(s_lq4[i]);
        __syncthreads();
    }
#endif

    const uint32_t d = hc.d;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(hc.up_w);
    const __amdgpu_buffer_rsrc_t srd_xn = make_srd(hc.xn);
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(hc.up_s);
    GPtr<float> of32 = as_gptr<float>(out_f32_va);
    const uint32_t s = sub >> 3, t8 = sub & 7u;
    const float inv_hc = 1.0f / static_cast<float>(hc.hc);
    for (uint32_t ch = wg * 8u + hw; ch < d; ch += nwg * 8u) {
        const uint32_t row = s * d + ch;
        float a = 0.0f;
        if (s < hc.hc) {
            GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(row) * nb_k;
#if VJ_DENSE_W4
            const uint32_t roff = row * (K >> 1);
            const uint4* s_lq4 = reinterpret_cast<const uint4*>(s_lq);
            for (uint32_t b = t8; b < nb_k; b += 8u) {
                const uint4 w0 = mubuf_x4_nt(srd_w, roff + (b << 4));
                a = fmaf(static_cast<float>(dot32_w4_a8(w0, s_lq4[b * 2u], s_lq4[b * 2u + 1u])), f16(wdr[b]) * s_ls[b], a);
            }
#else
            const uint32_t roff = row * K;
            for (uint32_t t = t8; t < n16_k; t += 16u) {
                const uint32_t t1 = t + 8u;
                const bool h1 = (t1 < n16_k);
                const uint4 w0 = mubuf_x4_nt(srd_w, roff + (t << 4));
                const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, roff + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t b0 = t >> 1, b1 = t1 >> 1;
                const uint16_t s0 = wdr[b0];
                const uint16_t s1 = h1 ? wdr[b1] : 0u;
                const uint4 x0 = *reinterpret_cast<const uint4*>(s_lq + (t << 4));
                int32_t d0 = dot4(w0.x, x0.x); d0 = dot4(w0.y, x0.y, d0); d0 = dot4(w0.z, x0.z, d0); d0 = dot4(w0.w, x0.w, d0);
                a = fmaf(static_cast<float>(d0), f16(s0) * s_ls[b0], a);
                if (h1) {
                    const uint4 x1 = *reinterpret_cast<const uint4*>(s_lq + (t1 << 4));
                    int32_t d1 = dot4(w1.x, x1.x); d1 = dot4(w1.y, x1.y, d1); d1 = dot4(w1.z, x1.z, d1); d1 = dot4(w1.w, x1.w, d1);
                    a = fmaf(static_cast<float>(d1), f16(s1) * s_ls[b1], a);
                }
            }
#endif
        }
        a += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0xB1, 0xF, 0xF, true));
        a += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0x4E, 0xF, 0xF, true));
        a += swz32<0x101F>(a);
        float g = (t8 == 0u && s < hc.hc) ? (mubuf_f32_glc(srd_xn, row << 2) / (1.0f + __expf(-a))) : 0.0f;
        g += swz32<0x201F>(g);
        g += swz32<0x401F>(g);
        if (sub == 0u) of32[ch] = g * inv_hc;
    }
}

// Fused HC pre-mix stage C: quantize silu(li/hc) into LDS + hc_up GEMV + HcReduce + Q8 (+ optional F32 & Sub4)!
// Eliminates HcActScale, g[hc*d] HBM2 buffer, HcReduce, and QuantizeF32(Sub4) — 4 ops -> 1 pass!
__device__ __forceinline__ void hc_up_reduce_q8(const HcSiteDesc& hc,
                                                uint64_t out_f32_va, uint64_t out_q8_va, uint64_t out_sc_va,
                                                uint64_t out_s4q_va, uint64_t out_s4s_va,
                                                uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/) {
    const uint32_t tid = fresh_tid();
    __shared__ alignas(16) int8_t s_lq[512];
    __shared__ float s_ls[16];
    __shared__ float s_v[32];  // 32 channels reduced per WG -> quantize 1 block-32 directly!
    const uint32_t K = hc.hc_rank, nb_k = K >> 5, n16_k = K >> 4;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    // 1. Quantize silu(li[0..K-1] / hc) into LDS once per WG (L2-cached glc=1, slc=0!)
    const __amdgpu_buffer_rsrc_t srd_li = make_srd(hc.li);
    for (uint32_t b = hw; b < nb_k; b += 8u) {
        const uint32_t c = b * 32u + sub;
        const float v = (c < K) ? vmm::hc_act_scale(mubuf_f32_glc(srd_li, c << 2), hc.hc) : 0.0f;
        quant_q8_32(b, c, K, v, s_lq, s_ls, sub);
    }
    __syncthreads();
#if VJ_DENSE_W4
    {
        uint4* s_lq4 = reinterpret_cast<uint4*>(s_lq);
        for (uint32_t i = tid; i < n16_k; i += kThreads) s_lq4[i] = perm_x16_for_w4(s_lq4[i]);
        __syncthreads();
    }
#endif

    // 2. Each WG processes 32 output channels (1 block-32!) at a time:
    //    4 Wave64s x 4 streams/wave (16 lanes/stream) -> wave64-register reduction across all 4 streams (ZERO inner __syncthreads()!)
    const uint32_t d = hc.d, nb_d = d >> 5;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(hc.up_w);
    const __amdgpu_buffer_rsrc_t srd_xn = make_srd(hc.xn);
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(hc.up_s);
    GPtr<float> of32 = out_f32_va ? as_gptr<float>(out_f32_va) : nullptr;
    GPtr<int8_t> oq8 = as_gptr<int8_t>(out_q8_va);
    GPtr<float> osc = as_gptr<float>(out_sc_va);
    auto* os4q = out_s4q_va ? reinterpret_cast<uint8_t*>(out_s4q_va) : nullptr;
    auto* os4s = out_s4s_va ? reinterpret_cast<float*>(out_s4s_va) : nullptr;

    const uint32_t sub16 = tid & 15u, row_in_wg = tid >> 4;  // 16 rows in parallel (4 channels x 4 streams)
    const float inv_hc = 1.0f / static_cast<float>(hc.hc);
    for (uint32_t blk = wg; blk < nb_d; blk += nwg) {
        // 32 channels split into 8 mini-batches of 4 channels
        #pragma nounroll
        for (uint32_t mb = 0u; mb < 8u; ++mb) {
            const uint32_t ch = blk * 32u + mb * 4u + (row_in_wg >> 2);
            const uint32_t s = row_in_wg & 3u;
            const uint32_t row = s * d + ch;
            float a = 0.0f;
            if (s < hc.hc && ch < d) {
#if VJ_DENSE_W4
                const uint4* s_lq4 = reinterpret_cast<const uint4*>(s_lq);
                for (uint32_t bk = sub16; bk < nb_k; bk += 16u) {
                    const uint4 wv = mubuf_x4_nt(srd_w, row * (K >> 1) + (bk << 4));
                    a = fmaf(static_cast<float>(dot32_w4_a8(wv, s_lq4[bk * 2u], s_lq4[bk * 2u + 1u])),
                             f16(wd[static_cast<uint64_t>(row) * nb_k + bk]) * s_ls[bk], a);
                }
#else
                for (uint32_t t = sub16; t < n16_k; t += 16u) {
                    const uint4 wv = mubuf_x4_nt(srd_w, row * K + (t << 4));
                    const uint4 xv = *reinterpret_cast<const uint4*>(s_lq + (t << 4));
                    const uint32_t bk = t >> 1;
                    int32_t dp = dot4(wv.x, xv.x);
                    dp = dot4(wv.y, xv.y, dp);
                    dp = dot4(wv.z, xv.z, dp);
                    dp = dot4(wv.w, xv.w, dp);
                    a = fmaf(static_cast<float>(dp), f16(wd[static_cast<uint64_t>(row) * nb_k + bk]) * s_ls[bk], a);
                }
#endif
            }
            a += __shfl_xor(a, 8, 16);
            a += __shfl_xor(a, 4, 16);
            a += __shfl_xor(a, 2, 16);
            a += __shfl_xor(a, 1, 16);
            // Wave64 register butterfly across all 4 streams (lanes 0,16,32,48) -> ZERO __syncthreads() in mb loop!
            float g = (sub16 == 0u && s < hc.hc && ch < d) ? (mubuf_f32_glc(srd_xn, row << 2) / (1.0f + __expf(-a))) : 0.0f;
            g += __shfl_xor(g, 16, 64);
            g += __shfl_xor(g, 32, 64);
            if ((tid & 63u) == 0u) s_v[mb * 4u + (tid >> 6)] = g * inv_hc;
        }
        __syncthreads();
        // First 32 threads quantize the 32 channels in registers -> Q8 + optional F32 + optional Sub4!
        if (tid < 32u) {
            const uint32_t col = blk * 32u + tid;
            const float v = s_v[tid];
            if (of32 && col < d) of32[col] = v;
            quant_q8_32_g(blk, col, d, v, oq8, osc, tid);
            if (os4q && os4s) quant_sub4_32(blk, col, d, v, os4q, os4s, tid);
        }
        __syncthreads();
    }
}

// Single-flag BAR0 P2P AllReduce (direct-pushed FP16 in GEMV epilogue -> 0 pre-AR bar_glc, 0 partial push re-read!) + register-fused float4 HcPost+ss!
static __device__ __forceinline__ bool ar_tile_hcpost_ss_leaf(
    uint64_t ar_va, uint32_t epoch_ovr, uint64_t hc_va, uint64_t inj_va, uint64_t ss_out_va,
    uint32_t hc_n, uint32_t cols, uint64_t bar_base, uint32_t bar_slot,
    uint32_t wg, uint32_t nwg, uint32_t* status, bool /*already_pushed*/ = true) {
    const uint32_t tid = fresh_tid();
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    __shared__ vegajet::vmar::ArTileDesc d;
    __shared__ float s_pw[8];
    __shared__ float s_wsum[4];
    __shared__ uint32_t s_ok;
    if (tid < sizeof(vegajet::vmar::ArTileDesc) / 4u) {
        reinterpret_cast<uint32_t*>(&d)[tid] = as_gptr<const uint32_t>(ar_va)[tid];
    }
    if (hc_n > 1u && inj_va && tid < hc_n && tid < 8u) {
        GPtr<const float> inj_p = as_gptr<const float>(inj_va);
        s_pw[tid] = 2.0f / (1.0f + __expf(-ld_f32_glc_pipe(&inj_p[tid]) * (1.0f / static_cast<float>(hc_n))));
    }
    __syncthreads();
    if (tid == 0u && epoch_ovr) d.epoch = epoch_ovr;
    __syncthreads();
    const uint32_t tiles = vegajet::vmar::ar_tiles(d);
    const uint32_t row_stride = vegajet::vmar::ar_row_stride(d);
    const bool fast_fp16 = ((d.reserved[0] & vegajet::vmar::kArFlagFp16Wire) != 0u) &&
                           (d.n > 1u) && (d.n <= 4u) && (d.rows == cols) && (tiles <= nwg) &&
                           ((d.rows & 7u) == 0u) && ((d.tile_rows & 7u) == 0u) && ((row_stride & 7u) == 0u);
    if (fast_fp16) {
        const uint32_t t = wg;
        const uint32_t r0 = t * d.tile_rows;
        const uint32_t r1 = (r0 + d.tile_rows < d.rows) ? (r0 + d.tile_rows) : d.rows;
        const uint32_t pairs_row = row_stride >> 1;
        const uint64_t bank_p = static_cast<uint64_t>(d.epoch & 1u) * d.n * pairs_row;
        const __amdgpu_buffer_rsrc_t srd_part = make_srd(d.partial);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __threadfence_system();
        __syncthreads();
        // 1. Single arrival counter across all nwg WGs -> 1 UC PCIe flag/remote peer + 1 L2 local_done flag!
        GPtr<uint32_t> arr_p = as_gptr<uint32_t>(bar_base + (bar_slot == 0u ? 128ull : 0ull) + 32ull);
        if (tid == 0u) {
            const uint32_t arr = __atomic_fetch_add(arr_p, 1u, __ATOMIC_RELAXED) + 1u;
            if (arr == nwg) {
                __atomic_store_n(arr_p, 0u, __ATOMIC_RELAXED);
                __threadfence_system();
                const uint64_t foff = static_cast<uint64_t>(d.me) * vegajet::vmar::kPeerFlagU32Stride;
                for (uint32_t c = 0u; c < d.n; ++c) {
                    if (c == d.me) continue;
                    __atomic_store_n(as_gptr<uint32_t>(d.peer_flag[c]) + foff, d.epoch, __ATOMIC_RELEASE);
                }
                st_u32_glc(arr_p + 1u, d.epoch);
            }
        }
        if (wg >= tiles) return true;
        if (tid == 0u) {
            // 2. Spin on local_done + remote peers' single flag (c != d.me)!
            constexpr uint64_t kTimeoutTicks = 200000000ULL;
            const uint64_t t0 = vegajet::vmar::ar_clock();
            uint32_t ok = 1u;
            while (static_cast<int32_t>(ld_u32_glc(arr_p + 1u) - d.epoch) < 0) {
                if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks) { ok = 0u; break; }
                __builtin_amdgcn_s_sleep(1);
            }
            for (uint32_t c = 0u; c < d.n && ok; ++c) {
                if (c == d.me) continue;
                GPtr<const uint32_t> fp = as_gptr<const uint32_t>(d.flag) + static_cast<uint64_t>(c) * vegajet::vmar::kPeerFlagU32Stride;
                while (static_cast<int32_t>(ld_u32_glc(fp) - d.epoch) < 0) {
                    if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks) { ok = 0u; break; }
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            s_ok = ok;
        }
        __syncthreads();
        if (!s_ok) { if (tid == 0u && status) atomicOr(status, 2u); return false; }
        // 4. Register-fused Reduce (canonical rank order 0..n-1) + float4 HcPost + wave64 ss (ZERO d.out HBM2 round-trip!)
        const uint32_t n4 = (r1 - r0) >> 2;
        if (tid < 64u && tid < n4) {
            const uint32_t r = r0 + (tid << 2);
            const uint32_t p2 = r >> 2;
            const float4 lp_raw = mubuf_f32x4_glc(srd_part, r << 2);
            const float2 l01 = __half22float2(__float22half2_rn(make_float2(lp_raw.x, lp_raw.y)));
            const float2 l23 = __half22float2(__float22half2_rn(make_float2(lp_raw.z, lp_raw.w)));
            GPtr<const uint2> rx2 = reinterpret_cast<GPtr<const uint2>>(as_gptr<const uint32_t>(d.rx) + bank_p);
            const uint64_t p2_stride = pairs_row >> 1;
            float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (d.n == 3u) {
                const uint32_t rA = (d.me == 0u) ? 1u : 0u;
                const uint32_t rB = (d.me == 2u) ? 1u : 2u;
                uint2 wA, wB;
                asm volatile(
                    "global_load_dwordx2 %0, %2, off glc slc\n\t"
                    "global_load_dwordx2 %1, %3, off glc slc\n\t"
                    "s_waitcnt vmcnt(0)\n"
                    : "=&v"(wA), "=&v"(wB)
                    : "v"(rx2 + static_cast<uint64_t>(rA) * p2_stride + p2),
                      "v"(rx2 + static_cast<uint64_t>(rB) * p2_stride + p2)
                    : "memory");
                const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&wA.x));
                const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&wA.y));
                const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&wB.x));
                const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&wB.y));
                const float2 c0_01 = (d.me == 0u) ? l01 : a01;
                const float2 c0_23 = (d.me == 0u) ? l23 : a23;
                const float2 c1_01 = (d.me == 1u) ? l01 : ((d.me == 0u) ? a01 : b01);
                const float2 c1_23 = (d.me == 1u) ? l23 : ((d.me == 0u) ? a23 : b23);
                const float2 c2_01 = (d.me == 2u) ? l01 : b01;
                const float2 c2_23 = (d.me == 2u) ? l23 : b23;
                mv.x = (c0_01.x + c1_01.x) + c2_01.x;
                mv.y = (c0_01.y + c1_01.y) + c2_01.y;
                mv.z = (c0_23.x + c1_23.x) + c2_23.x;
                mv.w = (c0_23.y + c1_23.y) + c2_23.y;
            } else {
                for (uint32_t c = 0u; c < d.n; ++c) {
                    float2 f01, f23;
                    if (c == d.me) {
                        f01 = l01; f23 = l23;
                    } else {
                        uint2 wc;
                        asm volatile("global_load_dwordx2 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)\n"
                                     : "=&v"(wc) : "v"(rx2 + static_cast<uint64_t>(c) * p2_stride + p2) : "memory");
                        f01 = __half22float2(*reinterpret_cast<const __half2*>(&wc.x));
                        f23 = __half22float2(*reinterpret_cast<const __half2*>(&wc.y));
                    }
                    mv.x += f01.x; mv.y += f01.y; mv.z += f23.x; mv.w += f23.y;
                }
            }
            const __amdgpu_buffer_rsrc_t srd_hc = make_srd(hc_va);
            GPtr<float4> hc4 = as_gptr<float4>(hc_va);
            for (uint32_t s = 0u; s < hc_n; ++s) {
                const float pw = (hc_n > 1u) ? s_pw[s] : 1.0f;
                const uint32_t idx = s * cols + r;
                float4 hv = mubuf_f32x4_glc(srd_hc, idx << 2);
                hv.x = fmaf(mv.x, pw, hv.x);
                hv.y = fmaf(mv.y, pw, hv.y);
                hv.z = fmaf(mv.z, pw, hv.z);
                hv.w = fmaf(mv.w, pw, hv.w);
                hc4[idx >> 2] = hv;
                if (ss_out_va != 0ull && s < 4u) {
                    const float ss = wave_sum(fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, hv.w * hv.w))));
                    if (tid == 0u) as_gptr<float>(ss_out_va)[s * tiles + t] = ss;
                }
            }
        }
        return true;
    }
    if (wg >= tiles) return true;
    // Generic F32 fallback (only when FP16 wire fast path is disabled)
    asm volatile("buffer_wbinvl1" ::: "memory");
    const uint64_t bank_f = static_cast<uint64_t>(d.epoch & 1u) * d.n * row_stride;
    for (uint32_t t = wg; t < tiles; t += nwg) {
        const uint32_t r0 = t * d.tile_rows;
        const uint32_t r1 = (r0 + d.tile_rows < d.rows) ? (r0 + d.tile_rows) : d.rows;
        for (uint32_t c = 0u; c < d.n; ++c) {
            GPtr<float> dst = as_gptr<float>(d.peer_rx[c]) + bank_f + static_cast<uint64_t>(d.me) * row_stride;
            for (uint32_t r = r0 + tid; r < r1; r += kThreads) dst[r] = as_gptr<const float>(d.partial)[r];
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0u) vegajet::vmar::ar_post_flags(d, t);
    }
    GPtr<float> hc = as_gptr<float>(hc_va);
    for (uint32_t t = wg; t < tiles; t += nwg) {
        if (tid == 0u) s_ok = vegajet::vmar::ar_wait_tile(d, t) ? 1u : 0u;
        __syncthreads();
        if (!s_ok) { if (tid == 0u && status) atomicOr(status, 2u); return false; }
        asm volatile("buffer_wbinvl1" ::: "memory");
        const uint32_t r0 = t * d.tile_rows;
        const uint32_t r1 = (r0 + d.tile_rows < d.rows) ? (r0 + d.tile_rows) : d.rows;
        GPtr<const float> rx_f = as_gptr<const float>(d.rx) + bank_f;
        for (uint32_t r = r0 + tid; r < r1; r += kThreads) {
            float acc = 0.0f;
            for (uint32_t c = 0u; c < d.n; ++c) acc += rx_f[static_cast<uint64_t>(c) * row_stride + r];
            as_gptr<float>(d.out)[r] = acc;
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        GPtr<const float> mo = as_gptr<const float>(d.out);
        for (uint32_t s = 0u; s < hc_n; ++s) {
            const float pw = (hc_n > 1u) ? s_pw[s] : 1.0f;
            float ss = 0.0f;
            for (uint32_t r = r0 + tid; r < r1; r += kThreads) {
                const float x = fmaf(ld_f32_glc_pipe(&mo[r]), pw, ld_f32_glc_pipe(&hc[s * cols + r]));
                hc[s * cols + r] = x;
                ss = fmaf(x, x, ss);
            }
            if (ss_out_va != 0ull && s < 4u) {
                const float ws = wave_sum(ss);
                if (lane == 0u) s_wsum[wave] = ws;
                __syncthreads();
                if (tid == 0u) as_gptr<float>(ss_out_va)[s * tiles + t] = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
                __syncthreads();
            }
        }
    }
    return true;
}

static __device__ __forceinline__ bool ar_tile_hcpost_ss(
    uint64_t ar_va, uint32_t epoch_ovr, uint64_t hc_va, uint64_t inj_va, uint64_t ss_out_va,
    uint32_t hc_n, uint32_t cols, uint64_t bar_base, uint32_t bar_slot, uint32_t sense,
    uint32_t wg, uint32_t nwg, uint32_t* status, bool do_bar, bool already_pushed = false) {
    if (!ar_tile_hcpost_ss_leaf(ar_va, epoch_ovr, hc_va, inj_va, ss_out_va, hc_n, cols, bar_base, bar_slot, wg, nwg, status, already_pushed))
        return false;
    return do_bar ? bar_glc(bar_base, bar_slot, nwg, sense, status) : true;
}

__device__ __forceinline__ bool ar_tile_straight_sync(uint64_t ar_va, uint32_t epoch_ovr, uint64_t bar_base,
                                                      uint32_t bar_slot, uint32_t sense,
                                                      uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/, uint32_t* status,
                                                      bool /*wake_all*/ = true) {
    const uint32_t tid = fresh_tid();
    __shared__ vegajet::vmar::ArTileDesc d;
    if (tid < sizeof(vegajet::vmar::ArTileDesc) / 4u) {
        reinterpret_cast<uint32_t*>(&d)[tid] = as_gptr<const uint32_t>(ar_va)[tid];
    }
    __syncthreads();
    if (tid == 0u && epoch_ovr) d.epoch = epoch_ovr;
    __syncthreads();
    const uint32_t tiles = vegajet::vmar::ar_tiles(d);
    if (wg < tiles) {
        asm volatile("buffer_wbinvl1" ::: "memory");  // coherent read of d.partial written before bar_glc
        for (uint32_t t = wg; t < tiles; t += nwg) {
            vegajet::vmar::ar_push_tile(d, t, tid, kThreads);
            __syncthreads();
            if (tid == 0u) vegajet::vmar::ar_post_flags(d, t);
        }
        __shared__ uint32_t ar_ok;
        for (uint32_t t = wg; t < tiles; t += nwg) {
            if (tid == 0u) ar_ok = vegajet::vmar::ar_wait_tile(d, t) ? 1u : 0u;
            __syncthreads();
            if (!ar_ok) { if (tid == 0u && status) atomicOr(status, 2u); return false; }
            asm volatile("buffer_wbinvl1" ::: "memory");
            vegajet::vmar::ar_reduce_tile(d, t, tid, kThreads);
            __syncthreads();
        }
    }
    return bar_glc(bar_base, bar_slot, nwg, sense, status);
}

}  // namespace

#ifdef VJ_VM_LEAN
#define VJ_PROF_STAMP(pva_ptr, idx, wg, tid) do { const void* _p = (pva_ptr); asm volatile("" : "+s"(_p) :: "memory"); } while (0)
#define VJ_PROF_ENABLED 0
#else
static __device__ __attribute__((noinline)) void prof_stamp(const uint64_t* pva_ptr, uint32_t idx, uint32_t wg, uint32_t tid) {
    if (__builtin_expect(wg == 0u && tid == 0u, 0)) {
        const uint64_t pva = *reinterpret_cast<const volatile uint64_t*>(pva_ptr);
        if (pva) as_gptr<uint64_t>(pva)[idx] = __builtin_amdgcn_s_memrealtime();
    }
}
#define VJ_PROF_STAMP(pva_ptr, idx, wg, tid) prof_stamp((pva_ptr), (idx), (wg), (tid))
#define VJ_PROF_ENABLED 1
#endif
// ====================================================================================================
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_ple_straight(const GdnStraightDesc* __restrict__ d, uint32_t /*pos_in*/, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = (sense_in & 3u) + 1u;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    asm volatile("buffer_wbinvl1" ::: "memory");
    const uint32_t nb_p = d->pe_dim >> 5;
    const auto* pe = reinterpret_cast<const float*>(d->pe_in);
    auto* pq = reinterpret_cast<int8_t*>(d->pe_q);
    auto* ps = reinterpret_cast<float*>(d->pe_s);
    for (uint32_t b = wg * 8u + hw; b < nb_p; b += nwg * 8u) {
        const uint32_t c = b * 32u + sub;
        quant_q8_32(b, c, d->pe_dim, (c < d->pe_dim) ? pe[c] : 0.0f, pq, ps, sub);
    }
    if (!bar_glc(d->bar_base, 0u, nwg, sense, status)) return;
    const uint32_t hcd = d->hc_attn.hc * d->hc_attn.d;
    mubuf_gemv_q8_8r(d->ple_kw, d->ple_ks, d->pe_q, d->pe_s, d->ple_pk, hcd, d->pe_dim, wg, nwg, tid);
    mubuf_gemv_q8_8r(d->ple_vw, d->ple_vs, d->pe_q, d->pe_s, d->ple_pv, d->hc_attn.d, d->pe_dim, wg, nwg, tid);
    if (!bar_glc(d->bar_base, 1u, nwg, sense, status)) return;
    __shared__ float s_red[16];
    const uint32_t hc = d->hc_attn.hc, dm = d->hc_attn.d;
    for (uint32_t s = wg; s < hc; s += nwg) {
        float kk = 0.0f, qq = 0.0f, qk = 0.0f;
        for (uint32_t i = tid; i < dm; i += kThreads) {
            const float kv = ld_f32_glc(reinterpret_cast<const float*>(d->ple_pk) + s * dm + i);
            const float qv = reinterpret_cast<const float*>(d->hc_buf)[s * dm + i];
            kk = fmaf(kv, kv, kk); qq = fmaf(qv, qv, qq);
            qk = fmaf(kv * reinterpret_cast<const float*>(d->ple_nw)[s * dm + i],
                      qv * reinterpret_cast<const float*>(d->ple_nw)[(hc + s) * dm + i], qk);
        }
        kk = wave_sum(kk); qq = wave_sum(qq); qk = wave_sum(qk);
        if (lane == 0u) { s_red[wave] = kk; s_red[4u + wave] = qq; s_red[8u + wave] = qk; }
        __syncthreads();
        const float ik = vmm::rms_inv(s_red[0] + s_red[1] + s_red[2] + s_red[3], dm, d->eps);
        const float iq = vmm::rms_inv(s_red[4] + s_red[5] + s_red[6] + s_red[7], dm, d->eps);
        const float gate = vmm::ple_gate((s_red[8] + s_red[9] + s_red[10] + s_red[11]) * ik * iq, dm);
        __syncthreads();
        float ss = 0.0f;
        for (uint32_t i = tid; i < dm; i += kThreads) {
            const float gv = ld_f32_glc(reinterpret_cast<const float*>(d->ple_pv) + i) * gate;
            reinterpret_cast<float*>(d->ple_pg)[s * dm + i] = gv;
            ss = fmaf(gv, gv, ss);
        }
        ss = wave_sum(ss);
        if (lane == 0u) s_red[12u + wave] = ss;
        __syncthreads();
        const float inv_c = vmm::rms_inv(s_red[12] + s_red[13] + s_red[14] + s_red[15], dm, d->eps);
        for (uint32_t i = tid; i < dm; i += kThreads) {
            const float gv = reinterpret_cast<float*>(d->ple_pg)[s * dm + i];
            reinterpret_cast<float*>(d->ple_pn)[s * dm + i] = gv * inv_c * reinterpret_cast<const float*>(d->ple_cnw)[s * dm + i];
        }
        __syncthreads();
    }
    if (!bar_glc(d->bar_base, 0u, nwg, sense + 4u, status)) return;
    const uint32_t K = d->ple_k, dil = d->ple_dil ? d->ple_dil : 1u, H = (K - 1u) * dil;
    for (uint32_t c = wg * kThreads + tid; c < hcd; c += nwg * kThreads) {
        const float v = ld_f32_glc(reinterpret_cast<const float*>(d->ple_pn) + c);
        const float* wc = reinterpret_cast<const float*>(d->ple_cw) + static_cast<uint64_t>(c) * K;
        float* hh = reinterpret_cast<float*>(d->ple_hist) + static_cast<uint64_t>(c) * H;
        float acc = v * wc[K - 1u];
        for (uint32_t k = 0u; k + 1u < K; ++k) acc = fmaf(hh[k * dil], wc[k], acc);
        for (uint32_t h = 0u; h + 1u < H; ++h) hh[h] = hh[h + 1u];
        if (H > 0u) hh[H - 1u] = v;
        reinterpret_cast<float*>(d->hc_buf)[c] +=
            ld_f32_glc(reinterpret_cast<const float*>(d->ple_pg) + c) + acc / (1.0f + __expf(-acc));
    }
}

// ====================================================================================================
// 1. STRAIGHT-LINE GDN PERSISTENT SUPER-KERNEL (0 bytecode loop, 0 mid-block L1D wipes)
// ====================================================================================================
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gdn_straight(const GdnStraightDesc* __restrict__ d, uint32_t /*pos_in*/, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = (sense_in & 3u) + 1u;
    const uint32_t tok_ep = sense_in >> 2;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    __shared__ uint4 s_gemv_xq[512];
    __shared__ float s_gemv_xd[256];
    VJ_PROF_STAMP(&d->prof_va, 0u, wg, tid);
    asm volatile("buffer_wbinvl1" ::: "memory");  // 1x launch-entry L1D flush only!

    // Stage 1 (stage=0: hc_attn_pre) -> GDN -> Stage 3 (stage=1: 240-WG hc_ffn_norm + hc_ffn_down + hc_ffn_up)
    #pragma nounroll
    for (uint32_t stage = 0u; stage < 2u; ++stage) {
        const HcSiteDesc& hc = (stage == 0u) ? d->hc_attn : d->hc_ffn;
        const uint64_t ss_mid = (d->ar_desc && d->hc_ffn.li) ? d->hc_ffn.li : 0ull;
        const uint64_t ss_va = (stage == 0u) ? d->hc_ss_va : ss_mid;
        const uint64_t mo_va = (stage == 0u || d->ar_desc != 0ull) ? 0ull : d->mo;
        const uint64_t inj_va = (stage == 0u) ? 0ull : (d->hc_attn.li + static_cast<uint64_t>(d->hc_attn.hc_rank) * 4ull);
        const uint32_t s_cur = (stage == 0u) ? (sense + 8u) : (sense + 28u);
        if (!hc_norm_q8_240wg(d->hc_buf, mo_va, inj_va, ss_va, hc, d->eps,
                              d->bar_base, 0u, s_cur, wg, nwg, tid, status)) return;
        if (!bar_glc(d->bar_base, 1u, nwg, s_cur, status)) return;
        VJ_PROF_STAMP(&d->prof_va, stage == 0u ? 1u : 11u, wg, tid);
        const uint32_t dn_rows = hc.hc_rank + hc.hc;
        mubuf_gemv_q8_2r(hc.down_w, hc.down_s, hc.xq, hc.xd, hc.li, dn_rows, hc.hc * hc.d, wg, nwg, tid, s_gemv_xq, s_gemv_xd);
        if (!bar_glc(d->bar_base, 0u, nwg, s_cur + 4u, status)) return;
        VJ_PROF_STAMP(&d->prof_va, stage == 0u ? 2u : 12u, wg, tid);
        hc_up_reduce_f32_240wg(hc, (stage == 0u) ? d->mo : d->fcur, wg, nwg, tid);
        if (stage == 1u) {
#if VJ_PROF_ENABLED
            if (__builtin_expect(*reinterpret_cast<const volatile uint64_t*>(&d->prof_va) != 0ull, 0)) {
                if (!bar_glc(d->bar_base, 1u, nwg, s_cur + 4u, status)) return;
                VJ_PROF_STAMP(&d->prof_va, 13u, wg, tid);
            }
#endif
            break;
        }
        if (!bar_glc(d->bar_base, 1u, nwg, sense + 12u, status)) return;
        VJ_PROF_STAMP(&d->prof_va, 3u, wg, tid);

        // Stage 2: FUSED (qkvz + GdnConv) || ba using 1-Wave64/row (4 rows/WG = 1024B bursts, 17% less 240-WG tail!)
        const uint32_t total = d->nv * d->dv, ch = 2u * d->nk * d->dk + total, K1 = d->conv_k - 1u;
        const uint32_t q_tiles = (d->qkvz_rows + 3u) >> 2;
        const uint32_t b_tiles = (d->ba_rows + 3u) >> 2;
        const uint32_t tot_tiles = q_tiles + b_tiles;
        {
            const GdnStraightDesc* dp = d;
            asm volatile("" : "+s"(dp) :: "memory");
            const uint32_t t_q = fresh_tid();
            const uint32_t qsub = t_q & 31u, qhw = t_q >> 5;
            const uint32_t qlane = t_q & 63u, qwave = t_q >> 6;
            const uint32_t cols = dp->hc_attn.d, nb = cols >> 5;
            const __amdgpu_buffer_rsrc_t srd_x = make_srd(dp->mo);
            uint32_t* sq_u32 = reinterpret_cast<uint32_t*>(s_gemv_xq);
            for (uint32_t b = qhw; b < nb; b += 8u) {
                const uint32_t c = b * 32u + qsub;
                const float v = (c < cols) ? mubuf_f32_glc(srd_x, c << 2) : 0.0f;
                const float mx = warp32_max(fabsf(v));
                const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
                const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))))));
                const uint32_t b1 = __shfl_down(b0, 1, 32), b2 = __shfl_down(b0, 2, 32), b3 = __shfl_down(b0, 3, 32);
                if ((qsub & 3u) == 0u && c < cols) sq_u32[c >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                if (qsub == 0u) s_gemv_xd[b] = mx * (1.0f / 127.0f);
            }
            __syncthreads();
#if VJ_DENSE_W4
            for (uint32_t i = t_q; i < (cols >> 4); i += kThreads) s_gemv_xq[i] = perm_x16_for_w4(s_gemv_xq[i]);
            __syncthreads();
#endif
            GPtr<const float> cw_p = as_gptr<const float>(dp->conv_w);
            GPtr<float> cs_p = as_gptr<float>(dp->conv_st);
            GPtr<float> co_p = as_gptr<float>(dp->conv_out);
            for (uint32_t tile = wg; tile < tot_tiles; tile += nwg) {
                const bool is_q = (tile < q_tiles);
                const uint32_t r = (is_q ? tile : (tile - q_tiles)) * 4u + qwave;
                const uint32_t rows = is_q ? dp->qkvz_rows : dp->ba_rows;
                if (r >= rows) continue;
                const __amdgpu_buffer_rsrc_t srd_w = make_srd(is_q ? dp->qkvz_w : dp->ba_w);
                GPtr<const uint16_t> wdr = as_gptr<const uint16_t>(is_q ? dp->qkvz_s : dp->ba_s) + static_cast<uint64_t>(r) * nb;
                GPtr<float> y = as_gptr<float>(is_q ? dp->qkvz_out : dp->ba_out);
                float a = 0.0f;
#if VJ_DENSE_W4
                const uint32_t row_off = r * (cols >> 1);
                for (uint32_t b = qlane; b < nb; b += 64u) {
                    const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 4));
                    a = fmaf(static_cast<float>(dot32_w4_a8(w0, s_gemv_xq[b * 2u], s_gemv_xq[b * 2u + 1u])), f16(wdr[b]) * s_gemv_xd[b], a);
                }
#else
                const uint32_t row_off = r * cols;
                const uint32_t n16 = cols >> 4;
                for (uint32_t t = qlane; t < n16; t += 128u) {
                    const uint32_t t1 = t + 64u;
                    const bool h1 = (t1 < n16);
                    const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (t << 4));
                    const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t b0 = t >> 1, b1 = t1 >> 1;
                    const uint16_t s0 = wdr[b0];
                    const uint16_t s1 = h1 ? wdr[b1] : 0u;
                    const uint4 x0 = s_gemv_xq[t];
                    int32_t d0 = dot4(w0.x, x0.x); d0 = dot4(w0.y, x0.y, d0); d0 = dot4(w0.z, x0.z, d0); d0 = dot4(w0.w, x0.w, d0);
                    a = fmaf(static_cast<float>(d0), f16(s0) * s_gemv_xd[b0], a);
                    if (h1) {
                        const uint4 x1 = s_gemv_xq[t1];
                        int32_t d1 = dot4(w1.x, x1.x); d1 = dot4(w1.y, x1.y, d1); d1 = dot4(w1.z, x1.z, d1); d1 = dot4(w1.w, x1.w, d1);
                        a = fmaf(static_cast<float>(d1), f16(s1) * s_gemv_xd[b1], a);
                    }
                }
#endif
                a = wave_sum(a);
                if (qlane == 0u) {
                    if (is_q && r < ch) {
                        GPtr<const float> wc = cw_p + static_cast<uint64_t>(r) * dp->conv_k;
                        GPtr<float> st = cs_p + static_cast<uint64_t>(r) * K1;
                        float acc = a * wc[K1];
                        for (uint32_t k = 0u; k < K1; ++k) acc = fmaf(st[k], wc[k], acc);
                        for (uint32_t k = 0u; k + 1u < K1; ++k) st[k] = st[k + 1u];
                        if (K1 > 0u) st[K1 - 1u] = a;
                        co_p[r] = acc / (1.0f + __expf(-acc));
                    } else {
                        y[r] = a;
                    }
                }
            }
            __syncthreads();
        }
        if (!bar_glc(d->bar_base, 0u, nwg, sense + 16u, status)) return;
        VJ_PROF_STAMP(&d->prof_va, 4u, wg, tid);
        VJ_PROF_STAMP(&d->prof_va, 5u, wg, tid);

        // GdnDelta + FUSED GatedNorm+Q8 (SINGLE-COPY GatedNorm outside GdnDelta loop -> 0 SGPR overlap, 0 redundant 240-WG gnorm!)
        {
            const GdnStraightDesc* dp = d;
            asm volatile("" : "+s"(dp) :: "memory");
            const uint32_t td = fresh_tid();
            const uint32_t dsub = td & 31u, dhw = td >> 5, dlane = td & 63u, dwave = td >> 6;
            const float out_scale = rsqrtf(static_cast<float>(dp->dv));
            GPtr<const float> dtb = as_gptr<const float>(dp->dt_bias);
            GPtr<const float> aa = as_gptr<const float>(dp->a_arr);
            GPtr<float> gdn_st_p = as_gptr<float>(dp->gdn_st);
            GPtr<float> gdn_out_p = as_gptr<float>(dp->gdn_out);
            const bool fuse_gn_delta = (dp->dk == 128u && dp->dv == 128u && dp->nv <= 64u && (dp->nv * 16u <= nwg) && dp->oq && dp->os);
            if (dp->dk == 128u && (dp->dv & 7u) == 0u) {
                typedef float f32x4 __attribute__((ext_vector_type(4)));
                float4* s_q4 = reinterpret_cast<float4*>(s_gemv_xq);         // 32 float4 = 512 B
                float4* s_k4 = reinterpret_cast<float4*>(s_gemv_xq) + 32u;   // 32 float4 = 512 B
                const __amdgpu_buffer_rsrc_t srd_conv = make_srd(dp->conv_out);
                const __amdgpu_buffer_rsrc_t srd_ba = make_srd(dp->ba_out);
                for (uint32_t e_base = wg * 8u; e_base < total; e_base += nwg * 8u) {
                    const uint32_t h = e_base / dp->dv;
                    const uint32_t kh = h % dp->nk;
                    if (dhw < 2u) {
                        const uint32_t base_c = (dhw == 0u ? kh : (dp->nk + kh)) * 128u + dsub * 4u;
                        float4 v4 = mubuf_f32x4_glc(srd_conv, base_c << 2);
                        const float sq = warp32_sum(fmaf(v4.x, v4.x, fmaf(v4.y, v4.y, fmaf(v4.z, v4.z, v4.w * v4.w))));
                        const float inv = vmm::l2_inv(sq, dp->eps);
                        v4.x *= inv; v4.y *= inv; v4.z *= inv; v4.w *= inv;
                        if (dhw == 0u) s_q4[dsub] = v4; else s_k4[dsub] = v4;
                    }
                    __syncthreads();
                    const uint32_t e = e_base + dhw;
                    if (e < total) {
                        const float v = mubuf_f32_glc(srd_conv, (2u * dp->nk * 128u + e) << 2);
                        const float a_in = mubuf_f32_glc(srd_ba, (dp->nv + h) << 2);
                        const float b_in = mubuf_f32_glc(srd_ba, h << 2);
                        const float gv = __expf(vmm::softplus(a_in + dtb[h]) * aa[h]);
                        const float bv = vmm::sigmoid(b_in);
                        GPtr<f32x4> s_ptr4 = reinterpret_cast<GPtr<f32x4>>(gdn_st_p + static_cast<uint64_t>(e) * 128u);
                        f32x4 s4 = __builtin_nontemporal_load(s_ptr4 + dsub);
                        s4[0] *= gv; s4[1] *= gv; s4[2] *= gv; s4[3] *= gv;
                        const float4 k4 = s_k4[dsub];
                        const float pred = warp32_sum(fmaf(s4[0], k4.x, fmaf(s4[1], k4.y, fmaf(s4[2], k4.z, s4[3] * k4.w))));
                        const float delta = (v - pred) * bv;
                        s4[0] = fmaf(k4.x, delta, s4[0]);
                        s4[1] = fmaf(k4.y, delta, s4[1]);
                        s4[2] = fmaf(k4.z, delta, s4[2]);
                        s4[3] = fmaf(k4.w, delta, s4[3]);
                        __builtin_nontemporal_store(s4, s_ptr4 + dsub);
                        const float4 q4 = s_q4[dsub];
                        const float o = warp32_sum(fmaf(s4[0], q4.x, fmaf(s4[1], q4.y, fmaf(s4[2], q4.z, s4[3] * q4.w)))) * out_scale;
                        if (dsub == 0u) {
                            if (fuse_gn_delta) st_f32_glc(gdn_out_p + e, o);
                            else gdn_out_p[e] = o;
                        }
                    }
                    __syncthreads();
                }
            } else {
                GPtr<const float> conv = as_gptr<const float>(dp->conv_out);
                GPtr<const float> ba = as_gptr<const float>(dp->ba_out);
                for (uint32_t e_base = wg * 4u; e_base < total; e_base += nwg * 4u) {
                    const uint32_t e = e_base + dwave;
                    if (e < total) {
                        const uint32_t h = e / dp->dv, kh = h % dp->nk, dk = dp->dk;
                        const float v = ld_f32_glc_pipe(&conv[2u * dp->nk * dk + e]);
                        const float a_in = ld_f32_glc_pipe(&ba[dp->nv + h]);
                        const float b_in = ld_f32_glc_pipe(&ba[h]);
                        const float q0 = (dlane < dk) ? ld_f32_glc_pipe(&conv[kh * dk + dlane]) : 0.0f;
                        const float q1 = (dlane + 64u < dk) ? ld_f32_glc_pipe(&conv[kh * dk + dlane + 64u]) : 0.0f;
                        const float k0 = (dlane < dk) ? ld_f32_glc_pipe(&conv[(dp->nk + kh) * dk + dlane]) : 0.0f;
                        const float k1 = (dlane + 64u < dk) ? ld_f32_glc_pipe(&conv[(dp->nk + kh) * dk + dlane + 64u]) : 0.0f;
                        const float gv = __expf(vmm::softplus(a_in + dtb[h]) * aa[h]);
                        const float bv = vmm::sigmoid(b_in);
                        const float q_inv = vmm::l2_inv(wave_sum(fmaf(q0, q0, q1 * q1)), dp->eps);
                        const float k_inv = vmm::l2_inv(wave_sum(fmaf(k0, k0, k1 * k1)), dp->eps);
                        GPtr<float> s_ptr = gdn_st_p + static_cast<uint64_t>(e) * dk;
                        float s0 = (dlane < dk) ? s_ptr[dlane] * gv : 0.0f;
                        float s1 = (dlane + 64u < dk) ? s_ptr[dlane + 64u] * gv : 0.0f;
                        const float delta = (v - wave_sum(fmaf(s0, k0 * k_inv, s1 * (k1 * k_inv)))) * bv;
                        if (dlane < dk) { s0 = fmaf(k0 * k_inv, delta, s0); s_ptr[dlane] = s0; }
                        if (dlane + 64u < dk) { s1 = fmaf(k1 * k_inv, delta, s1); s_ptr[dlane + 64u] = s1; }
                        const float o = wave_sum(fmaf(s0, q0 * q_inv, s1 * (q1 * q_inv))) * out_scale;
                        if (dlane == 0u) gdn_out_p[e] = o;
                    }
                }
            }
            // Single-copy GatedNorm+Q8 (when fuse_gn_delta: runs immediately on 16th WG per head BEFORE single bar_glc!)
            uint32_t gn_beg = dp->nv, gn_end = dp->nv, gn_step = 1u;
            if (fuse_gn_delta) {
                if (wg * 8u < total) {
                    const uint32_t h = (wg * 8u) >> 7;
                    __shared__ uint32_t s_last;
                    if (td == 0u) {
                        GPtr<uint32_t> hc_p = as_gptr<uint32_t>(dp->bar_base + 256ull) + h;
                        s_last = ((__atomic_fetch_add(hc_p, 1u, __ATOMIC_RELAXED) & 15u) == 15u) ? 1u : 0u;
                    }
                    __syncthreads();
                    if (s_last) { gn_beg = h; gn_end = h + 1u; }
                }
            } else {
                if (!bar_glc(dp->bar_base, 1u, nwg, sense + 20u, status)) return;
                if (dp->dv == 128u && dp->oq && dp->os) { gn_beg = wg; gn_end = dp->nv; gn_step = nwg; }
            }
            if (dwave == 0u && gn_beg < gn_end) {
                const uint32_t hw_in_w = dlane >> 5;
                const __amdgpu_buffer_rsrc_t srd_go = make_srd(dp->gdn_out);
                const __amdgpu_buffer_rsrc_t srd_z = make_srd(dp->qkvz_out + static_cast<uint64_t>(ch) * 4ull);
                GPtr<const float> gn_w = as_gptr<const float>(dp->ssm_nw);
                GPtr<int8_t> oq_g = as_gptr<int8_t>(dp->oq);
                GPtr<float> os_g = as_gptr<float>(dp->os);
                for (uint32_t h_idx = gn_beg; h_idx < gn_end; h_idx += gn_step) {
                    const uint32_t h_off = h_idx * 128u;
                    const float x0 = mubuf_f32_glc(srd_go, (h_off + dlane) << 2);
                    const float x1 = mubuf_f32_glc(srd_go, (h_off + dlane + 64u) << 2);
                    const float g0 = mubuf_f32_glc(srd_z, (h_off + dlane) << 2);
                    const float g1 = mubuf_f32_glc(srd_z, (h_off + dlane + 64u) << 2);
                    const float inv = vmm::rms_inv(wave_sum(fmaf(x0, x0, x1 * x1)), 128u, dp->eps);
                    const float gv0 = dp->silu_gate ? (g0 / (1.0f + __expf(-g0))) : (1.0f / (1.0f + __expf(-g0)));
                    const float gv1 = dp->silu_gate ? (g1 / (1.0f + __expf(-g1))) : (1.0f / (1.0f + __expf(-g1)));
                    const float v0 = gn_w ? (x0 * inv * gn_w[dlane] * gv0) : (x0 * gv0);
                    const float v1 = gn_w ? (x1 * inv * gn_w[dlane + 64u] * gv1) : (x1 * gv1);
                    const float sm = gn_w ? 1.0f : inv;
                    quant_q8_32_g(h_idx * 4u + hw_in_w, h_off + dlane, total, v0, oq_g, os_g, dsub, sm);
                    quant_q8_32_g(h_idx * 4u + 2u + hw_in_w, h_off + dlane + 64u, total, v1, oq_g, os_g, dsub, sm);
                }
            }
            if (!bar_glc(dp->bar_base, fuse_gn_delta ? 1u : 0u, nwg, sense + 20u, status)) return;
            VJ_PROF_STAMP(&dp->prof_va, 6u, wg, tid);
            VJ_PROF_STAMP(&dp->prof_va, 7u, wg, tid);
        }

        // ssm_out 8-row/WG GEMV + DIRECT 16B FP16 BAR0 peer push (DELETES pre-AR bar_glc!)
        const uint32_t ep = tok_ep ? (tok_ep + d->ar_idx) : 0u;
        const bool pushed = mubuf_gemv_q8_8r_ar(d->out_w, d->out_s, d->oq, d->os, d->mo, d->hc_attn.d, total,
                                                d->ar_desc, ep, wg, nwg, s_gemv_xq, s_gemv_xd);
        if (!pushed) {
            if (!bar_glc(d->bar_base, 1u, nwg, sense + 24u, status)) return;
        }
        VJ_PROF_STAMP(&d->prof_va, 8u, wg, tid);
        if (d->ar_desc) {
            const uint64_t next_inj = d->hc_attn.li + static_cast<uint64_t>(d->hc_attn.hc_rank) * 4ull;
            if (!ar_tile_hcpost_ss(d->ar_desc, ep, d->hc_buf, next_inj, d->hc_ffn.li,
                                   d->hc_ffn.hc, d->hc_ffn.d, d->bar_base, 0u, sense + 24u, wg, nwg, status, true, pushed)) return;
        }
        VJ_PROF_STAMP(&d->prof_va, 9u, wg, tid);
    }
}

// ====================================================================================================
// 2. STRAIGHT-LINE GQA PERSISTENT SUPER-KERNEL (0 bytecode loop, 0 mid-block L1D wipes)
// ====================================================================================================
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gqa_straight(const GqaStraightDesc* __restrict__ d, uint32_t pos_in, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = (sense_in & 3u) + 1u;
    const uint32_t tok_ep = sense_in >> 2;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const bool use_tf = (tok_ep != 0u) && (nwg <= 256u) && (d->head_dim <= 512u) && ((d->head_dim & (d->head_dim - 1u)) == 0u);
    __shared__ uint4 s_gemv_xq[512];
    __shared__ float s_gemv_xd[256];
    asm volatile("buffer_wbinvl1" ::: "memory");
    VJ_PROF_STAMP(&d->prof_va, 0u, wg, tid);

    // Stage 1 (stage=0: hc_attn_pre) -> GQA -> Stage 3 (stage=1: 240-WG hc_ffn_norm + hc_ffn_down + hc_ffn_up)
    #pragma nounroll
    for (uint32_t stage = 0u; stage < 2u; ++stage) {
        const HcSiteDesc& hc = (stage == 0u) ? d->hc_attn : d->hc_ffn;
        const uint64_t ss_mid = (d->ar_desc && d->hc_ffn.li) ? d->hc_ffn.li : 0ull;
        const uint64_t ss_va = (stage == 0u) ? d->hc_ss_va : ss_mid;
        const uint64_t mo_va = (stage == 0u || d->ar_desc != 0ull) ? 0ull : d->mo;
        const uint64_t inj_va = (stage == 0u) ? 0ull : (d->hc_attn.li + static_cast<uint64_t>(d->hc_attn.hc_rank) * 4ull);
        const uint32_t s_cur = (stage == 0u) ? sense : (sense + 28u);
        if (!hc_norm_q8_240wg(d->hc_buf, mo_va, inj_va, ss_va, hc, d->eps,
                              d->bar_base, 0u, s_cur, wg, nwg, tid, status)) return;
        if (!bar_glc(d->bar_base, 1u, nwg, s_cur, status)) return;
        VJ_PROF_STAMP(&d->prof_va, stage == 0u ? 1u : 11u, wg, tid);
        const uint32_t dn_rows = hc.hc_rank + hc.hc;
        mubuf_gemv_q8_2r(hc.down_w, hc.down_s, hc.xq, hc.xd, hc.li, dn_rows, hc.hc * hc.d, wg, nwg, tid, s_gemv_xq, s_gemv_xd);
        if (!bar_glc(d->bar_base, 0u, nwg, s_cur + 4u, status)) return;
        VJ_PROF_STAMP(&d->prof_va, stage == 0u ? 2u : 12u, wg, tid);
        hc_up_reduce_f32_240wg(hc, (stage == 0u) ? d->mo : d->fcur, wg, nwg, tid);
        if (stage == 1u) {
#if VJ_PROF_ENABLED
            if (__builtin_expect(*reinterpret_cast<const volatile uint64_t*>(&d->prof_va) != 0ull, 0)) {
                if (!bar_glc(d->bar_base, 1u, nwg, s_cur + 4u, status)) return;
                VJ_PROF_STAMP(&d->prof_va, 13u, wg, tid);
            }
#endif
            break;
        }
        if (!bar_glc(d->bar_base, 1u, nwg, sense + 4u, status)) return;
        VJ_PROF_STAMP(&d->prof_va, 3u, wg, tid);

        // Stage 2: CONCURRENT Q || K || V sharing 1x inline LDS quant of d->mo (ZERO 16-WG sequential K/V tails!)
        const uint32_t q_dim = d->q_heads * d->head_dim;
        const uint32_t kv_dim = d->kv_heads * d->head_dim;
        {
            const GqaStraightDesc* dp = d;
            asm volatile("" : "+s"(dp) :: "memory");
            const uint32_t t_q = fresh_tid();
            const uint32_t sub = t_q & 31u, hw = t_q >> 5;
            const uint32_t cols = dp->hc_attn.d, nb = cols >> 5;
            const __amdgpu_buffer_rsrc_t srd_x = make_srd(dp->mo);
            uint32_t* sq_u32 = reinterpret_cast<uint32_t*>(s_gemv_xq);
            for (uint32_t b = hw; b < nb; b += 8u) {
                const uint32_t c = b * 32u + sub;
                const float v = (c < cols) ? mubuf_f32_glc(srd_x, c << 2) : 0.0f;
                const float mx = warp32_max(fabsf(v));
                const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
                const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))))));
                const uint32_t b1 = __shfl_down(b0, 1, 32), b2 = __shfl_down(b0, 2, 32), b3 = __shfl_down(b0, 3, 32);
                if ((sub & 3u) == 0u && c < cols) sq_u32[c >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                if (sub == 0u) s_gemv_xd[b] = mx * (1.0f / 127.0f);
            }
            __syncthreads();
#if VJ_DENSE_W4
            for (uint32_t i = t_q; i < (cols >> 4); i += kThreads) s_gemv_xq[i] = perm_x16_for_w4(s_gemv_xq[i]);
            __syncthreads();
#endif
            const uint32_t q_rows = dp->gated_q ? (2u * q_dim) : q_dim;
            const uint32_t q_tiles = (q_rows + 3u) >> 2;
            const uint32_t kv_tiles = (kv_dim + 3u) >> 2;
            const uint32_t tot_tiles = q_tiles + 2u * kv_tiles;
            const uint32_t qlane = t_q & 63u, qwave = t_q >> 6;
            for (uint32_t tile = wg; tile < tot_tiles; tile += nwg) {
                const GqaStraightDesc* d2 = dp;
                asm volatile("" : "+s"(d2) :: "memory");
                uint64_t w_va, s_va, y_va;
                uint32_t r, rows;
                if (tile < q_tiles) {
                    w_va = d2->q_w; s_va = d2->q_s; y_va = d2->qg_out; r = tile * 4u + qwave; rows = q_rows;
                } else if (tile < q_tiles + kv_tiles) {
                    w_va = d2->k_w; s_va = d2->k_s; y_va = d2->k_out; r = (tile - q_tiles) * 4u + qwave; rows = kv_dim;
                } else {
                    w_va = d2->v_w; s_va = d2->v_s; y_va = d2->v_out; r = (tile - q_tiles - kv_tiles) * 4u + qwave; rows = kv_dim;
                }
                if (r >= rows) continue;
                const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
                GPtr<const uint16_t> wdr = as_gptr<const uint16_t>(s_va) + static_cast<uint64_t>(r) * nb;
                GPtr<float> y = as_gptr<float>(y_va);
                float a = 0.0f;
#if VJ_DENSE_W4
                const uint32_t row_off = r * (cols >> 1);
                for (uint32_t b = qlane; b < nb; b += 64u) {
                    const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 4));
                    a = fmaf(static_cast<float>(dot32_w4_a8(w0, s_gemv_xq[b * 2u], s_gemv_xq[b * 2u + 1u])), f16(wdr[b]) * s_gemv_xd[b], a);
                }
#else
                const uint32_t row_off = r * cols;
                const uint32_t n16 = cols >> 4;
                for (uint32_t t = qlane; t < n16; t += 128u) {
                    const uint32_t t1 = t + 64u;
                    const bool h1 = (t1 < n16);
                    const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (t << 4));
                    const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t b0 = t >> 1, b1 = t1 >> 1;
                    const uint16_t s0 = wdr[b0];
                    const uint16_t s1 = h1 ? wdr[b1] : 0u;
                    const uint4 x0 = s_gemv_xq[t];
                    int32_t d0 = dot4(w0.x, x0.x); d0 = dot4(w0.y, x0.y, d0); d0 = dot4(w0.z, x0.z, d0); d0 = dot4(w0.w, x0.w, d0);
                    a = fmaf(static_cast<float>(d0), f16(s0) * s_gemv_xd[b0], a);
                    if (h1) {
                        const uint4 x1 = s_gemv_xq[t1];
                        int32_t d1 = dot4(w1.x, x1.x); d1 = dot4(w1.y, x1.y, d1); d1 = dot4(w1.z, x1.z, d1); d1 = dot4(w1.w, x1.w, d1);
                        a = fmaf(static_cast<float>(d1), f16(s1) * s_gemv_xd[b1], a);
                    }
                }
#endif
                a = wave_sum(a);
                if (qlane == 0u) y[r] = a;
            }
            __syncthreads();
        }
        if (!bar_glc(d->bar_base, 0u, nwg, sense + 8u, status)) return;
        VJ_PROF_STAMP(&d->prof_va, 4u, wg, tid);

        // S1: Fused QkNormRopeKv + PagedKvStore (ZERO PagedKvStore bar_glc, ZERO k_out round-trip!)
        const uint32_t hd = d->head_dim, half = (d->rot_dim ? d->rot_dim : hd) >> 1;
        const uint32_t lane = tid & 63u, wave = tid >> 6;
        const float pos_f = static_cast<float>(pos_in);
        GPtr<const float> invf = as_gptr<const float>(d->inv_freq);
        float* s_rope = reinterpret_cast<float*>(s_gemv_xq) + wave * 256u;
        const uint32_t tot_h = d->q_heads + d->kv_heads;
        const uint32_t pg0 = as_gptr<const uint32_t>(d->page_table)[pos_in / d->page_tokens];
        const uint64_t kv_base0 = (static_cast<uint64_t>(pg0) * d->page_tokens + (pos_in % d->page_tokens)) * kv_dim;
        GPtr<uint16_t> kc0 = as_gptr<uint16_t>(d->k_cache) + kv_base0;
        GPtr<uint16_t> vc0 = as_gptr<uint16_t>(d->v_cache) + kv_base0;
        GPtr<const float> vo0 = as_gptr<const float>(d->v_out);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __syncthreads();
        for (uint32_t h_base = wg * 4u; h_base < tot_h; h_base += nwg * 4u) {
            const uint32_t h = h_base + wave;
            const bool active_h = (h < tot_h);
            const bool is_q = (h < d->q_heads);
            const uint32_t lh = is_q ? h : (h - d->q_heads);
            GPtr<float> v = active_h ? (as_gptr<float>(is_q ? d->qg_out : d->k_out) + lh * hd) : nullptr;
            GPtr<const float> nw = active_h ? as_gptr<const float>(is_q ? d->q_nw : d->k_nw) : nullptr;
            if (active_h) {
                float ss = 0.0f;
                for (uint32_t i = lane; i < hd; i += 64u) {
                    const float x = ld_f32_glc_pipe(&v[i]);
                    s_rope[i] = x;
                    ss = fmaf(x, x, ss);
                }
                const float inv = vmm::rms_inv(wave_sum(ss), hd, d->eps);
                for (uint32_t i = lane; i < hd; i += 64u) s_rope[i] = s_rope[i] * inv * (nw ? nw[i] : 1.0f);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __syncthreads();
            if (active_h) {
                const uint32_t kh_off = lh * hd;
                for (uint32_t i = lane; i < half; i += 64u) {
                    float s, c;
                    const float ang = invf ? (pos_f * invf[i])
                                           : (pos_f * __powf(10000.0f, -2.0f * static_cast<float>(i) / static_cast<float>(half * 2u)));
                    __sincosf(ang, &s, &c);
                    const float a = s_rope[i], b = s_rope[i + half];
                    const float ra = a * c - b * s, rb = b * c + a * s;
                    if (is_q) { v[i] = ra; v[i + half] = rb; }
                    else {
                        kc0[kh_off + i] = __half_as_ushort(__float2half_rn(ra));
                        kc0[kh_off + i + half] = __half_as_ushort(__float2half_rn(rb));
                    }
                }
                for (uint32_t i = 2u * half + lane; i < hd; i += 64u) {
                    if (is_q) v[i] = s_rope[i];
                    else kc0[kh_off + i] = __half_as_ushort(__float2half_rn(s_rope[i]));
                }
                if (!is_q) {
                    for (uint32_t i = lane; i < hd; i += 64u)
                        vc0[kh_off + i] = __half_as_ushort(__float2half_rn(ld_f32_glc_pipe(&vo0[kh_off + i])));
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __syncthreads();
        }
        if (!bar_glc(d->bar_base, 0u, nwg, sense + 12u, status)) return;
        VJ_PROF_STAMP(&d->prof_va, 5u, wg, tid);
        VJ_PROF_STAMP(&d->prof_va, 6u, wg, tid);

        // FlashDecodeGqa (1 Wave64/Q head, overlapped K+V dual-load in 1 waitcnt!) + FUSED GatedNorm+Q8!
        {
            const uint32_t t_fd = fresh_tid();
            const uint32_t flane = t_fd & 63u, fwave = t_fd >> 6;
            float* s_q = reinterpret_cast<float*>(s_gemv_xq);
            GPtr<const uint32_t> pt = as_gptr<const uint32_t>(d->page_table);
            GPtr<const uint16_t> kc = as_gptr<const uint16_t>(d->k_cache);
            GPtr<const uint16_t> vc = as_gptr<const uint16_t>(d->v_cache);
            GPtr<const float> gz_all = as_gptr<const float>(d->qg_out) + q_dim;
            GPtr<int8_t> oq_g = as_gptr<int8_t>(d->oq);
            GPtr<float> os_g = as_gptr<float>(d->os);
            const uint32_t ctx = pos_in + 1u;
            const uint32_t i4 = flane * 4u;
            const bool active_l = (i4 < hd);
            float* sq = s_q + fwave * 256u;
            for (uint32_t qh = wg * 4u + fwave; qh < d->q_heads; qh += nwg * 4u) {
                const uint32_t kvh = (qh + d->q_head_off) / d->gqa_group;
                GPtr<const float> q = as_gptr<const float>(d->qg_out) + qh * hd;
                for (uint32_t i = flane; i < hd; i += 64u) sq[i] = ld_f32_glc_pipe(&q[i]) * d->scale;
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();
                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, mx = -1e30f, l = 0.0f;
                const float qv0 = active_l ? sq[i4 + 0u] : 0.0f;
                const float qv1 = active_l ? sq[i4 + 1u] : 0.0f;
                const float qv2 = active_l ? sq[i4 + 2u] : 0.0f;
                const float qv3 = active_l ? sq[i4 + 3u] : 0.0f;
                for (uint32_t t = 0u; t < ctx; ++t) {
                    const uint32_t pg = pt[t / d->page_tokens], off = t % d->page_tokens;
                    const uint64_t b = (static_cast<uint64_t>(pg) * d->page_tokens + off) * kv_dim + kvh * hd;
                    uint2 kv = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
                    float s = 0.0f;
                    if (active_l) {
                        asm volatile(
                            "global_load_dwordx2 %0, %2, off glc\n\t"
                            "global_load_dwordx2 %1, %3, off glc\n\t"
                            "s_waitcnt vmcnt(0)\n"
                            : "=&v"(kv), "=&v"(vv)
                            : "v"(&kc[b + i4]), "v"(&vc[b + i4])
                            : "memory");
                        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
                        const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
                        s = fmaf(qv0, k01.x, fmaf(qv1, k01.y, fmaf(qv2, k23.x, qv3 * k23.y)));
                    }
                    s = wave_sum(s);
                    const float nmx = fmaxf(mx, s);
                    const float a = __expf(mx - nmx), bv = __expf(s - nmx);
                    l = l * a + bv;
                    if (active_l) {
                        const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
                        const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
                        o0 = fmaf(bv, v01.x, o0 * a);
                        o1 = fmaf(bv, v01.y, o1 * a);
                        o2 = fmaf(bv, v23.x, o2 * a);
                        o3 = fmaf(bv, v23.y, o3 * a);
                    }
                    mx = nmx;
                }
                const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
                if (active_l) {
                    float y0 = o0 * inv_l, y1 = o1 * inv_l, y2 = o2 * inv_l, y3 = o3 * inv_l;
                    if (d->gated_q) {
                        const float4 gv = ld_f32x4_glc_pipe(reinterpret_cast<GPtr<const float4>>(&gz_all[qh * hd + i4]));
                        y0 *= 1.0f / (1.0f + __expf(-gv.x));
                        y1 *= 1.0f / (1.0f + __expf(-gv.y));
                        y2 *= 1.0f / (1.0f + __expf(-gv.z));
                        y3 *= 1.0f / (1.0f + __expf(-gv.w));
                    }
                    sq[i4 + 0u] = y0; sq[i4 + 1u] = y1; sq[i4 + 2u] = y2; sq[i4 + 3u] = y3;
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();
                const uint32_t hsub = flane & 31u, hw2 = flane >> 5;
                const uint32_t nb_h = hd >> 5;
                for (uint32_t bh = hw2; bh < nb_h; bh += 2u) {
                    const uint32_t ch = bh * 32u + hsub;
                    const uint32_t gc = qh * hd + ch;
                    quant_q8_32_g(gc >> 5, gc, q_dim, sq[ch], oq_g, os_g, hsub);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __syncthreads();
        }
        if (!bar_glc(d->bar_base, 1u, nwg, sense + 16u, status)) return;
        VJ_PROF_STAMP(&d->prof_va, 7u, wg, tid);
        VJ_PROF_STAMP(&d->prof_va, 8u, wg, tid);

        // attn_output 8-row/WG GEMV + DIRECT 16B FP16 BAR0 peer push (DELETES pre-AR bar_glc!)
        const uint32_t ep = tok_ep ? (tok_ep + d->ar_idx) : 0u;
        const bool pushed = mubuf_gemv_q8_8r_ar(d->o_w, d->o_s, d->oq, d->os, d->mo, d->hc_attn.d, q_dim,
                                                d->ar_desc, ep, wg, nwg, s_gemv_xq, s_gemv_xd);
        if (!pushed) {
            if (!bar_glc(d->bar_base, 0u, nwg, sense + 24u, status)) return;
        }
        VJ_PROF_STAMP(&d->prof_va, 9u, wg, tid);
        if (d->ar_desc) {
            const uint64_t next_inj = d->hc_attn.li + static_cast<uint64_t>(d->hc_attn.hc_rank) * 4ull;
            if (!ar_tile_hcpost_ss(d->ar_desc, ep, d->hc_buf, next_inj, d->hc_ffn.li,
                                   d->hc_ffn.hc, d->hc_ffn.d, d->bar_base, 1u, sense + 24u, wg, nwg, status, true, pushed)) return;
        }
        VJ_PROF_STAMP(&d->prof_va, 10u, wg, tid);
    }
}

// ====================================================================================================
// 3. STRAIGHT-LINE MoE FFN PERSISTENT SUPER-KERNEL
//    - Router || Shared Gate+Up -> SiLU*Up -> Q8 (ZERO intermediate HBM2 writes!)
//    - Wave64 DPP Top-K
//    - Fused Routed Q4Dot8 Gate+Up -> SiLU*Up -> Sub4Activation in registers (ZERO eg/eu HBM2 writes!)
//    - Fused Routed Q4Dot8 Down + Shared Q8 Down + Weighted Combine in registers (ZERO ed/fr/sd HBM2 writes!)
//    - ArTile + inline HcPost!
// ====================================================================================================
static __device__ __forceinline__ bool moe_phase1_phase2_device(
    const MoeStraightDesc* d, uint8_t* s_pool, uint32_t wg, uint32_t nwg, uint32_t tid, uint32_t wave, uint32_t lane,
    uint32_t sense, uint32_t* status, bool run_shared_gu = false, uint32_t tok_ep = 0u) {
    if (d->top_k == 0u || d->top_k > 32u || d->hc > 4u) {
        if (tid == 0u && status) atomicOr(status, 1u);
        return false;
    }
    const uint32_t cols = d->d, c4n = cols >> 2, nb_d = cols >> 5;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t rtr_wgs = (d->experts + 1u) >> 1;  // 2 rows/WG -> 128 WGs for 256 experts (ZERO 2x tail!)
    const uint32_t rtr_active = (rtr_wgs < nwg) ? rtr_wgs : nwg;
    const uint32_t shg_wg = rtr_wgs;
    const uint32_t sh_tiles = (run_shared_gu && d->sh_ff > 0u) ? (d->sh_ff >> 3) : 0u;
    const uint32_t sh_wg0 = rtr_wgs + (d->shg_w ? 1u : 0u);
    const uint32_t p1_active = sh_wg0 + sh_tiles;
    // Phase 1: 2-row/WG Router (0..127) || Shared Gate (128) || Shared Expert Gate+Up (129..129+sh_tiles-1)!
    if (wg < sh_wg0) {
        auto* s_xf = reinterpret_cast<float4*>(s_pool);                  // 8192 B (up to cols=2048)
        auto* s_part = reinterpret_cast<float*>(s_pool + 8192u);         // 16 B
        const __amdgpu_buffer_rsrc_t srd_xf = make_srd(d->fcur);
        for (uint32_t c = tid; c < c4n; c += kThreads) s_xf[c] = mubuf_f32x4_glc(srd_xf, c << 4);
        __syncthreads();
        if (wg < rtr_wgs) {
            const __amdgpu_buffer_rsrc_t srd_rw = make_srd(d->rtr_w);
            GPtr<const float> rb = d->rtr_b ? as_gptr<const float>(d->rtr_b) : nullptr;
            GPtr<float> lg = as_gptr<float>(d->rtr_lg);
            const uint32_t half_w = wave >> 1, local_t = tid & 127u;
            for (uint32_t r_base = wg * 2u; r_base < d->experts; r_base += rtr_active * 2u) {
                const uint32_t r = r_base + half_w;
                float a = 0.0f;
                if (r < d->experts) {
                    const uint32_t roff = r * (cols << 2);
                    #pragma unroll 4
                    for (uint32_t c = local_t; c < c4n; c += 128u) {
                        const float4 wv = mubuf_f32x4_nt(srd_rw, roff + (c << 4));
                        const float4 xv = s_xf[c];
                        a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
                        a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
                    }
                    a = wave_sum(a);
                }
                if (lane == 0u) s_part[wave] = a;
                __syncthreads();
                if (tid < 2u && (r_base + tid) < d->experts) {
                    const uint32_t rr = r_base + tid;
                    lg[rr] = (s_part[tid * 2u] + s_part[tid * 2u + 1u]) + (rb ? rb[rr] : 0.0f);
                }
                __syncthreads();
            }
        } else if (d->shg_w && wg == shg_wg) {
            const __amdgpu_buffer_rsrc_t srd_sw = make_srd(d->shg_w);
            float a = 0.0f;
            #pragma unroll 2
            for (uint32_t c = tid; c < c4n; c += kThreads) {
                const float4 wv = mubuf_f32x4_nt(srd_sw, c << 4);
                const float4 xv = s_xf[c];
                a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
                a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
            }
            a = wave_sum(a);
            if (lane == 0u) s_part[wave] = a;
            __syncthreads();
            if (tid == 0u) {
                const float z = s_part[0] + s_part[1] + s_part[2] + s_part[3];
                as_gptr<float>(d->sh_wt)[0] = 1.0f / (1.0f + __expf(-z));
            }
            __syncthreads();
        }
    } else if (sh_tiles > 0u && wg < p1_active) {
        // Shared Expert Gate+Up runs IN PARALLEL with Router on idle WGs 129..129+sh_tiles-1!
        // Quantizes d->fcur directly into LDS sm_xq/sm_xd (zero fcq/fcs HBM2 round-trip!), writes to non-aliasing d->efs ($eu)!
        auto* sm_xq_b = reinterpret_cast<int8_t*>(s_pool);               // 2048 B
        auto* sm_xd = reinterpret_cast<float*>(s_pool + 2048u);          // 256 B
        const __amdgpu_buffer_rsrc_t srd_xf = make_srd(d->fcur);
        for (uint32_t b = hw; b < nb_d; b += 8u) {
            const uint32_t c = b * 32u + sub;
            const float v = (c < cols) ? mubuf_f32_glc(srd_xf, c << 2) : 0.0f;
            quant_q8_32(b, c, cols, v, sm_xq_b, sm_xd, sub);
        }
        __syncthreads();
        uint4* sm_xq = reinterpret_cast<uint4*>(sm_xq_b);
#if VJ_DENSE_W4
        for (uint32_t i = tid; i < (cols >> 4); i += kThreads) sm_xq[i] = perm_x16_for_w4(sm_xq[i]);
        __syncthreads();
#endif
        const __amdgpu_buffer_rsrc_t srd_sg = make_srd(d->sg_w);
        const __amdgpu_buffer_rsrc_t srd_su = make_srd(d->su_w);
        GPtr<const uint16_t> sgs = as_gptr<const uint16_t>(d->sg_s);
        GPtr<const uint16_t> sus = as_gptr<const uint16_t>(d->su_s);
        GPtr<float> sh_tmp = as_gptr<float>(d->efs);
        const uint32_t r = (wg - sh_wg0) * 8u + hw;
        if (r < d->sh_ff) {
            float ag = 0.0f, au = 0.0f;
#if VJ_DENSE_W4
            const uint32_t roff = r * (cols >> 1);
            for (uint32_t b = sub; b < nb_d; b += 32u) {
                const uint4 wg0 = mubuf_x4_nt(srd_sg, roff + (b << 4));
                const uint4 wu0 = mubuf_x4_nt(srd_su, roff + (b << 4));
                const uint4 xa = sm_xq[b * 2u], xb = sm_xq[b * 2u + 1u];
                const float xs0 = sm_xd[b];
                ag = fmaf(static_cast<float>(dot32_w4_a8(wg0, xa, xb)), f16(sgs[static_cast<uint64_t>(r) * nb_d + b]) * xs0, ag);
                au = fmaf(static_cast<float>(dot32_w4_a8(wu0, xa, xb)), f16(sus[static_cast<uint64_t>(r) * nb_d + b]) * xs0, au);
            }
#else
            const uint32_t roff = r * cols;
            const uint32_t n16 = cols >> 4;
            for (uint32_t t = sub; t < n16; t += 32u) {
                const uint4 wg0 = mubuf_x4_nt(srd_sg, roff + (t << 4));
                const uint4 wu0 = mubuf_x4_nt(srd_su, roff + (t << 4));
                const uint32_t b0 = t >> 1;
                const uint16_t gs0 = sgs[static_cast<uint64_t>(r) * nb_d + b0];
                const uint16_t us0 = sus[static_cast<uint64_t>(r) * nb_d + b0];
                const uint4 x0 = sm_xq[t];
                const float xs0 = sm_xd[b0];
                int32_t dg0 = dot4(wg0.x, x0.x); dg0 = dot4(wg0.y, x0.y, dg0); dg0 = dot4(wg0.z, x0.z, dg0); dg0 = dot4(wg0.w, x0.w, dg0);
                ag = fmaf(static_cast<float>(dg0), f16(gs0) * xs0, ag);
                int32_t du0 = dot4(wu0.x, x0.x); du0 = dot4(wu0.y, x0.y, du0); du0 = dot4(wu0.z, x0.z, du0); du0 = dot4(wu0.w, x0.w, du0);
                au = fmaf(static_cast<float>(du0), f16(us0) * xs0, au);
            }
#endif
            ag = warp32_sum(ag);
            au = warp32_sum(au);
            if (sub == 0u) sh_tmp[r] = (ag / (1.0f + __expf(-ag))) * au;
        }
    }
    const bool use_tf = (tok_ep != 0u) && (nwg <= 256u);
    if (use_tf) {
        const uint32_t tag_p1 = tile_flag_tag(tok_ep, 1u);
        tile_flag_post(d->bar_base, wg, tag_p1);
        tile_flag_wait_par(d->bar_base, tid, tid < rtr_active, tag_p1, status);
    } else {
        if (!bar_glc(d->bar_base, 0u, nwg, sense, status)) return false;
    }
    VJ_PROF_STAMP(&d->prof_va, 6u, wg, tid);

    // Phase 2 (ZERO wg==0 bottleneck, ZERO grid barrier!):
    // EVERY WG's wave-0 runs register-resident Wave64 Top-K directly from L2-hot 1 KiB rtr_lg
    // and stores s_eids/s_wts in persistent LDS tail [8960..9216)!
    auto* s_eids = reinterpret_cast<uint32_t*>(s_pool + 8960u);          // 128 B (up to top_k=32)
    auto* s_wts  = reinterpret_cast<float*>(s_pool + 9088u);             // 128 B (up to top_k=32)
    {
        const __amdgpu_buffer_rsrc_t srd_lg = make_srd(d->rtr_lg);
        const bool sig = (d->router_flags & SigmoidRouter) != 0u;
        const bool norm = (d->router_flags & RouterNorm) != 0u;
        if (d->experts <= 256u) {
            if (tid < 64u) {
                float x0 = -INFINITY, x1 = -INFINITY, x2 = -INFINITY, x3 = -INFINITY;
                if ((tid * 4u + 3u) < d->experts) {
                    const float4 xv = mubuf_f32x4_glc(srd_lg, tid << 4);
                    x0 = sig ? (1.0f / (1.0f + __expf(-xv.x))) : xv.x;
                    x1 = sig ? (1.0f / (1.0f + __expf(-xv.y))) : xv.y;
                    x2 = sig ? (1.0f / (1.0f + __expf(-xv.z))) : xv.z;
                    x3 = sig ? (1.0f / (1.0f + __expf(-xv.w))) : xv.w;
                } else {
                    const uint32_t e0 = tid * 4u;
                    if (e0 + 0u < d->experts) { const float z = mubuf_f32_glc(srd_lg, (e0 + 0u) << 2); x0 = sig ? (1.0f / (1.0f + __expf(-z))) : z; }
                    if (e0 + 1u < d->experts) { const float z = mubuf_f32_glc(srd_lg, (e0 + 1u) << 2); x1 = sig ? (1.0f / (1.0f + __expf(-z))) : z; }
                    if (e0 + 2u < d->experts) { const float z = mubuf_f32_glc(srd_lg, (e0 + 2u) << 2); x2 = sig ? (1.0f / (1.0f + __expf(-z))) : z; }
                }
                float lm = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                float mx = -INFINITY, sig_sum = 0.0f;
                for (uint32_t j = 0u; j < d->top_k; ++j) {
                    const float best = wave64_max_dpp(lm);
                    if (j == 0u) mx = best;
                    const uint64_t m0 = __ballot(x0 == best);
                    const uint64_t m1 = __ballot(x1 == best);
                    const uint64_t m2 = __ballot(x2 == best);
                    const uint64_t m3 = __ballot(x3 == best);
                    const uint64_t ma = m0 | m1 | m2 | m3;
                    const uint32_t wl = static_cast<uint32_t>(__ffsll(static_cast<long long>(ma)) - 1);
                    const uint32_t wq = ((m0 >> wl) & 1ULL) ? 0u
                                      : (((m1 >> wl) & 1ULL) ? 1u
                                      : (((m2 >> wl) & 1ULL) ? 2u : 3u));
                    const uint32_t bi = wl * 4u + wq;
                    if (tid == wl) {
                        if (wq == 0u) x0 = -INFINITY;
                        else if (wq == 1u) x1 = -INFINITY;
                        else if (wq == 2u) x2 = -INFINITY;
                        else x3 = -INFINITY;
                        lm = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                    }
                    if (tid == 0u) { s_eids[j] = bi; s_wts[j] = best; sig_sum += best; }
                }
                if (tid == 0u) {
                    if (sig) {
                        const float inv = norm ? (1.0f / (sig_sum < vmm::kRouterNormClamp ? vmm::kRouterNormClamp : sig_sum)) : 1.0f;
                        const float sc = (d->router_scale != 0.0f) ? (inv * d->router_scale) : inv;
                        for (uint32_t j = 0u; j < d->top_k; ++j) s_wts[j] *= sc;
                    } else {
                        float denom = 0.0f;
                        for (uint32_t j = 0u; j < d->top_k; ++j) { const float ev = __expf(s_wts[j] - mx); s_wts[j] = ev; denom += ev; }
                        const float inv = 1.0f / denom;
                        for (uint32_t j = 0u; j < d->top_k; ++j) s_wts[j] *= inv;
                    }
                    const uint32_t dep_b = (d->router_flags >> 24) & 0xffu;
                    if (dep_b != 0u && d->top_k > 1u) {
                        const float thr = s_wts[0] * (static_cast<float>(dep_b) * (1.0f / 255.0f));
                        float osum = 0.0f, ksum = 0.0f;
                        for (uint32_t j = 0u; j < d->top_k; ++j) {
                            osum += s_wts[j];
                            if (j > 0u && s_wts[j] < thr) { s_wts[j] = 0.0f; s_eids[j] = 0xffffffffu; }
                            else ksum += s_wts[j];
                        }
                        if (ksum > 0.0f && ksum < osum) {
                            const float ren = osum / ksum;
                            for (uint32_t j = 0u; j < d->top_k; ++j) s_wts[j] *= ren;
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            auto* s_prob = reinterpret_cast<float*>(s_pool);                 // 2048 B
            auto* s_val = reinterpret_cast<float*>(s_pool + 2048u);          // 16 B
            auto* s_idx = reinterpret_cast<uint32_t*>(s_pool + 2064u);       // 16 B
            auto* s_sel = reinterpret_cast<float*>(s_pool + 2112u);          // 2048 B
            float mx = -INFINITY;
            for (uint32_t e = tid; e < d->experts && e < 512u; e += kThreads) {
                const float z = mubuf_f32_glc(srd_lg, e << 2);
                const float p = sig ? (1.0f / (1.0f + __expf(-z))) : z;
                s_prob[e] = p; s_sel[e] = p;
            }
            __syncthreads();
            for (uint32_t j = 0u; j < d->top_k; ++j) {
                float bv = -INFINITY; uint32_t bi = 0xffffffffu;
                for (uint32_t e = tid; e < d->experts && e < 512u; e += kThreads) {
                    const float v = s_sel[e];
                    if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                }
                #pragma unroll
                for (uint32_t off = 32u; off > 0u; off >>= 1) {
                    const float ov = __shfl_xor(bv, off, 64);
                    const uint32_t oi = __shfl_xor(bi, off, 64);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0u) { s_val[wave] = bv; s_idx[wave] = bi; }
                __syncthreads();
                if (tid == 0u) {
                    float gv = s_val[0]; uint32_t gi = s_idx[0];
                    for (uint32_t w = 1u; w < 4u; ++w)
                        if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) { gv = s_val[w]; gi = s_idx[w]; }
                    if (j == 0u) mx = gv;
                    s_eids[j] = gi;
                    if (gi < 512u) s_sel[gi] = -INFINITY;
                }
                __syncthreads();
            }
            if (tid == 0u) {
                if (sig) {
                    float sum = 0.0f;
                    for (uint32_t j = 0u; j < d->top_k; ++j) { const float p = s_prob[s_eids[j]]; s_wts[j] = p; sum += p; }
                    if (norm) {
                        const float den = sum < vmm::kRouterNormClamp ? vmm::kRouterNormClamp : sum;
                        for (uint32_t j = 0u; j < d->top_k; ++j) s_wts[j] /= den;
                    }
                    if (d->router_scale != 0.0f && d->router_scale != 1.0f)
                        for (uint32_t j = 0u; j < d->top_k; ++j) s_wts[j] *= d->router_scale;
                } else {
                    float denom = 0.0f;
                    for (uint32_t j = 0u; j < d->top_k; ++j) { const float ev = __expf(s_prob[s_eids[j]] - mx); s_wts[j] = ev; denom += ev; }
                    for (uint32_t j = 0u; j < d->top_k; ++j) s_wts[j] /= denom;
                }
            }
            __syncthreads();
        }
    }
    return true;
}

static __device__ __forceinline__ void moe_phase5_ar_hc_device(
    const MoeStraightDesc* d, uint32_t bar_slot, uint32_t sense_in, uint32_t sense,
    uint32_t wg, uint32_t nwg, uint32_t tid, uint32_t* status) {
    if (d->ar_desc) {
        const uint32_t ep = (sense_in >> 2) ? ((sense_in >> 2) + d->ar_idx) : 0u;
        if (!ar_tile_straight_sync(d->ar_desc, ep, d->bar_base, bar_slot, sense, wg, nwg, tid, status)) return;
    }
    if (d->hc > 1u) {
        const uint32_t cols = d->d;
        GPtr<const float> inj = as_gptr<const float>(d->li_ffn + static_cast<uint64_t>(d->hc_rank) * 4ull);
        GPtr<const float> fo = as_gptr<const float>(d->fo);
        GPtr<float> hc = as_gptr<float>(d->hc_buf);
        const uint32_t tot = d->hc * cols;
        for (uint32_t i = wg * kThreads + tid; i < tot; i += nwg * kThreads) {
            const uint32_t s = i / cols, c = i % cols;
            const float w = 2.0f / (1.0f + __expf(-ld_f32_glc_pipe(&inj[s]) * (1.0f / static_cast<float>(d->hc))));
            hc[i] = fmaf(ld_f32_glc_pipe(&fo[c]), w, hc[i]);
        }
    }
}

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_moe_tp_straight(const MoeStraightDesc* __restrict__ d, uint32_t /*pos_in*/, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = (sense_in & 3u) + 1u;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    const uint32_t cols = d->d, nb_d = cols >> 5;
    const uint32_t nb_ff = (d->ff_local + 31u) >> 5;
    const uint32_t nb_sh = d->sh_ff >> 5;
    __shared__ alignas(16) uint8_t s_pool[9216];  // 9 KB reused across all phases -> <= 16 KB/WG -> 4 WGs/CU (240 WGs)!
    asm volatile("buffer_wbinvl1" ::: "memory");
    VJ_PROF_STAMP(&d->prof_va, 0u, wg, tid);

    const uint32_t tok_ep = sense_in >> 2;
    const bool use_tf = (tok_ep != 0u) && (nwg <= 256u);
    const bool sh_in_p1 = (d->sh_ff > 0u) && (d->efs != 0ull) &&
                          (((d->experts + 1u) >> 1) + 1u + (d->sh_ff >> 3) <= nwg);
    if (!moe_phase1_phase2_device(d, s_pool, wg, nwg, tid, wave, lane, sense, status, sh_in_p1, tok_ep)) return;
    VJ_PROF_STAMP(&d->prof_va, 1u, wg, tid);

    // Phase 3 (192-WG 8-row split Gate+Up -> SiLU*Up -> 4-way atomic block-32 Sub4 to d->eq/d->es!):
    {
        auto* sm_efq_b = s_pool;                                         // 1024 B
        auto* sm_efs = reinterpret_cast<float*>(s_pool + 1024u);         // 512 B
        auto* sm_act = reinterpret_cast<float*>(s_pool + 1536u);         // 128 B
        const uint32_t blk_cnt = d->top_k * nb_ff;
        const uint32_t r_tiles4 = blk_cnt * 4u;
        const bool split4_gu = (d->efq != 0ull) && (blk_cnt * 128u <= 7168u) && (blk_cnt <= 256u) && (r_tiles4 <= nwg);
        const uint32_t r_tiles = split4_gu ? r_tiles4 : blk_cnt;
        const uint32_t sh_tiles = sh_in_p1 ? 0u : nb_sh;
        const uint32_t p3_wgs = r_tiles + sh_tiles;
        const uint32_t n_act3 = (p3_wgs < nwg) ? p3_wgs : nwg;
        if (wg < n_act3) {
            const __amdgpu_buffer_rsrc_t srd_xf = make_srd(d->fcur);
            for (uint32_t b = hw; b < nb_d; b += 8u) {
                const uint32_t c = b * 32u + sub;
                quant_sub4_32(b, c, cols, (c < cols) ? mubuf_f32_glc(srd_xf, c << 2) : 0.0f, sm_efq_b, sm_efs, sub);
            }
            __syncthreads();
            const uint4* sm_efq = reinterpret_cast<const uint4*>(sm_efq_b);
            const uint32_t wrow_bytes = nb_d * 16u;
            const uint32_t* s_eids = reinterpret_cast<const uint32_t*>(s_pool + 8960u);
            for (uint32_t tile = wg; tile < r_tiles; tile += nwg) {
                const uint32_t blk_id = split4_gu ? (tile >> 2) : tile;
                const uint32_t j = blk_id / nb_ff;
                const uint32_t blk = blk_id % nb_ff;
                const uint32_t eid = __builtin_amdgcn_readfirstlane(s_eids[j]);
                const uint32_t g4_beg = split4_gu ? (tile & 3u) : 0u;
                const uint32_t g4_end = split4_gu ? (g4_beg + 1u) : 4u;
                if (eid < d->experts) {
                    const __amdgpu_buffer_rsrc_t srd_g = make_srd(d->eg_w + static_cast<uint64_t>(eid) * d->eg_w_stride);
                    const __amdgpu_buffer_rsrc_t srd_u = make_srd(d->eu_w + static_cast<uint64_t>(eid) * d->eg_w_stride);
                    GPtr<const uint16_t> gs = as_gptr<const uint16_t>(d->eg_s + static_cast<uint64_t>(eid) * d->eg_s_stride);
                    GPtr<const uint16_t> us = as_gptr<const uint16_t>(d->eu_s + static_cast<uint64_t>(eid) * d->eg_s_stride);
                    for (uint32_t g4 = g4_beg; g4 < g4_end; ++g4) {
                        const uint32_t r = blk * 32u + g4 * 8u + hw;
                        float ag = 0.0f, au = 0.0f;
                        if (r < d->ff_local) {
                            const uint32_t roff = r * wrow_bytes;
                            for (uint32_t b = sub; b < nb_d; b += 64u) {
                                const uint32_t b1 = b + 32u;
                                const bool has1 = (b1 < nb_d);
                                const uint4 wgv0 = mubuf_x4_nt(srd_g, roff + b * 16u);
                                const uint4 wuv0 = mubuf_x4_nt(srd_u, roff + b * 16u);
                                const uint4 wgv1 = has1 ? mubuf_x4_nt(srd_g, roff + b1 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                                const uint4 wuv1 = has1 ? mubuf_x4_nt(srd_u, roff + b1 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                                const uint16_t gsc0 = gs[static_cast<uint64_t>(r) * nb_d + b];
                                const uint16_t usc0 = us[static_cast<uint64_t>(r) * nb_d + b];
                                const uint16_t gsc1 = has1 ? gs[static_cast<uint64_t>(r) * nb_d + b1] : 0u;
                                const uint16_t usc1 = has1 ? us[static_cast<uint64_t>(r) * nb_d + b1] : 0u;
                                const uint4 xv0 = sm_efq[b];
                                const float xs0 = sm_efs[b * 2u];
                                int32_t dg0 = dot8(wgv0.x, xv0.x); dg0 = dot8(wgv0.y, xv0.y, dg0); dg0 = dot8(wgv0.z, xv0.z, dg0); dg0 = dot8(wgv0.w, xv0.w, dg0);
                                ag = fmaf(static_cast<float>(dg0), f16(gsc0) * xs0, ag);
                                int32_t du0 = dot8(wuv0.x, xv0.x); du0 = dot8(wuv0.y, xv0.y, du0); du0 = dot8(wuv0.z, xv0.z, du0); du0 = dot8(wuv0.w, xv0.w, du0);
                                au = fmaf(static_cast<float>(du0), f16(usc0) * xs0, au);
                                if (has1) {
                                    const uint4 xv1 = sm_efq[b1];
                                    const float xs1 = sm_efs[b1 * 2u];
                                    int32_t dg1 = dot8(wgv1.x, xv1.x); dg1 = dot8(wgv1.y, xv1.y, dg1); dg1 = dot8(wgv1.z, xv1.z, dg1); dg1 = dot8(wgv1.w, xv1.w, dg1);
                                    ag = fmaf(static_cast<float>(dg1), f16(gsc1) * xs1, ag);
                                    int32_t du1 = dot8(wuv1.x, xv1.x); du1 = dot8(wuv1.y, xv1.y, du1); du1 = dot8(wuv1.z, xv1.z, du1); du1 = dot8(wuv1.w, xv1.w, du1);
                                    au = fmaf(static_cast<float>(du1), f16(usc1) * xs1, au);
                                }
                            }
                        }
                        ag = warp32_sum(ag);
                        au = warp32_sum(au);
                        if (sub == 0u) sm_act[(split4_gu ? 0u : (g4 * 8u)) + hw] = (ag / (1.0f + __expf(-ag))) * au;
                    }
                } else if (sub == 0u) {
                    for (uint32_t g4 = g4_beg; g4 < g4_end; ++g4) sm_act[(split4_gu ? 0u : (g4 * 8u)) + hw] = 0.0f;
                }
                __syncthreads();
                if (split4_gu) {
                    GPtr<float> efq_f = as_gptr<float>(d->efq) + blk_id * 32u;
                    if (tid < 8u) st_f32_glc(efq_f + g4_beg * 8u + tid, sm_act[tid]);
                    __syncthreads();
                    if (tid == 0u) {
                        GPtr<uint32_t> cnt_p = as_gptr<uint32_t>(d->efq + 7168ull) + blk_id;
                        sm_act[16] = __uint_as_float(__atomic_fetch_add(cnt_p, 1u, __ATOMIC_RELAXED));
                    }
                    __syncthreads();
                    if ((__float_as_uint(sm_act[16]) & 3u) == 3u && tid < 32u) {
                        const uint32_t c = blk * 32u + tid;
                        const __amdgpu_buffer_rsrc_t srd_ef = make_srd(d->efq + static_cast<uint64_t>(blk_id) * 128ull);
                        const float v = (c < d->ff_local)
                            ? (((tid >> 3) == g4_beg) ? sm_act[tid & 7u] : mubuf_f32_glc(srd_ef, tid << 2))
                            : 0.0f;
                        uint8_t* eq_j = reinterpret_cast<uint8_t*>(d->eq) + static_cast<uint64_t>(j) * nb_ff * 16u;
                        float* es_j = reinterpret_cast<float*>(d->es) + static_cast<uint64_t>(j) * nb_ff * 2u;
                        quant_sub4_32(blk, c, d->ff_local, v, eq_j, es_j, tid);
                    }
                } else if (tid < 32u) {
                    const uint32_t c = blk * 32u + tid;
                    uint8_t* eq_j = reinterpret_cast<uint8_t*>(d->eq) + static_cast<uint64_t>(j) * nb_ff * 16u;
                    float* es_j = reinterpret_cast<float*>(d->es) + static_cast<uint64_t>(j) * nb_ff * 2u;
                    quant_sub4_32(blk, c, d->ff_local, (c < d->ff_local) ? sm_act[tid] : 0.0f, eq_j, es_j, tid);
                }
                __syncthreads();
            }
        }
        if (!bar_glc(d->bar_base, 1u, nwg, sense, status)) return;
    }
    VJ_PROF_STAMP(&d->prof_va, 2u, wg, tid);

    // Phase 4 (240/240 WGs = 100% GPU!) + DIRECT FP16 BAR0 peer push in epilogue (DELETES pre-AR bar_glc!)
    const uint32_t ep_moe = (d->ar_desc && tok_ep) ? (tok_ep + d->ar_idx) : 0u;
    bool moe_pushed = false;
    {
        auto* s_eq_b = s_pool;                                           // 2048 B
        auto* s_es = reinterpret_cast<float*>(s_pool + 2048u);           // 1024 B
        auto* s_xq_b = reinterpret_cast<int8_t*>(s_pool + 3072u);        // 256 B
        auto* s_xs = reinterpret_cast<float*>(s_pool + 3328u);           // 32 B
        auto (*s_wred)[8] = reinterpret_cast<float (*)[8]>(s_pool + 3360u); // 128 B
        auto* s_ard = reinterpret_cast<vegajet::vmar::ArTileDesc*>(s_pool + 3504u); // 112 B
        const uint32_t* s_eids = reinterpret_cast<const uint32_t*>(s_pool + 8960u);
        const float* s_wts = reinterpret_cast<const float*>(s_pool + 9088u);
        const uint32_t tot_eb = d->top_k * nb_ff;
        const __amdgpu_buffer_rsrc_t srd_eq = make_srd(d->eq);
        const __amdgpu_buffer_rsrc_t srd_es = make_srd(d->es);
        uint4* s_eq_w = reinterpret_cast<uint4*>(s_eq_b);
        for (uint32_t eb = tid; eb < tot_eb; eb += kThreads) s_eq_w[eb] = mubuf_x4_glc(srd_eq, eb << 4);
        for (uint32_t i = tid; i < tot_eb * 2u; i += kThreads) s_es[i] = mubuf_f32_glc(srd_es, i << 2);
        if (d->sh_ff > 0u && hw < nb_sh) {
            const __amdgpu_buffer_rsrc_t srd_sh = make_srd(d->efs);
            const uint32_t c = hw * 32u + sub;
            const float v = (c < d->sh_ff) ? mubuf_f32_glc(srd_sh, c << 2) : 0.0f;
            quant_q8_32(hw, c, d->sh_ff, v, s_xq_b, s_xs, sub);
        }
        if (d->ar_desc != 0ull && tid < sizeof(vegajet::vmar::ArTileDesc) / 4u) {
            reinterpret_cast<uint32_t*>(s_ard)[tid] = as_gptr<const uint32_t>(d->ar_desc)[tid];
        }
        __syncthreads();
        if (d->ar_desc != 0ull) {
            if (tid == 0u && ep_moe != 0u) s_ard->epoch = ep_moe;
            __syncthreads();
            const uint32_t tiles = vegajet::vmar::ar_tiles(*s_ard);
            const uint32_t row_stride = vegajet::vmar::ar_row_stride(*s_ard);
            moe_pushed = ((s_ard->reserved[0] & vegajet::vmar::kArFlagFp16Wire) != 0u) &&
                         (s_ard->n > 1u) && (s_ard->n <= 4u) && (s_ard->rows == cols) && (tiles <= nwg) &&
                         ((s_ard->rows & 7u) == 0u) && ((s_ard->tile_rows & 7u) == 0u) && ((row_stride & 7u) == 0u);
        }
        typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
        const uint32_t pairs_row = moe_pushed ? (vegajet::vmar::ar_row_stride(*s_ard) >> 1) : 0u;
        const uint64_t bank_p = moe_pushed ? (static_cast<uint64_t>(s_ard->epoch & 1u) * s_ard->n * pairs_row) : 0ull;
        VJ_PROF_STAMP(&d->prof_va, 3u, wg, tid);

        const uint4* s_eq = reinterpret_cast<const uint4*>(s_eq_b);
        uint4* s_xq = reinterpret_cast<uint4*>(s_xq_b);
#if VJ_DENSE_W4
        if (d->sh_ff > 0u) {
            const uint32_t n16_sh_p = d->sh_ff >> 4;
            for (uint32_t i = tid; i < n16_sh_p; i += kThreads) s_xq[i] = perm_x16_for_w4(s_xq[i]);
            __syncthreads();
        }
#endif
        const uint32_t wrow_bytes = nb_ff * 16u;
        const uint32_t sub8 = lane & 7u, r_in_w = lane >> 3;
        const float sw_v = d->shg_w ? ld_f32_glc_pipe(as_gptr<const float>(d->sh_wt)) : 1.0f;
        const __amdgpu_buffer_rsrc_t srd_sd = make_srd(d->sd_w);
        GPtr<const uint16_t> sds = as_gptr<const uint16_t>(d->sd_s);
        GPtr<float> fo = as_gptr<float>(d->fo);
        const uint32_t n16_sh = d->sh_ff >> 4;
        for (uint32_t r_base = wg * 8u; r_base < cols; r_base += nwg * 8u) {
            const uint32_t r = r_base + r_in_w;
            float wa = 0.0f;
            if (r < cols) {
                const uint32_t roff = r * wrow_bytes;
                for (uint32_t j = wave; j < d->top_k; j += 8u) {
                    const uint32_t j1 = j + 4u;
                    const uint32_t eid0 = s_eids[j];
                    const uint32_t eid1 = (j1 < d->top_k) ? s_eids[j1] : d->experts;
                    const bool ok0 = (eid0 < d->experts) && (sub8 < nb_ff);
                    const bool ok1 = (eid1 < d->experts) && (sub8 < nb_ff);
                    const uint4 wv0 = ok0 ? mubuf_x4_nt(make_srd(d->ed_w + static_cast<uint64_t>(eid0) * d->ed_w_stride), roff + sub8 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 wv1 = ok1 ? mubuf_x4_nt(make_srd(d->ed_w + static_cast<uint64_t>(eid1) * d->ed_w_stride), roff + sub8 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                    const uint16_t sc0 = ok0 ? as_gptr<const uint16_t>(d->ed_s + static_cast<uint64_t>(eid0) * d->ed_s_stride)[static_cast<uint64_t>(r) * nb_ff + sub8] : 0u;
                    const uint16_t sc1 = ok1 ? as_gptr<const uint16_t>(d->ed_s + static_cast<uint64_t>(eid1) * d->ed_s_stride)[static_cast<uint64_t>(r) * nb_ff + sub8] : 0u;
                    if (eid0 < d->experts) {
                        float aj0 = 0.0f;
                        if (sub8 < nb_ff) {
                            const uint4 xv0 = s_eq[j * nb_ff + sub8];
                            int32_t dp0 = dot8(wv0.x, xv0.x); dp0 = dot8(wv0.y, xv0.y, dp0); dp0 = dot8(wv0.z, xv0.z, dp0); dp0 = dot8(wv0.w, xv0.w, dp0);
                            aj0 = static_cast<float>(dp0) * (f16(sc0) * s_es[(j * nb_ff + sub8) * 2u]);
                        }
                        aj0 += __shfl_xor(aj0, 4, 8); aj0 += __shfl_xor(aj0, 2, 8); aj0 += __shfl_xor(aj0, 1, 8);
                        wa = fmaf(s_wts[j], aj0, wa);
                    }
                    if (eid1 < d->experts) {
                        float aj1 = 0.0f;
                        if (sub8 < nb_ff) {
                            const uint4 xv1 = s_eq[j1 * nb_ff + sub8];
                            int32_t dp1 = dot8(wv1.x, xv1.x); dp1 = dot8(wv1.y, xv1.y, dp1); dp1 = dot8(wv1.z, xv1.z, dp1); dp1 = dot8(wv1.w, xv1.w, dp1);
                            aj1 = static_cast<float>(dp1) * (f16(sc1) * s_es[(j1 * nb_ff + sub8) * 2u]);
                        }
                        aj1 += __shfl_xor(aj1, 4, 8); aj1 += __shfl_xor(aj1, 2, 8); aj1 += __shfl_xor(aj1, 1, 8);
                        wa = fmaf(s_wts[j1], aj1, wa);
                    }
                }
                if (wave == 0u && d->sh_ff > 0u) {
                    float ash = 0.0f;
#if VJ_DENSE_W4
                    for (uint32_t b = sub8; b < nb_sh; b += 8u) {
                        const uint4 wv = mubuf_x4_nt(srd_sd, r * (d->sh_ff >> 1) + (b << 4));
                        ash = fmaf(static_cast<float>(dot32_w4_a8(wv, s_xq[b * 2u], s_xq[b * 2u + 1u])),
                                   f16(sds[static_cast<uint64_t>(r) * nb_sh + b]) * s_xs[b], ash);
                    }
#else
                    for (uint32_t t = sub8; t < n16_sh; t += 8u) {
                        const uint4 wv = mubuf_x4_nt(srd_sd, r * d->sh_ff + (t << 4));
                        const uint4 xv = s_xq[t];
                        const uint32_t b = t >> 1;
                        int32_t dp = dot4(wv.x, xv.x); dp = dot4(wv.y, xv.y, dp); dp = dot4(wv.z, xv.z, dp); dp = dot4(wv.w, xv.w, dp);
                        ash = fmaf(static_cast<float>(dp), f16(sds[static_cast<uint64_t>(r) * nb_sh + b]) * s_xs[b], ash);
                    }
#endif
                    ash += __shfl_xor(ash, 4, 8); ash += __shfl_xor(ash, 2, 8); ash += __shfl_xor(ash, 1, 8);
                    wa = fmaf(sw_v, ash, wa);
                }
            }
            if (sub8 == 0u) s_wred[wave][r_in_w] = wa;
            __syncthreads();
            if (tid < 8u && (r_base + tid) < cols) {
                const float fv = s_wred[0][tid] + s_wred[1][tid] + s_wred[2][tid] + s_wred[3][tid];
                fo[r_base + tid] = fv;
                s_wred[0][tid] = fv;
            }
            __syncthreads();
            if (moe_pushed && tid == 0u) {
                const __half2 h0 = __float22half2_rn(make_float2(s_wred[0][0], s_wred[0][1]));
                const __half2 h1 = __float22half2_rn(make_float2(s_wred[0][2], s_wred[0][3]));
                const __half2 h2 = __float22half2_rn(make_float2(s_wred[0][4], s_wred[0][5]));
                const __half2 h3 = __float22half2_rn(make_float2(s_wred[0][6], s_wred[0][7]));
                const u32x4 pv = {
                    *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)
                };
                const uint32_t q_off = r_base >> 3;
                for (uint32_t c = 0u; c < s_ard->n; ++c) {
                    if (c == s_ard->me) continue;
                    GPtr<uint32_t> dst = as_gptr<uint32_t>(s_ard->peer_rx[c]) + bank_p + static_cast<uint64_t>(s_ard->me) * pairs_row;
                    __builtin_nontemporal_store(pv, reinterpret_cast<GPtr<u32x4>>(dst) + q_off);
                }
            }
            __syncthreads();
        }
    }
    if (!moe_pushed) {
        if (!bar_glc(d->bar_base, 0u, nwg, sense + 4u, status)) return;
    }
    VJ_PROF_STAMP(&d->prof_va, 4u, wg, tid);
    if (d->ar_desc != 0ull) {
        const uint64_t inj_va = (d->hc > 1u) ? (d->li_ffn + static_cast<uint64_t>(d->hc_rank) * 4ull) : 0ull;
        ar_tile_hcpost_ss(d->ar_desc, ep_moe, d->hc_buf, inj_va, d->hc_ss_va,
                          d->hc, d->d, d->bar_base, 1u, sense + 4u, wg, nwg, status, false, moe_pushed);
    } else if (d->hc > 1u) {
        GPtr<const float> inj = as_gptr<const float>(d->li_ffn + static_cast<uint64_t>(d->hc_rank) * 4ull);
        GPtr<const float> fo = as_gptr<const float>(d->fo);
        GPtr<float> hc = as_gptr<float>(d->hc_buf);
        const uint32_t tot = d->hc * cols;
        for (uint32_t i = wg * kThreads + tid; i < tot; i += nwg * kThreads) {
            const uint32_t s = i / cols, c = i % cols;
            const float w = 2.0f / (1.0f + __expf(-ld_f32_glc_pipe(&inj[s]) * (1.0f / static_cast<float>(d->hc))));
            hc[i] = fmaf(ld_f32_glc_pipe(&fo[c]), w, hc[i]);
        }
    }
#if VJ_PROF_ENABLED
    if (__builtin_expect(*reinterpret_cast<const volatile uint64_t*>(&d->prof_va) != 0ull, 0)) {
        if (!bar_glc(d->bar_base, 1u, nwg, sense + 8u, status)) return;
        VJ_PROF_STAMP(&d->prof_va, 5u, wg, tid);
    }
#endif
}

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_moe_straight(const MoeStraightDesc* __restrict__ d, uint32_t /*pad*/, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = (sense_in & 3u) + 1u;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    const uint32_t cols = d->d, nb_d = cols >> 5;
    const uint32_t nb_ff = (d->ff_local + 31u) >> 5;
    const uint32_t nb_sh = d->sh_ff >> 5;
    __shared__ alignas(16) uint8_t s_pool[9216];  // 9 KB reused across phases -> 4 WGs/CU (240 WGs)!
    asm volatile("buffer_wbinvl1" ::: "memory");

    if (!moe_phase1_phase2_device(d, s_pool, wg, nwg, tid, wave, lane, sense, status)) return;

    // Generic fallback path (TP=1 or ff_local > 256):
    // Phase 3: Fused Routed Q4Dot8 Gate+Up -> SiLU*Up -> Sub4Activation in registers
    {
        auto* sm_efq_b = s_pool;                                         // 1024 B
        auto* sm_efs = reinterpret_cast<float*>(s_pool + 1024u);         // 512 B
        auto* sm_act = reinterpret_cast<float*>(s_pool + 1536u);         // 128 B
        const auto* xf = reinterpret_cast<const float*>(d->fcur);
        for (uint32_t b = hw; b < nb_d; b += 8u) {
            const uint32_t c = b * 32u + sub;
            quant_sub4_32(b, c, cols, (c < cols) ? xf[c] : 0.0f, sm_efq_b, sm_efs, sub);
        }
        __syncthreads();
        const uint4* sm_efq = reinterpret_cast<const uint4*>(sm_efq_b);
        const uint32_t total_tiles = d->top_k * nb_ff;
        const uint32_t wrow_bytes = nb_d * 16u;
        const uint32_t* s_eids = reinterpret_cast<const uint32_t*>(s_pool + 8960u);
        for (uint32_t tile = wg; tile < total_tiles; tile += nwg) {
            const uint32_t j = tile / nb_ff;
            const uint32_t blk = tile % nb_ff;
            const uint32_t eid = __builtin_amdgcn_readfirstlane(s_eids[j]);
            if (eid >= d->experts) continue;
            const __amdgpu_buffer_rsrc_t srd_g = make_srd(d->eg_w + static_cast<uint64_t>(eid) * d->eg_w_stride);
            const __amdgpu_buffer_rsrc_t srd_u = make_srd(d->eu_w + static_cast<uint64_t>(eid) * d->eg_w_stride);
            GPtr<const uint16_t> gs = as_gptr<const uint16_t>(d->eg_s + static_cast<uint64_t>(eid) * d->eg_s_stride);
            GPtr<const uint16_t> us = as_gptr<const uint16_t>(d->eu_s + static_cast<uint64_t>(eid) * d->eg_s_stride);
            for (uint32_t g4 = 0u; g4 < 4u; ++g4) {
                const uint32_t r = blk * 32u + g4 * 8u + hw;
                float ag = 0.0f, au = 0.0f;
                if (r < d->ff_local) {
                    const uint32_t roff = r * wrow_bytes;
                    for (uint32_t b = sub; b < nb_d; b += 32u) {
                        const uint4 xv = sm_efq[b];
                        const float xs = sm_efs[b * 2u];
                        const uint4 wgv = mubuf_x4_nt(srd_g, roff + b * 16u);
                        int32_t dg = dot8(wgv.x, xv.x); dg = dot8(wgv.y, xv.y, dg); dg = dot8(wgv.z, xv.z, dg); dg = dot8(wgv.w, xv.w, dg);
                        ag = fmaf(static_cast<float>(dg), f16(gs[static_cast<uint64_t>(r) * nb_d + b]) * xs, ag);
                        const uint4 wuv = mubuf_x4_nt(srd_u, roff + b * 16u);
                        int32_t du = dot8(wuv.x, xv.x); du = dot8(wuv.y, xv.y, du); du = dot8(wuv.z, xv.z, du); du = dot8(wuv.w, xv.w, du);
                        au = fmaf(static_cast<float>(du), f16(us[static_cast<uint64_t>(r) * nb_d + b]) * xs, au);
                    }
                }
                ag = warp32_sum(ag);
                au = warp32_sum(au);
                if (sub == 0u) sm_act[g4 * 8u + hw] = (ag / (1.0f + __expf(-ag))) * au;
                __syncthreads();
            }
            if (tid < 32u) {
                const uint32_t c = blk * 32u + tid;
                uint8_t* eq_j = reinterpret_cast<uint8_t*>(d->eq) + static_cast<uint64_t>(j) * nb_ff * 16u;
                float* es_j = reinterpret_cast<float*>(d->es) + static_cast<uint64_t>(j) * nb_ff * 2u;
                quant_sub4_32(blk, c, d->ff_local, (c < d->ff_local) ? sm_act[tid] : 0.0f, eq_j, es_j, tid);
            }
            __syncthreads();
        }
    }
    // Phase 3b: Shared expert Fused Gate+Up -> SiLU*Up -> Q8 (quantizes d->fcur directly into LDS!)
    if (d->sh_ff > 0u) {
        auto* sm_xq_b = reinterpret_cast<int8_t*>(s_pool);               // 2048 B
        auto* sm_xd = reinterpret_cast<float*>(s_pool + 2048u);          // 256 B
        auto* sm_sact = reinterpret_cast<float*>(s_pool + 2304u);        // 128 B
        const __amdgpu_buffer_rsrc_t srd_xf = make_srd(d->fcur);
        for (uint32_t b = hw; b < nb_d; b += 8u) {
            const uint32_t c = b * 32u + sub;
            quant_q8_32(b, c, cols, (c < cols) ? mubuf_f32_glc(srd_xf, c << 2) : 0.0f, sm_xq_b, sm_xd, sub);
        }
        __syncthreads();
        uint4* sm_xq = reinterpret_cast<uint4*>(sm_xq_b);
#if VJ_DENSE_W4
        for (uint32_t i = tid; i < (cols >> 4); i += kThreads) sm_xq[i] = perm_x16_for_w4(sm_xq[i]);
        __syncthreads();
#endif
        const __amdgpu_buffer_rsrc_t srd_sg = make_srd(d->sg_w);
        const __amdgpu_buffer_rsrc_t srd_su = make_srd(d->su_w);
        const auto* sgs = reinterpret_cast<const uint16_t*>(d->sg_s);
        const auto* sus = reinterpret_cast<const uint16_t*>(d->su_s);
        for (uint32_t blk = wg; blk < nb_sh; blk += nwg) {
            for (uint32_t g4 = 0u; g4 < 4u; ++g4) {
                const uint32_t r = blk * 32u + g4 * 8u + hw;
                float ag = 0.0f, au = 0.0f;
#if VJ_DENSE_W4
                const uint32_t roff = r * (cols >> 1);
                for (uint32_t b = sub; b < nb_d; b += 32u) {
                    const uint4 x0 = sm_xq[b * 2u], x1 = sm_xq[b * 2u + 1u];
                    const float xs = sm_xd[b];
                    const uint4 wg0 = mubuf_x4_nt(srd_sg, roff + (b << 4));
                    const uint4 wu0 = mubuf_x4_nt(srd_su, roff + (b << 4));
                    ag = fmaf(static_cast<float>(dot32_w4_a8(wg0, x0, x1)), f16(sgs[static_cast<uint64_t>(r) * nb_d + b]) * xs, ag);
                    au = fmaf(static_cast<float>(dot32_w4_a8(wu0, x0, x1)), f16(sus[static_cast<uint64_t>(r) * nb_d + b]) * xs, au);
                }
#else
                const uint32_t roff = r * cols;
                for (uint32_t b = sub; b < nb_d; b += 32u) {
                    const uint4 x0 = sm_xq[b * 2u], x1 = sm_xq[b * 2u + 1u];
                    const float xs = sm_xd[b];
                    const uint4 wg0 = mubuf_x4_nt(srd_sg, roff + (b << 5));
                    const uint4 wg1 = mubuf_x4_nt(srd_sg, roff + (b << 5) + 16u);
                    int32_t dg = dot4(wg0.x, x0.x); dg = dot4(wg0.y, x0.y, dg); dg = dot4(wg0.z, x0.z, dg); dg = dot4(wg0.w, x0.w, dg);
                    dg = dot4(wg1.x, x1.x, dg); dg = dot4(wg1.y, x1.y, dg); dg = dot4(wg1.z, x1.z, dg); dg = dot4(wg1.w, x1.w, dg);
                    ag = fmaf(static_cast<float>(dg), f16(sgs[static_cast<uint64_t>(r) * nb_d + b]) * xs, ag);
                    const uint4 wu0 = mubuf_x4_nt(srd_su, roff + (b << 5));
                    const uint4 wu1 = mubuf_x4_nt(srd_su, roff + (b << 5) + 16u);
                    int32_t du = dot4(wu0.x, x0.x); du = dot4(wu0.y, x0.y, du); du = dot4(wu0.z, x0.z, du); du = dot4(wu0.w, x0.w, du);
                    du = dot4(wu1.x, x1.x, du); du = dot4(wu1.y, x1.y, du); du = dot4(wu1.z, x1.z, du); du = dot4(wu1.w, x1.w, du);
                    au = fmaf(static_cast<float>(du), f16(sus[static_cast<uint64_t>(r) * nb_d + b]) * xs, au);
                }
#endif
                ag = warp32_sum(ag);
                au = warp32_sum(au);
                if (sub == 0u) sm_sact[g4 * 8u + hw] = (ag / (1.0f + __expf(-ag))) * au;
                __syncthreads();
            }
            if (tid < 32u) {
                quant_q8_32(blk, blk * 32u + tid, d->sh_ff, sm_sact[tid],
                            reinterpret_cast<int8_t*>(d->xq), reinterpret_cast<float*>(d->xs), tid);
            }
            __syncthreads();
        }
    }
    if (!bar_glc(d->bar_base, 0u, nwg, sense + 4u, status)) return;

    // Generic Phase 4 (8 rows/WG):
    {
        const uint32_t wrow_bytes = nb_ff * 16u;
        GPtr<float> fo = as_gptr<float>(d->fo);
        const float sw_v = d->shg_w ? ld_f32_glc_pipe(as_gptr<const float>(d->sh_wt)) : 1.0f;
        const __amdgpu_buffer_rsrc_t srd_sd = make_srd(d->sd_w);
        GPtr<const uint16_t> sds = as_gptr<const uint16_t>(d->sd_s);
        const __amdgpu_buffer_rsrc_t srd_xq = make_srd(d->xq);
        const __amdgpu_buffer_rsrc_t srd_xs = make_srd(d->xs);
        for (uint32_t r = wg * 8u + hw; r < cols; r += nwg * 8u) {
            const uint32_t* s_eids = reinterpret_cast<const uint32_t*>(s_pool + 8960u);
            const float* s_wts = reinterpret_cast<const float*>(s_pool + 9088u);
            float total_a = 0.0f;
            for (uint32_t j = 0u; j < d->top_k; ++j) {
                const uint32_t eid = __builtin_amdgcn_readfirstlane(s_eids[j]);
                if (eid >= d->experts) continue;
                const float wj = s_wts[j];
                const __amdgpu_buffer_rsrc_t srd_ed = make_srd(d->ed_w + static_cast<uint64_t>(eid) * d->ed_w_stride);
                GPtr<const uint16_t> eds = as_gptr<const uint16_t>(d->ed_s + static_cast<uint64_t>(eid) * d->ed_s_stride);
                const __amdgpu_buffer_rsrc_t srd_eq = make_srd(d->eq + static_cast<uint64_t>(j) * wrow_bytes);
                const __amdgpu_buffer_rsrc_t srd_es = make_srd(d->es + static_cast<uint64_t>(j) * nb_ff * 8u);
                const uint32_t roff = r * wrow_bytes;
                float aj = 0.0f;
                for (uint32_t b = sub; b < nb_ff; b += 32u) {
                    const uint4 wv = mubuf_x4_nt(srd_ed, roff + b * 16u);
                    const uint4 xv = mubuf_x4_glc(srd_eq, b * 16u);
                    const float xs = __uint_as_float(mubuf_u32_glc(srd_es, b * 8u));
                    int32_t dp = dot8(wv.x, xv.x); dp = dot8(wv.y, xv.y, dp); dp = dot8(wv.z, xv.z, dp); dp = dot8(wv.w, xv.w, dp);
                    aj = fmaf(static_cast<float>(dp), f16(eds[static_cast<uint64_t>(r) * nb_ff + b]) * xs, aj);
                }
                total_a = fmaf(wj, warp32_sum(aj), total_a);
            }
            if (d->sh_ff > 0u) {
                float ash = 0.0f;
#if VJ_DENSE_W4
                const uint32_t roff = r * (d->sh_ff >> 1);
                for (uint32_t b = sub; b < nb_sh; b += 32u) {
                    const uint4 w0 = mubuf_x4_nt(srd_sd, roff + (b << 4));
                    const uint4 x0 = perm_x16_for_w4(mubuf_x4_glc(srd_xq, b << 5));
                    const uint4 x1 = perm_x16_for_w4(mubuf_x4_glc(srd_xq, (b << 5) + 16u));
                    const float xs = __uint_as_float(mubuf_u32_glc(srd_xs, b << 2));
                    ash = fmaf(static_cast<float>(dot32_w4_a8(w0, x0, x1)), f16(sds[static_cast<uint64_t>(r) * nb_sh + b]) * xs, ash);
                }
#else
                const uint32_t roff = r * d->sh_ff;
                for (uint32_t b = sub; b < nb_sh; b += 32u) {
                    const uint4 w0 = mubuf_x4_nt(srd_sd, roff + (b << 5));
                    const uint4 w1 = mubuf_x4_nt(srd_sd, roff + (b << 5) + 16u);
                    const uint4 x0 = mubuf_x4_glc(srd_xq, b << 5);
                    const uint4 x1 = mubuf_x4_glc(srd_xq, (b << 5) + 16u);
                    const float xs = __uint_as_float(mubuf_u32_glc(srd_xs, b << 2));
                    int32_t dp = dot4(w0.x, x0.x); dp = dot4(w0.y, x0.y, dp); dp = dot4(w0.z, x0.z, dp); dp = dot4(w0.w, x0.w, dp);
                    dp = dot4(w1.x, x1.x, dp); dp = dot4(w1.y, x1.y, dp); dp = dot4(w1.z, x1.z, dp); dp = dot4(w1.w, x1.w, dp);
                    ash = fmaf(static_cast<float>(dp), f16(sds[static_cast<uint64_t>(r) * nb_sh + b]) * xs, ash);
                }
#endif
                total_a = fmaf(sw_v, warp32_sum(ash), total_a);
            }
            if (sub == 0u) fo[r] = total_a;
        }
    }
    if (!bar_glc(d->bar_base, 3u, nwg, sense, status)) return;

    // Phase 5: ArTile + inline HcPost
    moe_phase5_ar_hc_device(d, 4u, sense_in, sense, wg, nwg, tid, status);
}

// ====================================================================================================
// 4. STRAIGHT-LINE LM HEAD PERSISTENT SUPER-KERNEL (ZERO logits HBM2 write/read!)
//    - Optional HC pre-mix (output_hc_*)
//    - LDS-cached 4-SGPR MUBUF dwordx4 output.weight GEMV with in-register per-WG argmax
//    - 1-WG final argmax -> io.next + io.reserved[11] (+52 B)
// ====================================================================================================
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_head_straight(const HeadStraightDesc* __restrict__ d, uint32_t /*pos_in*/, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = (sense_in & 3u) + 1u;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    asm volatile("buffer_wbinvl1" ::: "memory");

    if (d->hc_out.hc > 1u) {
        if (!hc_norm_q8_240wg(d->hc_buf, 0ull, 0ull, d->hc_ss_va, d->hc_out, d->eps,
                              d->bar_base, 0u, sense, wg, nwg, tid, status)) return;
        if (!bar_glc(d->bar_base, 0u, nwg, sense, status)) return;
        mubuf_gemv_q8_1wg(d->hc_out.down_w, d->hc_out.down_s, d->hc_out.xq, d->hc_out.xd, d->hc_out.li,
                          d->hc_out.hc_rank, d->hc_out.hc * d->hc_out.d, wg, nwg, tid);
        if (!bar_glc(d->bar_base, 1u, nwg, sense, status)) return;
        hc_up_reduce_q8(d->hc_out, 0ull, d->hcq, d->hcs, 0ull, 0ull, wg, nwg, tid);
        if (!bar_glc(d->bar_base, 0u, nwg, sense + 4u, status)) return;
    }

    // Stream output.weight [vocab_local, d] Q8 with LDS-cached hcq/hcs and in-register argmax
    __shared__ uint4 s_xq[256];
    __shared__ float s_xd[128];
    __shared__ float s_bv[16];
    __shared__ uint32_t s_bi[16];
    const uint32_t cols = d->d, nb = cols >> 5;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(d->lm_w);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(d->hcq);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(d->hcs);
    for (uint32_t t = tid; t < (cols >> 4); t += kThreads) {
        const uint4 xv = mubuf_x4_glc(srd_x, t << 4);
#if VJ_DENSE_W4
        s_xq[t] = perm_x16_for_w4(xv);
#else
        s_xq[t] = xv;
#endif
    }
    for (uint32_t b = tid; b < nb; b += kThreads) s_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
    __syncthreads();

    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(d->lm_s);
    const uint32_t n16_lm = cols >> 4;
    float bv = -INFINITY, bv2 = -INFINITY;
    uint32_t bi = 0xffffffffu, bi2 = 0xffffffffu;
    for (uint32_t r = wg * 8u + hw; r < d->vocab_local; r += nwg * 8u) {
        GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
        float a = 0.0f;
#if VJ_DENSE_W4
        const uint32_t row_off = r * (cols >> 1);
        for (uint32_t b = sub; b < nb; b += 64u) {
            const uint32_t b1 = b + 32u;
            const bool h1 = (b1 < nb);
            const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 4));
            const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (b1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
            const uint16_t s0 = wdr[b];
            const uint16_t s1 = h1 ? wdr[b1] : 0u;
            a = fmaf(static_cast<float>(dot32_w4_a8(w0, s_xq[b * 2u], s_xq[b * 2u + 1u])), f16(s0) * s_xd[b], a);
            if (h1) a = fmaf(static_cast<float>(dot32_w4_a8(w1, s_xq[b1 * 2u], s_xq[b1 * 2u + 1u])), f16(s1) * s_xd[b1], a);
        }
#else
        const uint32_t row_off = r * cols;
        for (uint32_t t = sub; t < n16_lm; t += 128u) {
            const uint32_t t1 = t + 32u, t2 = t + 64u, t3 = t + 96u;
            const bool h1 = (t1 < n16_lm), h2 = (t2 < n16_lm), h3 = (t3 < n16_lm);
            const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (t << 4));
            const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w2 = h2 ? mubuf_x4_nt(srd_w, row_off + (t2 << 4)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w3 = h3 ? mubuf_x4_nt(srd_w, row_off + (t3 << 4)) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t b0 = t >> 1, b1 = t1 >> 1, b2 = t2 >> 1, b3 = t3 >> 1;
            const uint16_t s0 = wdr[b0];
            const uint16_t s1 = h1 ? wdr[b1] : 0u;
            const uint16_t s2 = h2 ? wdr[b2] : 0u;
            const uint16_t s3 = h3 ? wdr[b3] : 0u;
            const uint4 x0 = s_xq[t];
            int32_t d0 = dot4(w0.x, x0.x); d0 = dot4(w0.y, x0.y, d0); d0 = dot4(w0.z, x0.z, d0); d0 = dot4(w0.w, x0.w, d0);
            a = fmaf(static_cast<float>(d0), f16(s0) * s_xd[b0], a);
            if (h1) {
                const uint4 x1 = s_xq[t1];
                int32_t d1 = dot4(w1.x, x1.x); d1 = dot4(w1.y, x1.y, d1); d1 = dot4(w1.z, x1.z, d1); d1 = dot4(w1.w, x1.w, d1);
                a = fmaf(static_cast<float>(d1), f16(s1) * s_xd[b1], a);
            }
            if (h2) {
                const uint4 x2 = s_xq[t2];
                int32_t d2 = dot4(w2.x, x2.x); d2 = dot4(w2.y, x2.y, d2); d2 = dot4(w2.z, x2.z, d2); d2 = dot4(w2.w, x2.w, d2);
                a = fmaf(static_cast<float>(d2), f16(s2) * s_xd[b2], a);
            }
            if (h3) {
                const uint4 x3 = s_xq[t3];
                int32_t d3 = dot4(w3.x, x3.x); d3 = dot4(w3.y, x3.y, d3); d3 = dot4(w3.z, x3.z, d3); d3 = dot4(w3.w, x3.w, d3);
                a = fmaf(static_cast<float>(d3), f16(s3) * s_xd[b3], a);
            }
        }
#endif
        a = warp32_sum(a);
        if (sub == 0u) {
            if (a > bv || (a == bv && r < bi)) { bv2 = bv; bi2 = bi; bv = a; bi = r; }
            else if (a > bv2 || (a == bv2 && r < bi2)) { bv2 = a; bi2 = r; }
        }
    }
    if (sub == 0u) { s_bv[hw] = bv; s_bi[hw] = bi; s_bv[8u + hw] = bv2; s_bi[8u + hw] = bi2; }
    __syncthreads();
    if (tid == 0u) {
        float gv = -INFINITY, gv2 = -INFINITY;
        uint32_t gi = 0xffffffffu, gi2 = 0xffffffffu;
        for (uint32_t k = 0u; k < 16u; ++k) {
            const float cv = s_bv[k];
            const uint32_t ci = s_bi[k];
            if (ci == 0xffffffffu) continue;
            if (cv > gv || (cv == gv && ci < gi)) { gv2 = gv; gi2 = gi; gv = cv; gi = ci; }
            else if (ci != gi && (cv > gv2 || (cv == gv2 && ci < gi2))) { gv2 = cv; gi2 = ci; }
        }
        reinterpret_cast<float*>(d->part_val)[wg] = gv;
        reinterpret_cast<uint32_t*>(d->part_idx)[wg] = (gi == 0xffffffffu) ? 0xffffffffu : (gi + d->row0);
        reinterpret_cast<float*>(d->part_val)[nwg + wg] = gv2;
        reinterpret_cast<uint32_t*>(d->part_idx)[nwg + wg] = (gi2 == 0xffffffffu) ? 0xffffffffu : (gi2 + d->row0);
    }
    if (!bar_glc(d->bar_base, 3u, nwg, sense, status)) return;

    if (wg == 0u) {
        const __amdgpu_buffer_rsrc_t srd_pv = make_srd(d->part_val);
        const __amdgpu_buffer_rsrc_t srd_pi = make_srd(d->part_idx);
        float tv = -INFINITY, tv2 = -INFINITY;
        uint32_t ti = 0xffffffffu, ti2 = 0xffffffffu;
        const uint32_t n2 = nwg * 2u;
        for (uint32_t i = tid; i < n2; i += kThreads) {
            const float v = __uint_as_float(mubuf_u32_glc(srd_pv, i << 2));
            const uint32_t idx = mubuf_u32_glc(srd_pi, i << 2);
            if (idx == 0xffffffffu) continue;
            if (v > tv || (v == tv && idx < ti)) { tv2 = tv; ti2 = ti; tv = v; ti = idx; }
            else if (idx != ti && (v > tv2 || (v == tv2 && idx < ti2))) { tv2 = v; ti2 = idx; }
        }
        #pragma unroll
        for (uint32_t off = 32u; off > 0u; off >>= 1) {
            const float ov1 = __shfl_xor(tv, off, 64), ov2 = __shfl_xor(tv2, off, 64);
            const uint32_t oi1 = __shfl_xor(ti, off, 64), oi2 = __shfl_xor(ti2, off, 64);
            if (oi1 != 0xffffffffu) {
                if (ov1 > tv || (ov1 == tv && oi1 < ti)) { tv2 = tv; ti2 = ti; tv = ov1; ti = oi1; }
                else if (oi1 != ti && (ov1 > tv2 || (ov1 == tv2 && oi1 < ti2))) { tv2 = ov1; ti2 = oi1; }
            }
            if (oi2 != 0xffffffffu && oi2 != ti && (ov2 > tv2 || (ov2 == tv2 && oi2 < ti2))) { tv2 = ov2; ti2 = oi2; }
        }
        if (lane == 0u) { s_bv[wave] = tv; s_bi[wave] = ti; s_bv[4u + wave] = tv2; s_bi[4u + wave] = ti2; }
        __syncthreads();
        if (tid == 0u) {
            float gv = -INFINITY, gv2 = -INFINITY;
            uint32_t gi = 0xffffffffu, gi2 = 0xffffffffu;
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float cv = s_bv[w];
                const uint32_t ci = s_bi[w];
                if (ci == 0xffffffffu) continue;
                if (cv > gv || (cv == gv && ci < gi)) { gv2 = gv; gi2 = gi; gv = cv; gi = ci; }
                else if (ci != gi && (cv > gv2 || (cv == gv2 && ci < gi2))) { gv2 = cv; gi2 = ci; }
            }
            if (d->tp_n > 1u && d->peer_pair[d->me] != 0ull && d->peer_flag[d->me] != 0ull) {
                // Deterministic 16-byte (top1 + top2) BAR0 tropical semiring reduction across TP ranks!
                const uint32_t ep = (sense_in >> 2) ? (sense_in >> 2) : 1u;
                const uint32_t bank = (ep & 1u) * (d->tp_n * 2u);
                const ArgmaxPair mine1{gv, gi};
                const ArgmaxPair mine2{gv2, gi2};
                for (uint32_t c = 0u; c < d->tp_n; ++c) {
                    auto* dst = reinterpret_cast<ArgmaxPair*>(d->peer_pair[c]) + bank + d->me * 2u;
                    dst[0] = mine1;
                    dst[1] = mine2;
                }
                vegajet::vmar::ar_fence_system();
                for (uint32_t c = 0u; c < d->tp_n; ++c) {
                    __atomic_store_n(reinterpret_cast<uint32_t*>(d->peer_flag[c]) + d->me, ep, __ATOMIC_RELEASE);
                }
                constexpr uint64_t kTimeoutTicks = 200000000ULL;
                const uint64_t t0 = vegajet::vmar::ar_clock();
                bool ok = true;
                for (uint32_t c = 0u; c < d->tp_n && ok; ++c) {
                    const uint32_t* f = reinterpret_cast<const uint32_t*>(d->peer_flag[d->me]) + c;
                    while (static_cast<int32_t>(__atomic_load_n(f, __ATOMIC_ACQUIRE) - ep) < 0) {
                        if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks) { ok = false; break; }
                        vegajet::vmar::ar_pause();
                    }
                }
                if (!ok) {
                    if (status) atomicOr(status, 2u);
                    return;
                }
                asm volatile("buffer_wbinvl1" ::: "memory");
                vegajet::vmar::ar_fence_system();
                const uint32_t* rx = reinterpret_cast<const uint32_t*>(reinterpret_cast<const ArgmaxPair*>(d->peer_pair[d->me]) + bank);
                float best_v = -INFINITY, best_v2 = -INFINITY;
                uint32_t best_i = 0xffffffffu, best_i2 = 0xffffffffu;
                for (uint32_t c = 0u; c < d->tp_n * 2u; ++c) {
                    const uint32_t vb = vegajet::vmar::ar_load_rx_u32(rx + c * 2u);
                    const uint32_t ib = vegajet::vmar::ar_load_rx_u32(rx + c * 2u + 1u);
                    const float pv = __uint_as_float(vb);
                    if (ib == 0xffffffffu) continue;
                    if (pv > best_v || (pv == best_v && ib < best_i)) { best_v2 = best_v; best_i2 = best_i; best_v = pv; best_i = ib; }
                    else if (ib != best_i && (pv > best_v2 || (pv == best_v2 && ib < best_i2))) { best_v2 = pv; best_i2 = ib; }
                }
                gv = best_v; gi = best_i;
                gv2 = best_v2; gi2 = best_i2;
            }
            *reinterpret_cast<int32_t*>(d->out_next) = static_cast<int32_t>(gi);
            *reinterpret_cast<int32_t*>(d->out_next + 48ull) = static_cast<int32_t>(gi2);  // IoBlock::reserved[10]
            *reinterpret_cast<float*>(d->out_next + 52ull) = gv;                           // IoBlock::reserved[11]
        }
    }
}
