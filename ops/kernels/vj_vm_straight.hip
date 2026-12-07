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
__device__ __forceinline__ float wave_sum(float x) {
    x += __shfl_xor(x, 32, 64); x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 8, 64);  x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 2, 64);  x += __shfl_xor(x, 1, 64);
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
__device__ __forceinline__ uint32_t mubuf_u32_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, soff, 1);
}
__device__ __forceinline__ float ld_f32_glc(const float* p) {
    float v;
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ float ld_f32_glc_pipe(const float* p) {
    return ld_f32_glc(p);
}
__device__ __forceinline__ uint32_t ld_u32_glc(const uint32_t* p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint16_t ld_u16_glc(const uint16_t* p) {
    uint32_t v;
    asm volatile("global_load_ushort %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return static_cast<uint16_t>(v);
}

// L2-coherent grid barrier (matches vj_ornith_mega.hip grid_barrier_glc_only: ZERO __threadfence() / buffer_wbinvl1_vol!)
__device__ __forceinline__ bool bar_glc(uint64_t bar_base, uint32_t slot, uint32_t n_wgs, uint32_t sense, uint32_t* status) {
    uint32_t* bar = reinterpret_cast<uint32_t*>(bar_base + static_cast<uint64_t>(slot) * 128ull);
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncthreads();
    __shared__ uint32_t timed_out;
    if (threadIdx.x == 0u) {
        timed_out = 0u;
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
            if (!done) {
                timed_out = 1u;
                if (status) atomicOr(status, 2u);
            }
        }
    }
    __syncthreads();
    return timed_out == 0u;
}

// Coherent Q8 quantization of a 32-element half-wave
__device__ __forceinline__ void quant_q8_32(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                            int8_t* q, float* sc, uint32_t sub) {
    const float mx = warp32_max(fabsf(v));
    const float d = mx * (1.0f / 127.0f);
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    if (col < cols) q[col] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))));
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

// 4-SGPR MUBUF Q8 GEMV: 2-row/WG mode (2 Wave64s per row -> 130 WGs for 260 rows, zero 2x tail!)
__device__ __forceinline__ void mubuf_gemv_q8_2r(uint64_t w_va, uint64_t s_va, uint64_t x_va, uint64_t xd_va,
                                                 uint64_t y_va, uint32_t rows, uint32_t cols,
                                                 uint32_t wg, uint32_t nwg, uint32_t tid) {
    __shared__ float s_part[4];
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
    const auto* wd = reinterpret_cast<const uint16_t*>(s_va);
    auto* y = reinterpret_cast<float*>(y_va);
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t half_w = wave >> 1, local_t = tid & 127u;  // 2 rows/WG, 128 threads/row
    for (uint32_t r_base = wg * 2u; r_base < rows; r_base += nwg * 2u) {
        const uint32_t r = r_base + half_w;
        float a = 0.0f;
        if (r < rows) {
            const uint32_t row_off = r * cols;
            const uint16_t* wdr = wd + static_cast<uint64_t>(r) * nb;
            for (uint32_t t = local_t; t < n16; t += 128u) {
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
                                                  uint32_t wg, uint32_t nwg, uint32_t tid) {
    __shared__ float s_part[4];
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
    const auto* wd = reinterpret_cast<const uint16_t*>(s_va);
    auto* y = reinterpret_cast<float*>(y_va);
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    for (uint32_t r = wg; r < rows; r += nwg) {
        const uint32_t row_off = r * cols;
        const uint16_t* wdr = wd + static_cast<uint64_t>(r) * nb;
        float a = 0.0f;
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
        a = wave_sum(a);
        if (lane == 0u) s_part[wave] = a;
        __syncthreads();
        if (tid == 0u) y[r] = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        __syncthreads();
    }
}

// 4-SGPR MUBUF Q8 GEMV: 8-row/WG streaming (32-elem/iter, 8 v_dot4 per scale/FMA, LDS-cached x when cols<=4096)
__device__ __forceinline__ void mubuf_gemv_q8_8r(uint64_t w_va, uint64_t s_va, uint64_t x_va, uint64_t xd_va,
                                                 uint64_t y_va, uint32_t rows, uint32_t cols,
                                                 uint32_t wg, uint32_t nwg, uint32_t tid,
                                                 uint4* s_xq = nullptr, float* s_xd = nullptr) {
    const uint32_t nb = cols >> 5;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
    const bool use_lds = (s_xq != nullptr && s_xd != nullptr && cols <= 4096u);
    if (use_lds) {
        for (uint32_t t = tid; t < (cols >> 4); t += kThreads) s_xq[t] = mubuf_x4_glc(srd_x, t << 4);
        for (uint32_t b = tid; b < nb; b += kThreads) s_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
        __syncthreads();
    }
    const auto* wd = reinterpret_cast<const uint16_t*>(s_va);
    auto* y = reinterpret_cast<float*>(y_va);
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
        const uint32_t row_off = r * cols;
        const uint16_t* wdr = wd + static_cast<uint64_t>(r) * nb;
        float a = 0.0f;
        for (uint32_t b = sub; b < nb; b += 32u) {
            const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 5));
            const uint4 w1 = mubuf_x4_nt(srd_w, row_off + (b << 5) + 16u);
            const uint4 x0 = use_lds ? s_xq[b * 2u] : mubuf_x4_glc(srd_x, b << 5);
            const uint4 x1 = use_lds ? s_xq[b * 2u + 1u] : mubuf_x4_glc(srd_x, (b << 5) + 16u);
            const float xs = use_lds ? s_xd[b] : __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
            int32_t d = dot4(w0.x, x0.x);
            d = dot4(w0.y, x0.y, d);
            d = dot4(w0.z, x0.z, d);
            d = dot4(w0.w, x0.w, d);
            d = dot4(w1.x, x1.x, d);
            d = dot4(w1.y, x1.y, d);
            d = dot4(w1.z, x1.z, d);
            d = dot4(w1.w, x1.w, d);
            a = fmaf(static_cast<float>(d), f16(wdr[b]) * xs, a);
        }
        a = warp32_sum(a);
        if (sub == 0u) y[r] = a;
    }
    if (use_lds) __syncthreads();
}

// Fused HC pre-mix stage A: HcNorm + Q8 (and optional fused HcPost update of $hc in registers!)
__device__ __forceinline__ void hc_post_norm_q8(uint64_t hc_va, uint64_t mo_va, uint64_t prev_inj_va,
                                                const HcSiteDesc& hc, float eps,
                                                uint32_t wg, uint32_t nwg, uint32_t tid) {
    __shared__ float s_sum[4];
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t d = hc.d, nb = d >> 5;
    auto* hc_buf = reinterpret_cast<float*>(hc_va);
    const auto* mo = mo_va ? reinterpret_cast<const float*>(mo_va) : nullptr;
    const auto* inj = prev_inj_va ? reinterpret_cast<const float*>(prev_inj_va) : nullptr;
    const auto* nw = reinterpret_cast<const float*>(hc.norm_w);
    auto* xn = reinterpret_cast<float*>(hc.xn);
    auto* xq = reinterpret_cast<int8_t*>(hc.xq);
    auto* xd = reinterpret_cast<float*>(hc.xd);
    for (uint32_t s = wg; s < hc.hc; s += nwg) {
        const float pw = (mo && inj) ? (2.0f / (1.0f + __expf(-ld_f32_glc_pipe(&inj[s]) * (1.0f / static_cast<float>(hc.hc))))) : 0.0f;
        float* x = hc_buf + static_cast<uint64_t>(s) * d;
        float ss = 0.0f;
        for (uint32_t c = tid; c < d; c += kThreads) {
            float xv = ld_f32_glc_pipe(&x[c]);
            if (mo) {
                xv = fmaf(ld_f32_glc_pipe(&mo[c]), pw, xv);
                x[c] = xv;
            }
            ss = fmaf(xv, xv, ss);
        }
        ss = wave_sum(ss);
        if (lane == 0u) s_sum[wave] = ss;
        __syncthreads();
        const float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / static_cast<float>(d) + eps);
        const float* wr = nw + static_cast<uint64_t>(s) * d;
        float* xnr = xn + static_cast<uint64_t>(s) * d;
        int8_t* xqr = xq + static_cast<uint64_t>(s) * d;
        float* xdr = xd + static_cast<uint64_t>(s) * nb;
        for (uint32_t b = hw; b < nb; b += 8u) {
            const uint32_t c = b * 32u + sub;
            const float v = (c < d) ? (x[c] * inv * wr[c]) : 0.0f;
            if (c < d) xnr[c] = v;
            quant_q8_32(b, c, d, v, xqr, xdr, sub);
        }
        __syncthreads();
    }
}

// Fused HC pre-mix stage C: quantize silu(li/hc) into LDS + hc_up GEMV + HcReduce + Q8 (+ optional F32 & Sub4)!
// Eliminates HcActScale, g[hc*d] HBM2 buffer, HcReduce, and QuantizeF32(Sub4) — 4 ops -> 1 pass!
__device__ __forceinline__ void hc_up_reduce_q8(const HcSiteDesc& hc,
                                                uint64_t out_f32_va, uint64_t out_q8_va, uint64_t out_sc_va,
                                                uint64_t out_s4q_va, uint64_t out_s4s_va,
                                                uint32_t wg, uint32_t nwg, uint32_t tid) {
    __shared__ alignas(16) int8_t s_lq[512];
    __shared__ float s_ls[16];
    __shared__ float s_v[32];  // 32 channels reduced per WG -> quantize 1 block-32 directly!
    const uint32_t K = hc.hc_rank, nb_k = K >> 5, n16_k = K >> 4;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    // 1. Quantize silu(li[0..K-1] / hc) into LDS once per WG
    const auto* li = reinterpret_cast<const float*>(hc.li);
    for (uint32_t b = hw; b < nb_k; b += 8u) {
        const uint32_t c = b * 32u + sub;
        const float v = (c < K) ? vmm::hc_act_scale(ld_f32_glc_pipe(&li[c]), hc.hc) : 0.0f;
        quant_q8_32(b, c, K, v, s_lq, s_ls, sub);
    }
    __syncthreads();

    // 2. Each WG processes 32 output channels (1 block-32!) at a time:
    //    4 Wave64s x 4 streams/wave (16 lanes/stream) -> wave64-register reduction across all 4 streams (ZERO inner __syncthreads()!)
    const uint32_t d = hc.d, nb_d = d >> 5;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(hc.up_w);
    const auto* xn = reinterpret_cast<const float*>(hc.xn);
    const auto* wd = reinterpret_cast<const uint16_t*>(hc.up_s);
    auto* of32 = out_f32_va ? reinterpret_cast<float*>(out_f32_va) : nullptr;
    auto* oq8 = reinterpret_cast<int8_t*>(out_q8_va);
    auto* osc = reinterpret_cast<float*>(out_sc_va);
    auto* os4q = out_s4q_va ? reinterpret_cast<uint8_t*>(out_s4q_va) : nullptr;
    auto* os4s = out_s4s_va ? reinterpret_cast<float*>(out_s4s_va) : nullptr;

    const uint32_t sub16 = tid & 15u, row_in_wg = tid >> 4;  // 16 rows in parallel (4 channels x 4 streams)
    const float inv_hc = 1.0f / static_cast<float>(hc.hc);
    for (uint32_t blk = wg; blk < nb_d; blk += nwg) {
        // 32 channels split into 8 mini-batches of 4 channels (each 4 channels x 4 streams = 16 rows = 256 threads!)
        for (uint32_t mb = 0u; mb < 8u; ++mb) {
            const uint32_t ch = blk * 32u + mb * 4u + (row_in_wg >> 2);
            const uint32_t s = row_in_wg & 3u;
            const uint32_t row = s * d + ch;
            float a = 0.0f;
            if (sub16 < n16_k && s < hc.hc && ch < d) {
                const uint4 wv = mubuf_x4_nt(srd_w, row * K + (sub16 << 4));
                const uint4 xv = *reinterpret_cast<const uint4*>(s_lq + (sub16 << 4));
                const uint32_t bk = sub16 >> 1;
                int32_t dp = dot4(wv.x, xv.x);
                dp = dot4(wv.y, xv.y, dp);
                dp = dot4(wv.z, xv.z, dp);
                dp = dot4(wv.w, xv.w, dp);
                a = static_cast<float>(dp) * (f16(wd[static_cast<uint64_t>(row) * nb_k + bk]) * s_ls[bk]);
            }
            a += __shfl_xor(a, 8, 16);
            a += __shfl_xor(a, 4, 16);
            a += __shfl_xor(a, 2, 16);
            a += __shfl_xor(a, 1, 16);
            // Lane 0 of each 16-lane group has g[s, ch]; combine across 4 streams in LDS!
            __shared__ float s_g[16];
            if (sub16 == 0u) s_g[row_in_wg] = (s < hc.hc && ch < d) ? (ld_f32_glc(&xn[row]) / (1.0f + __expf(-a))) : 0.0f;
            __syncthreads();
            if (tid < 4u) {
                const uint32_t c_loc = mb * 4u + tid;
                s_v[c_loc] = (s_g[tid * 4u + 0u] + s_g[tid * 4u + 1u] + s_g[tid * 4u + 2u] + s_g[tid * 4u + 3u]) * inv_hc;
            }
            __syncthreads();
        }
        // First 32 threads quantize the 32 channels in registers -> Q8 + optional F32 + optional Sub4!
        if (tid < 32u) {
            const uint32_t col = blk * 32u + tid;
            const float v = s_v[tid];
            if (of32 && col < d) of32[col] = v;
            quant_q8_32(blk, col, d, v, oq8, osc, tid);
            if (os4q && os4s) quant_sub4_32(blk, col, d, v, os4q, os4s, tid);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void ar_tile_straight(uint64_t ar_va, uint32_t epoch_ovr, uint32_t wg, uint32_t nwg, uint32_t tid, uint32_t* status) {
    __shared__ vegajet::vmar::ArTileDesc d;
    if (tid < sizeof(vegajet::vmar::ArTileDesc) / 4u) {
        reinterpret_cast<uint32_t*>(&d)[tid] = reinterpret_cast<const uint32_t*>(ar_va)[tid];
    }
    __syncthreads();
    if (tid == 0u && epoch_ovr) d.epoch = epoch_ovr;
    __syncthreads();
    const uint32_t tiles = vegajet::vmar::ar_tiles(d);
    for (uint32_t t = wg; t < tiles; t += nwg) {
        vegajet::vmar::ar_push_tile(d, t, tid, kThreads);
        __syncthreads();
        if (tid == 0u) vegajet::vmar::ar_post_flags(d, t);
    }
    __shared__ uint32_t ar_ok;
    for (uint32_t t = wg; t < tiles; t += nwg) {
        if (tid == 0u) ar_ok = vegajet::vmar::ar_wait_tile(d, t) ? 1u : 0u;
        __syncthreads();
        if (!ar_ok) { if (tid == 0u && status) atomicOr(status, 2u); return; }
        vegajet::vmar::ar_reduce_tile(d, t, tid, kThreads);
        __syncthreads();
    }
}

}  // namespace

// ====================================================================================================
// 0. STRAIGHT-LINE PLE INJECTION KERNEL (dispatched only on PLE table layers, e.g. 2/40 layers)
// ====================================================================================================
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_ple_straight(const GdnStraightDesc* __restrict__ d, uint32_t /*pos_in*/, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = sense_in & 3u;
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
    __shared__ float s_red[12];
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
        float ss = 0.0f;
        for (uint32_t i = tid; i < dm; i += kThreads) {
            const float gv = ld_f32_glc(reinterpret_cast<const float*>(d->ple_pv) + i) * gate;
            reinterpret_cast<float*>(d->ple_pg)[s * dm + i] = gv;
            ss = fmaf(gv, gv, ss);
        }
        ss = wave_sum(ss);
        if (lane == 0u) s_red[wave] = ss;
        __syncthreads();
        const float inv_c = vmm::rms_inv(s_red[0] + s_red[1] + s_red[2] + s_red[3], dm, d->eps);
        for (uint32_t i = tid; i < dm; i += kThreads) {
            const float gv = reinterpret_cast<float*>(d->ple_pg)[s * dm + i];
            reinterpret_cast<float*>(d->ple_pn)[s * dm + i] = gv * inv_c * reinterpret_cast<const float*>(d->ple_cnw)[s * dm + i];
        }
        __syncthreads();
    }
    if (!bar_glc(d->bar_base, 2u, nwg, sense, status)) return;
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
    const uint32_t sense = sense_in & 3u;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    __shared__ uint4 s_gemv_xq[256];
    __shared__ float s_gemv_xd[128];
    asm volatile("buffer_wbinvl1" ::: "memory");  // 1x launch-entry L1D flush only!

    // Stage 1 (stage=0: hc_attn_pre) -> GDN -> Stage 3 (stage=1: fused HcPost + hc_ffn_pre)
    for (uint32_t stage = 0u; stage < 2u; ++stage) {
        const HcSiteDesc& hc = (stage == 0u) ? d->hc_attn : d->hc_ffn;
        const uint64_t mo_va = (stage == 0u) ? 0ull : d->mo;
        const uint64_t inj_va = (stage == 0u) ? 0ull : (d->hc_attn.li + static_cast<uint64_t>(d->hc_attn.hc_rank) * 4ull);
        const uint32_t s_cur = (stage == 0u) ? sense : (sense + 4u);
        const uint32_t b_off = (stage == 0u) ? 4u : 3u;
        hc_post_norm_q8(d->hc_buf, mo_va, inj_va, hc, d->eps, wg, nwg, tid);
        if (!bar_glc(d->bar_base, b_off, nwg, s_cur, status)) return;
        mubuf_gemv_q8_1wg(hc.down_w, hc.down_s, hc.xq, hc.xd, hc.li,
                          hc.hc_rank + hc.hc, hc.hc * hc.d, wg, nwg, tid);
        if (!bar_glc(d->bar_base, b_off + 1u, nwg, s_cur, status)) return;
        hc_up_reduce_q8(hc,
                        (stage == 0u) ? 0ull : d->fcur,
                        (stage == 0u) ? d->acq : d->fcq,
                        (stage == 0u) ? d->acs : d->fcs,
                        0ull, 0ull,
                        wg, nwg, tid);
        if (stage == 1u) break;
        if (!bar_glc(d->bar_base, 6u, nwg, sense, status)) return;

        // Stage 2: GDN (qkvz || ba -> GdnConv -> GdnDelta -> GatedNorm+Q8 -> ssm_out -> [ArTile])
        mubuf_gemv_q8_8r(d->qkvz_w, d->qkvz_s, d->acq, d->acs, d->qkvz_out, d->qkvz_rows, d->hc_attn.d, wg, nwg, tid, s_gemv_xq, s_gemv_xd);
        mubuf_gemv_q8_1wg(d->ba_w, d->ba_s, d->acq, d->acs, d->ba_out, d->ba_rows, d->hc_attn.d, wg, nwg, tid);
        if (!bar_glc(d->bar_base, 7u, nwg, sense, status)) return;

        const uint32_t total = d->nv * d->dv, ch = 2u * d->nk * d->dk + total, K1 = d->conv_k - 1u;
        for (uint32_t c = wg * kThreads + tid; c < ch; c += nwg * kThreads) {
            const float x = ld_f32_glc(reinterpret_cast<const float*>(d->qkvz_out) + c);
            const float* wc = reinterpret_cast<const float*>(d->conv_w) + static_cast<uint64_t>(c) * d->conv_k;
            float* st = reinterpret_cast<float*>(d->conv_st) + static_cast<uint64_t>(c) * K1;
            float acc = x * wc[K1];
            for (uint32_t k = 0u; k < K1; ++k) acc = fmaf(st[k], wc[k], acc);
            for (uint32_t k = 0u; k + 1u < K1; ++k) st[k] = st[k + 1u];
            if (K1 > 0u) st[K1 - 1u] = x;
            reinterpret_cast<float*>(d->conv_out)[c] = acc / (1.0f + __expf(-acc));
        }
        if (!bar_glc(d->bar_base, 8u, nwg, sense, status)) return;

        // GdnDelta (1 Wave64 per (h, j), pipelined glc loads, 0 extra SRDs!)
        const float out_scale = rsqrtf(static_cast<float>(d->dv));
        const auto* conv = reinterpret_cast<const float*>(d->conv_out);
        const auto* ba = reinterpret_cast<const float*>(d->ba_out);
        const auto* dtb = reinterpret_cast<const float*>(d->dt_bias);
        const auto* aa = reinterpret_cast<const float*>(d->a_arr);
        for (uint32_t e = wg * 4u + wave; e < total; e += nwg * 4u) {
            const uint32_t h = e / d->dv, kh = h % d->nk, dk = d->dk;
            const float v = ld_f32_glc_pipe(&conv[2u * d->nk * dk + e]);
            const float a_in = ld_f32_glc_pipe(&ba[d->nv + h]);
            const float b_in = ld_f32_glc_pipe(&ba[h]);
            const float q0 = (lane < dk) ? ld_f32_glc_pipe(&conv[kh * dk + lane]) : 0.0f;
            const float q1 = (lane + 64u < dk) ? ld_f32_glc_pipe(&conv[kh * dk + lane + 64u]) : 0.0f;
            const float k0 = (lane < dk) ? ld_f32_glc_pipe(&conv[(d->nk + kh) * dk + lane]) : 0.0f;
            const float k1 = (lane + 64u < dk) ? ld_f32_glc_pipe(&conv[(d->nk + kh) * dk + lane + 64u]) : 0.0f;
            const float gv = __expf(vmm::softplus(a_in + dtb[h]) * aa[h]);
            const float bv = vmm::sigmoid(b_in);
            const float q_inv = vmm::l2_inv(wave_sum(fmaf(q0, q0, q1 * q1)), d->eps);
            const float k_inv = vmm::l2_inv(wave_sum(fmaf(k0, k0, k1 * k1)), d->eps);
            float* s_ptr = reinterpret_cast<float*>(d->gdn_st) + static_cast<uint64_t>(e) * dk;
            float s0 = (lane < dk) ? s_ptr[lane] * gv : 0.0f;
            float s1 = (lane + 64u < dk) ? s_ptr[lane + 64u] * gv : 0.0f;
            const float delta = (v - wave_sum(fmaf(s0, k0 * k_inv, s1 * (k1 * k_inv)))) * bv;
            if (lane < dk) { s0 = fmaf(k0 * k_inv, delta, s0); s_ptr[lane] = s0; }
            if (lane + 64u < dk) { s1 = fmaf(k1 * k_inv, delta, s1); s_ptr[lane + 64u] = s1; }
            const float o = wave_sum(fmaf(s0, q0 * q_inv, s1 * (q1 * q_inv))) * out_scale;
            if (lane == 0u) reinterpret_cast<float*>(d->gdn_out)[e] = o;
        }
        if (!bar_glc(d->bar_base, 9u, nwg, sense, status)) return;

        // GatedNorm + Q8 (ssm_norm * gate(z), pipelined glc loads!)
        {
            __shared__ float s_gn[4];
            const uint32_t nb_dv = d->dv >> 5;
            const auto* gn_w = reinterpret_cast<const float*>(d->ssm_nw);
            const auto* z_base = reinterpret_cast<const float*>(d->qkvz_out) + ch;
            for (uint32_t h = wg; h < d->nv; h += nwg) {
                const float* xr = reinterpret_cast<const float*>(d->gdn_out) + h * d->dv;
                const float* zr = z_base + h * d->dv;
                float ss = 0.0f;
                for (uint32_t c = tid; c < d->dv; c += kThreads) {
                    const float v = ld_f32_glc_pipe(&xr[c]);
                    ss = fmaf(v, v, ss);
                }
                ss = wave_sum(ss);
                if (lane == 0u) s_gn[wave] = ss;
                __syncthreads();
                const float inv = vmm::rms_inv(s_gn[0] + s_gn[1] + s_gn[2] + s_gn[3], d->dv, d->eps);
                int8_t* qr = reinterpret_cast<int8_t*>(d->oq) + h * d->dv;
                float* sr = reinterpret_cast<float*>(d->os) + h * nb_dv;
                for (uint32_t b = hw; b < nb_dv; b += 8u) {
                    const uint32_t c = b * 32u + sub;
                    float v = 0.0f;
                    if (c < d->dv) {
                        const float g = ld_f32_glc_pipe(&zr[c]);
                        const float xr_v = ld_f32_glc_pipe(&xr[c]);
                        const float gv = d->silu_gate ? (g / (1.0f + __expf(-g))) : (1.0f / (1.0f + __expf(-g)));
                        v = xr_v * inv * gn_w[c] * gv;
                    }
                    quant_q8_32(b, c, d->dv, v, qr, sr, sub);
                }
                __syncthreads();
            }
        }
        if (!bar_glc(d->bar_base, 0u, nwg, sense + 4u, status)) return;

        // ssm_out GEMV + optional TP ArTile
        mubuf_gemv_q8_8r(d->out_w, d->out_s, d->oq, d->os, d->mo, d->hc_attn.d, total, wg, nwg, tid, s_gemv_xq, s_gemv_xd);
        if (!bar_glc(d->bar_base, 1u, nwg, sense + 4u, status)) return;
        if (d->ar_desc) {
            const uint32_t ep = (sense_in >> 2) ? ((sense_in >> 2) + d->ar_idx) : 0u;
            ar_tile_straight(d->ar_desc, ep, wg, nwg, tid, status);
            if (!bar_glc(d->bar_base, 2u, nwg, sense + 4u, status)) return;
        }
    }
}

// ====================================================================================================
// 2. STRAIGHT-LINE GQA PERSISTENT SUPER-KERNEL (0 bytecode loop, 0 mid-block L1D wipes)
// ====================================================================================================
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gqa_straight(const GqaStraightDesc* __restrict__ d, uint32_t pos_in, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = sense_in & 3u;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    __shared__ uint4 s_gemv_xq[256];
    __shared__ float s_gemv_xd[128];
    asm volatile("buffer_wbinvl1" ::: "memory");

    // Stage 1 (stage=0: hc_attn_pre) -> GQA -> Stage 3 (stage=1: fused HcPost + hc_ffn_pre)
    for (uint32_t stage = 0u; stage < 2u; ++stage) {
        const HcSiteDesc& hc = (stage == 0u) ? d->hc_attn : d->hc_ffn;
        const uint64_t mo_va = (stage == 0u) ? 0ull : d->mo;
        const uint64_t inj_va = (stage == 0u) ? 0ull : (d->hc_attn.li + static_cast<uint64_t>(d->hc_attn.hc_rank) * 4ull);
        const uint32_t s_cur = (stage == 0u) ? sense : (sense + 4u);
        hc_post_norm_q8(d->hc_buf, mo_va, inj_va, hc, d->eps, wg, nwg, tid);
        if (!bar_glc(d->bar_base, 0u, nwg, s_cur, status)) return;
        mubuf_gemv_q8_1wg(hc.down_w, hc.down_s, hc.xq, hc.xd, hc.li,
                          hc.hc_rank + hc.hc, hc.hc * hc.d, wg, nwg, tid);
        if (!bar_glc(d->bar_base, 1u, nwg, s_cur, status)) return;
        hc_up_reduce_q8(hc,
                        (stage == 0u) ? 0ull : d->fcur,
                        (stage == 0u) ? d->acq : d->fcq,
                        (stage == 0u) ? d->acs : d->fcs,
                        0ull, 0ull,
                        wg, nwg, tid);
        if (stage == 1u) break;
        if (!bar_glc(d->bar_base, 2u, nwg, sense, status)) return;

        // Stage 2: Q || K || V (all 3 via 8-row/WG LDS-cached MUBUF!)
        const uint32_t q_dim = d->q_heads * d->head_dim;
        const uint32_t kv_dim = d->kv_heads * d->head_dim;
        mubuf_gemv_q8_8r(d->q_w, d->q_s, d->acq, d->acs, d->qg_out, d->gated_q ? (2u * q_dim) : q_dim, d->hc_attn.d, wg, nwg, tid, s_gemv_xq, s_gemv_xd);
        for (uint32_t kv = 0u; kv < 2u; ++kv) {
            mubuf_gemv_q8_8r(kv ? d->v_w : d->k_w, kv ? d->v_s : d->k_s,
                             d->acq, d->acs, kv ? d->v_out : d->k_out, kv_dim, d->hc_attn.d, wg, nwg, tid, s_gemv_xq, s_gemv_xd);
        }
        if (!bar_glc(d->bar_base, 3u, nwg, sense, status)) return;

        // QkNormRopeKv (Q and K in parallel)
        const uint32_t hd = d->head_dim, half = (d->rot_dim ? d->rot_dim : hd) >> 1;
        const uint32_t lane = tid & 63u, wave = tid >> 6;
        const float pos_f = static_cast<float>(pos_in);
        const auto* invf = reinterpret_cast<const float*>(d->inv_freq);
        for (uint32_t h = wg * 4u + wave; h < d->q_heads + d->kv_heads; h += nwg * 4u) {
            const bool is_q = (h < d->q_heads);
            const uint32_t lh = is_q ? h : (h - d->q_heads);
            float* v = reinterpret_cast<float*>(is_q ? d->qg_out : d->k_out) + lh * hd;
            const float* nw = reinterpret_cast<const float*>(is_q ? d->q_nw : d->k_nw);
            float ss = 0.0f;
            for (uint32_t i = lane; i < hd; i += 64u) { const float x = ld_f32_glc(&v[i]); ss = fmaf(x, x, ss); }
            const float inv = vmm::rms_inv(wave_sum(ss), hd, d->eps);
            for (uint32_t i = lane; i < hd; i += 64u) v[i] = ld_f32_glc(&v[i]) * inv * (nw ? nw[i] : 1.0f);
            for (uint32_t i = lane; i < half; i += 64u) {
                float s, c;
                const float ang = invf ? (pos_f * invf[i])
                                       : (pos_f * __powf(10000.0f, -2.0f * static_cast<float>(i) / static_cast<float>(half * 2u)));
                __sincosf(ang, &s, &c);
                const float a = v[i], b = v[i + half];
                v[i] = a * c - b * s;
                v[i + half] = b * c + a * s;
            }
        }
        if (!bar_glc(d->bar_base, 4u, nwg, sense, status)) return;

        // PagedKvStore
        {
            const uint32_t pg = reinterpret_cast<const uint32_t*>(d->page_table)[pos_in / d->page_tokens];
            const uint32_t off = pos_in % d->page_tokens;
            const uint64_t base = (static_cast<uint64_t>(pg) * d->page_tokens + off) * kv_dim;
            auto* kc = reinterpret_cast<uint16_t*>(d->k_cache) + base;
            auto* vc = reinterpret_cast<uint16_t*>(d->v_cache) + base;
            for (uint32_t i = wg * kThreads + tid; i < kv_dim; i += nwg * kThreads) {
                kc[i] = __half_as_ushort(__float2half_rn(ld_f32_glc(reinterpret_cast<const float*>(d->k_out) + i)));
                vc[i] = __half_as_ushort(__float2half_rn(ld_f32_glc(reinterpret_cast<const float*>(d->v_out) + i)));
            }
        }
        if (!bar_glc(d->bar_base, 5u, nwg, sense, status)) return;

        // FlashDecodeGqa (1 Wave64 per q_head, Q in LDS -> 0 B spill & <= 52 VGPR!)
        {
            __shared__ float s_q[4 * 256];
            const auto* pt = reinterpret_cast<const uint32_t*>(d->page_table);
            const auto* kc = reinterpret_cast<const uint16_t*>(d->k_cache);
            const auto* vc = reinterpret_cast<const uint16_t*>(d->v_cache);
            const uint32_t ctx = pos_in + 1u;
            float* sq = s_q + wave * 256u;
            for (uint32_t qh = wg * 4u + wave; qh < d->q_heads; qh += nwg * 4u) {
                const uint32_t kvh = (qh + d->q_head_off) / d->gqa_group;
                const float* q = reinterpret_cast<const float*>(d->qg_out) + qh * hd;
                for (uint32_t i = lane; i < hd; i += 64u) sq[i] = ld_f32_glc(&q[i]) * d->scale;
                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, mx = -1e30f, l = 0.0f;
                for (uint32_t t = 0u; t < ctx; ++t) {
                    const uint32_t pg = pt[t / d->page_tokens], off = t % d->page_tokens;
                    const uint64_t b = (static_cast<uint64_t>(pg) * d->page_tokens + off) * kv_dim + kvh * hd;
                    float s = 0.0f;
                    for (uint32_t i = lane; i < hd; i += 64u) s = fmaf(sq[i], f16(ld_u16_glc(&kc[b + i])), s);
                    s = wave_sum(s);
                    const float nmx = fmaxf(mx, s);
                    const float a = __expf(mx - nmx), bv = __expf(s - nmx);
                    l = l * a + bv;
                    o0 = o0 * a + ((lane < hd) ? bv * f16(ld_u16_glc(&vc[b + lane])) : 0.0f);
                    o1 = o1 * a + ((lane + 64u < hd) ? bv * f16(ld_u16_glc(&vc[b + lane + 64u])) : 0.0f);
                    o2 = o2 * a + ((lane + 128u < hd) ? bv * f16(ld_u16_glc(&vc[b + lane + 128u])) : 0.0f);
                    o3 = o3 * a + ((lane + 192u < hd) ? bv * f16(ld_u16_glc(&vc[b + lane + 192u])) : 0.0f);
                    mx = nmx;
                }
                const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
                float* o = reinterpret_cast<float*>(d->attn_out) + qh * hd;
                if (lane < hd) o[lane] = o0 * inv_l;
                if (lane + 64u < hd) o[lane + 64u] = o1 * inv_l;
                if (lane + 128u < hd) o[lane + 128u] = o2 * inv_l;
                if (lane + 192u < hd) o[lane + 192u] = o3 * inv_l;
            }
        }
        if (!bar_glc(d->bar_base, 6u, nwg, sense, status)) return;

        // GatedNorm (GateOnly sigmoid) + Q8
        {
            const uint32_t sub = tid & 31u, hw = tid >> 5;
            const uint32_t nb_q = q_dim >> 5;
            const auto* ao = reinterpret_cast<const float*>(d->attn_out);
            const auto* gz = reinterpret_cast<const float*>(d->qg_out) + q_dim;
            auto* oq = reinterpret_cast<int8_t*>(d->oq);
            auto* os = reinterpret_cast<float*>(d->os);
            for (uint32_t b = wg * 8u + hw; b < nb_q; b += nwg * 8u) {
                const uint32_t c = b * 32u + sub;
                float v = (c < q_dim) ? ld_f32_glc(&ao[c]) : 0.0f;
                if (d->gated_q && c < q_dim) v *= (1.0f / (1.0f + __expf(-ld_f32_glc(&gz[c]))));
                quant_q8_32(b, c, q_dim, v, oq, os, sub);
            }
        }
        if (!bar_glc(d->bar_base, 7u, nwg, sense, status)) return;

        // attn_output GEMV + optional TP ArTile
        mubuf_gemv_q8_8r(d->o_w, d->o_s, d->oq, d->os, d->mo, d->hc_attn.d, q_dim, wg, nwg, tid, s_gemv_xq, s_gemv_xd);
        if (!bar_glc(d->bar_base, 8u, nwg, sense, status)) return;
        if (d->ar_desc) {
            const uint32_t ep = (sense_in >> 2) ? ((sense_in >> 2) + d->ar_idx) : 0u;
            ar_tile_straight(d->ar_desc, ep, wg, nwg, tid, status);
            if (!bar_glc(d->bar_base, 9u, nwg, sense, status)) return;
        }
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
    uint32_t sense, uint32_t* status) {
    const uint32_t cols = d->d, c4n = cols >> 2;
    // Phase 1: Router FP32 GEMV (float4 coalesced + LDS xf) + Shared Gate scalar on wg == nwg-1
    {
        auto* s_xf = reinterpret_cast<float4*>(s_pool);                  // 8192 B (up to cols=2048)
        auto* s_part = reinterpret_cast<float*>(s_pool + 8192u);         // 16 B
        const auto* xf4 = reinterpret_cast<const float4*>(d->fcur);
        for (uint32_t c = tid; c < c4n; c += kThreads) s_xf[c] = xf4[c];
        __syncthreads();
        const auto* rw = reinterpret_cast<const float4*>(d->rtr_w);
        const auto* rb = d->rtr_b ? reinterpret_cast<const float*>(d->rtr_b) : nullptr;
        auto* lg = reinterpret_cast<float*>(d->rtr_lg);
        for (uint32_t r = wg; r < d->experts; r += nwg) {
            const float4* wr = rw + static_cast<uint64_t>(r) * c4n;
            float a = 0.0f;
            for (uint32_t c = tid; c < c4n; c += kThreads) {
                const float4 wv = wr[c], xv = s_xf[c];
                a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
                a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
            }
            a = wave_sum(a);
            if (lane == 0u) s_part[wave] = a;
            __syncthreads();
            if (tid == 0u) lg[r] = (s_part[0] + s_part[1] + s_part[2] + s_part[3]) + (rb ? rb[r] : 0.0f);
            __syncthreads();
        }
        if (d->shg_w && wg == (nwg - 1u)) {
            const auto* sw = reinterpret_cast<const float4*>(d->shg_w);
            float a = 0.0f;
            for (uint32_t c = tid; c < c4n; c += kThreads) {
                const float4 wv = sw[c], xv = s_xf[c];
                a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
                a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
            }
            a = wave_sum(a);
            if (lane == 0u) s_part[wave] = a;
            __syncthreads();
            if (tid == 0u) {
                const float z = s_part[0] + s_part[1] + s_part[2] + s_part[3];
                reinterpret_cast<float*>(d->sh_wt)[0] = 1.0f / (1.0f + __expf(-z));
            }
            __syncthreads();
        }
    }
    if (!bar_glc(d->bar_base, 0u, nwg, sense, status)) return false;

    // Phase 2: Wave64 DPP Top-K on wg == 0 (< 2 us!)
    if (wg == 0u) {
        auto* s_prob = reinterpret_cast<float*>(s_pool);                 // 2048 B
        auto* s_sel = reinterpret_cast<float*>(s_pool + 2048u);          // 2048 B
        auto* s_val = reinterpret_cast<float*>(s_pool + 4096u);          // 16 B
        auto* s_idx = reinterpret_cast<uint32_t*>(s_pool + 4112u);       // 16 B
        const auto* lg = reinterpret_cast<const float*>(d->rtr_lg);
        const bool sig = (d->router_flags & SigmoidRouter) != 0u;
        const bool norm = (d->router_flags & RouterNorm) != 0u;
        for (uint32_t e = tid; e < d->experts && e < 512u; e += kThreads) {
            const float z = ld_f32_glc(&lg[e]);
            const float p = sig ? (1.0f / (1.0f + __expf(-z))) : z;
            s_prob[e] = p;
            s_sel[e] = p;
        }
        __syncthreads();
        auto* ids = reinterpret_cast<uint32_t*>(d->ids);
        auto* wt = reinterpret_cast<float*>(d->wt);
        float mx = -INFINITY;
        for (uint32_t j = 0u; j < d->top_k; ++j) {
            float bv = -INFINITY;
            uint32_t bi = 0xffffffffu;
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
                float gv = s_val[0];
                uint32_t gi = s_idx[0];
                for (uint32_t w = 1u; w < 4u; ++w)
                    if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) { gv = s_val[w]; gi = s_idx[w]; }
                if (j == 0u) mx = gv;
                ids[j] = gi;
                if (gi < 512u) s_sel[gi] = -INFINITY;
            }
            __syncthreads();
        }
        if (tid == 0u) {
            if (sig) {
                float sum = 0.0f;
                for (uint32_t j = 0u; j < d->top_k; ++j) { const float p = s_prob[ids[j]]; wt[j] = p; sum += p; }
                if (norm) {
                    const float den = sum < vmm::kRouterNormClamp ? vmm::kRouterNormClamp : sum;
                    for (uint32_t j = 0u; j < d->top_k; ++j) wt[j] /= den;
                }
                if (d->router_scale != 0.0f && d->router_scale != 1.0f)
                    for (uint32_t j = 0u; j < d->top_k; ++j) wt[j] *= d->router_scale;
            } else {
                float denom = 0.0f;
                for (uint32_t j = 0u; j < d->top_k; ++j) { const float ev = __expf(s_prob[ids[j]] - mx); wt[j] = ev; denom += ev; }
                for (uint32_t j = 0u; j < d->top_k; ++j) wt[j] /= denom;
            }
        }
    }
    return bar_glc(d->bar_base, 1u, nwg, sense, status);
}

static __device__ __forceinline__ void moe_phase5_ar_hc_device(
    const MoeStraightDesc* d, uint32_t bar_slot, uint32_t sense_in, uint32_t sense,
    uint32_t wg, uint32_t nwg, uint32_t tid, uint32_t* status) {
    if (d->ar_desc) {
        const uint32_t ep = (sense_in >> 2) ? ((sense_in >> 2) + d->ar_idx) : 0u;
        ar_tile_straight(d->ar_desc, ep, wg, nwg, tid, status);
        if (!bar_glc(d->bar_base, bar_slot, nwg, sense, status)) return;
    }
    if (d->hc > 1u) {
        const uint32_t cols = d->d;
        const auto* inj = reinterpret_cast<const float*>(d->li_ffn + static_cast<uint64_t>(d->hc_rank) * 4ull);
        const auto* fo = reinterpret_cast<const float*>(d->fo);
        auto* hc = reinterpret_cast<float*>(d->hc_buf);
        const uint32_t tot = d->hc * cols;
        for (uint32_t i = wg * kThreads + tid; i < tot; i += nwg * kThreads) {
            const uint32_t s = i / cols, c = i % cols;
            const float w = vmm::hc_post_weight_gated(inj, d->hc, s);
            hc[i] = fmaf(ld_f32_glc(&fo[c]), w, hc[i]);
        }
    }
}

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_moe_tp_straight(const MoeStraightDesc* __restrict__ d, uint32_t /*pos_in*/, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = sense_in & 3u;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    const uint32_t cols = d->d, nb_d = cols >> 5;
    const uint32_t nb_ff = (d->ff_local + 31u) >> 5;
    const uint32_t nb_sh = d->sh_ff >> 5;
    __shared__ alignas(16) uint8_t s_pool[9216];  // 9 KB reused across all phases -> <= 16 KB/WG -> 4 WGs/CU (240 WGs)!
    asm volatile("buffer_wbinvl1" ::: "memory");

    if (!moe_phase1_phase2_device(d, s_pool, wg, nwg, tid, wave, lane, sense, status)) return;

    // Phase 3 (240-WG TP>=2 fast path):
    //   - Routed Gate+Up: 8 rows/WG (e.g. 192 WGs), writes FP32 silu(gate)*up -> d->fo[0..top_k*ff_local-1]
    //   - Shared Gate+Up: 8 rows/WG (e.g. 24 WGs, in parallel on remaining WGs!), writes FP32 silu(gate)*up -> d->rtr_lg[0..sh_ff-1]
    {
        auto* sm_efq_b = s_pool;                                         // 1024 B
        auto* sm_efs = reinterpret_cast<float*>(s_pool + 1024u);         // 512 B
        const auto* xf = reinterpret_cast<const float*>(d->fcur);
        for (uint32_t b = hw; b < nb_d; b += 8u) {
            const uint32_t c = b * 32u + sub;
            quant_sub4_32(b, c, cols, (c < cols) ? xf[c] : 0.0f, sm_efq_b, sm_efs, sub);
        }
        __syncthreads();
        const uint4* sm_efq = reinterpret_cast<const uint4*>(sm_efq_b);
        const uint32_t g8_per_exp = d->ff_local >> 3;
        const uint32_t r_tiles = d->top_k * g8_per_exp;
        const uint32_t sh_tiles = d->sh_ff >> 3;
        const uint32_t wrow_bytes = nb_d * 16u;
        auto* fo_tmp = reinterpret_cast<float*>(d->fo);
        for (uint32_t tile = wg; tile < r_tiles; tile += nwg) {
            const uint32_t j = tile / g8_per_exp;
            const uint32_t r = (tile % g8_per_exp) * 8u + hw;
            const uint32_t eid = __builtin_amdgcn_readfirstlane(ld_u32_glc(reinterpret_cast<const uint32_t*>(d->ids) + j));
            if (eid >= d->experts) continue;
            const __amdgpu_buffer_rsrc_t srd_g = make_srd(d->eg_w + static_cast<uint64_t>(eid) * d->eg_w_stride);
            const __amdgpu_buffer_rsrc_t srd_u = make_srd(d->eu_w + static_cast<uint64_t>(eid) * d->eg_w_stride);
            const auto* gs = reinterpret_cast<const uint16_t*>(d->eg_s + static_cast<uint64_t>(eid) * d->eg_s_stride);
            const auto* us = reinterpret_cast<const uint16_t*>(d->eu_s + static_cast<uint64_t>(eid) * d->eg_s_stride);
            const uint32_t roff = r * wrow_bytes;
            float ag = 0.0f, au = 0.0f;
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
            ag = warp32_sum(ag);
            au = warp32_sum(au);
            if (sub == 0u) fo_tmp[j * d->ff_local + r] = (ag / (1.0f + __expf(-ag))) * au;
        }
        if (d->sh_ff > 0u) {
            auto* sm_xq = reinterpret_cast<uint4*>(s_pool + 1536u);      // 2048 B
            auto* sm_xd = reinterpret_cast<float*>(s_pool + 3584u);      // 256 B
            bool loaded_x = false;
            const __amdgpu_buffer_rsrc_t srd_sg = make_srd(d->sg_w);
            const __amdgpu_buffer_rsrc_t srd_su = make_srd(d->su_w);
            const auto* sgs = reinterpret_cast<const uint16_t*>(d->sg_s);
            const auto* sus = reinterpret_cast<const uint16_t*>(d->su_s);
            auto* sh_tmp = reinterpret_cast<float*>(d->rtr_lg);
            for (uint32_t st = wg; st < r_tiles + sh_tiles; st += nwg) {
                if (st < r_tiles) continue;
                if (!loaded_x) {
                    const __amdgpu_buffer_rsrc_t srd_x = make_srd(d->fcq);
                    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(d->fcs);
                    for (uint32_t t = tid; t < (cols >> 4); t += kThreads) sm_xq[t] = mubuf_x4_glc(srd_x, t << 4);
                    for (uint32_t b = tid; b < nb_d; b += kThreads) sm_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
                    __syncthreads();
                    loaded_x = true;
                }
                const uint32_t r = (st - r_tiles) * 8u + hw;
                const uint32_t roff = r * cols;
                float ag = 0.0f, au = 0.0f;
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
                ag = warp32_sum(ag);
                au = warp32_sum(au);
                if (sub == 0u) sh_tmp[r] = (ag / (1.0f + __expf(-ag))) * au;
            }
        }
    }
    if (!bar_glc(d->bar_base, 2u, nwg, sense, status)) return;

    // Phase 4 (240/240 WGs = 100% GPU!): Quantize d->fo -> LDS s_eq/s_es and d->rtr_lg -> LDS s_xq/s_xs,
    // sync bar_glc(3), then 8 rows/WG x 4 waves!
    {
        auto* s_eq_b = s_pool;                                           // 2048 B
        auto* s_es = reinterpret_cast<float*>(s_pool + 2048u);           // 1024 B
        auto* s_xq_b = reinterpret_cast<int8_t*>(s_pool + 3072u);        // 256 B
        auto* s_xs = reinterpret_cast<float*>(s_pool + 3328u);           // 32 B
        auto* s_eids = reinterpret_cast<uint32_t*>(s_pool + 3360u);      // 64 B
        auto* s_wts = reinterpret_cast<float*>(s_pool + 3424u);          // 64 B
        auto (*s_wred)[8] = reinterpret_cast<float (*)[8]>(s_pool + 3488u); // 128 B
        const __amdgpu_buffer_rsrc_t srd_fo = make_srd(d->fo);
        const uint32_t tot_eb = d->top_k * nb_ff;
        for (uint32_t eb = hw; eb < tot_eb; eb += 8u) {
            const uint32_t j = eb / nb_ff, blk = eb % nb_ff;
            const uint32_t c = blk * 32u + sub;
            const float v = (c < d->ff_local) ? __uint_as_float(mubuf_u32_glc(srd_fo, (j * d->ff_local + c) << 2)) : 0.0f;
            quant_sub4_32(eb, eb * 32u + sub, tot_eb * 32u, v, s_eq_b, s_es, sub);
        }
        if (d->sh_ff > 0u) {
            const __amdgpu_buffer_rsrc_t srd_sh = make_srd(d->rtr_lg);
            if (hw < nb_sh) {
                const uint32_t c = hw * 32u + sub;
                const float v = (c < d->sh_ff) ? __uint_as_float(mubuf_u32_glc(srd_sh, c << 2)) : 0.0f;
                quant_q8_32(hw, c, d->sh_ff, v, s_xq_b, s_xs, sub);
            }
        }
        if (tid < d->top_k) {
            s_eids[tid] = ld_u32_glc(reinterpret_cast<const uint32_t*>(d->ids) + tid);
            s_wts[tid] = ld_f32_glc(reinterpret_cast<const float*>(d->wt) + tid);
        }
        if (!bar_glc(d->bar_base, 3u, nwg, sense, status)) return;

        const uint4* s_eq = reinterpret_cast<const uint4*>(s_eq_b);
        const uint4* s_xq = reinterpret_cast<const uint4*>(s_xq_b);
        const uint32_t wrow_bytes = nb_ff * 16u;
        const uint32_t sub8 = lane & 7u, r_in_w = lane >> 3;
        const float sw_v = d->shg_w ? ld_f32_glc(reinterpret_cast<const float*>(d->sh_wt)) : 1.0f;
        const __amdgpu_buffer_rsrc_t srd_sd = make_srd(d->sd_w);
        const auto* sds = reinterpret_cast<const uint16_t*>(d->sd_s);
        auto* fo = reinterpret_cast<float*>(d->fo);
        for (uint32_t r_base = wg * 8u; r_base < cols; r_base += nwg * 8u) {
            const uint32_t r = r_base + r_in_w;
            float wa = 0.0f;
            if (r < cols) {
                const uint32_t roff = r * wrow_bytes;
                for (uint32_t j = wave; j < d->top_k; j += 4u) {
                    const uint32_t eid = s_eids[j];
                    if (eid >= d->experts) continue;
                    const __amdgpu_buffer_rsrc_t srd_ed = make_srd(d->ed_w + static_cast<uint64_t>(eid) * d->ed_w_stride);
                    const auto* eds = reinterpret_cast<const uint16_t*>(d->ed_s + static_cast<uint64_t>(eid) * d->ed_s_stride);
                    float aj = 0.0f;
                    if (sub8 < nb_ff) {
                        const uint4 wv = mubuf_x4_nt(srd_ed, roff + sub8 * 16u);
                        const uint4 xv = s_eq[j * nb_ff + sub8];
                        int32_t dp = dot8(wv.x, xv.x); dp = dot8(wv.y, xv.y, dp); dp = dot8(wv.z, xv.z, dp); dp = dot8(wv.w, xv.w, dp);
                        aj = static_cast<float>(dp) * (f16(eds[static_cast<uint64_t>(r) * nb_ff + sub8]) * s_es[(j * nb_ff + sub8) * 2u]);
                    }
                    aj += __shfl_xor(aj, 4, 8);
                    aj += __shfl_xor(aj, 2, 8);
                    aj += __shfl_xor(aj, 1, 8);
                    wa = fmaf(s_wts[j], aj, wa);
                }
                if (d->sh_ff > 0u && wave == 0u) {
                    float ash = 0.0f;
                    if (sub8 < nb_sh) {
                        const uint32_t sroff = r * d->sh_ff + (sub8 << 5);
                        const uint4 w0 = mubuf_x4_nt(srd_sd, sroff);
                        const uint4 w1 = mubuf_x4_nt(srd_sd, sroff + 16u);
                        const uint4 x0 = s_xq[sub8 * 2u], x1 = s_xq[sub8 * 2u + 1u];
                        int32_t dp = dot4(w0.x, x0.x); dp = dot4(w0.y, x0.y, dp); dp = dot4(w0.z, x0.z, dp); dp = dot4(w0.w, x0.w, dp);
                        dp = dot4(w1.x, x1.x, dp); dp = dot4(w1.y, x1.y, dp); dp = dot4(w1.z, x1.z, dp); dp = dot4(w1.w, x1.w, dp);
                        ash = static_cast<float>(dp) * (f16(sds[static_cast<uint64_t>(r) * nb_sh + sub8]) * s_xs[sub8]);
                    }
                    ash += __shfl_xor(ash, 4, 8);
                    ash += __shfl_xor(ash, 2, 8);
                    ash += __shfl_xor(ash, 1, 8);
                    wa = fmaf(sw_v, ash, wa);
                }
            }
            if (sub8 == 0u) s_wred[wave][r_in_w] = wa;
            __syncthreads();
            if (tid < 8u && (r_base + tid) < cols) {
                fo[r_base + tid] = s_wred[0][tid] + s_wred[1][tid] + s_wred[2][tid] + s_wred[3][tid];
            }
            __syncthreads();
        }
    }
    if (!bar_glc(d->bar_base, 4u, nwg, sense, status)) return;
    moe_phase5_ar_hc_device(d, 5u, sense_in, sense, wg, nwg, tid, status);
}

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_moe_straight(const MoeStraightDesc* __restrict__ d, uint32_t /*pad*/, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = sense_in & 3u;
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
        for (uint32_t tile = wg; tile < total_tiles; tile += nwg) {
            const uint32_t j = tile / nb_ff;
            const uint32_t blk = tile % nb_ff;
            const uint32_t eid = __builtin_amdgcn_readfirstlane(ld_u32_glc(reinterpret_cast<const uint32_t*>(d->ids) + j));
            if (eid >= d->experts) continue;
            const __amdgpu_buffer_rsrc_t srd_g = make_srd(d->eg_w + static_cast<uint64_t>(eid) * d->eg_w_stride);
            const __amdgpu_buffer_rsrc_t srd_u = make_srd(d->eu_w + static_cast<uint64_t>(eid) * d->eg_w_stride);
            const auto* gs = reinterpret_cast<const uint16_t*>(d->eg_s + static_cast<uint64_t>(eid) * d->eg_s_stride);
            const auto* us = reinterpret_cast<const uint16_t*>(d->eu_s + static_cast<uint64_t>(eid) * d->eg_s_stride);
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
    // Phase 3b: Shared expert Fused Gate+Up -> SiLU*Up -> Q8
    if (d->sh_ff > 0u) {
        auto* sm_xq = reinterpret_cast<uint4*>(s_pool);                  // 2048 B
        auto* sm_xd = reinterpret_cast<float*>(s_pool + 2048u);          // 256 B
        auto* sm_sact = reinterpret_cast<float*>(s_pool + 2304u);        // 128 B
        const __amdgpu_buffer_rsrc_t srd_x = make_srd(d->fcq);
        const __amdgpu_buffer_rsrc_t srd_xd = make_srd(d->fcs);
        for (uint32_t t = tid; t < (cols >> 4); t += kThreads) sm_xq[t] = mubuf_x4_glc(srd_x, t << 4);
        for (uint32_t b = tid; b < nb_d; b += kThreads) sm_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
        __syncthreads();
        const __amdgpu_buffer_rsrc_t srd_sg = make_srd(d->sg_w);
        const __amdgpu_buffer_rsrc_t srd_su = make_srd(d->su_w);
        const auto* sgs = reinterpret_cast<const uint16_t*>(d->sg_s);
        const auto* sus = reinterpret_cast<const uint16_t*>(d->su_s);
        for (uint32_t blk = wg; blk < nb_sh; blk += nwg) {
            for (uint32_t g4 = 0u; g4 < 4u; ++g4) {
                const uint32_t r = blk * 32u + g4 * 8u + hw;
                const uint32_t roff = r * cols;
                float ag = 0.0f, au = 0.0f;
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
    if (!bar_glc(d->bar_base, 2u, nwg, sense, status)) return;

    // Generic Phase 4 (8 rows/WG):
    {
        const uint32_t wrow_bytes = nb_ff * 16u;
        auto* fo = reinterpret_cast<float*>(d->fo);
        const float sw_v = d->shg_w ? ld_f32_glc(reinterpret_cast<const float*>(d->sh_wt)) : 1.0f;
        const __amdgpu_buffer_rsrc_t srd_sd = make_srd(d->sd_w);
        const auto* sds = reinterpret_cast<const uint16_t*>(d->sd_s);
        const __amdgpu_buffer_rsrc_t srd_xq = make_srd(d->xq);
        const __amdgpu_buffer_rsrc_t srd_xs = make_srd(d->xs);
        for (uint32_t r = wg * 8u + hw; r < cols; r += nwg * 8u) {
            float total_a = 0.0f;
            for (uint32_t j = 0u; j < d->top_k; ++j) {
                const uint32_t eid = __builtin_amdgcn_readfirstlane(ld_u32_glc(reinterpret_cast<const uint32_t*>(d->ids) + j));
                if (eid >= d->experts) continue;
                const float wj = ld_f32_glc(reinterpret_cast<const float*>(d->wt) + j);
                const __amdgpu_buffer_rsrc_t srd_ed = make_srd(d->ed_w + static_cast<uint64_t>(eid) * d->ed_w_stride);
                const auto* eds = reinterpret_cast<const uint16_t*>(d->ed_s + static_cast<uint64_t>(eid) * d->ed_s_stride);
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
                const uint32_t roff = r * d->sh_ff;
                float ash = 0.0f;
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
    const uint32_t sense = sense_in & 3u;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    asm volatile("buffer_wbinvl1" ::: "memory");

    if (d->hc_out.hc > 1u) {
        hc_post_norm_q8(d->hc_buf, 0ull, 0ull, d->hc_out, d->eps, wg, nwg, tid);
        if (!bar_glc(d->bar_base, 0u, nwg, sense, status)) return;
        mubuf_gemv_q8_1wg(d->hc_out.down_w, d->hc_out.down_s, d->hc_out.xq, d->hc_out.xd, d->hc_out.li,
                          d->hc_out.hc_rank, d->hc_out.hc * d->hc_out.d, wg, nwg, tid);
        if (!bar_glc(d->bar_base, 1u, nwg, sense, status)) return;
        hc_up_reduce_q8(d->hc_out, 0ull, d->hcq, d->hcs, 0ull, 0ull, wg, nwg, tid);
        if (!bar_glc(d->bar_base, 2u, nwg, sense, status)) return;
    }

    // Stream output.weight [vocab_local, d] Q8 with LDS-cached hcq/hcs and in-register argmax
    __shared__ uint4 s_xq[256];
    __shared__ float s_xd[128];
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    const uint32_t cols = d->d, nb = cols >> 5;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(d->lm_w);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(d->hcq);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(d->hcs);
    for (uint32_t t = tid; t < (cols >> 4); t += kThreads) s_xq[t] = mubuf_x4_glc(srd_x, t << 4);
    for (uint32_t b = tid; b < nb; b += kThreads) s_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
    __syncthreads();

    const auto* wd = reinterpret_cast<const uint16_t*>(d->lm_s);
    float bv = -INFINITY;
    uint32_t bi = 0xffffffffu;
    for (uint32_t r = wg * 8u + hw; r < d->vocab_local; r += nwg * 8u) {
        const uint32_t row_off = r * cols;
        const uint16_t* wdr = wd + static_cast<uint64_t>(r) * nb;
        float a = 0.0f;
        for (uint32_t b = sub; b < nb; b += 32u) {
            const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 5));
            const uint4 w1 = mubuf_x4_nt(srd_w, row_off + (b << 5) + 16u);
            const uint4 x0 = s_xq[b * 2u], x1 = s_xq[b * 2u + 1u];
            const float xs = s_xd[b];
            int32_t dp = dot4(w0.x, x0.x); dp = dot4(w0.y, x0.y, dp); dp = dot4(w0.z, x0.z, dp); dp = dot4(w0.w, x0.w, dp);
            dp = dot4(w1.x, x1.x, dp); dp = dot4(w1.y, x1.y, dp); dp = dot4(w1.z, x1.z, dp); dp = dot4(w1.w, x1.w, dp);
            a = fmaf(static_cast<float>(dp), f16(wdr[b]) * xs, a);
        }
        a = warp32_sum(a);
        if (sub == 0u && (a > bv || (a == bv && r < bi))) { bv = a; bi = r; }
    }
    if (sub == 0u) { s_bv[hw] = bv; s_bi[hw] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_bv[0]; uint32_t gi = s_bi[0];
        for (uint32_t k = 1u; k < 8u; ++k)
            if (s_bv[k] > gv || (s_bv[k] == gv && s_bi[k] < gi)) { gv = s_bv[k]; gi = s_bi[k]; }
        reinterpret_cast<float*>(d->part_val)[wg] = gv;
        reinterpret_cast<uint32_t*>(d->part_idx)[wg] = (gi == 0xffffffffu) ? 0xffffffffu : (gi + d->row0);
    }
    if (!bar_glc(d->bar_base, 3u, nwg, sense, status)) return;

    if (wg == 0u) {
        const __amdgpu_buffer_rsrc_t srd_pv = make_srd(d->part_val);
        const __amdgpu_buffer_rsrc_t srd_pi = make_srd(d->part_idx);
        float tv = -INFINITY;
        uint32_t ti = 0xffffffffu;
        for (uint32_t i = tid; i < nwg; i += kThreads) {
            const float v = __uint_as_float(mubuf_u32_glc(srd_pv, i << 2));
            const uint32_t idx = mubuf_u32_glc(srd_pi, i << 2);
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        #pragma unroll
        for (uint32_t off = 32u; off > 0u; off >>= 1) {
            const float ov = __shfl_xor(tv, off, 64);
            const uint32_t oi = __shfl_xor(ti, off, 64);
            if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
        }
        if (lane == 0u) { s_bv[wave] = tv; s_bi[wave] = ti; }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_bv[0]; uint32_t gi = s_bi[0];
            for (uint32_t w = 1u; w < 4u; ++w)
                if (s_bv[w] > gv || (s_bv[w] == gv && s_bi[w] < gi)) { gv = s_bv[w]; gi = s_bi[w]; }
            *reinterpret_cast<int32_t*>(d->out_next) = static_cast<int32_t>(gi);
            *reinterpret_cast<float*>(d->out_next + 52ull) = gv;
        }
    }
}
