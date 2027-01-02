#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "../include/ggml_iq_tables.hpp"
#include "../include/qwen4exp_super_desc.hpp"
#include "vj_quant_ops.hiph"

using namespace mi50::quant;

// ============================================================================
// Bare-Metal AMD gfx906 (Vega 20 / MI50) Wave64 DP4A/FDOT2 Kernels for Qwen3.8-Flash-Next
// Full 48-layer TP=2 inference: Planar Q6_K/Q8_0/IQ2_S/IQ4_NL + native v_dot4_i32_i8 & v_dot2_f32_f16
// ============================================================================

constexpr uint32_t kMaxGpus = 4;
constexpr uint32_t kMailboxMaxElems = 16384;

struct alignas(64) AllReduceMailboxDev {
    volatile uint32_t epoch[kMaxGpus][16];
    uint16_t          payload[kMaxGpus][kMailboxMaxElems];
    uint16_t          reduced[kMailboxMaxElems];
};

struct alignas(4096) AllReduceFlagsDev {
    volatile uint32_t epoch[kMaxGpus][64][16];
};

struct alignas(4096) AllReducePayloadDev {
    uint8_t rx_rank[kMaxGpus][2][1048576];
};

typedef uint32_t u32x4_nt __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2_nt __attribute__((ext_vector_type(2)));
typedef __fp16   half2_v  __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float d_fp16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float wave64_sum(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8,  64);
    v += __shfl_xor(v, 4,  64);
    v += __shfl_xor(v, 2,  64);
    v += __shfl_xor(v, 1,  64);
    return v;
}

__device__ __forceinline__ float subwave16_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

__device__ __forceinline__ float subwave8_sum(float v) {
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    return v;
}

__device__ __forceinline__ float subwave4_sum(float v) {
    v += __shfl_xor(v, 2, 4);
    v += __shfl_xor(v, 1, 4);
    return v;
}

// Streaming decode weight loads via __builtin_nontemporal_load (exact gfx906 glc slc + compiler-tracked s_waitcnt!)
__device__ __forceinline__ uint16_t ldg_u16_stream(const uint16_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}
__device__ __forceinline__ uint32_t ldg_u32_stream(const uint32_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}
__device__ __forceinline__ uint2 ldg_u32x2_stream(const uint2* ptr) {
    u32x2_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x2_nt*>(ptr));
    return make_uint2(v[0], v[1]);
}
__device__ __forceinline__ uint4 ldg_u32x4_stream(const uint4* ptr) {
    u32x4_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void stg_u32x4_stream(uint4* ptr, uint4 val) {
    u32x4_nt v = {val.x, val.y, val.z, val.w};
    __builtin_nontemporal_store(v, reinterpret_cast<u32x4_nt*>(ptr));
}
__device__ __forceinline__ void stg_f32_stream(float* ptr, float val) {
    __builtin_nontemporal_store(val, ptr);
}

__device__ __forceinline__ int32_t d_sdot4(uint32_t a, uint32_t b, int32_t acc) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), acc, false);
}

__device__ __forceinline__ float d_fdot2_u32(uint32_t a, uint32_t b, float acc) {
    union { uint32_t u; half2_v h; } ua{a}, ub{b};
    return __builtin_amdgcn_fdot2(ua.h, ub.h, acc, false);
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

// High-precision decay near 1.0 (5-FMA Horner for |x| <= 1/16, err < 9e-11)
__device__ __forceinline__ float d_gdn_decay(float log_decay) {
    if (fabsf(log_decay) <= 0.0625f) {
        float p = fmaf(log_decay, 0.0083333333333333332f, 0.041666666666666664f);
        p = fmaf(log_decay, p, 0.16666666666666666f);
        p = fmaf(log_decay, p, 0.5f);
        p = fmaf(log_decay, p, 1.0f);
        return fmaf(log_decay, p, 1.0f);
    }
    return __expf(log_decay);
}

__device__ __forceinline__ uint32_t load_u32_glc(const volatile uint32_t* ptr) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)"
                 : "=v"(v) : "v"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void store_u32_glc(volatile uint32_t* ptr, uint32_t val) {
    asm volatile("global_store_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)"
                 :: "v"(ptr), "v"(val) : "memory");
}

__device__ __forceinline__ uint32_t load_u32_glc_slc(const volatile uint32_t* ptr) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)"
                 : "=v"(v) : "v"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void store_u32_glc_slc(volatile uint32_t* ptr, uint32_t val) {
    asm volatile("global_store_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)"
                 :: "v"(ptr), "v"(val) : "memory");
}

// Inline subwave-16 Q8_1_16 activation quantizer (ZERO extra launches, ZERO LDS!)
// 16 consecutive lanes (sub = lane & 15) quantize one 16-elem micro-block!
__device__ __forceinline__ void quantize_q8_1_16_sub16(
    float val, uint32_t sub, uint32_t blk16_idx,
    int8_t* __restrict__ out_q, float* __restrict__ out_d, int16_t* __restrict__ out_sum8) {
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor(amax, 8, 16));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 16));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 16));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 16));
    float d     = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv_d);
    q = max(-127, min(127, q));
    out_q[blk16_idx * 16u + sub] = static_cast<int8_t>(q);
    if (sub == 0u) out_d[blk16_idx] = d;
    if (out_sum8 != nullptr) {
        int s8 = q;
        s8 += __shfl_xor(s8, 4, 8);
        s8 += __shfl_xor(s8, 2, 8);
        s8 += __shfl_xor(s8, 1, 8);
        if ((sub & 7u) == 0u) out_sum8[blk16_idx * 2u + (sub >> 3)] = static_cast<int16_t>(s8);
    }
}

// Fast staging memcpy (required by KfdRuntime::upload_to_vram / download_from_vram)
extern "C" __global__ __launch_bounds__(256, 8)
void kfd_memcpy_u32(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, uint64_t n_u32) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u32) dst[idx] = src[idx];
}

// Replicate embedding x[2560] across 4 HC streams + stage ple_2560 & quantize ple_2560 to Q8_1_16
extern "C" __global__ __launch_bounds__(256, 8)
void hc_init_streams_kernel(
    const float* __restrict__ emb_2560,
    const float* __restrict__ ple_in_2560,
    float*       __restrict__ res_hc_10240,
    float*       __restrict__ ple_vram_2560,
    int8_t*      __restrict__ ple_q8_2560,
    float*       __restrict__ ple_d_160,
    uint64_t*    __restrict__ trace_slot) {
    if (trace_slot && blockIdx.x == 0u && threadIdx.x == 0u) trace_slot[0] = __builtin_amdgcn_s_memrealtime();
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2560u) {
        const uint32_t* ep = reinterpret_cast<const uint32_t*>(emb_2560);
        const uint32_t* pp = reinterpret_cast<const uint32_t*>(ple_in_2560);
        float v = __uint_as_float(load_u32_glc_slc(ep + i));
        float p = __uint_as_float(load_u32_glc_slc(pp + i));
        res_hc_10240[i]        = v;
        res_hc_10240[i + 2560] = v;
        res_hc_10240[i + 5120] = v;
        res_hc_10240[i + 7680] = v;
        ple_vram_2560[i]       = p;
        quantize_q8_1_16_sub16(p, i & 15u, i >> 4, ple_q8_2560, ple_d_160, nullptr);
    }
    __syncthreads();
    if (trace_slot && blockIdx.x == 0u && threadIdx.x == 0u) trace_slot[9] = __builtin_amdgcn_s_memrealtime();
}

// ============================================================================
// Device Wave64 DP4A Dot-Product Primitives (100% Native gfx906 v_dot4_i32_i8!)
// ============================================================================

// Planar Q8_0 Wave64 DP4A dot (cols multiple of 256 or 1024)
__device__ __forceinline__ float dot_q8_planar_dp4a_wave64(
    const int8_t* __restrict__ qs_row, const uint16_t* __restrict__ ds_row,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    uint32_t cols, uint32_t lane) {
    float acc = 0.0f;
    if ((cols & 1023u) == 0u) {
        const uint32_t chunks = cols >> 10;
        const uint32_t b_in   = lane >> 1;
        const uint32_t half   = lane & 1u;
        for (uint32_t ch = 0; ch < chunks; ++ch) {
            uint32_t ib    = ch * 32u + b_in;
            uint32_t blk16 = ib * 2u + half;
            uint4 wv = ldg_u32x4_stream(reinterpret_cast<const uint4*>(qs_row + blk16 * 16u));
            uint4 xv = *reinterpret_cast<const uint4*>(xq + blk16 * 16u);
            int32_t dp = d_sdot4(wv.x, xv.x, 0);
            dp = d_sdot4(wv.y, xv.y, dp);
            dp = d_sdot4(wv.z, xv.z, dp);
            dp = d_sdot4(wv.w, xv.w, dp);
            acc = fmaf(d_fp16_to_f32(ds_row[ib]) * xd[blk16], static_cast<float>(dp), acc);
        }
    } else {
        // cols multiple of 256 (e.g. 2560 -> 10 chunks of 256): 1 lane = 4 elems = 1 u32!
        const uint32_t chunks = cols >> 8;
        const uint32_t b_in   = lane >> 3;
        const uint32_t sub    = lane & 7u;
        const uint32_t* xq32  = reinterpret_cast<const uint32_t*>(xq);
        for (uint32_t ch = 0; ch < chunks; ++ch) {
            uint32_t ib    = ch * 8u + b_in;
            uint32_t blk16 = ib * 2u + (sub >> 2);
            uint32_t widx  = ib * 8u + sub;
            uint32_t wv = ldg_u32_stream(reinterpret_cast<const uint32_t*>(qs_row) + widx);
            uint32_t xv = xq32[widx];
            int32_t dp  = d_sdot4(wv, xv, 0);
            acc = fmaf(d_fp16_to_f32(ds_row[ib]) * xd[blk16], static_cast<float>(dp), acc);
        }
    }
    return wave64_sum(acc);
}

// Planar Q8_0 subwave-8 DP4A partial dot (for cols=320 shared expert down)
__device__ __forceinline__ float dot_q8_planar_sub8_dp4a_partial(
    const int8_t* __restrict__ qs_row, const uint16_t* __restrict__ ds_row,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    uint32_t cols, uint32_t sub) {
    const uint32_t nb = cols >> 5;
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(qs_row);
    const uint32_t* xq32 = reinterpret_cast<const uint32_t*>(xq);
    float acc = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        uint32_t widx  = ib * 8u + sub;
        uint32_t blk16 = ib * 2u + (sub >> 2);
        uint32_t wv    = ldg_u32_stream(qs32 + widx);
        uint32_t xv    = xq32[widx];
        int32_t dp     = d_sdot4(wv, xv, 0);
        acc = fmaf(d_fp16_to_f32(ds_row[ib]) * xd[blk16], static_cast<float>(dp), acc);
    }
    return acc;
}

// Planar Q6_K Wave64 DP4A dot (1 KiB LDS sm_qh LUT -> 673 GB/s HBM2!)
__device__ __forceinline__ float dot_q6k_planar_dp4a_wave64(
    const uint32_t* __restrict__ ql_row,
    const uint16_t* __restrict__ qh_row,
    const int8_t*   __restrict__ sc_row,
    const uint16_t* __restrict__ d_row,
    const uint32_t* __restrict__ xq32,
    const float*    __restrict__ xd,
    const int16_t*  __restrict__ xsum8,
    const uint32_t* __restrict__ sm_qh,
    uint32_t cols, uint32_t lane) {
    const uint32_t iters = cols >> 9; // 5 for 2560, 6 for 3072
    float acc = 0.0f;
    for (uint32_t it = 0; it < iters; ++it) {
        uint32_t g   = it * 64u + lane;
        uint32_t ql4 = ldg_u32_stream(ql_row + g);
        uint16_t qh2 = ldg_u16_stream(qh_row + g);
        uint32_t w0  = (ql4 & 0x0F0F0F0Fu) | sm_qh[qh2 & 0xFFu];
        uint32_t w1  = ((ql4 >> 4) & 0x0F0F0F0Fu) | sm_qh[qh2 >> 8];
        uint32_t x0  = xq32[g * 2u];
        uint32_t x1  = xq32[g * 2u + 1u];
        int32_t  dp  = d_sdot4(w0, x0, 0);
        dp           = d_sdot4(w1, x1, dp) - 32 * static_cast<int32_t>(xsum8[g]);
        float scale  = d_fp16_to_f32(d_row[g >> 5]) * static_cast<float>(sc_row[g >> 1]) * xd[g >> 1];
        acc          = fmaf(scale, static_cast<float>(dp), acc);
    }
    return wave64_sum(acc);
}

// Planar Reordered-Pair IQ4_NL subwave-8 DP4A partial dot (512B LDS pair LUT, 100% v_dot4_i32_i8!)
__device__ __forceinline__ float dot_iq4_nl_planar_sub8_dp4a_partial(
    const uint32_t* __restrict__ qs_row32,
    const uint16_t* __restrict__ ds_row,
    const uint32_t* __restrict__ xq32,
    const float*    __restrict__ xd,
    const uint16_t* __restrict__ sm_iq4_pair,
    uint32_t cols, uint32_t sub) {
    const uint32_t chunks = cols >> 6; // 5 for cols=320 (each chunk = 8 u32 = 32 B = 64 elems)
    float acc = 0.0f;
    for (uint32_t k = 0; k < chunks; ++k) {
        uint32_t widx  = k * 8u + sub; // 0..39
        uint32_t ib32  = widx >> 2;    // 0..9
        uint32_t blk16 = widx >> 1;    // 0..19
        uint32_t qv    = ldg_u32_stream(qs_row32 + widx);
        uint32_t w0    = static_cast<uint32_t>(sm_iq4_pair[qv & 0xFFu]) |
                        (static_cast<uint32_t>(sm_iq4_pair[(qv >> 8) & 0xFFu]) << 16);
        uint32_t w1    = static_cast<uint32_t>(sm_iq4_pair[(qv >> 16) & 0xFFu]) |
                        (static_cast<uint32_t>(sm_iq4_pair[qv >> 24]) << 16);
        int32_t dp     = d_sdot4(w0, xq32[widx * 2u], 0);
        dp             = d_sdot4(w1, xq32[widx * 2u + 1u], dp);
        acc            = fmaf(d_fp16_to_f32(ds_row[ib32]) * xd[blk16], static_cast<float>(dp), acc);
    }
    return acc;
}

// Q2_0 dot product (cols multiple of 64; used on only 3 layers L08/10/13)
__device__ __forceinline__ float dot_q2_0_wave64(const block_q2_0* __restrict__ row, const float* __restrict__ x, uint32_t cols, uint32_t lane) {
    const uint32_t nb = cols >> 6;
    const uint32_t byte_idx = lane >> 2;
    const uint32_t bit_off  = (lane & 3u) * 2u;
    float acc = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        float d = d_fp16_to_f32(row[ib].d);
        int q = static_cast<int>((row[ib].qs[byte_idx] >> bit_off) & 3u) - 1;
        acc = fmaf(d * static_cast<float>(q), x[ib * 64u + lane], acc);
    }
    return wave64_sum(acc);
}

// Branchless 4-bit sign expansion -> two's complement negate of 4 non-zero int8 bytes (ZERO LDS!)
__device__ __forceinline__ uint32_t apply_4signs_i8x4(uint32_t g32, uint32_t s4) {
    uint32_t b = (s4 * 0x00204081u) & 0x01010101u;
    uint32_t m = (b << 8) - b;
    return (g32 ^ m) + b;
}

// Fused Single-Stream Gate+Up IQ2_S Wave64 DP4A Dot:
// 1 pointer instead of 6! 1664 B (416 u32) contiguous per row: [320 u32 qp_gu | 80 u32 hs_gu | 10 u32 d_gu]
// 1 global_load_dword glc+slc fetches BOTH gate & up! xq/xd staged in LDS (0 global x loads!)
__device__ __forceinline__ void dot2_iq2_s_merged_dp4a_wave64(
    const uint32_t* __restrict__ row416,
    const uint32_t* __restrict__ sm_xq32,
    const float*    __restrict__ sm_xd,
    const uint64_t* __restrict__ sm_grid,
    uint32_t lane, float& out_g, float& out_u) {
    const uint32_t l     = lane & 3u;
    const uint32_t qh_sh = 8u - 2u * l;
    const uint32_t* hs_p = row416 + 320u;
    const uint32_t* d_p  = row416 + 400u;
    float acc_g = 0.0f, acc_u = 0.0f;
    #pragma nounroll
    for (uint32_t it = 0; it < 5u; ++it) {
        uint32_t g    = it * 64u + lane;
        uint32_t qp2  = ldg_u32_stream(row416 + g); // 256 B contiguous glc+slc: lo16=gate, hi16=up!
        uint32_t hs2  = hs_p[g >> 2];               // L1 hit in same 1.6 KiB row!
        uint32_t d2   = d_p[g >> 5];                // L1 hit in same 1.6 KiB row!
        uint32_t x0   = sm_xq32[g * 2u];
        uint32_t x1   = sm_xq32[g * 2u + 1u];
        float    xdv  = sm_xd[g >> 1];

        // Gate
        {
            uint32_t qp   = qp2 & 0xFFFFu;
            uint32_t hs   = hs2 & 0xFFFFu;
            uint32_t gidx = (qp & 0xFFu) | (((hs & 0xFFu) << qh_sh) & 0x300u);
            uint64_t grd  = sm_grid[gidx];
            uint32_t sg   = qp >> 8;
            uint32_t w0   = apply_4signs_i8x4(static_cast<uint32_t>(grd), sg & 0xFu);
            uint32_t w1   = apply_4signs_i8x4(static_cast<uint32_t>(grd >> 32), sg >> 4);
            int32_t  dp   = d_sdot4(w1, x1, d_sdot4(w0, x0, 0));
            uint32_t sc   = hs >> 8;
            float    dl   = d_fp16_to_f32(static_cast<uint16_t>(d2 & 0xFFFFu))
                          * (0.5f + static_cast<float>((l < 2u) ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
            acc_g         = fmaf(dl * xdv, static_cast<float>(dp), acc_g);
        }
        // Up
        {
            uint32_t qp   = qp2 >> 16;
            uint32_t hs   = hs2 >> 16;
            uint32_t gidx = (qp & 0xFFu) | (((hs & 0xFFu) << qh_sh) & 0x300u);
            uint64_t grd  = sm_grid[gidx];
            uint32_t sg   = qp >> 8;
            uint32_t w0   = apply_4signs_i8x4(static_cast<uint32_t>(grd), sg & 0xFu);
            uint32_t w1   = apply_4signs_i8x4(static_cast<uint32_t>(grd >> 32), sg >> 4);
            int32_t  dp   = d_sdot4(w1, x1, d_sdot4(w0, x0, 0));
            uint32_t sc   = hs >> 8;
            float    dl   = d_fp16_to_f32(static_cast<uint16_t>(d2 >> 16))
                          * (0.5f + static_cast<float>((l < 2u) ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
            acc_u         = fmaf(dl * xdv, static_cast<float>(dp), acc_u);
        }
    }
    out_g = wave64_sum(acc_g);
    out_u = wave64_sum(acc_u);
}

// IQ3_XXS Fused Gate+Up Wave64 DP4A Dot (4 layers)
__device__ __forceinline__ void dot2_iq3_xxs_dp4a_wave64(
    const block_iq3_xxs* __restrict__ rg, const block_iq3_xxs* __restrict__ ru,
    const uint32_t* __restrict__ xq32, const float* __restrict__ xd,
    const uint32_t* __restrict__ sm_grid, const uint8_t* __restrict__ sm_ksigns,
    const uint32_t* __restrict__ sm_signmask,
    uint32_t cols, uint32_t lane, float& out_g, float& out_u) {
    const uint32_t nb   = cols >> 8;
    const uint32_t ib32 = lane >> 3;
    const uint32_t l    = (lane >> 1) & 3u;
    const uint32_t half = lane & 1u;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        uint32_t g4  = ib * 64u + lane;
        uint32_t xv  = xq32[g4];
        float    xdv = xd[g4 >> 2];
        auto step = [&](const block_iq3_xxs& b) -> float {
            float d = d_fp16_to_f32(b.d);
            const uint8_t* ss = b.qs + 64u + 4u * ib32;
            uint32_t aux32 = static_cast<uint32_t>(ss[0]) |
                             (static_cast<uint32_t>(ss[1]) << 8) |
                             (static_cast<uint32_t>(ss[2]) << 16) |
                             (static_cast<uint32_t>(ss[3]) << 24);
            float db     = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            uint32_t sgn = sm_ksigns[(aux32 >> (7u * l)) & 127u];
            uint32_t m   = sm_signmask[half ? (sgn >> 4) : (sgn & 0xFu)];
            uint32_t g32 = sm_grid[b.qs[ib32 * 8u + 2u * l + half]];
            uint32_t w   = (g32 ^ m) + (m & 0x01010101u);
            int32_t  dp  = d_sdot4(w, xv, 0);
            return db * xdv * static_cast<float>(dp);
        };
        acc_g += step(rg[ib]);
        acc_u += step(ru[ib]);
    }
    out_g = wave64_sum(acc_g);
    out_u = wave64_sum(acc_u);
}

// IQ4_XS Fused Gate+Up Wave64 Dot (4 layers)
__device__ __forceinline__ void dot2_iq4_xs_wave64(
    const block_iq4_xs* __restrict__ rg, const block_iq4_xs* __restrict__ ru,
    const float* __restrict__ x, const int8_t* __restrict__ sm_iq4,
    uint32_t cols, uint32_t lane, float& out_g, float& out_u) {
    const uint32_t nb   = cols >> 8;
    const uint32_t ib32 = lane >> 3;
    const uint32_t sub  = (lane & 7u) * 2u;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        const float* xb = x + ib * 256u + ib32 * 32u + sub;
        float x0 = xb[0], x1 = xb[1], x2 = xb[16], x3 = xb[17];
        auto step = [&](const block_iq4_xs& b) -> float {
            float d = d_fp16_to_f32(b.d);
            int ls = ((b.scales_l[ib32 >> 1] >> (4u * (ib32 & 1u))) & 0xFu) |
                     (((b.scales_h >> (2u * ib32)) & 3u) << 4);
            float dl = d * static_cast<float>(ls - 32);
            uint8_t q0 = b.qs[ib32 * 16u + sub];
            uint8_t q1 = b.qs[ib32 * 16u + sub + 1u];
            float s = fmaf(static_cast<float>(sm_iq4[q0 & 0xFu]), x0,
                      fmaf(static_cast<float>(sm_iq4[q0 >> 4]),   x2,
                      fmaf(static_cast<float>(sm_iq4[q1 & 0xFu]), x1,
                           static_cast<float>(sm_iq4[q1 >> 4]) *  x3)));
            return dl * s;
        };
        acc_g += step(rg[ib]);
        acc_u += step(ru[ib]);
    }
    out_g = wave64_sum(acc_g);
    out_u = wave64_sum(acc_u);
}

// ============================================================================
// Standalone GEMV Kernels (Planar Q6_K DP4A 2-row/wave, Planar Q8_0 DP4A, F16 fdot2, F32)
// ============================================================================
// 2-row/wave 1KiB-LDS sm_qh Planar Q6_K DP4A GEMV (dual parallel streams -> 520-673 GB/s!)
// Grid: ((rows + 7) / 8) * 256, Block: 256
extern "C" __global__ __launch_bounds__(256, 4)
void gemv_q6k_dp4a_f32(
    const uint32_t* __restrict__ ql,
    const uint16_t* __restrict__ qh,
    const int8_t*   __restrict__ sc,
    const uint16_t* __restrict__ d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    const int16_t*  __restrict__ xsum8,
    float*          __restrict__ y,
    uint32_t rows, uint32_t cols) {
    __shared__ uint32_t sm_qh[256];
    {
        uint32_t b = threadIdx.x;
        sm_qh[b] = ((b & 3u) << 4) | (((b >> 2) & 3u) << 12) | (((b >> 4) & 3u) << 20) | (((b >> 6) & 3u) << 28);
    }
    __syncthreads();

    const uint32_t wave  = threadIdx.x >> 6;
    const uint32_t lane  = threadIdx.x & 63u;
    const uint32_t r0    = (blockIdx.x * 4u + wave) * 2u;
    if (r0 >= rows) return;
    const uint32_t r1    = (r0 + 1u < rows) ? (r0 + 1u) : r0;
    const uint64_t nb    = cols >> 8;
    const uint64_t q_str = nb * 32ULL;
    const uint64_t s_str = nb * 16ULL;
    const uint32_t* xq32 = reinterpret_cast<const uint32_t*>(xq);
    const uint32_t iters = cols >> 9;

    const uint32_t* ql0 = ql + static_cast<uint64_t>(r0) * q_str;
    const uint16_t* qh0 = qh + static_cast<uint64_t>(r0) * q_str;
    const int8_t*   sc0 = sc + static_cast<uint64_t>(r0) * s_str;
    const uint16_t* d0  = d  + static_cast<uint64_t>(r0) * nb;

    const uint32_t* ql1 = ql + static_cast<uint64_t>(r1) * q_str;
    const uint16_t* qh1 = qh + static_cast<uint64_t>(r1) * q_str;
    const int8_t*   sc1 = sc + static_cast<uint64_t>(r1) * s_str;
    const uint16_t* d1  = d  + static_cast<uint64_t>(r1) * nb;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t it = 0; it < iters; ++it) {
        uint32_t g   = it * 64u + lane;
        uint32_t x0  = xq32[g * 2u];
        uint32_t x1  = xq32[g * 2u + 1u];
        float    xdv = xd[g >> 1];
        int32_t  xs  = 32 * static_cast<int32_t>(xsum8[g]);

        uint32_t a_ql = ldg_u32_stream(ql0 + g);
        uint16_t a_qh = ldg_u16_stream(qh0 + g);
        uint32_t b_ql = ldg_u32_stream(ql1 + g);
        uint16_t b_qh = ldg_u16_stream(qh1 + g);

        uint32_t aw0 = (a_ql & 0x0F0F0F0Fu) | sm_qh[a_qh & 0xFFu];
        uint32_t aw1 = ((a_ql >> 4) & 0x0F0F0F0Fu) | sm_qh[a_qh >> 8];
        int32_t  adp = d_sdot4(aw1, x1, d_sdot4(aw0, x0, 0)) - xs;
        acc0 = fmaf(d_fp16_to_f32(d0[g >> 5]) * static_cast<float>(sc0[g >> 1]) * xdv, static_cast<float>(adp), acc0);

        uint32_t bw0 = (b_ql & 0x0F0F0F0Fu) | sm_qh[b_qh & 0xFFu];
        uint32_t bw1 = ((b_ql >> 4) & 0x0F0F0F0Fu) | sm_qh[b_qh >> 8];
        int32_t  bdp = d_sdot4(bw1, x1, d_sdot4(bw0, x0, 0)) - xs;
        acc1 = fmaf(d_fp16_to_f32(d1[g >> 5]) * static_cast<float>(sc1[g >> 1]) * xdv, static_cast<float>(bdp), acc1);
    }
    float s0 = wave64_sum(acc0);
    float s1 = wave64_sum(acc1);
    if (lane == 0u) {
        y[r0] = s0;
        if (r0 + 1u < rows) y[r0 + 1u] = s1;
    }
}

// Fused HC Down (Planar Q8_0 DP4A, 2-wave Split-K for cols=10240) + optional HC Inject (4 F32 rows)
extern "C" __global__ __launch_bounds__(128, 8)
void hc_down_inject_q8_planar(
    const int8_t*   __restrict__ qs,
    const uint16_t* __restrict__ ds,
    const float*    __restrict__ x_f32,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_d,
    float*          __restrict__ y_lo,
    const float*    __restrict__ w_inj,
    float*          __restrict__ y_inj,
    uint32_t rows, uint32_t cols, float scale_out) {
    const uint32_t bid  = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63u;
    __shared__ float sm_part[2];

    if (bid < rows) {
        const uint32_t chunks = cols >> 10; // 10
        const uint32_t b_in   = lane >> 1;  // 0..31
        const uint32_t half   = lane & 1u;
        const int8_t*   qs_row = qs + static_cast<uint64_t>(bid) * cols;
        const uint16_t* ds_row = ds + static_cast<uint64_t>(bid) * (cols >> 5);
        float acc = 0.0f;
        for (uint32_t ch = wave; ch < chunks; ch += 2u) {
            uint32_t ib    = ch * 32u + b_in;
            uint32_t blk16 = ib * 2u + half;
            uint4 wv = ldg_u32x4_stream(reinterpret_cast<const uint4*>(qs_row + blk16 * 16u));
            uint4 xv = *reinterpret_cast<const uint4*>(x_q8 + blk16 * 16u);
            int32_t dp = d_sdot4(wv.x, xv.x, 0);
            dp = d_sdot4(wv.y, xv.y, dp);
            dp = d_sdot4(wv.z, xv.z, dp);
            dp = d_sdot4(wv.w, xv.w, dp);
            acc = fmaf(d_fp16_to_f32(ds_row[ib]) * x_d[blk16], static_cast<float>(dp), acc);
        }
        float wsum = wave64_sum(acc);
        if (lane == 0u) sm_part[wave] = wsum;
        __syncthreads();
        if (threadIdx.x == 0u) {
            y_lo[bid] = d_silu((sm_part[0] + sm_part[1]) * scale_out);
        }
    } else if (w_inj != nullptr) {
        const uint32_t irow = bid - rows;
        if (irow < 4u) {
            const uint4* wr4 = reinterpret_cast<const uint4*>(w_inj + static_cast<uint64_t>(irow) * cols);
            const float4* x4 = reinterpret_cast<const float4*>(x_f32);
            const uint32_t n4 = cols >> 2;
            float acc = 0.0f;
            for (uint32_t c = threadIdx.x; c < n4; c += 128u) {
                uint4 wu = ldg_u32x4_stream(wr4 + c);
                float4 xv = x4[c];
                acc = fmaf(__uint_as_float(wu.x), xv.x,
                      fmaf(__uint_as_float(wu.y), xv.y,
                      fmaf(__uint_as_float(wu.z), xv.z,
                      fmaf(__uint_as_float(wu.w), xv.w, acc))));
            }
            float wsum = wave64_sum(acc);
            if (lane == 0u) sm_part[wave] = wsum;
            __syncthreads();
            if (threadIdx.x == 0u) {
                y_inj[irow] = (sm_part[0] + sm_part[1]) * scale_out;
            }
        }
    }
}

// Step 2: 128-bit-aligned LUT-free b=32 INT8 DP4A GEMV (2-row/wave, dwordx4, 781 GB/s = 93% HBM2!)
// Grid: (480 * 256 or 320 * 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void gemv_q8_128_v4_kernel(
    const uint4*    __restrict__ qs4,
    const uint16_t* __restrict__ ds,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    float*          __restrict__ y,
    uint32_t rows, uint32_t cols) {
    const uint32_t wave    = threadIdx.x >> 6;
    const uint32_t lane    = threadIdx.x & 63u;
    const uint32_t g_wave  = blockIdx.x * 4u + wave;
    const uint32_t stride  = gridDim.x * 4u;
    const uint32_t n_pairs = rows >> 1;
    const uint32_t row_u4  = cols >> 4;
    const uint32_t row_ds  = cols >> 5;
    const uint32_t iters   = cols >> 10;
    const uint4*   xq4     = reinterpret_cast<const uint4*>(xq);

    for (uint32_t p = g_wave; p < n_pairs; p += stride) {
        uint64_t r0 = p * 2ULL, r1 = r0 + 1ULL;
        const uint4*    w0 = qs4 + r0 * row_u4, *w1 = qs4 + r1 * row_u4;
        const uint16_t* d0 = ds  + r0 * row_ds, *d1 = ds  + r1 * row_ds;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t it = 0; it < iters; ++it) {
            uint32_t b16 = it * 64u + lane;
            uint4    xv  = xq4[b16];
            float    xdv = xd[b16];
            uint4    av  = ldg_u32x4_stream(w0 + b16);
            uint4    bv  = ldg_u32x4_stream(w1 + b16);
            int32_t  adp = d_sdot4(av.w, xv.w, d_sdot4(av.z, xv.z, d_sdot4(av.y, xv.y, d_sdot4(av.x, xv.x, 0))));
            int32_t  bdp = d_sdot4(bv.w, xv.w, d_sdot4(bv.z, xv.z, d_sdot4(bv.y, xv.y, d_sdot4(bv.x, xv.x, 0))));
            acc0 = fmaf(d_fp16_to_f32(d0[b16 >> 1]) * xdv, static_cast<float>(adp), acc0);
            acc1 = fmaf(d_fp16_to_f32(d1[b16 >> 1]) * xdv, static_cast<float>(bdp), acc1);
        }
        if ((cols & 1023u) != 0u && lane < ((cols & 1023u) >> 4)) {
            uint32_t b16 = iters * 64u + lane;
            uint4    xv  = xq4[b16];
            float    xdv = xd[b16];
            uint4    av  = ldg_u32x4_stream(w0 + b16);
            uint4    bv  = ldg_u32x4_stream(w1 + b16);
            int32_t  adp = d_sdot4(av.w, xv.w, d_sdot4(av.z, xv.z, d_sdot4(av.y, xv.y, d_sdot4(av.x, xv.x, 0))));
            int32_t  bdp = d_sdot4(bv.w, xv.w, d_sdot4(bv.z, xv.z, d_sdot4(bv.y, xv.y, d_sdot4(bv.x, xv.x, 0))));
            acc0 = fmaf(d_fp16_to_f32(d0[b16 >> 1]) * xdv, static_cast<float>(adp), acc0);
            acc1 = fmaf(d_fp16_to_f32(d1[b16 >> 1]) * xdv, static_cast<float>(bdp), acc1);
        }
        float s0 = wave64_sum(acc0), s1 = wave64_sum(acc1);
        if (lane == 0u) { y[r0] = s0; y[r1] = s1; }
    }
}

// General Planar Q8_0 DP4A GEMV (PLE key/val & L02 attn_qkvz): 4 rows/block (256 threads)
extern "C" __global__ __launch_bounds__(256, 8)
void gemv_q8_planar_dp4a_f32(
    const int8_t*   __restrict__ qs,
    const uint16_t* __restrict__ ds,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    float*          __restrict__ y,
    uint32_t rows, uint32_t cols, float scale_out, uint32_t apply_silu) {
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t row  = blockIdx.x * 4u + wave;
    if (row >= rows) return;
    const uint64_t nb = cols >> 5;
    float sum = dot_q8_planar_dp4a_wave64(qs + static_cast<uint64_t>(row) * cols,
                                          ds + static_cast<uint64_t>(row) * nb,
                                          xq, xd, cols, lane) * scale_out;
    if (lane == 0u) y[row] = apply_silu ? d_silu(sum) : sum;
}

// Vectorized float4 glc+slc F32 GEMV (for ssm_ab 48 rows)
extern "C" __global__ __launch_bounds__(64, 8)
void gemv_f32_f32(const float* __restrict__ w, const float* __restrict__ x,
                  float* __restrict__ y, uint32_t rows, uint32_t cols, float scale_out) {
    const uint32_t row  = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= rows) return;
    const uint4* wr4 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t n4 = cols >> 2;
    float acc = 0.0f;
    for (uint32_t c = lane; c < n4; c += 64u) {
        uint4 wu = ldg_u32x4_stream(wr4 + c);
        float4 xv = x4[c];
        acc = fmaf(__uint_as_float(wu.x), xv.x,
              fmaf(__uint_as_float(wu.y), xv.y,
              fmaf(__uint_as_float(wu.z), xv.z,
              fmaf(__uint_as_float(wu.w), xv.w, acc))));
    }
    float sum = wave64_sum(acc) * scale_out;
    if (lane == 0u) y[row] = sum;
}

// Fused MoE Router [512 rows] + Shared Gate [row 512] + Atomic Last-Block Top-10 Selection in ONE launch!
// High-Occupancy 257 WGs x 128 threads (2 rows/WG -> 514 waves, 6.72 us!)
// Grid: (257 * 128, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 8)
void moe_router_f16_kernel(
    const uint16_t* __restrict__ w_f16,         // [513, 2560]
    const uint16_t* __restrict__ x_f16,         // [2560]
    float*          __restrict__ router_logits, // [512]
    float*          __restrict__ sh_gate,       // [4] (sh_gate[0] = sigmoid, sh_gate[1] = atomic done counter!)
    int32_t*        __restrict__ out_ids_10,    // [10]
    float*          __restrict__ out_wts_10) {  // [10]
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t row  = blockIdx.x * 2u + wave;

    if (row < 513u) {
        const uint4* wr = reinterpret_cast<const uint4*>(w_f16 + static_cast<uint64_t>(row) * 2560ULL);
        const uint4* xr = reinterpret_cast<const uint4*>(x_f16);
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t it = 0; it < 5u; ++it) {
            uint32_t idx = it * 64u + lane;
            uint4 wv = ldg_u32x4_stream(wr + idx);
            uint4 xv = xr[idx];
            acc = d_fdot2_u32(wv.w, xv.w, d_fdot2_u32(wv.z, xv.z, d_fdot2_u32(wv.y, xv.y, d_fdot2_u32(wv.x, xv.x, acc))));
        }
        float sum = wave64_sum(acc);
        if (lane == 0u) {
            if (row < 512u) router_logits[row] = sum;
            else            sh_gate[0] = d_sigmoid(sum);
        }
    }

    __threadfence();
    __syncthreads();
    __shared__ uint32_t sm_is_last;
    if (threadIdx.x == 0u) {
        uint32_t* cnt = reinterpret_cast<uint32_t*>(sh_gate) + 1u;
        uint32_t prev = atomicAdd(cnt, 1u);
        if (prev == 256u) {
            *cnt = 0u;
            sm_is_last = 1u;
        } else {
            sm_is_last = 0u;
        }
    }
    __syncthreads();

    // Last finishing block's Wave 0 immediately computes Top-10 from L2-hot router_logits[512]!
    __shared__ float sm_top[10];
    if (sm_is_last && wave == 0u) {
        // Invalidate stale L1 lines before reading logits written by other CUs
        asm volatile("buffer_wbinvl1" ::: "memory");
        const float4* l4 = reinterpret_cast<const float4*>(router_logits);
        float4 a = l4[lane * 2u];
        float4 b = l4[lane * 2u + 1u];
        float v0 = a.x, v1 = a.y, v2 = a.z, v3 = a.w;
        float v4 = b.x, v5 = b.y, v6 = b.z, v7 = b.w;

        #pragma nounroll
        for (int sel = 0; sel < 10; ++sel) {
            float lv = v0; uint32_t lk = 0u;
            if (v1 > lv) { lv = v1; lk = 1u; }
            if (v2 > lv) { lv = v2; lk = 2u; }
            if (v3 > lv) { lv = v3; lk = 3u; }
            if (v4 > lv) { lv = v4; lk = 4u; }
            if (v5 > lv) { lv = v5; lk = 5u; }
            if (v6 > lv) { lv = v6; lk = 6u; }
            if (v7 > lv) { lv = v7; lk = 7u; }
            float mv = lv;
            mv = fmaxf(mv, __shfl_xor(mv, 32, 64));
            mv = fmaxf(mv, __shfl_xor(mv, 16, 64));
            mv = fmaxf(mv, __shfl_xor(mv, 8,  64));
            mv = fmaxf(mv, __shfl_xor(mv, 4,  64));
            mv = fmaxf(mv, __shfl_xor(mv, 2,  64));
            mv = fmaxf(mv, __shfl_xor(mv, 1,  64));
            uint64_t mask = __ballot(lv == mv);
            int win_lane = __ffsll(static_cast<long long>(mask)) - 1;
            int32_t win_id = __shfl(static_cast<int32_t>(lane * 8u + lk), win_lane, 64);
            if (lane == 0u) {
                out_ids_10[sel] = win_id;
                sm_top[sel] = mv;
            }
            if (static_cast<int>(lane) == win_lane) {
                if      (lk == 0u) v0 = -1e30f;
                else if (lk == 1u) v1 = -1e30f;
                else if (lk == 2u) v2 = -1e30f;
                else if (lk == 3u) v3 = -1e30f;
                else if (lk == 4u) v4 = -1e30f;
                else if (lk == 5u) v5 = -1e30f;
                else if (lk == 6u) v6 = -1e30f;
                else               v7 = -1e30f;
            }
        }
        if (lane == 0u) {
            float m = sm_top[0];
            float sum = 0.0f;
            for (int i = 0; i < 10; ++i) {
                float e = __expf(sm_top[i] - m);
                sm_top[i] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (int i = 0; i < 10; ++i) out_wts_10[i] = sm_top[i] * inv;
        }
    }
}

// ============================================================================
// Hyper-Connections (4 streams x 2560 = 10240)
// ============================================================================

// Grouped RMSNorm + Fused inline Q8_1_16 activation quantizer (float4 coalesced!)
extern "C" __global__ __launch_bounds__(256, 8)
void hc_norm_kernel(
    const float* __restrict__ res_hc,
    const float* __restrict__ gamma,
    float*       __restrict__ xn,
    int8_t*      __restrict__ xn_q8,
    float*       __restrict__ xn_d,
    float eps) {
    const uint32_t s   = blockIdx.x; // 0..3
    const uint32_t tid = threadIdx.x;
    const float* xs = res_hc + s * 2560u;
    const float* gs = gamma  + s * 2560u;
    float*       os = xn     + s * 2560u;

    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sq = 0.0f;
    for (uint32_t i = tid; i < 640u; i += 256u) {
        float4 v = xs4[i];
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    __shared__ float smem[4];
    float wsum = wave64_sum(sq);
    if ((tid & 63u) == 0u) smem[tid >> 6] = wsum;
    __syncthreads();
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float inv = rsqrtf(tot * (1.0f / 2560.0f) + eps);
    const uint32_t sub = tid & 15u;
    for (uint32_t i = tid; i < 2560u; i += 256u) {
        float out_v = xs[i] * inv * gs[i];
        os[i] = out_v;
        quantize_q8_1_16_sub16(out_v, sub, (s * 2560u + i) >> 4, xn_q8, xn_d, nullptr);
    }
}

// Fused HC Up (Transposed [2560, 4, 320] Planar Q8_0 DP4A!) + Sigmoid Gate + 4-stream Mean
// + Fused mixed_f32 + mixed_f16 + mixed_q8/d/sum8 epilogue (ZERO extra launches!)
// Grid: (160 * 256, 1, 1), Block: (256, 1, 1) -> 16 channels/block x 160 = 2560 channels (640 waves = 10.7 waves/CU!)
extern "C" __global__ __launch_bounds__(256, 4)
void hc_up_mix_kernel(
    const float*    __restrict__ xn,
    const float*    __restrict__ lo,
    const int8_t*   __restrict__ w_qs, // [2560 * 4, 320] transposed planar Q8_0
    const uint16_t* __restrict__ w_ds, // [2560 * 4, 10] FP16
    float*          __restrict__ mixed,
    uint16_t*       __restrict__ mixed_f16,
    int8_t*         __restrict__ mixed_q8,
    float*          __restrict__ mixed_d,
    int16_t*        __restrict__ mixed_sum8) {
    __shared__ int8_t sm_lo_q8[320];
    __shared__ float  sm_lo_d[20];
    __shared__ float  sm_mixed[16];

    // Quantize lo[320] into 20 Q8_1_16 micro-blocks inside LDS (~10 cycles!)
    {
        uint32_t tid = threadIdx.x;
        float v0 = lo[tid];
        quantize_q8_1_16_sub16(v0, tid & 15u, tid >> 4, sm_lo_q8, sm_lo_d, nullptr);
        if (tid < 64u) {
            float v1 = lo[256u + tid];
            quantize_q8_1_16_sub16(v1, tid & 15u, 16u + (tid >> 4), sm_lo_q8, sm_lo_d, nullptr);
        }
    }
    __syncthreads();

    const uint32_t tid       = threadIdx.x;
    const uint32_t ch_in_blk = tid >> 4;          // 0..15
    const uint32_t c         = blockIdx.x * 16u + ch_in_blk;
    const uint32_t s         = (tid >> 2) & 3u;   // 0..3 (4 streams)
    const uint32_t k4        = tid & 3u;          // 0..3 (4 lanes/stream x 5 uint4 = 320 B!)

    const uint64_t row       = static_cast<uint64_t>(c) * 4ULL + s;
    const uint4*   w_row4    = reinterpret_cast<const uint4*>(w_qs + row * 320ULL);
    const uint16_t* d_row    = w_ds + row * 10ULL;
    const uint4*   sm_lo_u4  = reinterpret_cast<const uint4*>(sm_lo_q8);

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t t = 0; t < 5u; ++t) {
        uint32_t blk16 = t * 4u + k4; // 0..19
        uint4 wv = ldg_u32x4_stream(w_row4 + blk16);
        uint4 xv = sm_lo_u4[blk16];
        int32_t dp = d_sdot4(wv.x, xv.x, 0);
        dp = d_sdot4(wv.y, xv.y, dp);
        dp = d_sdot4(wv.z, xv.z, dp);
        dp = d_sdot4(wv.w, xv.w, dp);
        acc = fmaf(d_fp16_to_f32(d_row[blk16 >> 1]) * sm_lo_d[blk16], static_cast<float>(dp), acc);
    }
    float g = subwave4_sum(acc);
    float contrib = (k4 == 0u) ? (xn[s * 2560u + c] * d_sigmoid(g)) : 0.0f;
    contrib += __shfl_xor(contrib, 8, 16);
    contrib += __shfl_xor(contrib, 4, 16);
    if ((tid & 15u) == 0u) {
        sm_mixed[ch_in_blk] = contrib * 0.25f;
    }
    __syncthreads();

    if (tid < 16u) {
        float mv = sm_mixed[tid];
        uint32_t gc = blockIdx.x * 16u + tid;
        mixed[gc]     = mv;
        mixed_f16[gc] = __half_as_ushort(__float2half(mv));
        quantize_q8_1_16_sub16(mv, tid, blockIdx.x, mixed_q8, mixed_d, mixed_sum8);
    }
}

// Reusable sense-reversing N-WG persistent grid barrier (L2-coherent glc only -> ZERO HBM2 thrashing!)
__device__ __forceinline__ void grid_barrier_n(volatile uint32_t* bar, uint32_t n_wgs, uint32_t& gen) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t old = atomicAdd(const_cast<uint32_t*>(&bar[0]), 1u);
        if (old == n_wgs - 1u) {
            store_u32_glc(&bar[0], 0u);
            store_u32_glc(&bar[16], gen + 1u);
        } else {
            while (load_u32_glc(&bar[16]) <= gen) {
                asm volatile("s_sleep 1");
            }
        }
    }
    __syncthreads();
    asm volatile("buffer_wbinvl1" ::: "memory");
    gen += 1u;
}
__device__ __forceinline__ void grid_barrier_120(volatile uint32_t* bar, uint32_t& gen) {
    grid_barrier_n(bar, 120u, gen);
}

// ============================================================================
// Persistent 360-WG (6 WGs/CU!) Fused [Optional AllReduce+HC Combine] + HC Norm + 1-Pass Down/Inject + Coalesced uint4 Up/Mix!
// Grid: (360 * 256, 1, 1), Block: (256, 1, 1) -> 1440 waves = 24 waves/CU (6 waves/SIMD = 3x occupancy vs 120 WG!)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void hc_mix_fused_kernel(
    float*          __restrict__ res_hc,
    const float*    __restrict__ gamma,
    float*          __restrict__ xn,
    int8_t*         __restrict__ xn_q8,
    float*          __restrict__ xn_d,
    const int8_t*   __restrict__ down_qs,
    const uint16_t* __restrict__ down_ds,
    float*          __restrict__ y_lo,
    const float*    __restrict__ w_inj,
    float*          __restrict__ y_inj,
    const int8_t*   __restrict__ up_qs,
    const uint16_t* __restrict__ up_ds,
    float*          __restrict__ mixed,
    uint16_t*       __restrict__ mixed_f16,
    int8_t*         __restrict__ mixed_q8,
    float*          __restrict__ mixed_d,
    int16_t*        __restrict__ mixed_sum8,
    volatile uint32_t* __restrict__ bar,
    AllReducePayloadDev* __restrict__ ar_payload,
    AllReduceFlagsDev*   __restrict__ ar_flags,
    float*               __restrict__ ar_branch,
    float eps,
    uint32_t base_gen,
    uint32_t ar_rank,
    uint32_t ar_epoch,
    uint32_t ar_wire_mode,
    uint32_t ar_split3,
    uint64_t* __restrict__ trace_slot) {
    const uint32_t bid  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    uint32_t gen = base_gen;
    if (trace_slot && bid == 0u && tid == 0u) trace_slot[0] = __builtin_amdgcn_s_memrealtime();

    __shared__ float   sm_part[4];
    __shared__ int8_t  sm_lo_q8[320];
    __shared__ float   sm_lo_d[20];
    __shared__ float   sm_ch[4][16];
    __shared__ uint8_t sm_wire[2816];

    // === PHASE 0 (Optional): Fused TP=2 Split-MTYPE AllReduce + HC Combine ===
    if (ar_epoch != 0u) {
        if (bid == 0u) {
            if (ar_split3 != 0u) {
                #pragma nounroll
                for (uint32_t c = tid; c < 2560u; c += 256u) {
                    ar_branch[c] = ar_branch[c] + ar_branch[2560u + c] + ar_branch[5120u + c];
                }
                __syncthreads();
            }
            const uint32_t slot = ar_epoch & 1u;
            const uint32_t peer = ar_rank ^ 1u;
            uint8_t*       my_buf   = &ar_payload->rx_rank[peer][slot][0];
            const uint8_t* peer_buf = &ar_payload->rx_rank[ar_rank][slot][0];

            if (ar_wire_mode == 0u) {
                const uint32_t sub32 = tid & 31u;
                int8_t*   sm_q = reinterpret_cast<int8_t*>(sm_wire);
                uint16_t* sm_d = reinterpret_cast<uint16_t*>(sm_wire + 2560u);
                for (uint32_t b = (tid >> 5); b < 80u; b += 8u) {
                    float v = ar_branch[b * 32u + sub32];
                    float amax = fabsf(v);
                    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 8,  32));
                    amax = fmaxf(amax, __shfl_xor(amax, 4,  32));
                    amax = fmaxf(amax, __shfl_xor(amax, 2,  32));
                    amax = fmaxf(amax, __shfl_xor(amax, 1,  32));
                    float d     = amax * (1.0f / 127.0f);
                    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    int q = max(-127, min(127, __float2int_rn(v * inv_d)));
                    sm_q[b * 32u + sub32] = static_cast<int8_t>(q);
                    if (sub32 == 0u) sm_d[b] = __half_as_ushort(__float2half(d));
                }
                __syncthreads();
                uint4* dst4 = reinterpret_cast<uint4*>(my_buf);
                const uint4* src4 = reinterpret_cast<const uint4*>(sm_wire);
                if (tid < 170u) stg_u32x4_stream(dst4 + tid, src4[tid]);
            } else if (ar_wire_mode == 1u) {
                uint4* dst4 = reinterpret_cast<uint4*>(my_buf);
                const float4* b4 = reinterpret_cast<const float4*>(ar_branch);
                #pragma nounroll
                for (uint32_t i = tid; i < 320u; i += 256u) {
                    uint4 pk;
                    {
                        float4 a = b4[i * 2u];
                        __half2 h0 = __floats2half2_rn(a.x, a.y), h1 = __floats2half2_rn(a.z, a.w);
                        pk.x = *reinterpret_cast<const uint32_t*>(&h0);
                        pk.y = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    {
                        float4 b = b4[i * 2u + 1u];
                        __half2 h2 = __floats2half2_rn(b.x, b.y), h3 = __floats2half2_rn(b.z, b.w);
                        pk.z = *reinterpret_cast<const uint32_t*>(&h2);
                        pk.w = *reinterpret_cast<const uint32_t*>(&h3);
                    }
                    stg_u32x4_stream(dst4 + i, pk);
                }
            } else {
                uint4* dst4 = reinterpret_cast<uint4*>(my_buf);
                const uint4* b4 = reinterpret_cast<const uint4*>(ar_branch);
                for (uint32_t i = tid; i < 640u; i += 256u) stg_u32x4_stream(dst4 + i, b4[i]);
            }

            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __threadfence_system();
            __syncthreads();
            if (tid == 0u) {
                store_u32_glc_slc(&ar_flags->epoch[peer][0][0], ar_epoch);
                while (load_u32_glc_slc(&ar_flags->epoch[ar_rank][0][0]) < ar_epoch) asm volatile("s_sleep 1");
            }
            __syncthreads();
            asm volatile("buffer_wbinvl1" ::: "memory");

            if (ar_wire_mode == 0u) {
                const uint4* src4 = reinterpret_cast<const uint4*>(peer_buf);
                uint4* dst4 = reinterpret_cast<uint4*>(sm_wire);
                if (tid < 170u) dst4[tid] = ldg_u32x4_stream(src4 + tid);
                __syncthreads();
                const int8_t*   sm_q = reinterpret_cast<const int8_t*>(sm_wire);
                const uint16_t* sm_d = reinterpret_cast<const uint16_t*>(sm_wire + 2560u);
                #pragma nounroll
                for (uint32_t c = tid; c < 2560u; c += 256u) {
                    mixed[c] = ar_branch[c] + static_cast<float>(sm_q[c]) * d_fp16_to_f32(sm_d[c >> 5]);
                }
            } else if (ar_wire_mode == 1u) {
                const uint4* src4 = reinterpret_cast<const uint4*>(peer_buf);
                const float4* b4  = reinterpret_cast<const float4*>(ar_branch);
                float4* m4        = reinterpret_cast<float4*>(mixed);
                #pragma nounroll
                for (uint32_t i = tid; i < 320u; i += 256u) {
                    uint4 pk = ldg_u32x4_stream(src4 + i);
                    float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
                    float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
                    float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
                    float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
                    float4 la = b4[i * 2u];
                    float4 lb = b4[i * 2u + 1u];
                    m4[i * 2u]      = make_float4(la.x + p0.x, la.y + p0.y, la.z + p1.x, la.w + p1.y);
                    m4[i * 2u + 1u] = make_float4(lb.x + p2.x, lb.y + p2.y, lb.z + p3.x, lb.w + p3.y);
                }
            } else {
                const uint4* src4 = reinterpret_cast<const uint4*>(peer_buf);
                const float4* b4  = reinterpret_cast<const float4*>(ar_branch);
                float4* m4        = reinterpret_cast<float4*>(mixed);
                #pragma nounroll
                for (uint32_t i = tid; i < 640u; i += 256u) {
                    uint4 pu  = ldg_u32x4_stream(src4 + i);
                    float4 la = b4[i];
                    m4[i] = make_float4(la.x + __uint_as_float(pu.x), la.y + __uint_as_float(pu.y),
                                        la.z + __uint_as_float(pu.z), la.w + __uint_as_float(pu.w));
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0u) {
                store_u32_glc(&bar[2], ar_epoch);
                if (trace_slot) trace_slot[1] = __builtin_amdgcn_s_memrealtime();
            }
        } else if (bid < 4u) {
            if (tid == 0u) {
                while (load_u32_glc(&bar[2]) < ar_epoch) asm volatile("s_sleep 2");
            }
            __syncthreads();
            asm volatile("buffer_wbinvl1" ::: "memory");
        }
    } else if (trace_slot && bid == 0u && tid == 0u) {
        trace_slot[1] = trace_slot[0];
    }

    // === PHASE 1: Fused [Optional HC Combine] + Grouped RMSNorm + inline Q8_1_16 (WGs 0..3 -> 1 WG per stream) ===
    if (bid < 4u) {
        float*       xs = res_hc + bid * 2560u;
        const float* gs = gamma  + bid * 2560u;
        float*       os = xn     + bid * 2560u;
        float sq = 0.0f;
        if (ar_epoch != 0u) {
            const float ws = 2.0f * d_sigmoid(y_inj[bid]);
            float4*       xs4 = reinterpret_cast<float4*>(xs);
            const float4* br4 = reinterpret_cast<const float4*>(mixed);
            #pragma nounroll
            for (uint32_t i = tid; i < 640u; i += 256u) {
                float4 v = xs4[i];
                float4 b = br4[i];
                v.x = fmaf(b.x, ws, v.x);
                v.y = fmaf(b.y, ws, v.y);
                v.z = fmaf(b.z, ws, v.z);
                v.w = fmaf(b.w, ws, v.w);
                xs4[i] = v;
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        } else {
            const float4* xs4 = reinterpret_cast<const float4*>(xs);
            #pragma nounroll
            for (uint32_t i = tid; i < 640u; i += 256u) {
                float4 v = xs4[i];
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        }
        float wsum = wave64_sum(sq);
        if (lane == 0u) sm_part[wave] = wsum;
        __syncthreads();
        float inv = rsqrtf((sm_part[0] + sm_part[1] + sm_part[2] + sm_part[3]) * (1.0f / 2560.0f) + eps);
        const uint32_t sub = tid & 15u;
        #pragma nounroll
        for (uint32_t i = tid; i < 2560u; i += 256u) {
            float ov = xs[i] * inv * gs[i];
            os[i] = ov;
            quantize_q8_1_16_sub16(ov, sub, (bid * 2560u + i) >> 4, xn_q8, xn_d, nullptr);
        }
    }
    grid_barrier_n(bar, 360u, gen);

    // === PHASE 2: 1-PASS HC Down (320 WGs, 4-wave Split-K uint4 DP4A) + HC Inject (4 WGs) ===
    const uint32_t total_down = (w_inj != nullptr) ? 324u : 320u;
    if (bid < 320u) {
        const uint4*    w4  = reinterpret_cast<const uint4*>(down_qs + static_cast<uint64_t>(bid) * 10240ULL);
        const uint16_t* ds  = down_ds + static_cast<uint64_t>(bid) * 320ULL;
        const uint4*    xq4 = reinterpret_cast<const uint4*>(xn_q8);
        float acc = 0.0f;
        #pragma nounroll
        for (uint32_t ch = wave; ch < 10u; ch += 4u) {
            uint32_t b16 = ch * 64u + lane;
            uint4    wv  = ldg_u32x4_stream(w4 + b16);
            uint4    xv  = xq4[b16];
            int32_t  dp  = d_sdot4(wv.w, xv.w, d_sdot4(wv.z, xv.z, d_sdot4(wv.y, xv.y, d_sdot4(wv.x, xv.x, 0))));
            acc = fmaf(d_fp16_to_f32(ds[b16 >> 1]) * xn_d[b16], static_cast<float>(dp), acc);
        }
        float ws = wave64_sum(acc);
        if (lane == 0u) sm_part[wave] = ws;
        __syncthreads();
        if (tid == 0u) y_lo[bid] = d_silu((sm_part[0] + sm_part[1] + sm_part[2] + sm_part[3]) * 0.25f);
    } else if (bid < total_down) {
        const uint32_t irow = bid - 320u;
        const uint4* wr4 = reinterpret_cast<const uint4*>(w_inj + static_cast<uint64_t>(irow) * 10240ULL);
        const float4* x4 = reinterpret_cast<const float4*>(xn);
        float acc = 0.0f;
        for (uint32_t c = tid; c < 2560u; c += 256u) {
            uint4 wu = ldg_u32x4_stream(wr4 + c);
            float4 xv = x4[c];
            acc = fmaf(__uint_as_float(wu.x), xv.x, fmaf(__uint_as_float(wu.y), xv.y,
                  fmaf(__uint_as_float(wu.z), xv.z, fmaf(__uint_as_float(wu.w), xv.w, acc))));
        }
        float ws = wave64_sum(acc);
        if (lane == 0u) sm_part[wave] = ws;
        __syncthreads();
        if (tid == 0u) y_inj[irow] = (sm_part[0] + sm_part[1] + sm_part[2] + sm_part[3]) * 0.25f;
    }
    grid_barrier_n(bar, 360u, gen);

    // === PHASE 3: Coalesced Wave64 uint4 HC Up (160 WGs x 16 channels = 2 coalesced 8-ch halves/WG -> inline mixed_f16/q8!) ===
    if (bid < 160u) {
        {
            float v0 = y_lo[tid];
            quantize_q8_1_16_sub16(v0, tid & 15u, tid >> 4, sm_lo_q8, sm_lo_d, nullptr);
            if (tid < 64u) {
                float v1 = y_lo[256u + tid];
                quantize_q8_1_16_sub16(v1, tid & 15u, 16u + (tid >> 4), sm_lo_q8, sm_lo_d, nullptr);
            }
        }
        __syncthreads();
        const uint4* sm_lo4 = reinterpret_cast<const uint4*>(sm_lo_q8);
        const uint4* up_qs4 = reinterpret_cast<const uint4*>(up_qs);
        const uint32_t s  = wave;
        const uint32_t ch = lane >> 3;
        const uint32_t k8 = lane & 7u;

        #pragma nounroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t blk8 = bid * 2u + h;
            const uint4*    base4 = up_qs4 + (static_cast<uint64_t>(blk8) * 4ULL + s) * 160ULL;
            const uint16_t* d_p   = up_ds  + (static_cast<uint64_t>(blk8) * 4ULL + s) * 80ULL + ch * 10ULL;
            uint4 wv0 = ldg_u32x4_stream(base4 + lane);
            uint4 xv0 = sm_lo4[k8];
            int32_t dp0 = d_sdot4(wv0.w, xv0.w, d_sdot4(wv0.z, xv0.z, d_sdot4(wv0.y, xv0.y, d_sdot4(wv0.x, xv0.x, 0))));
            float acc   = d_fp16_to_f32(d_p[k8 >> 1]) * sm_lo_d[k8] * static_cast<float>(dp0);
            uint4 wv1 = ldg_u32x4_stream(base4 + 64u + lane);
            uint4 xv1 = sm_lo4[k8 + 8u];
            int32_t dp1 = d_sdot4(wv1.w, xv1.w, d_sdot4(wv1.z, xv1.z, d_sdot4(wv1.y, xv1.y, d_sdot4(wv1.x, xv1.x, 0))));
            acc = fmaf(d_fp16_to_f32(d_p[(k8 + 8u) >> 1]) * sm_lo_d[k8 + 8u], static_cast<float>(dp1), acc);
            if (k8 < 4u) {
                uint4 wv2 = ldg_u32x4_stream(base4 + 128u + ch * 4u + k8);
                uint4 xv2 = sm_lo4[k8 + 16u];
                int32_t dp2 = d_sdot4(wv2.w, xv2.w, d_sdot4(wv2.z, xv2.z, d_sdot4(wv2.y, xv2.y, d_sdot4(wv2.x, xv2.x, 0))));
                acc = fmaf(d_fp16_to_f32(d_p[(k8 + 16u) >> 1]) * sm_lo_d[k8 + 16u], static_cast<float>(dp2), acc);
            }
            float g = subwave8_sum(acc);
            if (k8 == 0u) sm_ch[s][h * 8u + ch] = xn[s * 2560u + blk8 * 8u + ch] * d_sigmoid(g);
        }
        __syncthreads();
        if (tid < 16u) {
            float mv = (sm_ch[0][tid] + sm_ch[1][tid] + sm_ch[2][tid] + sm_ch[3][tid]) * 0.25f;
            sm_ch[0][tid] = mv;
        }
        __syncthreads();
        if (tid < 16u) {
            float mv = sm_ch[0][tid];
            uint32_t gc = bid * 16u + tid;
            mixed[gc]     = mv;
            mixed_f16[gc] = __half_as_ushort(__float2half(mv));
            float amax = 0.0f;
            #pragma nounroll
            for (uint32_t k = 0; k < 16u; ++k) amax = fmaxf(amax, fabsf(sm_ch[0][k]));
            float d = amax * (1.0f / 127.0f);
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t q = max(-127, min(127, __float2int_rn(mv * inv_d)));
            mixed_q8[gc] = static_cast<int8_t>(q);
            sm_ch[1][tid] = static_cast<float>(q);
            if (tid == 0u) mixed_d[bid] = d;
        }
        __syncthreads();
        if (tid < 2u && mixed_sum8 != nullptr) {
            int32_t s8 = 0;
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) s8 += static_cast<int32_t>(sm_ch[1][tid * 8u + k]);
            mixed_sum8[bid * 2u + tid] = static_cast<int16_t>(s8);
        }
        __syncthreads();
        if (trace_slot && bid == 0u && tid == 0u) trace_slot[9] = __builtin_amdgcn_s_memrealtime();
    }
}

extern "C" __global__ __launch_bounds__(256, 8)
void hc_combine_kernel(float* __restrict__ res_hc, const float* __restrict__ branch,
                       const float* __restrict__ inject) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 2560u) return;
    float b = branch[c];
    float w0 = 2.0f * d_sigmoid(inject[0]);
    float w1 = 2.0f * d_sigmoid(inject[1]);
    float w2 = 2.0f * d_sigmoid(inject[2]);
    float w3 = 2.0f * d_sigmoid(inject[3]);
    res_hc[c +    0u] = fmaf(b, w0, res_hc[c +    0u]);
    res_hc[c + 2560u] = fmaf(b, w1, res_hc[c + 2560u]);
    res_hc[c + 5120u] = fmaf(b, w2, res_hc[c + 5120u]);
    res_hc[c + 7680u] = fmaf(b, w3, res_hc[c + 7680u]);
}

// ============================================================================
// Layer-1 PLE Consumer
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 8)
void ple_consumer_kernel(
    float*       __restrict__ res_hc,
    const float* __restrict__ ple_key,
    const float* __restrict__ ple_val,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    const float* __restrict__ conv_w,
    float*       __restrict__ conv_hist,
    float eps) {
    const uint32_t s    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t base = s * 2560u;

    __shared__ float sm0[4], sm1[4];

    float sq_k = 0.0f, sq_q = 0.0f;
    for (uint32_t i = tid; i < 2560u; i += 256u) {
        float kv = ple_key[base + i];
        float qv = res_hc[base + i];
        sq_k = fmaf(kv, kv, sq_k);
        sq_q = fmaf(qv, qv, sq_q);
    }
    float wk = wave64_sum(sq_k), wq = wave64_sum(sq_q);
    if ((tid & 63u) == 0u) { sm0[tid >> 6] = wk; sm1[tid >> 6] = wq; }
    __syncthreads();
    float inv_k = rsqrtf((sm0[0] + sm0[1] + sm0[2] + sm0[3]) * (1.0f / 2560.0f) + eps);
    float inv_q = rsqrtf((sm1[0] + sm1[1] + sm1[2] + sm1[3]) * (1.0f / 2560.0f) + eps);

    float dot = 0.0f;
    for (uint32_t i = tid; i < 2560u; i += 256u) {
        float nk = ple_key[base + i] * inv_k * norm_key[base + i];
        float nq = res_hc[base + i]  * inv_q * norm_query[base + i];
        dot = fmaf(nk, nq, dot);
    }
    float wd = wave64_sum(dot);
    if ((tid & 63u) == 0u) sm0[tid >> 6] = wd;
    __syncthreads();
    float sc = (sm0[0] + sm0[1] + sm0[2] + sm0[3]) * (1.0f / 50.59644256269407f);
    float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
    float gate = d_sigmoid(sgn * mag);

    float sq_g = 0.0f;
    for (uint32_t i = tid; i < 2560u; i += 256u) {
        float g = ple_val[i] * gate;
        sq_g = fmaf(g, g, sq_g);
    }
    float wg = wave64_sum(sq_g);
    if ((tid & 63u) == 0u) sm0[tid >> 6] = wg;
    __syncthreads();
    float inv_g = rsqrtf((sm0[0] + sm0[1] + sm0[2] + sm0[3]) * (1.0f / 2560.0f) + eps);

    for (uint32_t i = tid; i < 2560u; i += 256u) {
        uint32_t ch = base + i;
        float g   = ple_val[i] * gate;
        float cur = g * inv_g * norm_conv[ch];

        float h0 = conv_hist[0 * 10240u + ch];
        float h3 = conv_hist[3 * 10240u + ch];
        float h6 = conv_hist[6 * 10240u + ch];
        #pragma unroll
        for (uint32_t t = 0; t < 8u; ++t) {
            conv_hist[t * 10240u + ch] = conv_hist[(t + 1u) * 10240u + ch];
        }
        conv_hist[8u * 10240u + ch] = cur;

        const float* cw = conv_w + ch * 4u;
        float cv = fmaf(h0, cw[0], fmaf(h3, cw[1], fmaf(h6, cw[2], cur * cw[3])));
        res_hc[ch] += g + d_silu(cv);
    }
}

// ============================================================================
// Gated DeltaNet (GDN) — 100% On-GPU, ZERO SOLVE_TRI, Wave64 Register-Resident
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 8)
void gdn_conv_silu_l2norm_kernel(
    float*       __restrict__ qkv_local,
    const float* __restrict__ cw_q,
    const float* __restrict__ cw_k,
    const float* __restrict__ cw_v,
    float*       __restrict__ conv_hist,
    float*       __restrict__ qk_inv_norm,
    float eps) {
    const uint32_t head = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t ch   = head * 128u + tid;

    const float* cw = nullptr;
    if (head < 8u)       cw = cw_q + ch * 4u;
    else if (head < 16u) cw = cw_k + (ch - 1024u) * 4u;
    else                 cw = cw_v + (ch - 2048u) * 4u;

    float h0  = conv_hist[0u * 5120u + ch];
    float h1  = conv_hist[1u * 5120u + ch];
    float h2  = conv_hist[2u * 5120u + ch];
    float cur = qkv_local[ch];

    conv_hist[0u * 5120u + ch] = h1;
    conv_hist[1u * 5120u + ch] = h2;
    conv_hist[2u * 5120u + ch] = cur;

    float y = d_silu(fmaf(h0, cw[0], fmaf(h1, cw[1], fmaf(h2, cw[2], cur * cw[3]))));
    qkv_local[ch] = y;

    if (head < 16u) {
        __shared__ float sm[2];
        float wsum = wave64_sum(y * y);
        if ((tid & 63u) == 0u) sm[tid >> 6] = wsum;
        __syncthreads();
        if (tid == 0u) {
            qk_inv_norm[head] = rsqrtf(sm[0] + sm[1] + eps);
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 8)
void gdn_recurrence_wave64_kernel(
    const float* __restrict__ qkv_local,
    const float* __restrict__ qk_inv_norm,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float*       __restrict__ state,
    float*       __restrict__ gdn_out) {
    const uint32_t vh   = blockIdx.x;
    const uint32_t tile = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t kh   = vh & 7u;
    const uint32_t vc0  = tile * 4u;

    const float q_scale = qk_inv_norm[kh] * 0.088388347648318447f;
    const float k_scale = qk_inv_norm[8u + kh];

    const uint32_t q_base = kh * 128u;
    const uint32_t k_base = 1024u + kh * 128u;
    const float q0 = qkv_local[q_base + lane]       * q_scale;
    const float q1 = qkv_local[q_base + lane + 64u] * q_scale;
    const float k0 = qkv_local[k_base + lane]       * k_scale;
    const float k1 = qkv_local[k_base + lane + 64u] * k_scale;

    const float decay = d_gdn_decay(d_softplus(alpha[vh] + dt_bias[vh]) * ssm_a[vh]);
    const float bgate = d_sigmoid(beta[vh]);

    const uint64_t s_head_base = static_cast<uint64_t>(vh) * 16384ULL;
    const float* v_ptr = qkv_local + 2048u + vh * 128u + vc0;

    #pragma unroll
    for (uint32_t c = 0; c < 4u; ++c) {
        float* scol = state + s_head_base + static_cast<uint64_t>(vc0 + c) * 128ULL;
        float s0 = scol[lane]       * decay;
        float s1 = scol[lane + 64u] * decay;

        float pred = wave64_sum(fmaf(s0, k0, s1 * k1));
        float delta = (v_ptr[c] - pred) * bgate;

        s0 = fmaf(k0, delta, s0);
        s1 = fmaf(k1, delta, s1);
        scol[lane]       = s0;
        scol[lane + 64u] = s1;

        float out_val = wave64_sum(fmaf(s0, q0, s1 * q1));
        if (lane == 0u) {
            gdn_out[vh * 128u + vc0 + c] = out_val;
        }
    }
}

// Per-Head RMSNorm * ssm_norm * sigmoid(z) + Fused Q8_1_16 epilogue for ssm_out DP4A!
extern "C" __global__ __launch_bounds__(64, 8)
void gdn_norm_sigmoid_gate_kernel(
    float*       __restrict__ gdn_out,
    const float* __restrict__ z_local,
    const float* __restrict__ ssm_norm,
    int8_t*      __restrict__ out_q8,
    float*       __restrict__ out_d,
    int16_t*     __restrict__ out_sum8,
    float eps) {
    const uint32_t vh   = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t i0   = vh * 128u + lane;
    const uint32_t i1   = i0 + 64u;
    float v0 = gdn_out[i0];
    float v1 = gdn_out[i1];
    float inv = rsqrtf(wave64_sum(fmaf(v0, v0, v1 * v1)) * (1.0f / 128.0f) + eps);
    float o0 = v0 * inv * ssm_norm[lane]       * d_sigmoid(z_local[i0]);
    float o1 = v1 * inv * ssm_norm[lane + 64u] * d_sigmoid(z_local[i1]);
    gdn_out[i0] = o0;
    gdn_out[i1] = o1;
    quantize_q8_1_16_sub16(o0, lane & 15u, i0 >> 4, out_q8, out_d, out_sum8);
    quantize_q8_1_16_sub16(o1, lane & 15u, i1 >> 4, out_q8, out_d, out_sum8);
}

// ============================================================================
// QSA Full Attention (12 layers, TP=2: 12 Q-heads, 1 KV-head per GPU, head_dim=256)
// Paged FP16 KV Cache (page_size=32) + Native v_dot2_f32_f16 Wave64 Split-K FlashDecoding + Lightning Indexer!
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 8)
void qsa_qk_norm_rope_kv_kernel(
    float*          __restrict__ q_full,
    float*          __restrict__ k_cur,
    const float*    __restrict__ v_cur,
    const float*    __restrict__ q_norm,
    const float*    __restrict__ k_norm,
    uint16_t*       __restrict__ kv_k,
    uint16_t*       __restrict__ kv_v,
    const uint32_t* __restrict__ page_tbl,
    uint32_t pos,
    float eps,
    float rope_theta) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    float* vec = (bid < 12u) ? (q_full + bid * 512u) : k_cur;
    const float* nw = (bid < 12u) ? q_norm : k_norm;

    __shared__ float sm[4];
    __shared__ float sh_vec[256];

    float val = vec[tid];
    float wsum = wave64_sum(val * val);
    if ((tid & 63u) == 0u) sm[tid >> 6] = wsum;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 256.0f) + eps);
    sh_vec[tid] = val * inv * nw[tid];
    __syncthreads();

    float out_v = sh_vec[tid];
    if (tid < 64u) {
        uint32_t pair = tid & 31u;
        float freq = __powf(rope_theta, -static_cast<float>(pair) * (1.0f / 32.0f));
        float ang  = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sh_vec[pair];
        float x1 = sh_vec[pair + 32u];
        out_v = (tid < 32u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (bid < 12u) {
        vec[tid] = out_v;
    } else {
        k_cur[tid] = out_v;
        uint64_t tok_slot = static_cast<uint64_t>(page_tbl[pos >> 5]) * 32ULL + (pos & 31u);
        kv_k[tok_slot * 256ULL + tid] = __half_as_ushort(__float2half(out_v));
        kv_v[tok_slot * 256ULL + tid] = __half_as_ushort(__float2half(v_cur[tid]));
    }
}

// Wave64 Split-K FlashDecoding over Paged FP16 KV Cache (native v_dot2_f32_f16, num_warps=4, num_stages=1, ZERO inner barriers!)
// Grid: (12 * 256, num_splits, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_gqa_attn_splitk_kernel(
    const float*    __restrict__ q_full,
    const uint16_t* __restrict__ kv_k,
    const uint16_t* __restrict__ kv_v,
    const uint32_t* __restrict__ page_tbl,
    const uint32_t* __restrict__ sel_toks, // nullptr for dense [0..n_toks), else sparse selected indices
    float*          __restrict__ split_buf,
    float*          __restrict__ attn_out,
    int8_t*         __restrict__ out_q8,
    float*          __restrict__ out_d,
    int16_t*        __restrict__ out_sum8,
    uint32_t n_toks,
    uint32_t num_splits) {
    const uint32_t h     = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 6;
    const uint32_t lane  = tid & 63u;

    const float4 qv4 = reinterpret_cast<const float4*>(q_full + h * 512u)[lane];
    const float q0 = qv4.x * 0.0625f;
    const float q1 = qv4.y * 0.0625f;
    const float q2 = qv4.z * 0.0625f;
    const float q3 = qv4.w * 0.0625f;
    __half2 qh01 = __floats2half2_rn(q0, q1);
    __half2 qh23 = __floats2half2_rn(q2, q3);
    const uint32_t qu0 = *reinterpret_cast<const uint32_t*>(&qh01);
    const uint32_t qu1 = *reinterpret_cast<const uint32_t*>(&qh23);

    const uint32_t t_per = (n_toks + num_splits - 1u) / num_splits;
    const uint32_t t_beg = split * t_per;
    const uint32_t t_end = (t_beg + t_per < n_toks) ? (t_beg + t_per) : n_toks;

    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(kv_k);
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(kv_v);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    #pragma nounroll
    for (uint32_t ti = t_beg + wave; ti < t_end; ti += 4u) {
        uint32_t t = (sel_toks != nullptr) ? sel_toks[ti] : ti;
        uint64_t tok_slot = static_cast<uint64_t>(page_tbl[t >> 5]) * 32ULL + (t & 31u);
        uint64_t base32   = tok_slot * 128ULL + lane * 2u;

        uint32_t ku0 = ldg_u32_stream(k32 + base32);
        uint32_t ku1 = ldg_u32_stream(k32 + base32 + 1u);
        float dot    = d_fdot2_u32(qu1, ku1, d_fdot2_u32(qu0, ku0, 0.0f));
        float score  = wave64_sum(dot);

        float new_max = fmaxf(m_max, score);
        float alpha   = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
        float p       = __expf(score - new_max);

        uint32_t vu0 = ldg_u32_stream(v32 + base32);
        uint32_t vu1 = ldg_u32_stream(v32 + base32 + 1u);
        float2 vf01  = __half22float2(*reinterpret_cast<const __half2*>(&vu0));
        float2 vf23  = __half22float2(*reinterpret_cast<const __half2*>(&vu1));

        o0 = fmaf(o0, alpha, p * vf01.x);
        o1 = fmaf(o1, alpha, p * vf01.y);
        o2 = fmaf(o2, alpha, p * vf23.x);
        o3 = fmaf(o3, alpha, p * vf23.y);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][256];
    if (lane == 0u) {
        sm_m[wave] = m_max;
        sm_l[wave] = l_sum;
    }
    sm_o[wave][lane * 4u + 0u] = o0;
    sm_o[wave][lane * 4u + 1u] = o1;
    sm_o[wave][lane * 4u + 2u] = o2;
    sm_o[wave][lane * 4u + 3u] = o3;
    __syncthreads();

    float m_tot = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (uint32_t w = 0; w < 4u; ++w) {
        if (sm_l[w] > 0.0f) {
            float sc = __expf(sm_m[w] - m_tot);
            l_tot = fmaf(sm_l[w], sc, l_tot);
            o_tot = fmaf(sm_o[w][tid], sc, o_tot);
        }
    }

    if (num_splits == 1u) {
        float ov = (l_tot > 0.0f ? (o_tot / l_tot) : 0.0f) * d_sigmoid(q_full[h * 512u + 256u + tid]);
        uint32_t idx = h * 256u + tid;
        attn_out[idx] = ov;
        quantize_q8_1_16_sub16(ov, tid & 15u, idx >> 4, out_q8, out_d, out_sum8);
    } else {
        float* dst = split_buf + static_cast<uint64_t>(h * num_splits + split) * 258ULL;
        dst[tid] = o_tot;
        if (tid == 0u) {
            dst[256u] = m_tot;
            dst[257u] = l_tot;
        }
    }
}

// Split-K FlashDecoding final merge + sigmoid(gate) + inline Q8_1_16 epilogue (12 WGs x 256 threads)
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_gqa_attn_reduce_kernel(
    const float* __restrict__ q_full,
    const float* __restrict__ split_buf,
    float*       __restrict__ attn_out,
    int8_t*      __restrict__ out_q8,
    float*       __restrict__ out_d,
    int16_t*     __restrict__ out_sum8,
    uint32_t num_splits) {
    const uint32_t h   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    float m_tot = -1e30f;
    for (uint32_t s = 0; s < num_splits; ++s) {
        const float* src = split_buf + static_cast<uint64_t>(h * num_splits + s) * 258ULL;
        if (src[257u] > 0.0f) m_tot = fmaxf(m_tot, src[256u]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint32_t s = 0; s < num_splits; ++s) {
        const float* src = split_buf + static_cast<uint64_t>(h * num_splits + s) * 258ULL;
        float ls = src[257u];
        if (ls > 0.0f) {
            float sc = __expf(src[256u] - m_tot);
            l_tot = fmaf(ls, sc, l_tot);
            o_tot = fmaf(src[tid], sc, o_tot);
        }
    }
    float ov = (l_tot > 0.0f ? (o_tot / l_tot) : 0.0f) * d_sigmoid(q_full[h * 512u + 256u + tid]);
    uint32_t idx = h * 256u + tid;
    attn_out[idx] = ov;
    quantize_q8_1_16_sub16(ov, tid & 15u, idx >> 4, out_q8, out_d, out_sum8);
}

// QSA Lightning Indexer Step 1: FP16 fdot2 projection of k_raw[128] (always) + q[512] (only when need_q!=0)
// Grid: ((need_q ? 160 : 32) * 256, 1, 1), Block: (256, 1, 1) -> 4 rows/WG
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_idx_proj_f16_kernel(
    const uint16_t* __restrict__ w_qk_f16, // [640, 2560]: rows 0..511 = q, rows 512..639 = k
    const uint16_t* __restrict__ x_f16,    // [2560]
    float*          __restrict__ qk_out,   // [640]: 0..511 = q, 512..639 = k
    uint32_t row_start,
    uint32_t n_rows) {
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t r    = blockIdx.x * 4u + wave;
    if (r >= n_rows) return;
    const uint32_t row = row_start + r;
    const uint4* wr = reinterpret_cast<const uint4*>(w_qk_f16 + static_cast<uint64_t>(row) * 2560ULL);
    const uint4* xr = reinterpret_cast<const uint4*>(x_f16);
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t it = 0; it < 5u; ++it) {
        uint32_t idx = it * 64u + lane;
        uint4 wv = ldg_u32x4_stream(wr + idx);
        uint4 xv = xr[idx];
        acc = d_fdot2_u32(wv.x, xv.x, acc);
        acc = d_fdot2_u32(wv.y, xv.y, acc);
        acc = d_fdot2_u32(wv.z, xv.z, acc);
        acc = d_fdot2_u32(wv.w, xv.w, acc);
    }
    float sum = wave64_sum(acc);
    if (lane == 0u) qk_out[row] = sum;
}

// QSA Lightning Indexer Step 2: update k_raw ring[4, 128]; if (pos&3)==3 pool+norm+RoPE -> idx_k_pool[pos>>2];
// if need_q!=0 also norm+RoPE the 4 q heads[4, 128]! Grid: (5 * 128, 1, 1) when need_q else (128, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 8)
void qsa_idx_pool_rope_kernel(
    float*       __restrict__ qk_buf,      // [640]: 0..511 = q, 512..639 = k_raw_cur
    float*       __restrict__ k_raw_ring,  // [4, 128]
    uint16_t*    __restrict__ k_pool_f16,  // [max_pools, 128]
    const float* __restrict__ q_norm,      // [128]
    const float* __restrict__ k_norm,      // [128]
    uint32_t pos,
    float eps,
    float rope_theta) {
    const uint32_t bid = blockIdx.x; // 0 = K pool update, 1..4 = Q heads 0..3
    const uint32_t tid = threadIdx.x;
    __shared__ float sm[2];
    __shared__ float sh_v[128];

    if (bid == 0u) {
        uint32_t slot = pos & 3u;
        float kc = qk_buf[512u + tid];
        k_raw_ring[slot * 128u + tid] = kc;
        if (slot != 3u) return;
        float mean_k = 0.25f * (k_raw_ring[0u + tid] + k_raw_ring[128u + tid] + k_raw_ring[256u + tid] + kc);
        float wsum = wave64_sum(mean_k * mean_k);
        if ((tid & 63u) == 0u) sm[tid >> 6] = wsum;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1]) * (1.0f / 128.0f) + eps);
        sh_v[tid] = mean_k * inv * k_norm[tid];
        __syncthreads();
        float out_v = sh_v[tid];
        uint32_t pool_id = pos >> 2;
        if (tid < 64u) {
            uint32_t pair = tid & 31u;
            float freq = __powf(rope_theta, -static_cast<float>(pair) * (1.0f / 32.0f));
            float ang  = static_cast<float>(pool_id * 4u) * freq;
            float s, c;
            __sincosf(ang, &s, &c);
            float x0 = sh_v[pair];
            float x1 = sh_v[pair + 32u];
            out_v = (tid < 32u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        k_pool_f16[static_cast<uint64_t>(pool_id) * 128ULL + tid] = __half_as_ushort(__float2half(out_v));
    } else {
        uint32_t qh = bid - 1u;
        float* qp = qk_buf + qh * 128u;
        float qv = qp[tid];
        float wsum = wave64_sum(qv * qv);
        if ((tid & 63u) == 0u) sm[tid >> 6] = wsum;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1]) * (1.0f / 128.0f) + eps);
        sh_v[tid] = qv * inv * q_norm[tid];
        __syncthreads();
        float out_v = sh_v[tid];
        if (tid < 64u) {
            uint32_t pair = tid & 31u;
            float freq = __powf(rope_theta, -static_cast<float>(pair) * (1.0f / 32.0f));
            float ang  = static_cast<float>(pos) * freq;
            float s, c;
            __sincosf(ang, &s, &c);
            float x0 = sh_v[pair];
            float x1 = sh_v[pair + 32u];
            out_v = (tid < 32u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        qp[tid] = out_v;
    }
}

// QSA Lightning Indexer Step 3 (only when seq_len > 2048): score all n_pool pools + select top-512 pools + tail!
// Phase A: score pools -> Grid ((n_pool + 3) / 4 * 256, 1, 1), Block (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_idx_score_pools_kernel(
    const float*    __restrict__ q_buf,      // [4, 128]
    const uint16_t* __restrict__ k_pool_f16, // [n_pool, 128]
    float*          __restrict__ scores,     // [n_pool]
    uint32_t n_pool) {
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t p    = blockIdx.x * 4u + wave;
    if (p >= n_pool) return;
    const uint16_t* kp = k_pool_f16 + static_cast<uint64_t>(p) * 128ULL;
    float k0 = d_fp16_to_f32(ldg_u16_stream(kp + lane));
    float k1 = d_fp16_to_f32(ldg_u16_stream(kp + lane + 64u));
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t h = 0; h < 4u; ++h) {
        const float* qp = q_buf + h * 128u;
        float d = wave64_sum(fmaf(qp[lane], k0, qp[lane + 64u] * k1));
        tot += fmaxf(d, 0.0f);
    }
    if (lane == 0u) scores[p] = tot * 0.088388347648318447f; // 1 / sqrt(128)
}

// Phase B: select top-512 pools out of n_pool (n_pool <= 8192) -> write 2048 + tail token indices!
// Grid: (256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_idx_topk512_kernel(
    float*    __restrict__ scores,   // [n_pool] (clobbered with -1e30 as picked)
    uint32_t* __restrict__ sel_toks, // [2052]
    uint32_t n_pool,
    uint32_t seq_len) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    __shared__ float    sm_v[4];
    __shared__ uint32_t sm_i[4];

    for (uint32_t k = 0; k < 512u; ++k) {
        float lv = -1e30f;
        uint32_t li = 0u;
        for (uint32_t p = tid; p < n_pool; p += 256u) {
            float v = scores[p];
            if (v > lv) { lv = v; li = p; }
        }
        float mv = lv;
        mv = fmaxf(mv, __shfl_xor(mv, 32, 64));
        mv = fmaxf(mv, __shfl_xor(mv, 16, 64));
        mv = fmaxf(mv, __shfl_xor(mv, 8,  64));
        mv = fmaxf(mv, __shfl_xor(mv, 4,  64));
        mv = fmaxf(mv, __shfl_xor(mv, 2,  64));
        mv = fmaxf(mv, __shfl_xor(mv, 1,  64));
        uint64_t mask = __ballot(lv == mv);
        int win_lane = __ffsll(static_cast<long long>(mask)) - 1;
        uint32_t win_id = __shfl(li, win_lane, 64);
        if (lane == 0u) { sm_v[wave] = mv; sm_i[wave] = win_id; }
        __syncthreads();
        if (tid == 0u) {
            float bv = sm_v[0]; uint32_t bi = sm_i[0];
            for (uint32_t w = 1u; w < 4u; ++w) {
                if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) { bv = sm_v[w]; bi = sm_i[w]; }
            }
            scores[bi] = -1e30f;
            sel_toks[k * 4u + 0u] = bi * 4u + 0u;
            sel_toks[k * 4u + 1u] = bi * 4u + 1u;
            sel_toks[k * 4u + 2u] = bi * 4u + 2u;
            sel_toks[k * 4u + 3u] = bi * 4u + 3u;
        }
        __syncthreads();
    }
    // Append incomplete tail tokens [n_pool*4 .. seq_len)
    if (tid < 4u) {
        uint32_t t = n_pool * 4u + tid;
        if (t < seq_len) sel_toks[2048u + tid] = t;
    }
}

// ============================================================================
// MoE Router Top-10 Selection (Branchless Wave64 fmaxf + __ballot + __ffsll!)
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 8)
void moe_router_top10_kernel(
    const float* __restrict__ logits_512,
    int32_t*     __restrict__ out_ids_10,
    float*       __restrict__ out_wts_10) {
    const uint32_t lane = threadIdx.x;
    const float4* l4 = reinterpret_cast<const float4*>(logits_512);
    float4 a = l4[lane * 2u];
    float4 b = l4[lane * 2u + 1u];
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};

    float top_scores[10];
    #pragma unroll
    for (int sel = 0; sel < 10; ++sel) {
        // Local max with lowest-index tiebreak
        float lv = v[0];
        uint32_t lk = 0u;
        #pragma unroll
        for (uint32_t k = 1u; k < 8u; ++k) {
            if (v[k] > lv) { lv = v[k]; lk = k; }
        }
        // Branchless Wave64 float max reduction
        float mv = lv;
        mv = fmaxf(mv, __shfl_xor(mv, 32, 64));
        mv = fmaxf(mv, __shfl_xor(mv, 16, 64));
        mv = fmaxf(mv, __shfl_xor(mv, 8,  64));
        mv = fmaxf(mv, __shfl_xor(mv, 4,  64));
        mv = fmaxf(mv, __shfl_xor(mv, 2,  64));
        mv = fmaxf(mv, __shfl_xor(mv, 1,  64));
        // Lowest lane holding mv wins exact lowest-ID tiebreak (since lane l owns [l*8..l*8+7])!
        uint64_t mask = __ballot(lv == mv);
        int win_lane = __ffsll(static_cast<long long>(mask)) - 1;
        int32_t win_id = __shfl(static_cast<int32_t>(lane * 8u + lk), win_lane, 64);
        if (lane == 0u) {
            out_ids_10[sel] = win_id;
            top_scores[sel] = mv;
        }
        if (static_cast<int>(lane) == win_lane) {
            v[lk] = -1e30f;
        }
    }

    if (lane == 0u) {
        float m = top_scores[0];
        float sum = 0.0f;
        float ex[10];
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            ex[i] = __expf(top_scores[i] - m);
            sum += ex[i];
        }
        float inv = 1.0f / sum;
        #pragma unroll
        for (int i = 0; i < 10; ++i) out_wts_10[i] = ex[i] * inv;
    }
}

// Step 2: Subwave-16 dwordx4 Merged IQ2_S Gate+Up (25 layers, 18.1 us!):
// Grid: (200 * 256, 1, 1) -> 16 rows/WG (16 consecutive rows of 1 expert -> immediate inline Q8_1_16!)
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gate_up_swiglu_iq2s(
    const uint32_t* __restrict__ wgu_merged, // [512, 320, 104 uint4]
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    const int32_t*  __restrict__ ids,
    float*          __restrict__ out_f32,
    int8_t*         __restrict__ out_q8,
    float*          __restrict__ out_d,
    uint32_t local_ffn, uint32_t cols) {
    __shared__ uint64_t sm_grid[1024];
    __shared__ float    sm_out[16];
    reinterpret_cast<uint4*>(sm_grid)[threadIdx.x]        = reinterpret_cast<const uint4*>(iq2s_grid)[threadIdx.x];
    reinterpret_cast<uint4*>(sm_grid)[threadIdx.x + 256u] = reinterpret_cast<const uint4*>(iq2s_grid)[threadIdx.x + 256u];
    __syncthreads();

    const uint32_t sub_id = threadIdx.x >> 4;  // 0..15 (16 consecutive rows!)
    const uint32_t lane16 = threadIdx.x & 15u;
    const uint32_t slot   = blockIdx.x / 20u;
    const uint32_t r_base = (blockIdx.x - slot * 20u) * 16u;
    const uint32_t exp_id = static_cast<uint32_t>(ids[slot]);
    const uint64_t erow   = static_cast<uint64_t>(exp_id) * local_ffn + r_base + sub_id;
    const uint4*   qp_p   = reinterpret_cast<const uint4*>(wgu_merged) + erow * 104ULL;
    const uint32_t* hs_p  = reinterpret_cast<const uint32_t*>(qp_p + 80u);
    const uint32_t* d_p   = reinterpret_cast<const uint32_t*>(qp_p + 100u);
    const uint4*   xq4    = reinterpret_cast<const uint4*>(xq);

    float ag = 0.0f, au = 0.0f;
    #pragma nounroll
    for (uint32_t it = 0; it < 5u; ++it) {
        uint32_t ib  = it * 16u + lane16;
        uint4    q   = ldg_u32x4_stream(qp_p + ib);
        uint32_t hs2 = ldg_u32_stream(hs_p + ib);
        uint32_t d2  = d_p[ib >> 3];
        uint4    xa  = xq4[ib * 2u];
        uint4    xb  = xq4[ib * 2u + 1u];
        float    xda = xd[ib * 2u];
        float    xdb = xd[ib * 2u + 1u];

        {
            uint32_t qh = hs2 & 0xFFu, sc = (hs2 >> 8) & 0xFFu;
            float gd = d_fp16_to_f32(static_cast<uint16_t>(d2 & 0xFFFFu)) * 0.25f;
            uint64_t g0 = sm_grid[(q.x & 0xFFu)        | ((qh << 8) & 0x300u)];
            uint64_t g1 = sm_grid[((q.x >> 16) & 0xFFu)| ((qh << 6) & 0x300u)];
            int32_t dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g0), (q.x >> 8) & 0xFu), xa.x, 0);
            dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g0 >> 32), (q.x >> 12) & 0xFu), xa.y, dp0);
            dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g1), (q.x >> 24) & 0xFu), xa.z, dp0);
            dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g1 >> 32), q.x >> 28), xa.w, dp0);
            ag = fmaf(gd * (0.5f + static_cast<float>(sc & 0xFu)) * xda, static_cast<float>(dp0), ag);

            uint64_t g2 = sm_grid[(q.y & 0xFFu)        | ((qh << 4) & 0x300u)];
            uint64_t g3 = sm_grid[((q.y >> 16) & 0xFFu)| ((qh << 2) & 0x300u)];
            int32_t dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g2), (q.y >> 8) & 0xFu), xb.x, 0);
            dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g2 >> 32), (q.y >> 12) & 0xFu), xb.y, dp1);
            dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g3), (q.y >> 24) & 0xFu), xb.z, dp1);
            dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g3 >> 32), q.y >> 28), xb.w, dp1);
            ag = fmaf(gd * (0.5f + static_cast<float>(sc >> 4)) * xdb, static_cast<float>(dp1), ag);
        }
        {
            uint32_t qh = (hs2 >> 16) & 0xFFu, sc = hs2 >> 24;
            float ud = d_fp16_to_f32(static_cast<uint16_t>(d2 >> 16)) * 0.25f;
            uint64_t g0 = sm_grid[(q.z & 0xFFu)        | ((qh << 8) & 0x300u)];
            uint64_t g1 = sm_grid[((q.z >> 16) & 0xFFu)| ((qh << 6) & 0x300u)];
            int32_t dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g0), (q.z >> 8) & 0xFu), xa.x, 0);
            dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g0 >> 32), (q.z >> 12) & 0xFu), xa.y, dp0);
            dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g1), (q.z >> 24) & 0xFu), xa.z, dp0);
            dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g1 >> 32), q.z >> 28), xa.w, dp0);
            au = fmaf(ud * (0.5f + static_cast<float>(sc & 0xFu)) * xda, static_cast<float>(dp0), au);

            uint64_t g2 = sm_grid[(q.w & 0xFFu)        | ((qh << 4) & 0x300u)];
            uint64_t g3 = sm_grid[((q.w >> 16) & 0xFFu)| ((qh << 2) & 0x300u)];
            int32_t dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g2), (q.w >> 8) & 0xFu), xb.x, 0);
            dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g2 >> 32), (q.w >> 12) & 0xFu), xb.y, dp1);
            dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g3), (q.w >> 24) & 0xFu), xb.z, dp1);
            dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g3 >> 32), q.w >> 28), xb.w, dp1);
            au = fmaf(ud * (0.5f + static_cast<float>(sc >> 4)) * xdb, static_cast<float>(dp1), au);
        }
    }
    float gs = subwave16_sum(ag), us = subwave16_sum(au);
    if (lane16 == 0u) sm_out[sub_id] = d_silu(gs) * us;
    __syncthreads();
    if (threadIdx.x < 16u) {
        float ov = sm_out[threadIdx.x];
        uint32_t idx = slot * local_ffn + r_base + threadIdx.x;
        out_f32[idx] = ov;
        quantize_q8_1_16_sub16(ov, threadIdx.x, idx >> 4, out_q8, out_d, nullptr);
    }
}

// Step 2: Subwave-16 dwordx4 Merged IQ3_XXS Gate+Up (19 layers, 5.5x faster: 94.9 -> 17.2 us!)
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gate_up_swiglu_iq3xxs(
    const uint32_t* __restrict__ wgu_merged, // [512, 320, 124 uint4]
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    const int32_t*  __restrict__ ids,
    float*          __restrict__ out_f32,
    int8_t*         __restrict__ out_q8,
    float*          __restrict__ out_d,
    uint32_t local_ffn, uint32_t cols) {
    __shared__ uint32_t sm_grid[256];
    __shared__ float    sm_out[16];
    sm_grid[threadIdx.x] = iq3xxs_grid[threadIdx.x];
    __syncthreads();

    const uint32_t sub_id = threadIdx.x >> 4;
    const uint32_t lane16 = threadIdx.x & 15u;
    const uint32_t slot   = blockIdx.x / 20u;
    const uint32_t r_base = (blockIdx.x - slot * 20u) * 16u;
    const uint32_t exp_id = static_cast<uint32_t>(ids[slot]);
    const uint64_t erow   = static_cast<uint64_t>(exp_id) * local_ffn + r_base + sub_id;
    const uint4*   qp_p   = reinterpret_cast<const uint4*>(wgu_merged) + erow * 124ULL;
    const uint2*   aux_p  = reinterpret_cast<const uint2*>(qp_p + 80u);
    const uint32_t* d_p   = reinterpret_cast<const uint32_t*>(qp_p + 120u);
    const uint4*   xq4    = reinterpret_cast<const uint4*>(xq);

    float ag = 0.0f, au = 0.0f;
    #pragma nounroll
    for (uint32_t it = 0; it < 5u; ++it) {
        uint32_t ib  = it * 16u + lane16;
        uint4    q   = ldg_u32x4_stream(qp_p + ib);
        uint2    ax  = ldg_u32x2_stream(aux_p + ib);
        uint32_t d2  = d_p[ib >> 3];
        uint4    xa  = xq4[ib * 2u];
        uint4    xb  = xq4[ib * 2u + 1u];
        float    xda = xd[ib * 2u];
        float    xdb = xd[ib * 2u + 1u];

        {
            uint32_t ga = ax.x;
            float gdb = d_fp16_to_f32(static_cast<uint16_t>(d2 & 0xFFFFu)) * (0.5f + static_cast<float>(ga >> 28)) * 0.5f;
            uint32_t s0 = ga & 127u;         s0 |= ((__popc(s0) & 1u) << 7);
            uint32_t s1 = (ga >> 7)  & 127u; s1 |= ((__popc(s1) & 1u) << 7);
            int32_t dp0 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.x >>  0) & 0xFFu], s0 & 0xFu), xa.x, 0);
            dp0 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.x >>  8) & 0xFFu], s0 >> 4),   xa.y, dp0);
            dp0 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.x >> 16) & 0xFFu], s1 & 0xFu), xa.z, dp0);
            dp0 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.x >> 24) & 0xFFu], s1 >> 4),   xa.w, dp0);
            ag = fmaf(gdb * xda, static_cast<float>(dp0), ag);

            uint32_t s2 = (ga >> 14) & 127u; s2 |= ((__popc(s2) & 1u) << 7);
            uint32_t s3 = (ga >> 21) & 127u; s3 |= ((__popc(s3) & 1u) << 7);
            int32_t dp1 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.y >>  0) & 0xFFu], s2 & 0xFu), xb.x, 0);
            dp1 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.y >>  8) & 0xFFu], s2 >> 4),   xb.y, dp1);
            dp1 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.y >> 16) & 0xFFu], s3 & 0xFu), xb.z, dp1);
            dp1 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.y >> 24) & 0xFFu], s3 >> 4),   xb.w, dp1);
            ag = fmaf(gdb * xdb, static_cast<float>(dp1), ag);
        }
        {
            uint32_t ua = ax.y;
            float udb = d_fp16_to_f32(static_cast<uint16_t>(d2 >> 16)) * (0.5f + static_cast<float>(ua >> 28)) * 0.5f;
            uint32_t s0 = ua & 127u;         s0 |= ((__popc(s0) & 1u) << 7);
            uint32_t s1 = (ua >> 7)  & 127u; s1 |= ((__popc(s1) & 1u) << 7);
            int32_t dp0 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.z >>  0) & 0xFFu], s0 & 0xFu), xa.x, 0);
            dp0 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.z >>  8) & 0xFFu], s0 >> 4),   xa.y, dp0);
            dp0 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.z >> 16) & 0xFFu], s1 & 0xFu), xa.z, dp0);
            dp0 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.z >> 24) & 0xFFu], s1 >> 4),   xa.w, dp0);
            au = fmaf(udb * xda, static_cast<float>(dp0), au);

            uint32_t s2 = (ua >> 14) & 127u; s2 |= ((__popc(s2) & 1u) << 7);
            uint32_t s3 = (ua >> 21) & 127u; s3 |= ((__popc(s3) & 1u) << 7);
            int32_t dp1 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.w >>  0) & 0xFFu], s2 & 0xFu), xb.x, 0);
            dp1 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.w >>  8) & 0xFFu], s2 >> 4),   xb.y, dp1);
            dp1 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.w >> 16) & 0xFFu], s3 & 0xFu), xb.z, dp1);
            dp1 = d_sdot4(apply_4signs_i8x4(sm_grid[(q.w >> 24) & 0xFFu], s3 >> 4),   xb.w, dp1);
            au = fmaf(udb * xdb, static_cast<float>(dp1), au);
        }
    }
    float gs = subwave16_sum(ag), us = subwave16_sum(au);
    if (lane16 == 0u) sm_out[sub_id] = d_silu(gs) * us;
    __syncthreads();
    if (threadIdx.x < 16u) {
        float ov = sm_out[threadIdx.x];
        uint32_t idx = slot * local_ffn + r_base + threadIdx.x;
        out_f32[idx] = ov;
        quantize_q8_1_16_sub16(ov, threadIdx.x, idx >> 4, out_q8, out_d, nullptr);
    }
}

// Step 2: Subwave-16 dwordx4 Merged IQ4_XS DP4A Gate+Up (4 layers, 3.5x faster: 42 -> ~12 us!)
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gate_up_swiglu_iq4xs(
    const uint32_t* __restrict__ wgu_merged, // [512, 320, 180 uint4]
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    const int32_t*  __restrict__ ids,
    float*          __restrict__ out_f32,
    int8_t*         __restrict__ out_q8,
    float*          __restrict__ out_d,
    uint32_t local_ffn, uint32_t cols) {
    __shared__ uint16_t sm_iq4[256];
    __shared__ float    sm_out[16];
    {
        uint8_t lo = static_cast<uint8_t>(kvalues_iq4nl[threadIdx.x & 0xFu]);
        uint8_t hi = static_cast<uint8_t>(kvalues_iq4nl[threadIdx.x >> 4]);
        sm_iq4[threadIdx.x] = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
    }
    __syncthreads();

    const uint32_t sub_id = threadIdx.x >> 4;
    const uint32_t lane16 = threadIdx.x & 15u;
    const uint32_t slot   = blockIdx.x / 20u;
    const uint32_t r_base = (blockIdx.x - slot * 20u) * 16u;
    const uint32_t exp_id = static_cast<uint32_t>(ids[slot]);
    const uint64_t erow   = static_cast<uint64_t>(exp_id) * local_ffn + r_base + sub_id;
    const uint4*   q_p    = reinterpret_cast<const uint4*>(wgu_merged) + erow * 180ULL;
    const uint32_t* d_p   = reinterpret_cast<const uint32_t*>(q_p + 160u);
    const uint4*   xq4    = reinterpret_cast<const uint4*>(xq);

    auto dp_u4 = [&](uint4 qv, uint4 xa, uint4 xb, float xda, float xdb, float dl) -> float {
        auto pair4 = [&](uint32_t v, uint32_t x0, uint32_t x1, int32_t acc) -> int32_t {
            uint32_t w0 = static_cast<uint32_t>(sm_iq4[v & 0xFFu]) | (static_cast<uint32_t>(sm_iq4[(v >> 8) & 0xFFu]) << 16);
            uint32_t w1 = static_cast<uint32_t>(sm_iq4[(v >> 16) & 0xFFu]) | (static_cast<uint32_t>(sm_iq4[v >> 24]) << 16);
            return d_sdot4(w1, x1, d_sdot4(w0, x0, acc));
        };
        int32_t d0 = pair4(qv.y, xa.z, xa.w, pair4(qv.x, xa.x, xa.y, 0));
        int32_t d1 = pair4(qv.w, xb.z, xb.w, pair4(qv.z, xb.x, xb.y, 0));
        return dl * fmaf(xda, static_cast<float>(d0), xdb * static_cast<float>(d1));
    };

    float ag = 0.0f, au = 0.0f;
    #pragma nounroll
    for (uint32_t it = 0; it < 5u; ++it) {
        uint32_t ib = it * 16u + lane16;
        uint4    gq = ldg_u32x4_stream(q_p + ib * 2u);
        uint4    uq = ldg_u32x4_stream(q_p + ib * 2u + 1u);
        uint32_t d2 = d_p[ib];
        uint4    xa = xq4[ib * 2u];
        uint4    xb = xq4[ib * 2u + 1u];
        float   xda = xd[ib * 2u];
        float   xdb = xd[ib * 2u + 1u];
        ag += dp_u4(gq, xa, xb, xda, xdb, d_fp16_to_f32(static_cast<uint16_t>(d2 & 0xFFFFu)));
        au += dp_u4(uq, xa, xb, xda, xdb, d_fp16_to_f32(static_cast<uint16_t>(d2 >> 16)));
    }
    float gs = subwave16_sum(ag), us = subwave16_sum(au);
    if (lane16 == 0u) sm_out[sub_id] = d_silu(gs) * us;
    __syncthreads();
    if (threadIdx.x < 16u) {
        float ov = sm_out[threadIdx.x];
        uint32_t idx = slot * local_ffn + r_base + threadIdx.x;
        out_f32[idx] = ov;
        quantize_q8_1_16_sub16(ov, threadIdx.x, idx >> 4, out_q8, out_d, nullptr);
    }
}

// Fused Shared Expert Gate + Up + SwiGLU (1KiB-LDS sm_qh Planar Q6_K DP4A, 16 rows/block -> fused Q8_1_16!)
extern "C" __global__ __launch_bounds__(256, 4)
void shared_gate_up_swiglu_q6k(
    const uint32_t* __restrict__ wg_ql, const uint16_t* __restrict__ wg_qh,
    const int8_t*   __restrict__ wg_sc, const uint16_t* __restrict__ wg_d,
    const uint32_t* __restrict__ wu_ql, const uint16_t* __restrict__ wu_qh,
    const int8_t*   __restrict__ wu_sc, const uint16_t* __restrict__ wu_d,
    const int8_t*   __restrict__ xq,    const float*    __restrict__ xd, const int16_t* __restrict__ xsum8,
    float* __restrict__ out_f32, int8_t* __restrict__ out_q8, float* __restrict__ out_d,
    uint32_t local_ffn, uint32_t cols) {
    __shared__ uint32_t sm_qh[256];
    __shared__ float    sm_out[16];
    {
        uint32_t b = threadIdx.x;
        sm_qh[b] = ((b & 3u) << 4) | (((b >> 2) & 3u) << 12) | (((b >> 4) & 3u) << 20) | (((b >> 6) & 3u) << 28);
    }
    __syncthreads();

    const uint32_t wave   = threadIdx.x >> 6;
    const uint32_t lane   = threadIdx.x & 63u;
    const uint64_t nb     = cols >> 8;
    const uint64_t q_str  = nb * 32ULL;
    const uint64_t s_str  = nb * 16ULL;
    const uint32_t* xq32  = reinterpret_cast<const uint32_t*>(xq);
    const uint32_t r_base = blockIdx.x * 16u;

    #pragma nounroll
    for (uint32_t r4 = 0; r4 < 4u; ++r4) {
        uint32_t local_r = wave * 4u + r4;
        uint32_t row     = r_base + local_r;
        float g = dot_q6k_planar_dp4a_wave64(
            wg_ql + row * q_str, wg_qh + row * q_str, wg_sc + row * s_str, wg_d + row * nb,
            xq32, xd, xsum8, sm_qh, cols, lane);
        float u = dot_q6k_planar_dp4a_wave64(
            wu_ql + row * q_str, wu_qh + row * q_str, wu_sc + row * s_str, wu_d + row * nb,
            xq32, xd, xsum8, sm_qh, cols, lane);
        if (lane == 0u) sm_out[local_r] = d_silu(g) * u;
    }
    __syncthreads();
    if (threadIdx.x < 16u) {
        float ov = sm_out[threadIdx.x];
        uint32_t idx = r_base + threadIdx.x;
        out_f32[idx] = ov;
        quantize_q8_1_16_sub16(ov, threadIdx.x, idx >> 4, out_q8, out_d, nullptr);
    }
}

// Step 2: 128-bit dwordx4 Shared Expert Gate+Up Q8_0 (ALL 48 layers!)
extern "C" __global__ __launch_bounds__(256, 4)
void shared_gate_up_swiglu_q8_planar(
    const int8_t* __restrict__ wg_qs, const uint16_t* __restrict__ wg_ds,
    const int8_t* __restrict__ wu_qs, const uint16_t* __restrict__ wu_ds,
    const int8_t* __restrict__ xq,    const float*    __restrict__ xd,
    float* __restrict__ out_f32, int8_t* __restrict__ out_q8, float* __restrict__ out_d,
    uint32_t local_ffn, uint32_t cols) {
    __shared__ float sm_out[16];
    const uint32_t wave   = threadIdx.x >> 6;
    const uint32_t lane   = threadIdx.x & 63u;
    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t row_u4 = cols >> 4;
    const uint32_t row_ds = cols >> 5;
    const uint4*   xq4    = reinterpret_cast<const uint4*>(xq);

    #pragma nounroll
    for (uint32_t r4 = 0; r4 < 4u; ++r4) {
        uint32_t local_r = wave * 4u + r4;
        uint64_t row     = r_base + local_r;
        const uint4*    wg4 = reinterpret_cast<const uint4*>(wg_qs) + row * row_u4;
        const uint4*    wu4 = reinterpret_cast<const uint4*>(wu_qs) + row * row_u4;
        const uint16_t* dg  = wg_ds + row * row_ds;
        const uint16_t* du  = wu_ds + row * row_ds;
        float ag = 0.0f, au = 0.0f;
        for (uint32_t it = 0; it < 2u; ++it) {
            uint32_t b16 = it * 64u + lane;
            uint4 xv = xq4[b16];
            float xdv = xd[b16];
            uint4 gv = ldg_u32x4_stream(wg4 + b16);
            uint4 uv = ldg_u32x4_stream(wu4 + b16);
            int32_t gdp = d_sdot4(gv.w, xv.w, d_sdot4(gv.z, xv.z, d_sdot4(gv.y, xv.y, d_sdot4(gv.x, xv.x, 0))));
            int32_t udp = d_sdot4(uv.w, xv.w, d_sdot4(uv.z, xv.z, d_sdot4(uv.y, xv.y, d_sdot4(uv.x, xv.x, 0))));
            ag = fmaf(d_fp16_to_f32(dg[b16 >> 1]) * xdv, static_cast<float>(gdp), ag);
            au = fmaf(d_fp16_to_f32(du[b16 >> 1]) * xdv, static_cast<float>(udp), au);
        }
        if (lane < 32u) {
            uint32_t b16 = 128u + lane;
            uint4 xv = xq4[b16];
            float xdv = xd[b16];
            uint4 gv = ldg_u32x4_stream(wg4 + b16);
            uint4 uv = ldg_u32x4_stream(wu4 + b16);
            int32_t gdp = d_sdot4(gv.w, xv.w, d_sdot4(gv.z, xv.z, d_sdot4(gv.y, xv.y, d_sdot4(gv.x, xv.x, 0))));
            int32_t udp = d_sdot4(uv.w, xv.w, d_sdot4(uv.z, xv.z, d_sdot4(uv.y, xv.y, d_sdot4(uv.x, xv.x, 0))));
            ag = fmaf(d_fp16_to_f32(dg[b16 >> 1]) * xdv, static_cast<float>(gdp), ag);
            au = fmaf(d_fp16_to_f32(du[b16 >> 1]) * xdv, static_cast<float>(udp), au);
        }
        float gs = wave64_sum(ag), us = wave64_sum(au);
        if (lane == 0u) sm_out[local_r] = d_silu(gs) * us;
    }
    __syncthreads();
    if (threadIdx.x < 16u) {
        float ov = sm_out[threadIdx.x];
        uint32_t idx = r_base + threadIdx.x;
        out_f32[idx] = ov;
        quantize_q8_1_16_sub16(ov, threadIdx.x, idx >> 4, out_q8, out_d, nullptr);
    }
}

// Fused MoE Down (8-row Interleaved Planar IQ4_NL DP4A!) + Balanced Shared Expert (Planar Q8_0 DP4A!)
// #pragma nounroll on k keeps <= 32 VGPRs -> 8 waves/SIMD (2x occupancy)!
extern "C" __global__ __launch_bounds__(128, 4)
void moe_down_accum_iq4nl_q8(
    const uint8_t*  __restrict__ wd_qs,
    const uint16_t* __restrict__ wd_ds,
    const int8_t*   __restrict__ moe_inter_q8,
    const float*    __restrict__ moe_inter_d,
    const int32_t*  __restrict__ expert_ids,
    const float*    __restrict__ expert_wts,
    const int8_t*   __restrict__ wsh_qs,
    const uint16_t* __restrict__ wsh_ds,
    const int8_t*   __restrict__ sh_inter_q8,
    const float*    __restrict__ sh_inter_d,
    const float*    __restrict__ sh_gate,
    float*          __restrict__ branch_out,
    uint32_t rows, uint32_t local_ffn) {
    __shared__ uint16_t sm_iq4_pair[256];
    __shared__ float    sm_part[2][8];
    #pragma unroll
    for (uint32_t i = threadIdx.x; i < 256u; i += 128u) {
        uint8_t lo = static_cast<uint8_t>(kvalues_iq4nl[i & 0xFu]);
        uint8_t hi = static_cast<uint8_t>(kvalues_iq4nl[i >> 4]);
        sm_iq4_pair[i] = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
    }
    __syncthreads();

    const uint32_t wave    = threadIdx.x >> 6;
    const uint32_t lane    = threadIdx.x & 63u;
    const uint32_t r_loc   = lane >> 3;
    const uint32_t sub     = lane & 7u;
    const uint32_t grp     = blockIdx.x;
    const uint32_t row     = grp * 8u + r_loc;

    const uint64_t n_grps       = rows >> 3;
    const uint64_t nb_exp       = local_ffn >> 5;
    const uint32_t* wd_qs32     = reinterpret_cast<const uint32_t*>(wd_qs);
    const uint32_t* mi_q8_32    = reinterpret_cast<const uint32_t*>(moe_inter_q8);
    float lane_total = 0.0f;

    const uint32_t slot_beg = wave * 5u;
    #pragma nounroll
    for (uint32_t s = 0; s < 5u; ++s) {
        uint32_t slot   = slot_beg + s;
        uint64_t exp_id = static_cast<uint64_t>(expert_ids[slot]);
        const uint32_t* blk_qs = wd_qs32 + (exp_id * n_grps + grp) * 320ULL;
        const uint16_t* row_ds = wd_ds   + (exp_id * rows + row) * nb_exp;
        const uint32_t* xq32   = mi_q8_32 + slot * 80u;
        const float*    xd     = moe_inter_d + slot * 20u;

        float p = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 5u; ++k) {
            uint32_t qv    = ldg_u32_stream(blk_qs + k * 64u + lane);
            uint32_t widx  = k * 8u + sub;
            uint32_t w0    = static_cast<uint32_t>(sm_iq4_pair[qv & 0xFFu]) |
                            (static_cast<uint32_t>(sm_iq4_pair[(qv >> 8) & 0xFFu]) << 16);
            uint32_t w1    = static_cast<uint32_t>(sm_iq4_pair[(qv >> 16) & 0xFFu]) |
                            (static_cast<uint32_t>(sm_iq4_pair[qv >> 24]) << 16);
            int32_t dp     = d_sdot4(w1, xq32[widx * 2u + 1u], d_sdot4(w0, xq32[widx * 2u], 0));
            p              = fmaf(d_fp16_to_f32(row_ds[widx >> 2]) * xd[widx >> 1], static_cast<float>(dp), p);
        }
        lane_total = fmaf(expert_wts[slot], p, lane_total);
    }
    // Load-balanced shared expert: Wave 0 does blocks 0..4, Wave 1 does blocks 5..9!
    {
        const uint32_t* sh_qs32 = reinterpret_cast<const uint32_t*>(wsh_qs + static_cast<uint64_t>(row) * local_ffn);
        const uint16_t* sh_ds   = wsh_ds + static_cast<uint64_t>(row) * nb_exp;
        const uint32_t* sxq32   = reinterpret_cast<const uint32_t*>(sh_inter_q8);
        float sh_p = 0.0f;
        const uint32_t ib_beg = wave * 5u;
        #pragma nounroll
        for (uint32_t ib = ib_beg; ib < ib_beg + 5u; ++ib) {
            uint32_t widx  = ib * 8u + sub;
            uint32_t wv    = ldg_u32_stream(sh_qs32 + widx);
            int32_t dp     = d_sdot4(wv, sxq32[widx], 0);
            sh_p           = fmaf(d_fp16_to_f32(sh_ds[ib]) * sh_inter_d[ib * 2u + (sub >> 2)], static_cast<float>(dp), sh_p);
        }
        lane_total = fmaf(sh_gate[0], sh_p, lane_total);
    }

    float wsum = subwave8_sum(lane_total);
    if (sub == 0u) sm_part[wave][r_loc] = wsum;
    __syncthreads();
    if (threadIdx.x < 8u) {
        branch_out[grp * 8u + threadIdx.x] = sm_part[0][threadIdx.x] + sm_part[1][threadIdx.x];
    }
}

extern "C" __global__ __launch_bounds__(256, 5)
void moe_down_accum_q2_0_q8(
    const block_q2_0* __restrict__ w_down,
    const float*      __restrict__ moe_inter,
    const int32_t*    __restrict__ expert_ids,
    const float*      __restrict__ expert_wts,
    const int8_t*     __restrict__ wsh_qs,
    const uint16_t*   __restrict__ wsh_ds,
    const int8_t*     __restrict__ sh_inter_q8,
    const float*      __restrict__ sh_inter_d,
    const float*      __restrict__ sh_gate,
    float*            __restrict__ branch_out,
    uint32_t rows, uint32_t local_ffn) {
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t row  = blockIdx.x * 4u + wave;
    if (row >= rows) return;

    const uint64_t nb_q2 = local_ffn >> 6;
    const uint64_t nb_q8 = local_ffn >> 5;
    float total = 0.0f;
    for (uint32_t slot = 0; slot < 10u; ++slot) {
        uint64_t exp_id = static_cast<uint64_t>(expert_ids[slot]);
        const block_q2_0* rptr = w_down + (exp_id * rows + row) * nb_q2;
        float d = dot_q2_0_wave64(rptr, moe_inter + slot * local_ffn, local_ffn, lane);
        total = fmaf(expert_wts[slot], d, total);
    }
    float sh_d = 0.0f;
    if (lane < 8u) {
        float sp = dot_q8_planar_sub8_dp4a_partial(
            wsh_qs + static_cast<uint64_t>(row) * local_ffn,
            wsh_ds + static_cast<uint64_t>(row) * nb_q8,
            sh_inter_q8, sh_inter_d, local_ffn, lane);
        sh_d = subwave8_sum(sp);
    }
    total = fmaf(sh_gate[0], sh_d, total);
    if (lane == 0u) branch_out[row] = total;
}

// ============================================================================
// Fused TP=2 AllReduce (FP16-wire 5 KiB PCIe mailbox) + HC Combine + Next-Block HC Norm+Q8!
// Eliminates 96 hc_combine launches AND 95 hc_norm launches (-0.91 ms/tok FREE!)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void tp2_allreduce_f32_mailbox(
    AllReduceMailboxDev* __restrict__ mbox,
    const float*         __restrict__ branch,
    float*               __restrict__ res_hc,
    const float*         __restrict__ inject,
    const float*         __restrict__ next_gamma, // if non-null, fuse next hc_norm + Q8_1_16!
    float*               __restrict__ out_xn,
    int8_t*              __restrict__ out_xn_q8,
    float*               __restrict__ out_xn_d,
    float eps,
    uint32_t n_elems,
    uint32_t rank,
    uint32_t epoch_id) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n_pairs = n_elems >> 1;
    uint32_t* my_slot = reinterpret_cast<uint32_t*>(&mbox->payload[rank][0]);
    for (uint32_t i = tid; i < n_pairs; i += 256u) {
        __half2 h2 = __floats2half2_rn(branch[i * 2u], branch[i * 2u + 1u]);
        uint32_t packed = *reinterpret_cast<const uint32_t*>(&h2);
        store_u32_glc_slc(my_slot + i, packed);
    }
    __syncthreads();
    __threadfence_system();

    if (tid == 0u) {
        store_u32_glc_slc(&mbox->epoch[rank][0], epoch_id);
        uint32_t peer = rank ^ 1u;
        while (load_u32_glc_slc(&mbox->epoch[peer][0]) < epoch_id) {
            asm volatile("s_sleep 1");
        }
    }
    __syncthreads();

    float w0 = 2.0f * d_sigmoid(inject[0]);
    float w1 = 2.0f * d_sigmoid(inject[1]);
    float w2 = 2.0f * d_sigmoid(inject[2]);
    float w3 = 2.0f * d_sigmoid(inject[3]);

    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    const uint32_t* peer_slot = reinterpret_cast<const uint32_t*>(&mbox->payload[rank ^ 1u][0]);
    for (uint32_t i = tid; i < n_pairs; i += 256u) {
        uint32_t packed = load_u32_glc_slc(peer_slot + i);
        __half2 h2 = *reinterpret_cast<const __half2*>(&packed);
        float2 pv = __half22float2(h2);
        uint32_t c0 = i * 2u;
        uint32_t c1 = c0 + 1u;
        float b0 = branch[c0] + pv.x;
        float b1 = branch[c1] + pv.y;

        float r00 = fmaf(b0, w0, res_hc[c0 +    0u]); res_hc[c0 +    0u] = r00;
        float r01 = fmaf(b0, w1, res_hc[c0 + 2560u]); res_hc[c0 + 2560u] = r01;
        float r02 = fmaf(b0, w2, res_hc[c0 + 5120u]); res_hc[c0 + 5120u] = r02;
        float r03 = fmaf(b0, w3, res_hc[c0 + 7680u]); res_hc[c0 + 7680u] = r03;

        float r10 = fmaf(b1, w0, res_hc[c1 +    0u]); res_hc[c1 +    0u] = r10;
        float r11 = fmaf(b1, w1, res_hc[c1 + 2560u]); res_hc[c1 + 2560u] = r11;
        float r12 = fmaf(b1, w2, res_hc[c1 + 5120u]); res_hc[c1 + 5120u] = r12;
        float r13 = fmaf(b1, w3, res_hc[c1 + 7680u]); res_hc[c1 + 7680u] = r13;

        sq0 = fmaf(r00, r00, fmaf(r10, r10, sq0));
        sq1 = fmaf(r01, r01, fmaf(r11, r11, sq1));
        sq2 = fmaf(r02, r02, fmaf(r12, r12, sq2));
        sq3 = fmaf(r03, r03, fmaf(r13, r13, sq3));
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t done_epoch = epoch_id + 1u;
        store_u32_glc_slc(&mbox->epoch[rank][0], done_epoch);
        uint32_t peer = rank ^ 1u;
        while (load_u32_glc_slc(&mbox->epoch[peer][0]) < done_epoch) {
            asm volatile("s_sleep 1");
        }
    }

    // Fused next-block hc_norm + Q8_1_16 while res_hc is 100% hot in L2 (overlapped with peer ack!)
    if (next_gamma != nullptr) {
        __shared__ float sm_sq[4][4];
        float ws0 = wave64_sum(sq0);
        float ws1 = wave64_sum(sq1);
        float ws2 = wave64_sum(sq2);
        float ws3 = wave64_sum(sq3);
        if ((tid & 63u) == 0u) {
            uint32_t w = tid >> 6;
            sm_sq[0][w] = ws0; sm_sq[1][w] = ws1; sm_sq[2][w] = ws2; sm_sq[3][w] = ws3;
        }
        __syncthreads();
        float inv0 = rsqrtf((sm_sq[0][0] + sm_sq[0][1] + sm_sq[0][2] + sm_sq[0][3]) * (1.0f / 2560.0f) + eps);
        float inv1 = rsqrtf((sm_sq[1][0] + sm_sq[1][1] + sm_sq[1][2] + sm_sq[1][3]) * (1.0f / 2560.0f) + eps);
        float inv2 = rsqrtf((sm_sq[2][0] + sm_sq[2][1] + sm_sq[2][2] + sm_sq[2][3]) * (1.0f / 2560.0f) + eps);
        float inv3 = rsqrtf((sm_sq[3][0] + sm_sq[3][1] + sm_sq[3][2] + sm_sq[3][3]) * (1.0f / 2560.0f) + eps);
        const uint32_t sub = tid & 15u;
        for (uint32_t i = tid; i < 2560u; i += 256u) {
            float o0 = res_hc[i +    0u] * inv0 * next_gamma[i +    0u]; out_xn[i +    0u] = o0;
            quantize_q8_1_16_sub16(o0, sub, (i +    0u) >> 4, out_xn_q8, out_xn_d, nullptr);
            float o1 = res_hc[i + 2560u] * inv1 * next_gamma[i + 2560u]; out_xn[i + 2560u] = o1;
            quantize_q8_1_16_sub16(o1, sub, (i + 2560u) >> 4, out_xn_q8, out_xn_d, nullptr);
            float o2 = res_hc[i + 5120u] * inv2 * next_gamma[i + 5120u]; out_xn[i + 5120u] = o2;
            quantize_q8_1_16_sub16(o2, sub, (i + 5120u) >> 4, out_xn_q8, out_xn_d, nullptr);
            float o3 = res_hc[i + 7680u] * inv3 * next_gamma[i + 7680u]; out_xn[i + 7680u] = o3;
            quantize_q8_1_16_sub16(o3, sub, (i + 7680u) >> 4, out_xn_q8, out_xn_d, nullptr);
        }
    }
}

// ============================================================================
// Lever 2 Interconnect Overhaul: Split-MTYPE (MTYPE_NC HugePage/P2P Payload + MTYPE_UC Flags)
// + 2-Slot Ping-Pong (SINGLE PCIe barrier!) + Coalesced dwordx4 Bursts + INT8/FP16/FP32 Wire!
// wire_mode: 0 = b=32 INT8 (2,720 B), 1 = FP16 (5,120 B), 2 = FP32 (10,240 B)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void tp2_allreduce_nc_kernel(
    AllReducePayloadDev* __restrict__ payload, // MTYPE_NC (2 MiB HugePage or PEER_BAR_P2P)
    AllReduceFlagsDev*   __restrict__ flags,   // MTYPE_UC (COHERENT | UNCACHED)
    float*               __restrict__ branch,  // [2560] (or [3*2560] when split3 != 0)
    float*               __restrict__ res_hc,  // [10240] 4-stream HC residual
    const float*         __restrict__ inject,  // [4] HC inject gates
    uint64_t*            __restrict__ trace_slot,
    uint32_t n_elems,
    uint32_t rank,
    uint32_t epoch_id,
    uint32_t wire_mode,
    uint32_t split3) {
    const uint32_t tid  = threadIdx.x;
    if (trace_slot && tid == 0u) trace_slot[0] = __builtin_amdgcn_s_memrealtime();
    if (split3 != 0u) {
        #pragma nounroll
        for (uint32_t c = tid; c < n_elems; c += 256u) {
            branch[c] = branch[c] + branch[n_elems + c] + branch[2u * n_elems + c];
        }
        __syncthreads();
    }
    const uint32_t slot = epoch_id & 1u;
    const uint32_t peer = rank ^ 1u;
    uint8_t*       my_buf   = &payload->rx_rank[peer][slot][0];
    const uint8_t* peer_buf = &payload->rx_rank[rank][slot][0];

    __shared__ uint8_t sm_wire[2816]; // 2560 B INT8 + 160 B FP16 scales = 2720 B (16 B aligned)

    // 1. Producer: Pack & write coalesced dwordx4 burst into MTYPE_NC payload
    if (wire_mode == 0u) {
        // b=32 INT8 wire (2,720 B = 170 uint4s -> ONE single unserialized coalesced burst!)
        const uint32_t n_blks = n_elems >> 5; // 80
        const uint32_t sub32  = tid & 31u;
        int8_t*   sm_q = reinterpret_cast<int8_t*>(sm_wire);
        uint16_t* sm_d = reinterpret_cast<uint16_t*>(sm_wire + n_elems);
        for (uint32_t b = (tid >> 5); b < n_blks; b += 8u) {
            float v = branch[b * 32u + sub32];
            float amax = fabsf(v);
            amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 8,  32));
            amax = fmaxf(amax, __shfl_xor(amax, 4,  32));
            amax = fmaxf(amax, __shfl_xor(amax, 2,  32));
            amax = fmaxf(amax, __shfl_xor(amax, 1,  32));
            float d     = amax * (1.0f / 127.0f);
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * inv_d);
            q = max(-127, min(127, q));
            sm_q[b * 32u + sub32] = static_cast<int8_t>(q);
            if (sub32 == 0u) sm_d[b] = __half_as_ushort(__float2half(d));
        }
        __syncthreads();
        const uint32_t total_u4 = (n_elems + n_blks * 2u + 15u) >> 4; // 170 for n_elems=2560
        uint4* dst4 = reinterpret_cast<uint4*>(my_buf);
        const uint4* src4 = reinterpret_cast<const uint4*>(sm_wire);
        for (uint32_t i = tid; i < total_u4; i += 256u) {
            stg_u32x4_stream(dst4 + i, src4[i]);
        }
    } else if (wire_mode == 1u) {
        // FP16 wire (5,120 B = 320 uint4s)
        const uint32_t total_u4 = n_elems >> 3; // 8 elems per uint4
        uint4* dst4 = reinterpret_cast<uint4*>(my_buf);
        const float4* b4 = reinterpret_cast<const float4*>(branch);
        for (uint32_t i = tid; i < total_u4; i += 256u) {
            float4 a = b4[i * 2u];
            float4 b = b4[i * 2u + 1u];
            __half2 h0 = __floats2half2_rn(a.x, a.y);
            __half2 h1 = __floats2half2_rn(a.z, a.w);
            __half2 h2 = __floats2half2_rn(b.x, b.y);
            __half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pk = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                  *reinterpret_cast<const uint32_t*>(&h1),
                                  *reinterpret_cast<const uint32_t*>(&h2),
                                  *reinterpret_cast<const uint32_t*>(&h3));
            stg_u32x4_stream(dst4 + i, pk);
        }
    } else {
        // FP32 wire (10,240 B = 640 uint4s)
        const uint32_t total_u4 = n_elems >> 2;
        uint4* dst4 = reinterpret_cast<uint4*>(my_buf);
        const uint4* b4 = reinterpret_cast<const uint4*>(branch);
        for (uint32_t i = tid; i < total_u4; i += 256u) {
            stg_u32x4_stream(dst4 + i, b4[i]);
        }
    }

    // 2. Single L1/L2 flush + system release + SINGLE ping-pong MTYPE_UC barrier!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __threadfence_system();
    __syncthreads();
    if (tid == 0u) {
        store_u32_glc_slc(&flags->epoch[peer][0][0], epoch_id);
        while (load_u32_glc_slc(&flags->epoch[rank][0][0]) < epoch_id) {
            asm volatile("s_sleep 1");
        }
    }
    __syncthreads();
    asm volatile("buffer_wbinvl1" ::: "memory");

    // 3. Consumer: Coalesced dwordx4 read from peer MTYPE_NC slot + Fused HC Combine!
    const float w0 = 2.0f * d_sigmoid(inject[0]);
    const float w1 = 2.0f * d_sigmoid(inject[1]);
    const float w2 = 2.0f * d_sigmoid(inject[2]);
    const float w3 = 2.0f * d_sigmoid(inject[3]);

    if (wire_mode == 0u) {
        const uint32_t n_blks   = n_elems >> 5;
        const uint32_t total_u4 = (n_elems + n_blks * 2u + 15u) >> 4;
        const uint4* src4 = reinterpret_cast<const uint4*>(peer_buf);
        uint4* dst4 = reinterpret_cast<uint4*>(sm_wire);
        for (uint32_t i = tid; i < total_u4; i += 256u) {
            dst4[i] = ldg_u32x4_stream(src4 + i);
        }
        __syncthreads();
        const int8_t*   sm_q = reinterpret_cast<const int8_t*>(sm_wire);
        const uint16_t* sm_d = reinterpret_cast<const uint16_t*>(sm_wire + n_elems);
        for (uint32_t c = tid; c < n_elems; c += 256u) {
            float pv = static_cast<float>(sm_q[c]) * d_fp16_to_f32(sm_d[c >> 5]);
            float b  = branch[c] + pv;
            res_hc[c +    0u] = fmaf(b, w0, res_hc[c +    0u]);
            res_hc[c + 2560u] = fmaf(b, w1, res_hc[c + 2560u]);
            res_hc[c + 5120u] = fmaf(b, w2, res_hc[c + 5120u]);
            res_hc[c + 7680u] = fmaf(b, w3, res_hc[c + 7680u]);
        }
    } else if (wire_mode == 1u) {
        const uint32_t total_u4 = n_elems >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(peer_buf);
        const float4* b4  = reinterpret_cast<const float4*>(branch);
        for (uint32_t i = tid; i < total_u4; i += 256u) {
            uint4 pk = ldg_u32x4_stream(src4 + i);
            float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
            float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
            float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
            float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
            float4 la = b4[i * 2u];
            float4 lb = b4[i * 2u + 1u];
            float vals[8] = {
                la.x + p0.x, la.y + p0.y, la.z + p1.x, la.w + p1.y,
                lb.x + p2.x, lb.y + p2.y, lb.z + p3.x, lb.w + p3.y
            };
            uint32_t c_base = i * 8u;
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) {
                uint32_t c = c_base + k;
                float b = vals[k];
                res_hc[c +    0u] = fmaf(b, w0, res_hc[c +    0u]);
                res_hc[c + 2560u] = fmaf(b, w1, res_hc[c + 2560u]);
                res_hc[c + 5120u] = fmaf(b, w2, res_hc[c + 5120u]);
                res_hc[c + 7680u] = fmaf(b, w3, res_hc[c + 7680u]);
            }
        }
    } else {
        const uint32_t total_u4 = n_elems >> 2;
        const uint4*  src4 = reinterpret_cast<const uint4*>(peer_buf);
        const float4* b4   = reinterpret_cast<const float4*>(branch);
        for (uint32_t i = tid; i < total_u4; i += 256u) {
            uint4 pu  = ldg_u32x4_stream(src4 + i);
            float4 la = b4[i];
            float vals[4] = {
                la.x + __uint_as_float(pu.x), la.y + __uint_as_float(pu.y),
                la.z + __uint_as_float(pu.z), la.w + __uint_as_float(pu.w)
            };
            uint32_t c_base = i * 4u;
            #pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                uint32_t c = c_base + k;
                float b = vals[k];
                res_hc[c +    0u] = fmaf(b, w0, res_hc[c +    0u]);
                res_hc[c + 2560u] = fmaf(b, w1, res_hc[c + 2560u]);
                res_hc[c + 5120u] = fmaf(b, w2, res_hc[c + 5120u]);
                res_hc[c + 7680u] = fmaf(b, w3, res_hc[c + 7680u]);
            }
        }
    }
    __syncthreads();
    if (trace_slot && tid == 0u) trace_slot[9] = __builtin_amdgcn_s_memrealtime();
}

// Persistent Split-MTYPE AllReduce RTT Microbenchmark WITH strict per-iteration data-integrity verification!
extern "C" __global__ __launch_bounds__(256, 4)
void tp2_allreduce_nc_rtt_bench(
    AllReducePayloadDev* __restrict__ payload,
    AllReduceFlagsDev*   __restrict__ flags,
    uint32_t*            __restrict__ err_out,
    uint32_t n_bytes_u4,
    uint32_t rank,
    uint32_t iters) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t peer = rank ^ 1u;
    uint32_t errs = 0u;

    for (uint32_t e = 1u; e <= iters; ++e) {
        const uint32_t slot = e & 1u;
        uint4*       my4   = reinterpret_cast<uint4*>(&payload->rx_rank[peer][slot][0]);
        const uint4* peer4 = reinterpret_cast<const uint4*>(&payload->rx_rank[rank][slot][0]);
        uint32_t my_tag   = (rank << 28) | e;
        uint32_t peer_tag = (peer << 28) | e;
        for (uint32_t i = tid; i < n_bytes_u4; i += 256u) {
            stg_u32x4_stream(my4 + i, make_uint4(my_tag + i, my_tag ^ i, my_tag + 1u, my_tag + 2u));
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __threadfence_system();
        __syncthreads();
        if (tid == 0u) {
            store_u32_glc_slc(&flags->epoch[peer][0][0], e);
            while (load_u32_glc_slc(&flags->epoch[rank][0][0]) < e) {
                asm volatile("s_sleep 1");
            }
        }
        __syncthreads();
        asm volatile("buffer_wbinvl1" ::: "memory");
        for (uint32_t i = tid; i < n_bytes_u4; i += 256u) {
            uint4 pv = ldg_u32x4_stream(peer4 + i);
            if (pv.x != (peer_tag + i) || pv.y != (peer_tag ^ i) || pv.z != (peer_tag + 1u) || pv.w != (peer_tag + 2u)) {
                errs += 1u;
            }
        }
        __syncthreads();
    }
    if (errs > 0u) atomicAdd(err_out, errs);
}

// ============================================================================
// Output Vocabulary 1KiB-LDS Planar Q6_K DP4A GEMV + Local Argmax (480 blocks = 8 WGs/CU!)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void vocab_q6k_argmax_kernel(
    const uint32_t* __restrict__ ql,
    const uint16_t* __restrict__ qh,
    const int8_t*   __restrict__ sc,
    const uint16_t* __restrict__ d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    const int16_t*  __restrict__ xsum8,
    float*          __restrict__ block_vals,
    int32_t*        __restrict__ block_ids,
    uint64_t*       __restrict__ trace_slot,
    uint32_t local_rows,
    uint32_t row_offset,
    uint32_t valid_vocab_limit) {
    if (trace_slot && blockIdx.x == 0u && threadIdx.x == 0u) trace_slot[0] = __builtin_amdgcn_s_memrealtime();
    __shared__ uint32_t sm_qh[256];
    __shared__ float    sm_v[4];
    __shared__ int32_t  sm_i[4];
    {
        uint32_t b = threadIdx.x;
        sm_qh[b] = ((b & 3u) << 4) | (((b >> 2) & 3u) << 12) | (((b >> 4) & 3u) << 20) | (((b >> 6) & 3u) << 28);
    }
    __syncthreads();

    const uint32_t wave   = threadIdx.x >> 6;
    const uint32_t lane   = threadIdx.x & 63u;
    const uint32_t g_wave = blockIdx.x * 4u + wave;
    const uint32_t stride = gridDim.x * 4u;
    const uint32_t* xq32  = reinterpret_cast<const uint32_t*>(xq);

    float best_v = -1e30f;
    int32_t best_id = -1;

    for (uint32_t r = g_wave; r < local_rows; r += stride) {
        uint32_t gid = row_offset + r;
        if (gid >= valid_vocab_limit) break;
        float val = dot_q6k_planar_dp4a_wave64(
            ql + static_cast<uint64_t>(r) * 320ULL,
            qh + static_cast<uint64_t>(r) * 320ULL,
            sc + static_cast<uint64_t>(r) * 160ULL,
            d  + static_cast<uint64_t>(r) * 10ULL,
            xq32, xd, xsum8, sm_qh, 2560u, lane);
        if (lane == 0u && val > best_v) {
            best_v = val;
            best_id = static_cast<int32_t>(gid);
        }
    }

    if (lane == 0u) {
        sm_v[wave] = best_v;
        sm_i[wave] = best_id;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv = sm_v[0];
        int32_t bi = sm_i[0];
        for (int k = 1; k < 4; ++k) {
            if (sm_v[k] > bv || (sm_v[k] == bv && sm_i[k] < bi)) {
                bv = sm_v[k];
                bi = sm_i[k];
            }
        }
        store_u32_glc_slc(reinterpret_cast<uint32_t*>(block_vals) + blockIdx.x, __float_as_uint(bv));
        store_u32_glc_slc(reinterpret_cast<uint32_t*>(block_ids)  + blockIdx.x, static_cast<uint32_t>(bi));
        __threadfence_system();
        if (trace_slot) {
            uint32_t* cnt = reinterpret_cast<uint32_t*>(&trace_slot[10]);
            uint32_t done = atomicAdd(cnt, 1u) + 1u;
            if (done == gridDim.x) {
                trace_slot[9] = __builtin_amdgcn_s_memrealtime();
                atomicExch(cnt, 0u);
            }
        }
    }
}


// ============================================================================
// STEP 1 + STEP 3: PERSISTENT 240-WG (60-CU x 4 WG/CU) SUPER-KERNELS
// Collapses 595 AQL launches/token -> ~101 launches/token!
// Zero-HBM intermediate L2 fusion + 3-way Split-K HC + 960-wave Balanced Split-E MoE Down
// + Double-Buffered reg_tile[0/1] Q8/IQ2_S/IQ3_XXS/IQ4_XS!
// ============================================================================

struct SuperHcSmem {
    uint8_t wire[2816];
    int8_t  lo_q8[320];
    float   lo_d[20];
    float   ch[4][16];
    float   part[4];
};

// Shared device helper: [Optional Split-MTYPE AR + Split3 Sum] + HC Combine + Norm
// + 3-way 960-wave Split-K HC Down + Overlapped uint4 HC Up || HC Inject (3 L2 barriers!)
__device__ __forceinline__ void super_phase_ar_hc_240(
    const SuperRuntimeDesc* __restrict__ S,
    uint64_t hc_norm_va, uint64_t hc_down_qs_va, uint64_t hc_down_ds_va,
    uint64_t hc_up_qs_va, uint64_t hc_up_ds_va, uint64_t hc_inject_va,
    SuperHcSmem& sm,
    uint32_t& gen,
    uint32_t ar_rank, uint32_t ar_epoch, uint32_t ar_wire_mode, uint32_t ar_split3) {
    const uint32_t bid    = blockIdx.x;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 6;
    const uint32_t lane   = tid & 63u;
    const uint32_t g_wave = bid * 4u + wave;

    volatile uint32_t* bar = reinterpret_cast<volatile uint32_t*>(S->hc_bar);
    float* res_hc = reinterpret_cast<float*>(S->res_hc);
    float* xn     = reinterpret_cast<float*>(S->xn);
    int8_t* xn_q8 = reinterpret_cast<int8_t*>(S->xn_q8);
    float* xn_d   = reinterpret_cast<float*>(S->xn_d);
    float* mixed  = reinterpret_cast<float*>(S->mixed);
    float* y_inj  = reinterpret_cast<float*>(S->hc_inject);
    const uint32_t wm      = ar_wire_mode & 0xFFu;
    const uint32_t tr_slot = (ar_wire_mode >> 8) & 127u;
    uint64_t* tr  = reinterpret_cast<uint64_t*>(S->trace) + tr_slot * 16u;
    if (bid == 0u && tid == 0u) {
        uint64_t t0 = __builtin_amdgcn_s_memrealtime();
        tr[0] = t0;
        if (ar_epoch == 0u) tr[1] = t0;
        tr[15] = ar_epoch;
    }

    // === PHASE 0 (Optional): Split-MTYPE AllReduce + optional deterministic 3-way branch sum ===
    if (ar_epoch != 0u) {
        if (bid == 0u) {
            float* ar_branch = reinterpret_cast<float*>(S->branch);
            auto* ar_payload = reinterpret_cast<AllReducePayloadDev*>(S->ar_payload);
            auto* ar_flags   = reinterpret_cast<AllReduceFlagsDev*>(S->ar_flags);
            const uint32_t slot = ar_epoch & 1u;
            const uint32_t peer = ar_rank ^ 1u;
            uint8_t*       my_buf   = &ar_payload->rx_rank[peer][slot][0];
            const uint8_t* peer_buf = &ar_payload->rx_rank[ar_rank][slot][0];

            if (wm == 0u) {
                // Fused Split-3 + 8-thread/block float4 INT8 quantize (3 iters, 3 shuffles, 32-bit LDS!)
                const uint32_t sub8 = tid & 7u;
                const uint32_t grp  = tid >> 3; // 0..31
                float4*   b4    = reinterpret_cast<float4*>(ar_branch);
                uint32_t* sm_q4 = reinterpret_cast<uint32_t*>(sm.wire);
                uint16_t* sm_d  = reinterpret_cast<uint16_t*>(sm.wire + 2560u);
                #pragma nounroll
                for (uint32_t b = grp; b < 80u; b += 32u) {
                    uint32_t idx = b * 8u + sub8;
                    float4 v = b4[idx];
                    if (ar_split3 != 0u) {
                        float4 v1 = b4[640u + idx], v2 = b4[1280u + idx];
                        v = make_float4(v.x + v1.x + v2.x, v.y + v1.y + v2.y, v.z + v1.z + v2.z, v.w + v1.w + v2.w);
                        b4[idx] = v;
                    }
                    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    amax = fmaxf(amax, __shfl_xor(amax, 4, 8));
                    amax = fmaxf(amax, __shfl_xor(amax, 2, 8));
                    amax = fmaxf(amax, __shfl_xor(amax, 1, 8));
                    float d     = amax * (1.0f / 127.0f);
                    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.x * inv_d))))));
                    uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.y * inv_d))))));
                    uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.z * inv_d))))));
                    uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.w * inv_d))))));
                    sm_q4[idx] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    if (sub8 == 0u) sm_d[b] = __half_as_ushort(__float2half(d));
                }
                __syncthreads();
                uint4* dst4 = reinterpret_cast<uint4*>(my_buf);
                const uint4* src4 = reinterpret_cast<const uint4*>(sm.wire);
                if (tid < 170u) stg_u32x4_stream(dst4 + tid, src4[tid]);
            } else if (wm == 1u) {
                uint4* dst4 = reinterpret_cast<uint4*>(my_buf);
                float4* b4  = reinterpret_cast<float4*>(ar_branch);
                #pragma nounroll
                for (uint32_t i = tid; i < 320u; i += 256u) {
                    uint4 pk;
                    {
                        float4 a = b4[i * 2u];
                        if (ar_split3 != 0u) {
                            float4 a1 = b4[640u + i * 2u], a2 = b4[1280u + i * 2u];
                            a = make_float4(a.x + a1.x + a2.x, a.y + a1.y + a2.y, a.z + a1.z + a2.z, a.w + a1.w + a2.w);
                            b4[i * 2u] = a;
                        }
                        __half2 h0 = __floats2half2_rn(a.x, a.y), h1 = __floats2half2_rn(a.z, a.w);
                        pk.x = *reinterpret_cast<const uint32_t*>(&h0);
                        pk.y = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    {
                        float4 b = b4[i * 2u + 1u];
                        if (ar_split3 != 0u) {
                            float4 b1 = b4[640u + i * 2u + 1u], b2 = b4[1280u + i * 2u + 1u];
                            b = make_float4(b.x + b1.x + b2.x, b.y + b1.y + b2.y, b.z + b1.z + b2.z, b.w + b1.w + b2.w);
                            b4[i * 2u + 1u] = b;
                        }
                        __half2 h2 = __floats2half2_rn(b.x, b.y), h3 = __floats2half2_rn(b.z, b.w);
                        pk.z = *reinterpret_cast<const uint32_t*>(&h2);
                        pk.w = *reinterpret_cast<const uint32_t*>(&h3);
                    }
                    stg_u32x4_stream(dst4 + i, pk);
                }
            } else {
                uint4*  dst4 = reinterpret_cast<uint4*>(my_buf);
                float4* b4   = reinterpret_cast<float4*>(ar_branch);
                #pragma nounroll
                for (uint32_t i = tid; i < 640u; i += 256u) {
                    float4 a = b4[i];
                    if (ar_split3 != 0u) {
                        float4 a1 = b4[640u + i], a2 = b4[1280u + i];
                        a = make_float4(a.x + a1.x + a2.x, a.y + a1.y + a2.y, a.z + a1.z + a2.z, a.w + a1.w + a2.w);
                        b4[i] = a;
                    }
                    stg_u32x4_stream(dst4 + i, make_uint4(__float_as_uint(a.x), __float_as_uint(a.y), __float_as_uint(a.z), __float_as_uint(a.w)));
                }
            }

            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __threadfence_system();
            __syncthreads();
            if (tid == 0u) {
                store_u32_glc_slc(&ar_flags->epoch[peer][0][0], ar_epoch);
                while (load_u32_glc_slc(&ar_flags->epoch[ar_rank][0][0]) < ar_epoch) asm volatile("s_sleep 1");
            }
            __syncthreads();
            asm volatile("buffer_wbinvl1" ::: "memory");

            if (wm == 0u) {
                const uint4* src4 = reinterpret_cast<const uint4*>(peer_buf);
                uint4* dst4 = reinterpret_cast<uint4*>(sm.wire);
                if (tid < 170u) dst4[tid] = ldg_u32x4_stream(src4 + tid);
                __syncthreads();
                const uint32_t* sm_q4 = reinterpret_cast<const uint32_t*>(sm.wire);
                const uint16_t* sm_d  = reinterpret_cast<const uint16_t*>(sm.wire + 2560u);
                const float4*   b4    = reinterpret_cast<const float4*>(ar_branch);
                float4*         m4    = reinterpret_cast<float4*>(mixed);
                #pragma nounroll
                for (uint32_t i = tid; i < 640u; i += 256u) {
                    uint32_t qw = sm_q4[i];
                    float sc = d_fp16_to_f32(sm_d[i >> 3]);
                    float4 la = b4[i];
                    m4[i] = make_float4(
                        la.x + static_cast<float>(static_cast<int8_t>(qw & 0xFFu)) * sc,
                        la.y + static_cast<float>(static_cast<int8_t>((qw >> 8) & 0xFFu)) * sc,
                        la.z + static_cast<float>(static_cast<int8_t>((qw >> 16) & 0xFFu)) * sc,
                        la.w + static_cast<float>(static_cast<int8_t>(qw >> 24)) * sc);
                }
            } else if (wm == 1u) {
                const uint4* src4 = reinterpret_cast<const uint4*>(peer_buf);
                const float4* b4  = reinterpret_cast<const float4*>(ar_branch);
                float4* m4        = reinterpret_cast<float4*>(mixed);
                #pragma nounroll
                for (uint32_t i = tid; i < 320u; i += 256u) {
                    uint4 pk = ldg_u32x4_stream(src4 + i);
                    float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
                    float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
                    float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
                    float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
                    float4 la = b4[i * 2u];
                    float4 lb = b4[i * 2u + 1u];
                    m4[i * 2u]      = make_float4(la.x + p0.x, la.y + p0.y, la.z + p1.x, la.w + p1.y);
                    m4[i * 2u + 1u] = make_float4(lb.x + p2.x, lb.y + p2.y, lb.z + p3.x, lb.w + p3.y);
                }
            } else {
                const uint4* src4 = reinterpret_cast<const uint4*>(peer_buf);
                const float4* b4  = reinterpret_cast<const float4*>(ar_branch);
                float4* m4        = reinterpret_cast<float4*>(mixed);
                #pragma nounroll
                for (uint32_t i = tid; i < 640u; i += 256u) {
                    uint4 pu  = ldg_u32x4_stream(src4 + i);
                    float4 la = b4[i];
                    m4[i] = make_float4(la.x + __uint_as_float(pu.x), la.y + __uint_as_float(pu.y),
                                        la.z + __uint_as_float(pu.z), la.w + __uint_as_float(pu.w));
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0u) {
                store_u32_glc(&bar[80], ar_epoch);
                tr[1] = __builtin_amdgcn_s_memrealtime();
            }
        } else if (bid < 40u) {
            if (tid == 0u) {
                while (load_u32_glc(&bar[80]) < ar_epoch) asm volatile("s_sleep 1");
            }
            __syncthreads();
            asm volatile("buffer_wbinvl1" ::: "memory");
        }
    }

    // === PHASE 1: 40-WG 1-PASS Fused [Optional HC Combine] + RMSNorm + inline Q8_1_16 (10 WGs/stream = 1 elem/thr!) ===
    if (bid < 40u) {
        const uint32_t s   = bid / 10u;       // 0..3
        const uint32_t c10 = bid - s * 10u;   // 0..9
        const uint32_t i   = c10 * 256u + tid;
        const uint32_t idx = s * 2560u + i;
        float v = res_hc[idx];
        if (ar_epoch != 0u) {
            v = fmaf(mixed[i], 2.0f * d_sigmoid(y_inj[s]), v);
            res_hc[idx] = v;
        }
        float wsum = wave64_sum(v * v);
        if (lane == 0u) sm.part[wave] = wsum;
        __syncthreads();
        float* rms_part = reinterpret_cast<float*>(S->hc_rms_part);
        if (tid == 0u) {
            rms_part[s * 10u + c10] = sm.part[0] + sm.part[1] + sm.part[2] + sm.part[3];
            __threadfence();
            uint32_t old = atomicAdd(const_cast<uint32_t*>(&bar[32u + s]), 1u);
            if (old == 9u) {
                store_u32_glc(&bar[32u + s], 0u);
                asm volatile("buffer_wbinvl1" ::: "memory");
                float tot = 0.0f;
                #pragma unroll
                for (uint32_t k = 0; k < 10u; ++k) tot += rms_part[s * 10u + k];
                rms_part[40u + s] = rsqrtf(tot * (1.0f / 2560.0f) + S->rms_eps);
                __threadfence();
                store_u32_glc(&bar[48u + s], gen + 1u);
            } else {
                while (load_u32_glc(&bar[48u + s]) <= gen) asm volatile("s_sleep 1");
            }
        }
        __syncthreads();
        asm volatile("buffer_wbinvl1" ::: "memory");
        float inv = rms_part[40u + s];
        float ov  = v * inv * reinterpret_cast<const float*>(hc_norm_va)[idx];
        xn[idx]   = ov;
        quantize_q8_1_16_sub16(ov, tid & 15u, idx >> 4, xn_q8, xn_d, nullptr);
    }
    grid_barrier_n(bar, 240u, gen); // Barrier 1
    if (bid == 0u && tid == 0u) tr[2] = __builtin_amdgcn_s_memrealtime();

    // === PHASE 2: Exact 960-Wave 3-Way Split-K HC Down (All 3-4 bursts issued concurrently!) ===
    {
        const uint32_t row = g_wave / 3u;
        const uint32_t sl  = g_wave - row * 3u;
        const uint32_t ch_beg = (sl == 0u) ? 0u : ((sl == 1u) ? 4u : 7u);
        const uint4*    w4  = reinterpret_cast<const uint4*>(hc_down_qs_va) + static_cast<uint64_t>(row) * 640ULL;
        const uint16_t* ds  = reinterpret_cast<const uint16_t*>(hc_down_ds_va) + static_cast<uint64_t>(row) * 320ULL;
        const uint4*    xq4 = reinterpret_cast<const uint4*>(xn_q8);

        const uint32_t b0 = ch_beg * 64u + lane;
        const uint32_t b1 = b0 + 64u;
        const uint32_t b2 = b0 + 128u;
        const uint32_t b3 = b0 + 192u;
        uint4 w0 = ldg_u32x4_stream(w4 + b0);
        uint4 w1 = ldg_u32x4_stream(w4 + b1);
        uint4 w2 = ldg_u32x4_stream(w4 + b2);
        uint4 x0 = xq4[b0];
        int32_t dp0 = d_sdot4(w0.w, x0.w, d_sdot4(w0.z, x0.z, d_sdot4(w0.y, x0.y, d_sdot4(w0.x, x0.x, 0))));
        float acc = d_fp16_to_f32(ds[b0 >> 1]) * xn_d[b0] * static_cast<float>(dp0);
        // w0 is now dead -> issue w3 concurrently behind dp1+dp2 (zero extra VGPRs!)
        uint4 w3 = (sl == 0u) ? ldg_u32x4_stream(w4 + b3) : make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = xq4[b1];
        int32_t dp1 = d_sdot4(w1.w, x1.w, d_sdot4(w1.z, x1.z, d_sdot4(w1.y, x1.y, d_sdot4(w1.x, x1.x, 0))));
        acc = fmaf(d_fp16_to_f32(ds[b1 >> 1]) * xn_d[b1], static_cast<float>(dp1), acc);
        uint4 x2 = xq4[b2];
        int32_t dp2 = d_sdot4(w2.w, x2.w, d_sdot4(w2.z, x2.z, d_sdot4(w2.y, x2.y, d_sdot4(w2.x, x2.x, 0))));
        acc = fmaf(d_fp16_to_f32(ds[b2 >> 1]) * xn_d[b2], static_cast<float>(dp2), acc);
        if (sl == 0u) {
            uint4 x3 = xq4[b3];
            int32_t dp3 = d_sdot4(w3.w, x3.w, d_sdot4(w3.z, x3.z, d_sdot4(w3.y, x3.y, d_sdot4(w3.x, x3.x, 0))));
            acc = fmaf(d_fp16_to_f32(ds[b3 >> 1]) * xn_d[b3], static_cast<float>(dp3), acc);
        }
        float ws = wave64_sum(acc);
        if (lane == 0u) reinterpret_cast<float*>(S->hc_lo_part)[g_wave] = ws;
    }
    grid_barrier_n(bar, 240u, gen); // Barrier 2
    if (bid == 0u && tid == 0u) tr[3] = __builtin_amdgcn_s_memrealtime();

    // === PHASE 3: Overlapped uint4 HC Up (160 WGs) || HC Inject (4 WGs) IN PARALLEL! ===
    if (bid < 160u) {
        const float* lop = reinterpret_cast<const float*>(S->hc_lo_part);
        {
            float v0 = d_silu((lop[tid * 3u] + lop[tid * 3u + 1u] + lop[tid * 3u + 2u]) * 0.25f);
            quantize_q8_1_16_sub16(v0, tid & 15u, tid >> 4, sm.lo_q8, sm.lo_d, nullptr);
            if (tid < 64u) {
                uint32_t idx = 256u + tid;
                float v1 = d_silu((lop[idx * 3u] + lop[idx * 3u + 1u] + lop[idx * 3u + 2u]) * 0.25f);
                quantize_q8_1_16_sub16(v1, tid & 15u, 16u + (tid >> 4), sm.lo_q8, sm.lo_d, nullptr);
            }
        }
        __syncthreads();
        const uint4*    sm_lo4 = reinterpret_cast<const uint4*>(sm.lo_q8);
        const uint4*    up_qs4 = reinterpret_cast<const uint4*>(hc_up_qs_va);
        const uint16_t* up_ds  = reinterpret_cast<const uint16_t*>(hc_up_ds_va);
        const uint32_t  s  = wave;
        const uint32_t  ch = lane >> 3;
        const uint32_t  k8 = lane & 7u;

        #pragma nounroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t blk8  = bid * 2u + h;
            const uint4*   base4 = up_qs4 + (static_cast<uint64_t>(blk8) * 4ULL + s) * 160ULL;
            const uint16_t* d_p  = up_ds  + (static_cast<uint64_t>(blk8) * 4ULL + s) * 80ULL + ch * 10ULL;
            // Issue ALL 3 bursts wv0, wv1, wv2 concurrently to saturate HBM2!
            uint4 wv0 = ldg_u32x4_stream(base4 + lane);
            uint4 wv1 = ldg_u32x4_stream(base4 + 64u + lane);
            uint4 wv2 = (k8 < 4u) ? ldg_u32x4_stream(base4 + 128u + ch * 4u + k8) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xv0 = sm_lo4[k8];
            int32_t dp0 = d_sdot4(wv0.w, xv0.w, d_sdot4(wv0.z, xv0.z, d_sdot4(wv0.y, xv0.y, d_sdot4(wv0.x, xv0.x, 0))));
            float acc   = d_fp16_to_f32(d_p[k8 >> 1]) * sm.lo_d[k8] * static_cast<float>(dp0);
            uint4 xv1 = sm_lo4[k8 + 8u];
            int32_t dp1 = d_sdot4(wv1.w, xv1.w, d_sdot4(wv1.z, xv1.z, d_sdot4(wv1.y, xv1.y, d_sdot4(wv1.x, xv1.x, 0))));
            acc = fmaf(d_fp16_to_f32(d_p[(k8 + 8u) >> 1]) * sm.lo_d[k8 + 8u], static_cast<float>(dp1), acc);
            if (k8 < 4u) {
                uint4 xv2 = sm_lo4[k8 + 16u];
                int32_t dp2 = d_sdot4(wv2.w, xv2.w, d_sdot4(wv2.z, xv2.z, d_sdot4(wv2.y, xv2.y, d_sdot4(wv2.x, xv2.x, 0))));
                acc = fmaf(d_fp16_to_f32(d_p[(k8 + 16u) >> 1]) * sm.lo_d[k8 + 16u], static_cast<float>(dp2), acc);
            }
            float g = subwave8_sum(acc);
            if (k8 == 0u) sm.ch[s][h * 8u + ch] = xn[s * 2560u + blk8 * 8u + ch] * d_sigmoid(g);
        }
        __syncthreads();
        if (tid < 16u) {
            float mv = (sm.ch[0][tid] + sm.ch[1][tid] + sm.ch[2][tid] + sm.ch[3][tid]) * 0.25f;
            uint32_t gc = bid * 16u + tid;
            mixed[gc] = mv;
            reinterpret_cast<uint16_t*>(S->mixed_f16)[gc] = __half_as_ushort(__float2half(mv));
            float amax = fabsf(mv);
            amax = fmaxf(amax, __shfl_xor(amax, 8, 16));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 16));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 16));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 16));
            float d = amax * (1.0f / 127.0f);
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t q = max(-127, min(127, __float2int_rn(mv * inv_d)));
            reinterpret_cast<int8_t*>(S->mixed_q8)[gc] = static_cast<int8_t>(q);
            if (tid == 0u) reinterpret_cast<float*>(S->mixed_d)[bid] = d;
        }
    } else if (bid < 164u && hc_inject_va != 0ULL) {
        // Deterministic 4-WG (1 WG/row) hc_inject: ZERO atomicAdd, 100% bit-exact across runs & GPUs, hidden behind HC Up!
        const uint32_t irow = bid - 160u;
        const uint4*  wr4 = reinterpret_cast<const uint4*>(hc_inject_va) + static_cast<uint64_t>(irow) * 2560ULL;
        const float4* x4  = reinterpret_cast<const float4*>(xn);
        float acc = 0.0f;
        #pragma nounroll
        for (uint32_t c = tid; c < 2560u; c += 256u) {
            uint4  wu = ldg_u32x4_stream(wr4 + c);
            float4 xv = x4[c];
            acc = fmaf(__uint_as_float(wu.x), xv.x, fmaf(__uint_as_float(wu.y), xv.y,
                  fmaf(__uint_as_float(wu.z), xv.z, fmaf(__uint_as_float(wu.w), xv.w, acc))));
        }
        float ws = wave64_sum(acc);
        if (lane == 0u) sm.part[wave] = ws;
        __syncthreads();
        if (tid == 0u) y_inj[irow] = (sm.part[0] + sm.part[1] + sm.part[2] + sm.part[3]) * 0.25f;
    }
    grid_barrier_n(bar, 240u, gen); // Barrier 3
    if (bid == 0u && tid == 0u) tr[4] = __builtin_amdgcn_s_memrealtime();
}

// Double-buffered 2-row/wave Q8_0 dwordx4 GEMV (cols = 2560 = 160 uint4 = 2x64 + 32!)
__device__ __forceinline__ void super_gemv_q8_2560_2row_240(
    const uint4* __restrict__ qs4, const uint16_t* __restrict__ ds,
    const uint4* __restrict__ xq4, const float* __restrict__ xd,
    float* __restrict__ y, uint32_t rows, uint32_t g_wave, uint32_t lane) {
    const uint32_t n_pairs = rows >> 1;
    #pragma nounroll
    for (uint32_t p = g_wave; p < n_pairs; p += 960u) {
        uint64_t r0 = p * 2ULL, r1 = r0 + 1ULL;
        const uint4*    w0 = qs4 + r0 * 160ULL, *w1 = qs4 + r1 * 160ULL;
        const uint16_t* d0 = ds  + r0 * 80ULL,  *d1 = ds  + r1 * 80ULL;
        // Issue chunk 0 and chunk 1 concurrently (double-buffered!)
        uint4 a0 = ldg_u32x4_stream(w0 + lane);
        uint4 b0 = ldg_u32x4_stream(w1 + lane);
        uint4 a1 = ldg_u32x4_stream(w0 + 64u + lane);
        uint4 b1 = ldg_u32x4_stream(w1 + 64u + lane);
        uint4 x0 = xq4[lane];
        float xd0 = xd[lane];
        int32_t adp0 = d_sdot4(a0.w, x0.w, d_sdot4(a0.z, x0.z, d_sdot4(a0.y, x0.y, d_sdot4(a0.x, x0.x, 0))));
        int32_t bdp0 = d_sdot4(b0.w, x0.w, d_sdot4(b0.z, x0.z, d_sdot4(b0.y, x0.y, d_sdot4(b0.x, x0.x, 0))));
        float acc0 = d_fp16_to_f32(d0[lane >> 1]) * xd0 * static_cast<float>(adp0);
        float acc1 = d_fp16_to_f32(d1[lane >> 1]) * xd0 * static_cast<float>(bdp0);

        uint4 x1 = xq4[64u + lane];
        float xd1 = xd[64u + lane];
        int32_t adp1 = d_sdot4(a1.w, x1.w, d_sdot4(a1.z, x1.z, d_sdot4(a1.y, x1.y, d_sdot4(a1.x, x1.x, 0))));
        int32_t bdp1 = d_sdot4(b1.w, x1.w, d_sdot4(b1.z, x1.z, d_sdot4(b1.y, x1.y, d_sdot4(b1.x, x1.x, 0))));
        acc0 = fmaf(d_fp16_to_f32(d0[(64u + lane) >> 1]) * xd1, static_cast<float>(adp1), acc0);
        acc1 = fmaf(d_fp16_to_f32(d1[(64u + lane) >> 1]) * xd1, static_cast<float>(bdp1), acc1);

        if (lane < 32u) {
            uint32_t b16 = 128u + lane;
            uint4 a2 = ldg_u32x4_stream(w0 + b16);
            uint4 b2 = ldg_u32x4_stream(w1 + b16);
            uint4 x2 = xq4[b16];
            float xd2 = xd[b16];
            int32_t adp2 = d_sdot4(a2.w, x2.w, d_sdot4(a2.z, x2.z, d_sdot4(a2.y, x2.y, d_sdot4(a2.x, x2.x, 0))));
            int32_t bdp2 = d_sdot4(b2.w, x2.w, d_sdot4(b2.z, x2.z, d_sdot4(b2.y, x2.y, d_sdot4(b2.x, x2.x, 0))));
            acc0 = fmaf(d_fp16_to_f32(d0[b16 >> 1]) * xd2, static_cast<float>(adp2), acc0);
            acc1 = fmaf(d_fp16_to_f32(d1[b16 >> 1]) * xd2, static_cast<float>(bdp2), acc1);
        }
        float s0 = wave64_sum(acc0), s1 = wave64_sum(acc1);
        if (lane == 0u) { y[r0] = s0; y[r1] = s1; }
    }
}

// 3-burst in-flight 1-row/wave Q8_0 dwordx4 GEMV (cols = 3072 = 192 uint4 = exact 3x64, rows = 2560 across 960 waves!)
__device__ __forceinline__ void super_gemv_q8_3072_1row_240(
    const uint4* __restrict__ qs4, const uint16_t* __restrict__ ds,
    const uint4* __restrict__ xq4, const float* __restrict__ xd,
    float* __restrict__ y, uint32_t rows, uint32_t g_wave, uint32_t lane) {
    #pragma nounroll
    for (uint32_t r = g_wave; r < rows; r += 960u) {
        const uint4*    w = qs4 + static_cast<uint64_t>(r) * 192ULL;
        const uint16_t* d = ds  + static_cast<uint64_t>(r) * 96ULL;
        // All 3 bursts issued simultaneously -> 3 KiB/wave in flight!
        uint4 w0 = ldg_u32x4_stream(w + lane);
        uint4 w1 = ldg_u32x4_stream(w + 64u + lane);
        uint4 w2 = ldg_u32x4_stream(w + 128u + lane);
        uint4 x0 = xq4[lane];
        int32_t dp0 = d_sdot4(w0.w, x0.w, d_sdot4(w0.z, x0.z, d_sdot4(w0.y, x0.y, d_sdot4(w0.x, x0.x, 0))));
        float acc = d_fp16_to_f32(d[lane >> 1]) * xd[lane] * static_cast<float>(dp0);
        uint4 x1 = xq4[64u + lane];
        int32_t dp1 = d_sdot4(w1.w, x1.w, d_sdot4(w1.z, x1.z, d_sdot4(w1.y, x1.y, d_sdot4(w1.x, x1.x, 0))));
        acc = fmaf(d_fp16_to_f32(d[(64u + lane) >> 1]) * xd[64u + lane], static_cast<float>(dp1), acc);
        uint4 x2 = xq4[128u + lane];
        int32_t dp2 = d_sdot4(w2.w, x2.w, d_sdot4(w2.z, x2.z, d_sdot4(w2.y, x2.y, d_sdot4(w2.x, x2.x, 0))));
        acc = fmaf(d_fp16_to_f32(d[(128u + lane) >> 1]) * xd[128u + lane], static_cast<float>(dp2), acc);
        float s = wave64_sum(acc);
        if (lane == 0u) y[r] = s;
    }
}

// ============================================================================
// SUPER-KERNEL 1: GDN Layer (36 layers: 7 launches -> 1 launch, 7 L2 barriers!)
// Grid: (240 * 256, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void layer_gdn_super_kernel(
    const LayerGdnDesc*     __restrict__ L,
    const SuperRuntimeDesc* __restrict__ S,
    uint32_t base_gen,
    uint32_t ar_rank,
    uint32_t ar_epoch,
    uint32_t ar_wire_mode,
    uint32_t ar_split3) {
    __shared__ SuperHcSmem sm;
    const uint32_t bid    = blockIdx.x;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 6;
    const uint32_t lane   = tid & 63u;
    const uint32_t g_wave = bid * 4u + wave;
    uint32_t gen = base_gen;
    volatile uint32_t* bar = reinterpret_cast<volatile uint32_t*>(S->hc_bar);

    // Phases 0-3: [AR+Split3] + HC Norm + 960-wave HC Down + Overlapped HC Up || HC Inject (Barriers 1-3)
    super_phase_ar_hc_240(S, L->hc_norm, L->hc_down_qs, L->hc_down_ds, L->hc_up_qs, L->hc_up_ds, L->hc_inject,
                          sm, gen, ar_rank, ar_epoch, ar_wire_mode, ar_split3);

    // Phase 4: attn_qkvz [8192, 2560] Q8_0 || ssm_ab [48, 2560] F32 (placed on g_wave 256..303 where QKVZ has 4 pairs vs 5!)
    super_gemv_q8_2560_2row_240(
        reinterpret_cast<const uint4*>(L->qkvz_qs), reinterpret_cast<const uint16_t*>(L->qkvz_ds),
        reinterpret_cast<const uint4*>(S->mixed_q8), reinterpret_cast<const float*>(S->mixed_d),
        reinterpret_cast<float*>(S->qkv_local), 8192u, g_wave, lane);
    if (g_wave >= 256u && g_wave < 304u) {
        const uint32_t ab_row = g_wave - 256u;
        const uint4*  wr4 = reinterpret_cast<const uint4*>(L->ssm_ab) + static_cast<uint64_t>(ab_row) * 640ULL;
        const float4* x4  = reinterpret_cast<const float4*>(S->mixed);
        float acc = 0.0f;
        #pragma nounroll
        for (uint32_t c = lane; c < 640u; c += 64u) {
            uint4 wu = ldg_u32x4_stream(wr4 + c);
            float4 xv = x4[c];
            acc = fmaf(__uint_as_float(wu.x), xv.x, fmaf(__uint_as_float(wu.y), xv.y,
                  fmaf(__uint_as_float(wu.z), xv.z, fmaf(__uint_as_float(wu.w), xv.w, acc))));
        }
        float sum = wave64_sum(acc);
        if (lane == 0u) reinterpret_cast<float*>(S->alpha)[ab_row] = sum;
    }
    uint64_t* tr = reinterpret_cast<uint64_t*>(S->trace) + ((ar_wire_mode >> 8) & 127u) * 16u;
    if (bid == 0u && tid == 0u) tr[14] = 1ULL; // GDN
    grid_barrier_n(bar, 240u, gen); // Barrier 4
    if (bid == 0u && tid == 0u) tr[5] = __builtin_amdgcn_s_memrealtime();

    // Phase 5: gdn_conv_silu_l2norm (40 heads = 20 WGs x 2 heads/WG!)
    if (bid < 20u) {
        const uint32_t h_sub = tid >> 7;        // 0 or 1
        const uint32_t head  = bid * 2u + h_sub;
        const uint32_t c_loc = tid & 127u;
        const uint32_t ch    = head * 128u + c_loc;
        const float* cw = (head < 8u)  ? (reinterpret_cast<const float*>(L->cw_q) + ch * 4u)
                        : ((head < 16u)? (reinterpret_cast<const float*>(L->cw_k) + (ch - 1024u) * 4u)
                                       : (reinterpret_cast<const float*>(L->cw_v) + (ch - 2048u) * 4u));
        float* hist = reinterpret_cast<float*>(L->conv_hist);
        float* qkv  = reinterpret_cast<float*>(S->qkv_local);
        float h0  = hist[0u * 5120u + ch];
        float h1  = hist[1u * 5120u + ch];
        float h2  = hist[2u * 5120u + ch];
        float cur = qkv[ch];
        hist[0u * 5120u + ch] = h1;
        hist[1u * 5120u + ch] = h2;
        hist[2u * 5120u + ch] = cur;
        float y = d_silu(fmaf(h0, cw[0], fmaf(h1, cw[1], fmaf(h2, cw[2], cur * cw[3]))));
        qkv[ch] = y;
        if (head < 16u) {
            float wsum = wave64_sum(y * y);
            if (lane == 0u) sm.part[wave] = wsum;
            __syncthreads();
            if (c_loc == 0u) {
                reinterpret_cast<float*>(S->qk_norm)[head] =
                    rsqrtf(sm.part[h_sub * 2u] + sm.part[h_sub * 2u + 1u] + S->rms_eps);
            }
        }
    }
    grid_barrier_n(bar, 240u, gen); // Barrier 5
    if (bid == 0u && tid == 0u) tr[6] = __builtin_amdgcn_s_memrealtime();

    // Phase 6: gdn_recurrence (768 Wave64 jobs <= 960 waves -> 1 SINGLE CONCURRENT PASS!)
    if (g_wave < 768u) {
        const uint32_t vh   = g_wave >> 5;
        const uint32_t tile = g_wave & 31u;
        const uint32_t kh   = vh & 7u;
        const uint32_t vc0  = tile * 4u;
        const float* qkv    = reinterpret_cast<const float*>(S->qkv_local);
        const float* qkn    = reinterpret_cast<const float*>(S->qk_norm);
        const float q_scale = qkn[kh] * 0.088388347648318447f;
        const float k_scale = qkn[8u + kh];
        const float q0 = qkv[kh * 128u + lane]             * q_scale;
        const float q1 = qkv[kh * 128u + lane + 64u]       * q_scale;
        const float k0 = qkv[1024u + kh * 128u + lane]     * k_scale;
        const float k1 = qkv[1024u + kh * 128u + lane + 64u] * k_scale;
        const float decay = d_gdn_decay(d_softplus(reinterpret_cast<const float*>(S->alpha)[vh] +
                                                   reinterpret_cast<const float*>(L->dt_bias)[vh]) *
                                        reinterpret_cast<const float*>(L->ssm_a)[vh]);
        const float bgate = d_sigmoid(reinterpret_cast<const float*>(S->beta)[vh]);
        float* state = reinterpret_cast<float*>(L->gdn_state) + static_cast<uint64_t>(vh) * 16384ULL;
        const float* v_ptr = qkv + 2048u + vh * 128u + vc0;
        float* gdn_out = reinterpret_cast<float*>(S->gdn_out);
        // Phase 6: Non-temporal streaming (glc=1 slc=1) + double-buffered c/c+1 prefetch (zero L2 thrash!)
        const uint32_t* scol0 = reinterpret_cast<const uint32_t*>(state + static_cast<uint64_t>(vc0) * 128ULL);
        float s0 = __uint_as_float(ldg_u32_stream(scol0 + lane));
        float s1 = __uint_as_float(ldg_u32_stream(scol0 + lane + 64u));
        #pragma nounroll
        for (uint32_t c = 0; c < 4u; ++c) {
            float ns0 = 0.0f, ns1 = 0.0f;
            if (c + 1u < 4u) {
                const uint32_t* nscol = reinterpret_cast<const uint32_t*>(state + static_cast<uint64_t>(vc0 + c + 1u) * 128ULL);
                ns0 = __uint_as_float(ldg_u32_stream(nscol + lane));
                ns1 = __uint_as_float(ldg_u32_stream(nscol + lane + 64u));
            }
            s0 *= decay;
            s1 *= decay;
            float pred = wave64_sum(fmaf(s0, k0, s1 * k1));
            float delta = (v_ptr[c] - pred) * bgate;
            s0 = fmaf(k0, delta, s0);
            s1 = fmaf(k1, delta, s1);
            float* dcol = state + static_cast<uint64_t>(vc0 + c) * 128ULL;
            stg_f32_stream(dcol + lane,       s0);
            stg_f32_stream(dcol + lane + 64u, s1);
            float out_val = wave64_sum(fmaf(s0, q0, s1 * q1));
            if (lane == 0u) gdn_out[vh * 128u + vc0 + c] = out_val;
            s0 = ns0;
            s1 = ns1;
        }
    }
    grid_barrier_n(bar, 240u, gen); // Barrier 6
    if (bid == 0u && tid == 0u) tr[7] = __builtin_amdgcn_s_memrealtime();

    // Phase 7: gdn_norm_sigmoid_gate (24 Wave64 jobs -> inline Q8_1_16 in L2!)
    if (g_wave < 24u) {
        const uint32_t i0 = g_wave * 128u + lane;
        const uint32_t i1 = i0 + 64u;
        float* gdn_out = reinterpret_cast<float*>(S->gdn_out);
        const float* z_loc = reinterpret_cast<const float*>(S->z_local);
        const float* snorm = reinterpret_cast<const float*>(L->ssm_norm);
        float v0 = gdn_out[i0], v1 = gdn_out[i1];
        float inv = rsqrtf(wave64_sum(fmaf(v0, v0, v1 * v1)) * (1.0f / 128.0f) + S->rms_eps);
        float o0 = v0 * inv * snorm[lane]       * d_sigmoid(z_loc[i0]);
        float o1 = v1 * inv * snorm[lane + 64u] * d_sigmoid(z_loc[i1]);
        gdn_out[i0] = o0;
        gdn_out[i1] = o1;
        quantize_q8_1_16_sub16(o0, lane & 15u, i0 >> 4,
                               reinterpret_cast<int8_t*>(S->gdn_out_q8),
                               reinterpret_cast<float*>(S->gdn_out_d), nullptr);
        quantize_q8_1_16_sub16(o1, lane & 15u, i1 >> 4,
                               reinterpret_cast<int8_t*>(S->gdn_out_q8),
                               reinterpret_cast<float*>(S->gdn_out_d), nullptr);
    }
    grid_barrier_n(bar, 240u, gen); // Barrier 7
    if (bid == 0u && tid == 0u) tr[8] = __builtin_amdgcn_s_memrealtime();

    // Phase 8: ssm_out [2560, 3072] 3-burst in-flight Q8_0 -> branch[0..2559]!
    super_gemv_q8_3072_1row_240(
        reinterpret_cast<const uint4*>(L->ssm_out_qs), reinterpret_cast<const uint16_t*>(L->ssm_out_ds),
        reinterpret_cast<const uint4*>(S->gdn_out_q8), reinterpret_cast<const float*>(S->gdn_out_d),
        reinterpret_cast<float*>(S->branch), 2560u, g_wave, lane);
    __syncthreads();
    if (bid == 0u && tid == 0u) tr[9] = __builtin_amdgcn_s_memrealtime();
}

// ============================================================================
// SUPER-KERNEL 2: QSA Attention Layer (12 layers for seq_len <= 2048: 7 launches -> 1 launch!)
// Grid: (240 * 256, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void layer_qsa_super_kernel(
    const LayerQsaDesc*     __restrict__ L,
    const SuperRuntimeDesc* __restrict__ S,
    uint32_t pos,
    uint32_t base_gen,
    uint32_t ar_rank,
    uint32_t ar_epoch,
    uint32_t ar_wire_mode,
    uint32_t ar_split3) {
    union QsaSmem {
        SuperHcSmem hc;
        struct {
            float m[4];
            float l[4];
            float o[4][256];
        } attn;
        struct {
            float sm[4];
            float sh_vec[256];
        } rope;
    };
    __shared__ QsaSmem sm;

    const uint32_t bid    = blockIdx.x;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 6;
    const uint32_t lane   = tid & 63u;
    const uint32_t g_wave = bid * 4u + wave;
    uint32_t gen = base_gen;
    volatile uint32_t* bar = reinterpret_cast<volatile uint32_t*>(S->hc_bar);

    // Phases 0-3: [AR+Split3] + HC Norm + HC Down + HC Up || HC Inject (Barriers 1-3)
    super_phase_ar_hc_240(S, L->hc_norm, L->hc_down_qs, L->hc_down_ds, L->hc_up_qs, L->hc_up_ds, L->hc_inject,
                          sm.hc, gen, ar_rank, ar_epoch, ar_wire_mode, ar_split3);

    // Phase 4: attn_qkv [6656, 2560] Q8_0 || idx_k_proj [128, 2560] FP16
    super_gemv_q8_2560_2row_240(
        reinterpret_cast<const uint4*>(L->qkv_qs), reinterpret_cast<const uint16_t*>(L->qkv_ds),
        reinterpret_cast<const uint4*>(S->mixed_q8), reinterpret_cast<const float*>(S->mixed_d),
        reinterpret_cast<float*>(S->q_full), 6656u, g_wave, lane);
    if (L->idx_qk_proj != 0ULL && g_wave < 128u) {
        const uint32_t row = 512u + g_wave;
        const uint4* wr = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(L->idx_qk_proj) +
                                                         static_cast<uint64_t>(row) * 2560ULL);
        const uint4* xr = reinterpret_cast<const uint4*>(S->mixed_f16);
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t it = 0; it < 5u; ++it) {
            uint32_t idx = it * 64u + lane;
            uint4 wv = ldg_u32x4_stream(wr + idx);
            uint4 xv = xr[idx];
            acc = d_fdot2_u32(wv.w, xv.w, d_fdot2_u32(wv.z, xv.z, d_fdot2_u32(wv.y, xv.y, d_fdot2_u32(wv.x, xv.x, acc))));
        }
        float sum = wave64_sum(acc);
        if (lane == 0u) reinterpret_cast<float*>(S->idx_qk_buf)[row] = sum;
    }
    uint64_t* tr = reinterpret_cast<uint64_t*>(S->trace) + ((ar_wire_mode >> 8) & 127u) * 16u;
    if (bid == 0u && tid == 0u) tr[14] = 2ULL; // QSA
    grid_barrier_n(bar, 240u, gen); // Barrier 4
    if (bid == 0u && tid == 0u) tr[5] = __builtin_amdgcn_s_memrealtime();

    // Phase 5: qsa_qk_norm_rope_kv (WGs 0..12) || idx_pool_k (WG 13) IN PARALLEL!
    if (bid < 13u) {
        float* q_full = reinterpret_cast<float*>(S->q_full);
        float* k_cur  = reinterpret_cast<float*>(S->k_cur);
        float* vec    = (bid < 12u) ? (q_full + bid * 512u) : k_cur;
        const float* nw = reinterpret_cast<const float*>((bid < 12u) ? L->q_norm : L->k_norm);
        float val = vec[tid];
        float wsum = wave64_sum(val * val);
        if (lane == 0u) sm.rope.sm[wave] = wsum;
        __syncthreads();
        float inv = rsqrtf((sm.rope.sm[0] + sm.rope.sm[1] + sm.rope.sm[2] + sm.rope.sm[3]) * (1.0f / 256.0f) + S->rms_eps);
        sm.rope.sh_vec[tid] = val * inv * nw[tid];
        __syncthreads();
        float out_v = sm.rope.sh_vec[tid];
        if (tid < 64u) {
            uint32_t pair = tid & 31u;
            float freq = __expf(-static_cast<float>(pair) * 0.5036904890924475f);
            float ang  = static_cast<float>(pos) * freq;
            float sv, cv;
            __sincosf(ang, &sv, &cv);
            float x0 = sm.rope.sh_vec[pair], x1 = sm.rope.sh_vec[pair + 32u];
            out_v = (tid < 32u) ? (x0 * cv - x1 * sv) : (x0 * sv + x1 * cv);
        }
        if (bid < 12u) {
            vec[tid] = out_v;
        } else {
            k_cur[tid] = out_v;
            const uint32_t* pt = reinterpret_cast<const uint32_t*>(S->kv_page_tbl);
            uint64_t tok_slot = static_cast<uint64_t>(pt[pos >> 5]) * 32ULL + (pos & 31u);
            reinterpret_cast<uint16_t*>(L->kv_k)[tok_slot * 256ULL + tid] = __half_as_ushort(__float2half(out_v));
            reinterpret_cast<uint16_t*>(L->kv_v)[tok_slot * 256ULL + tid] =
                __half_as_ushort(__float2half(reinterpret_cast<const float*>(S->v_cur)[tid]));
        }
    } else if (bid == 13u && L->idx_qk_proj != 0ULL && tid < 128u) {
        uint32_t slot = pos & 3u;
        float* k_raw = reinterpret_cast<float*>(L->idx_k_raw);
        float kc = reinterpret_cast<const float*>(S->idx_qk_buf)[512u + tid];
        k_raw[slot * 128u + tid] = kc;
        if (slot == 3u) {
            float mean_k = 0.25f * (k_raw[0u + tid] + k_raw[128u + tid] + k_raw[256u + tid] + kc);
            float wsum = wave64_sum(mean_k * mean_k);
            if (lane == 0u) sm.rope.sm[wave] = wsum;
            __syncthreads();
            float inv = rsqrtf((sm.rope.sm[0] + sm.rope.sm[1]) * (1.0f / 128.0f) + S->rms_eps);
            sm.rope.sh_vec[tid] = mean_k * inv * reinterpret_cast<const float*>(L->idx_k_norm)[tid];
            __syncthreads();
            float out_v = sm.rope.sh_vec[tid];
            uint32_t pool_id = pos >> 2;
            if (tid < 64u) {
                uint32_t pair = tid & 31u;
                float freq = __powf(S->rope_theta, -static_cast<float>(pair) * (1.0f / 32.0f));
                float ang  = static_cast<float>(pool_id * 4u) * freq;
                float sv, cv;
                __sincosf(ang, &sv, &cv);
                float x0 = sm.rope.sh_vec[pair], x1 = sm.rope.sh_vec[pair + 32u];
                out_v = (tid < 32u) ? (x0 * cv - x1 * sv) : (x0 * sv + x1 * cv);
            }
            reinterpret_cast<uint16_t*>(L->idx_k_pool)[static_cast<uint64_t>(pool_id) * 128ULL + tid] =
                __half_as_ushort(__float2half(out_v));
        }
    }
    grid_barrier_n(bar, 240u, gen); // Barrier 5
    if (bid == 0u && tid == 0u) tr[6] = __builtin_amdgcn_s_memrealtime();

    // Phase 6: Split-K FlashDecoding (12 heads x num_splits <= 96 WGs)
    const uint32_t n_toks     = pos + 1u;
    const uint32_t num_splits = (n_toks >= 128u) ? 8u : 1u;
    if (bid < 12u * num_splits) {
        const uint32_t h     = bid % 12u;
        const uint32_t split = bid / 12u;
        const float* q_full  = reinterpret_cast<const float*>(S->q_full);
        const float4 qv4 = reinterpret_cast<const float4*>(q_full + h * 512u)[lane];
        __half2 qh01 = __floats2half2_rn(qv4.x * 0.0625f, qv4.y * 0.0625f);
        __half2 qh23 = __floats2half2_rn(qv4.z * 0.0625f, qv4.w * 0.0625f);
        const uint32_t qu0 = *reinterpret_cast<const uint32_t*>(&qh01);
        const uint32_t qu1 = *reinterpret_cast<const uint32_t*>(&qh23);

        const uint32_t t_per = (n_toks + num_splits - 1u) / num_splits;
        const uint32_t t_beg = split * t_per;
        const uint32_t t_end = (t_beg + t_per < n_toks) ? (t_beg + t_per) : n_toks;
        const uint32_t* pt   = reinterpret_cast<const uint32_t*>(S->kv_page_tbl);
        const uint32_t* k32  = reinterpret_cast<const uint32_t*>(L->kv_k);
        const uint32_t* v32  = reinterpret_cast<const uint32_t*>(L->kv_v);

        float m_max = -1e30f, l_sum = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma nounroll
        for (uint32_t t = t_beg + wave; t < t_end; t += 4u) {
            uint64_t tok_slot = static_cast<uint64_t>(pt[t >> 5]) * 32ULL + (t & 31u);
            uint64_t base32   = tok_slot * 128ULL + lane * 2u;
            uint32_t ku0 = ldg_u32_stream(k32 + base32);
            uint32_t ku1 = ldg_u32_stream(k32 + base32 + 1u);
            float score  = wave64_sum(d_fdot2_u32(qu1, ku1, d_fdot2_u32(qu0, ku0, 0.0f)));
            float new_max = fmaxf(m_max, score);
            float alpha   = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
            float p       = __expf(score - new_max);
            uint32_t vu0 = ldg_u32_stream(v32 + base32);
            uint32_t vu1 = ldg_u32_stream(v32 + base32 + 1u);
            float2 vf01  = __half22float2(*reinterpret_cast<const __half2*>(&vu0));
            float2 vf23  = __half22float2(*reinterpret_cast<const __half2*>(&vu1));
            o0 = fmaf(o0, alpha, p * vf01.x);
            o1 = fmaf(o1, alpha, p * vf01.y);
            o2 = fmaf(o2, alpha, p * vf23.x);
            o3 = fmaf(o3, alpha, p * vf23.y);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        if (lane == 0u) { sm.attn.m[wave] = m_max; sm.attn.l[wave] = l_sum; }
        sm.attn.o[wave][lane * 4u + 0u] = o0;
        sm.attn.o[wave][lane * 4u + 1u] = o1;
        sm.attn.o[wave][lane * 4u + 2u] = o2;
        sm.attn.o[wave][lane * 4u + 3u] = o3;
        __syncthreads();

        float m_tot = fmaxf(fmaxf(sm.attn.m[0], sm.attn.m[1]), fmaxf(sm.attn.m[2], sm.attn.m[3]));
        float l_tot = 0.0f, o_tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            if (sm.attn.l[w] > 0.0f) {
                float sc = __expf(sm.attn.m[w] - m_tot);
                l_tot = fmaf(sm.attn.l[w], sc, l_tot);
                o_tot = fmaf(sm.attn.o[w][tid], sc, o_tot);
            }
        }
        if (num_splits == 1u) {
            float ov = (l_tot > 0.0f ? (o_tot / l_tot) : 0.0f) * d_sigmoid(q_full[h * 512u + 256u + tid]);
            uint32_t idx = h * 256u + tid;
            reinterpret_cast<float*>(S->attn_out)[idx] = ov;
            quantize_q8_1_16_sub16(ov, tid & 15u, idx >> 4,
                                   reinterpret_cast<int8_t*>(S->attn_out_q8),
                                   reinterpret_cast<float*>(S->attn_out_d), nullptr);
        } else {
            float* dst = reinterpret_cast<float*>(S->qsa_splitk) + static_cast<uint64_t>(h * num_splits + split) * 258ULL;
            dst[tid] = o_tot;
            if (tid == 0u) { dst[256u] = m_tot; dst[257u] = l_tot; }
        }
    }
    grid_barrier_n(bar, 240u, gen); // Barrier 6
    if (bid == 0u && tid == 0u) tr[7] = __builtin_amdgcn_s_memrealtime();

    if (num_splits > 1u) {
        if (bid < 12u) {
            const float* q_full = reinterpret_cast<const float*>(S->q_full);
            const float* sbuf   = reinterpret_cast<const float*>(S->qsa_splitk);
            float m_tot = -1e30f;
            for (uint32_t s = 0; s < num_splits; ++s) {
                const float* src = sbuf + static_cast<uint64_t>(bid * num_splits + s) * 258ULL;
                if (src[257u] > 0.0f) m_tot = fmaxf(m_tot, src[256u]);
            }
            float l_tot = 0.0f, o_tot = 0.0f;
            for (uint32_t s = 0; s < num_splits; ++s) {
                const float* src = sbuf + static_cast<uint64_t>(bid * num_splits + s) * 258ULL;
                float ls = src[257u];
                if (ls > 0.0f) {
                    float sc = __expf(src[256u] - m_tot);
                    l_tot = fmaf(ls, sc, l_tot);
                    o_tot = fmaf(src[tid], sc, o_tot);
                }
            }
            float ov = (l_tot > 0.0f ? (o_tot / l_tot) : 0.0f) * d_sigmoid(q_full[bid * 512u + 256u + tid]);
            uint32_t idx = bid * 256u + tid;
            reinterpret_cast<float*>(S->attn_out)[idx] = ov;
            quantize_q8_1_16_sub16(ov, tid & 15u, idx >> 4,
                                   reinterpret_cast<int8_t*>(S->attn_out_q8),
                                   reinterpret_cast<float*>(S->attn_out_d), nullptr);
        }
        grid_barrier_n(bar, 240u, gen); // Barrier 7 (only when num_splits > 1)
        if (bid == 0u && tid == 0u) tr[8] = __builtin_amdgcn_s_memrealtime();
    } else {
        if (bid == 0u && tid == 0u) tr[8] = tr[7];
    }

    // Phase 7: attn_output [2560, 3072] 3-burst in-flight Q8_0 -> branch[0..2559]!
    super_gemv_q8_3072_1row_240(
        reinterpret_cast<const uint4*>(L->out_qs), reinterpret_cast<const uint16_t*>(L->out_ds),
        reinterpret_cast<const uint4*>(S->attn_out_q8), reinterpret_cast<const float*>(S->attn_out_d),
        reinterpret_cast<float*>(S->branch), 2560u, g_wave, lane);
    __syncthreads();
    if (bid == 0u && tid == 0u) tr[9] = __builtin_amdgcn_s_memrealtime();
}

// ============================================================================
// SUPER-KERNEL 3: MoE Layer (48 layers: 5 launches -> 1 launch, 6 L2 barriers!)
// EXPS_TYPE: 0=IQ2_S, 1=IQ3_XXS, 2=IQ4_XS | DOWN_TYPE: 0=IQ4_NL (960-wave Split-E!), 1=Q2_0
// Grid: (240 * 256, 1, 1), Block: (256, 1, 1) -> LDS <= 8.3 KiB, VGPR <= 64, SPILL = 0!
// ============================================================================
template<int EXPS_TYPE, int DOWN_TYPE>
__device__ __forceinline__ void layer_moe_super_impl(
    const LayerMoeDesc*     __restrict__ L,
    const SuperRuntimeDesc* __restrict__ S,
    uint32_t base_gen,
    uint32_t ar_rank,
    uint32_t ar_epoch,
    uint32_t ar_wire_mode) {
    union MoeSmem {
        SuperHcSmem hc;
        struct {
            uint64_t grid_iq2s[(EXPS_TYPE == 0) ? 1024 : 1];
            uint32_t grid_iq3[(EXPS_TYPE == 1) ? 256 : 1];
            uint16_t iq4_pair[256];
            float    out16[16];
            float    top10[10];
        } moe;
    };
    __shared__ MoeSmem sm;

    const uint32_t bid    = blockIdx.x;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 6;
    const uint32_t lane   = tid & 63u;
    const uint32_t g_wave = bid * 4u + wave;
    uint32_t gen = base_gen;
    volatile uint32_t* bar = reinterpret_cast<volatile uint32_t*>(S->hc_bar);

    // Phases 0-3: Post-Attn AR (ar_split3=0) + HC Norm + HC Down + HC Up || HC Inject (Barriers 1-3)
    super_phase_ar_hc_240(S, L->hc_norm, L->hc_down_qs, L->hc_down_ds, L->hc_up_qs, L->hc_up_ds, L->hc_inject,
                          sm.hc, gen, ar_rank, ar_epoch, ar_wire_mode, 0u);

    // Phase 4: MoE Router F16 (513 waves; 128th finishing WG runs Top-10 overlapped behind fast unrolled ShGU!)
    //          || Shared Expert Gate+Up Q8_0 (320 waves unrolled 3-burst!) -> ELIMINATES BARRIER 5!
    if (g_wave < 513u) {
        const uint4* wr = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(L->router_f16) +
                                                         static_cast<uint64_t>(g_wave) * 2560ULL);
        const uint4* xr = reinterpret_cast<const uint4*>(S->mixed_f16);
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t it = 0; it < 5u; ++it) {
            uint32_t idx = it * 64u + lane;
            uint4 wv = ldg_u32x4_stream(wr + idx);
            uint4 xv = xr[idx];
            acc = d_fdot2_u32(wv.w, xv.w, d_fdot2_u32(wv.z, xv.z, d_fdot2_u32(wv.y, xv.y, d_fdot2_u32(wv.x, xv.x, acc))));
        }
        float sum = wave64_sum(acc);
        if (lane == 0u) {
            if (g_wave < 512u) {
                store_u32_glc(reinterpret_cast<volatile uint32_t*>(S->router_logits) + g_wave, __float_as_uint(sum));
            } else {
                reinterpret_cast<float*>(S->sh_gate)[0] = d_sigmoid(sum);
            }
        }
        if (bid < 128u) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            if (wave == 0u) {
                uint32_t old = 0u;
                if (lane == 0u) {
                    old = atomicAdd(const_cast<uint32_t*>(&bar[64]), 1u);
                    if (old == 127u) store_u32_glc(&bar[64], 0u);
                }
                if (__shfl(old, 0, 64) == 127u) {
                    asm volatile("buffer_wbinvl1" ::: "memory");
                    const float4* l4 = reinterpret_cast<const float4*>(S->router_logits);
                    float4 a = l4[lane * 2u];
                    float4 b = l4[lane * 2u + 1u];
                    float v0 = a.x, v1 = a.y, v2 = a.z, v3 = a.w;
                    float v4 = b.x, v5 = b.y, v6 = b.z, v7 = b.w;
                    int32_t* out_ids = reinterpret_cast<int32_t*>(S->expert_ids);
                    float*   out_wts = reinterpret_cast<float*>(S->expert_wts);
                    #pragma nounroll
                    for (int sel = 0; sel < 10; ++sel) {
                        float    lv = v0; uint32_t lk = 0u;
                        if (v1 > lv) { lv = v1; lk = 1u; }
                        if (v2 > lv) { lv = v2; lk = 2u; }
                        if (v3 > lv) { lv = v3; lk = 3u; }
                        if (v4 > lv) { lv = v4; lk = 4u; }
                        if (v5 > lv) { lv = v5; lk = 5u; }
                        if (v6 > lv) { lv = v6; lk = 6u; }
                        if (v7 > lv) { lv = v7; lk = 7u; }
                        uint32_t lid = lane * 8u + lk;
                        float mv = lv;
                        mv = fmaxf(mv, __shfl_xor(mv, 32, 64));
                        mv = fmaxf(mv, __shfl_xor(mv, 16, 64));
                        mv = fmaxf(mv, __shfl_xor(mv, 8,  64));
                        mv = fmaxf(mv, __shfl_xor(mv, 4,  64));
                        mv = fmaxf(mv, __shfl_xor(mv, 2,  64));
                        mv = fmaxf(mv, __shfl_xor(mv, 1,  64));
                        uint64_t mask = __ballot(lv == mv);
                        int win_lane = __ffsll(static_cast<long long>(mask)) - 1;
                        uint32_t win_id = __shfl(lid, win_lane, 64);
                        if (lane == 0u) {
                            out_ids[sel] = static_cast<int32_t>(win_id);
                            sm.moe.top10[sel] = mv;
                        }
                        if (lane == static_cast<uint32_t>(win_lane)) {
                            uint32_t wk = win_id & 7u;
                            if      (wk == 0u) v0 = -1e30f;
                            else if (wk == 1u) v1 = -1e30f;
                            else if (wk == 2u) v2 = -1e30f;
                            else if (wk == 3u) v3 = -1e30f;
                            else if (wk == 4u) v4 = -1e30f;
                            else if (wk == 5u) v5 = -1e30f;
                            else if (wk == 6u) v6 = -1e30f;
                            else               v7 = -1e30f;
                        }
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    if (lane < 16u) {
                        float e = (lane < 10u) ? __expf(sm.moe.top10[lane] - sm.moe.top10[0]) : 0.0f;
                        float s16 = subwave16_sum(e);
                        if (lane < 10u) out_wts[lane] = e / s16;
                    }
                }
            }
        }
    } else if (g_wave < 833u) {
        // 320 waves = 1 wave per Shared Expert (gate, up) row — fast unrolled 3-burst!
        const uint64_t row = g_wave - 513u;
        const uint4*    wg4 = reinterpret_cast<const uint4*>(L->sh_gate_qs) + row * 160ULL;
        const uint4*    wu4 = reinterpret_cast<const uint4*>(L->sh_up_qs)   + row * 160ULL;
        const uint16_t* dg  = reinterpret_cast<const uint16_t*>(L->sh_gate_ds) + row * 80ULL;
        const uint16_t* du  = reinterpret_cast<const uint16_t*>(L->sh_up_ds)   + row * 80ULL;
        const uint4*    xq4 = reinterpret_cast<const uint4*>(S->mixed_q8);
        const float*    xd  = reinterpret_cast<const float*>(S->mixed_d);
        uint4 g0 = ldg_u32x4_stream(wg4 + lane), u0 = ldg_u32x4_stream(wu4 + lane);
        uint4 g1 = ldg_u32x4_stream(wg4 + 64u + lane), u1 = ldg_u32x4_stream(wu4 + 64u + lane);
        uint4 x0 = xq4[lane]; float xd0 = xd[lane];
        int32_t gdp0 = d_sdot4(g0.w, x0.w, d_sdot4(g0.z, x0.z, d_sdot4(g0.y, x0.y, d_sdot4(g0.x, x0.x, 0))));
        int32_t udp0 = d_sdot4(u0.w, x0.w, d_sdot4(u0.z, x0.z, d_sdot4(u0.y, x0.y, d_sdot4(u0.x, x0.x, 0))));
        float ag = d_fp16_to_f32(dg[lane >> 1]) * xd0 * static_cast<float>(gdp0);
        float au = d_fp16_to_f32(du[lane >> 1]) * xd0 * static_cast<float>(udp0);
        uint4 x1 = xq4[64u + lane]; float xd1 = xd[64u + lane];
        int32_t gdp1 = d_sdot4(g1.w, x1.w, d_sdot4(g1.z, x1.z, d_sdot4(g1.y, x1.y, d_sdot4(g1.x, x1.x, 0))));
        int32_t udp1 = d_sdot4(u1.w, x1.w, d_sdot4(u1.z, x1.z, d_sdot4(u1.y, x1.y, d_sdot4(u1.x, x1.x, 0))));
        ag = fmaf(d_fp16_to_f32(dg[(64u + lane) >> 1]) * xd1, static_cast<float>(gdp1), ag);
        au = fmaf(d_fp16_to_f32(du[(64u + lane) >> 1]) * xd1, static_cast<float>(udp1), au);
        if (lane < 32u) {
            uint32_t b16 = 128u + lane;
            uint4 g2 = ldg_u32x4_stream(wg4 + b16), u2 = ldg_u32x4_stream(wu4 + b16);
            uint4 x2 = xq4[b16]; float xd2 = xd[b16];
            int32_t gdp2 = d_sdot4(g2.w, x2.w, d_sdot4(g2.z, x2.z, d_sdot4(g2.y, x2.y, d_sdot4(g2.x, x2.x, 0))));
            int32_t udp2 = d_sdot4(u2.w, x2.w, d_sdot4(u2.z, x2.z, d_sdot4(u2.y, x2.y, d_sdot4(u2.x, x2.x, 0))));
            ag = fmaf(d_fp16_to_f32(dg[b16 >> 1]) * xd2, static_cast<float>(gdp2), ag);
            au = fmaf(d_fp16_to_f32(du[b16 >> 1]) * xd2, static_cast<float>(udp2), au);
        }
        float gs = wave64_sum(ag), us = wave64_sum(au);
        if (lane == 0u) reinterpret_cast<float*>(S->sh_inter)[row] = d_silu(gs) * us;
    }
    uint64_t* tr = reinterpret_cast<uint64_t*>(S->trace) + ((ar_wire_mode >> 8) & 127u) * 16u;
    if (bid == 0u && tid == 0u) tr[14] = 3ULL + static_cast<uint64_t>(EXPS_TYPE) + (DOWN_TYPE ? 10ULL : 0ULL);
    grid_barrier_n(bar, 240u, gen); // Barrier 4 (eliminated Barrier 5!)
    if (bid == 0u && tid == 0u) {
        uint64_t t_now = __builtin_amdgcn_s_memrealtime();
        tr[5] = t_now;
        tr[6] = t_now;
    }

    // Phase 5: Double-Buffered Subwave-16 dwordx4 MoE Gate+Up (200 WGs) || sh_inter quant (WG 200)!
    if (bid == 200u) {
        const float* shi = reinterpret_cast<const float*>(S->sh_inter);
        quantize_q8_1_16_sub16(shi[tid], tid & 15u, tid >> 4,
                               reinterpret_cast<int8_t*>(S->sh_inter_q8),
                               reinterpret_cast<float*>(S->sh_inter_d), nullptr);
        if (tid < 64u) {
            uint32_t idx = 256u + tid;
            quantize_q8_1_16_sub16(shi[idx], tid & 15u, idx >> 4,
                                   reinterpret_cast<int8_t*>(S->sh_inter_q8),
                                   reinterpret_cast<float*>(S->sh_inter_d), nullptr);
        }
    } else if (bid < 200u) {
        const uint32_t sub_id = tid >> 4;
        const uint32_t lane16 = tid & 15u;
        const uint32_t slot   = bid / 20u;
        const uint32_t r_base = (bid - slot * 20u) * 16u;
        const uint32_t exp_id = static_cast<uint32_t>(reinterpret_cast<const int32_t*>(S->expert_ids)[slot]);
        const uint64_t erow   = static_cast<uint64_t>(exp_id) * 320ULL + r_base + sub_id;
        const uint4*   xq4    = reinterpret_cast<const uint4*>(S->mixed_q8);
        const float*   xd     = reinterpret_cast<const float*>(S->mixed_d);
        float ag = 0.0f, au = 0.0f;

        if constexpr (EXPS_TYPE == 0) {
            // IQ2_S (25L) with double-buffered prefetch!
            reinterpret_cast<uint4*>(sm.moe.grid_iq2s)[tid]        = reinterpret_cast<const uint4*>(iq2s_grid)[tid];
            reinterpret_cast<uint4*>(sm.moe.grid_iq2s)[tid + 256u] = reinterpret_cast<const uint4*>(iq2s_grid)[tid + 256u];
            __syncthreads();
            const uint4*    qp_p = reinterpret_cast<const uint4*>(L->exps_gu) + erow * 104ULL;
            const uint32_t* hs_p = reinterpret_cast<const uint32_t*>(qp_p + 80u);
            const uint32_t* d_p  = reinterpret_cast<const uint32_t*>(qp_p + 100u);
            uint32_t ib = lane16;
            uint4    q  = ldg_u32x4_stream(qp_p + ib);
            uint32_t hs2 = ldg_u32_stream(hs_p + ib);
            #pragma nounroll
            for (uint32_t it = 0; it < 5u; ++it) {
                uint4 q_n; uint32_t hs_n;
                uint32_t ib_n = (it + 1u) * 16u + lane16;
                if (it < 4u) {
                    q_n  = ldg_u32x4_stream(qp_p + ib_n);
                    hs_n = ldg_u32_stream(hs_p + ib_n);
                }
                uint32_t d2 = d_p[ib >> 3];
                uint4 xa = xq4[ib * 2u], xb = xq4[ib * 2u + 1u];
                float xda = xd[ib * 2u], xdb = xd[ib * 2u + 1u];
                {
                    uint32_t qh = hs2 & 0xFFu, sc = (hs2 >> 8) & 0xFFu;
                    float gd = d_fp16_to_f32(static_cast<uint16_t>(d2 & 0xFFFFu)) * 0.25f;
                    uint64_t g0 = sm.moe.grid_iq2s[(q.x & 0xFFu)         | ((qh << 8) & 0x300u)];
                    uint64_t g1 = sm.moe.grid_iq2s[((q.x >> 16) & 0xFFu) | ((qh << 6) & 0x300u)];
                    int32_t dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g0), (q.x >> 8) & 0xFu), xa.x, 0);
                    dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g0 >> 32), (q.x >> 12) & 0xFu), xa.y, dp0);
                    dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g1), (q.x >> 24) & 0xFu), xa.z, dp0);
                    dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g1 >> 32), q.x >> 28), xa.w, dp0);
                    ag = fmaf(gd * (0.5f + static_cast<float>(sc & 0xFu)) * xda, static_cast<float>(dp0), ag);
                    uint64_t g2 = sm.moe.grid_iq2s[(q.y & 0xFFu)         | ((qh << 4) & 0x300u)];
                    uint64_t g3 = sm.moe.grid_iq2s[((q.y >> 16) & 0xFFu) | ((qh << 2) & 0x300u)];
                    int32_t dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g2), (q.y >> 8) & 0xFu), xb.x, 0);
                    dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g2 >> 32), (q.y >> 12) & 0xFu), xb.y, dp1);
                    dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g3), (q.y >> 24) & 0xFu), xb.z, dp1);
                    dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g3 >> 32), q.y >> 28), xb.w, dp1);
                    ag = fmaf(gd * (0.5f + static_cast<float>(sc >> 4)) * xdb, static_cast<float>(dp1), ag);
                }
                {
                    uint32_t qh = (hs2 >> 16) & 0xFFu, sc = hs2 >> 24;
                    float ud = d_fp16_to_f32(static_cast<uint16_t>(d2 >> 16)) * 0.25f;
                    uint64_t g0 = sm.moe.grid_iq2s[(q.z & 0xFFu)         | ((qh << 8) & 0x300u)];
                    uint64_t g1 = sm.moe.grid_iq2s[((q.z >> 16) & 0xFFu) | ((qh << 6) & 0x300u)];
                    int32_t dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g0), (q.z >> 8) & 0xFu), xa.x, 0);
                    dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g0 >> 32), (q.z >> 12) & 0xFu), xa.y, dp0);
                    dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g1), (q.z >> 24) & 0xFu), xa.z, dp0);
                    dp0 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g1 >> 32), q.z >> 28), xa.w, dp0);
                    au = fmaf(ud * (0.5f + static_cast<float>(sc & 0xFu)) * xda, static_cast<float>(dp0), au);
                    uint64_t g2 = sm.moe.grid_iq2s[(q.w & 0xFFu)         | ((qh << 4) & 0x300u)];
                    uint64_t g3 = sm.moe.grid_iq2s[((q.w >> 16) & 0xFFu) | ((qh << 2) & 0x300u)];
                    int32_t dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g2), (q.w >> 8) & 0xFu), xb.x, 0);
                    dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g2 >> 32), (q.w >> 12) & 0xFu), xb.y, dp1);
                    dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g3), (q.w >> 24) & 0xFu), xb.z, dp1);
                    dp1 = d_sdot4(apply_4signs_i8x4(static_cast<uint32_t>(g3 >> 32), q.w >> 28), xb.w, dp1);
                    au = fmaf(ud * (0.5f + static_cast<float>(sc >> 4)) * xdb, static_cast<float>(dp1), au);
                }
                ib = ib_n; q = q_n; hs2 = hs_n;
            }
        } else if constexpr (EXPS_TYPE == 1) {
            // IQ3_XXS (19L) with double-buffered prefetch!
            sm.moe.grid_iq3[tid] = iq3xxs_grid[tid];
            __syncthreads();
            const uint4*    qp_p  = reinterpret_cast<const uint4*>(L->exps_gu) + erow * 124ULL;
            const uint2*    aux_p = reinterpret_cast<const uint2*>(qp_p + 80u);
            const uint32_t* d_p   = reinterpret_cast<const uint32_t*>(qp_p + 120u);
            uint32_t ib = lane16;
            uint4 q  = ldg_u32x4_stream(qp_p + ib);
            uint2 ax = ldg_u32x2_stream(aux_p + ib);
            #pragma nounroll
            for (uint32_t it = 0; it < 5u; ++it) {
                uint4 q_n; uint2 ax_n;
                uint32_t ib_n = (it + 1u) * 16u + lane16;
                if (it < 4u) {
                    q_n  = ldg_u32x4_stream(qp_p + ib_n);
                    ax_n = ldg_u32x2_stream(aux_p + ib_n);
                }
                uint32_t d2 = d_p[ib >> 3];
                uint4 xa = xq4[ib * 2u], xb = xq4[ib * 2u + 1u];
                float xda = xd[ib * 2u], xdb = xd[ib * 2u + 1u];
                {
                    uint32_t ga = ax.x;
                    float gdb = d_fp16_to_f32(static_cast<uint16_t>(d2 & 0xFFFFu)) * (0.5f + static_cast<float>(ga >> 28)) * 0.5f;
                    uint32_t s0 = ga & 127u;         s0 |= ((__popc(s0) & 1u) << 7);
                    uint32_t s1 = (ga >> 7)  & 127u; s1 |= ((__popc(s1) & 1u) << 7);
                    int32_t dp0 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.x >>  0) & 0xFFu], s0 & 0xFu), xa.x, 0);
                    dp0 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.x >>  8) & 0xFFu], s0 >> 4),   xa.y, dp0);
                    dp0 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.x >> 16) & 0xFFu], s1 & 0xFu), xa.z, dp0);
                    dp0 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.x >> 24) & 0xFFu], s1 >> 4),   xa.w, dp0);
                    ag = fmaf(gdb * xda, static_cast<float>(dp0), ag);
                    uint32_t s2 = (ga >> 14) & 127u; s2 |= ((__popc(s2) & 1u) << 7);
                    uint32_t s3 = (ga >> 21) & 127u; s3 |= ((__popc(s3) & 1u) << 7);
                    int32_t dp1 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.y >>  0) & 0xFFu], s2 & 0xFu), xb.x, 0);
                    dp1 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.y >>  8) & 0xFFu], s2 >> 4),   xb.y, dp1);
                    dp1 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.y >> 16) & 0xFFu], s3 & 0xFu), xb.z, dp1);
                    dp1 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.y >> 24) & 0xFFu], s3 >> 4),   xb.w, dp1);
                    ag = fmaf(gdb * xdb, static_cast<float>(dp1), ag);
                }
                {
                    uint32_t ua = ax.y;
                    float udb = d_fp16_to_f32(static_cast<uint16_t>(d2 >> 16)) * (0.5f + static_cast<float>(ua >> 28)) * 0.5f;
                    uint32_t s0 = ua & 127u;         s0 |= ((__popc(s0) & 1u) << 7);
                    uint32_t s1 = (ua >> 7)  & 127u; s1 |= ((__popc(s1) & 1u) << 7);
                    int32_t dp0 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.z >>  0) & 0xFFu], s0 & 0xFu), xa.x, 0);
                    dp0 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.z >>  8) & 0xFFu], s0 >> 4),   xa.y, dp0);
                    dp0 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.z >> 16) & 0xFFu], s1 & 0xFu), xa.z, dp0);
                    dp0 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.z >> 24) & 0xFFu], s1 >> 4),   xa.w, dp0);
                    au = fmaf(udb * xda, static_cast<float>(dp0), au);
                    uint32_t s2 = (ua >> 14) & 127u; s2 |= ((__popc(s2) & 1u) << 7);
                    uint32_t s3 = (ua >> 21) & 127u; s3 |= ((__popc(s3) & 1u) << 7);
                    int32_t dp1 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.w >>  0) & 0xFFu], s2 & 0xFu), xb.x, 0);
                    dp1 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.w >>  8) & 0xFFu], s2 >> 4),   xb.y, dp1);
                    dp1 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.w >> 16) & 0xFFu], s3 & 0xFu), xb.z, dp1);
                    dp1 = d_sdot4(apply_4signs_i8x4(sm.moe.grid_iq3[(q.w >> 24) & 0xFFu], s3 >> 4),   xb.w, dp1);
                    au = fmaf(udb * xdb, static_cast<float>(dp1), au);
                }
                ib = ib_n; q = q_n; ax = ax_n;
            }
        } else {
            // IQ4_XS (4L)
            uint8_t lo = static_cast<uint8_t>(kvalues_iq4nl[tid & 0xFu]);
            uint8_t hi = static_cast<uint8_t>(kvalues_iq4nl[tid >> 4]);
            sm.moe.iq4_pair[tid] = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
            __syncthreads();
            const uint4*    q_p = reinterpret_cast<const uint4*>(L->exps_gu) + erow * 180ULL;
            const uint32_t* d_p = reinterpret_cast<const uint32_t*>(q_p + 160u);
            auto dp_u4 = [&](uint4 qv, uint4 xa, uint4 xb, float xda, float xdb, float dl) -> float {
                auto pair4 = [&](uint32_t v, uint32_t x0, uint32_t x1, int32_t acc) -> int32_t {
                    uint32_t w0 = static_cast<uint32_t>(sm.moe.iq4_pair[v & 0xFFu]) | (static_cast<uint32_t>(sm.moe.iq4_pair[(v >> 8) & 0xFFu]) << 16);
                    uint32_t w1 = static_cast<uint32_t>(sm.moe.iq4_pair[(v >> 16) & 0xFFu]) | (static_cast<uint32_t>(sm.moe.iq4_pair[v >> 24]) << 16);
                    return d_sdot4(w1, x1, d_sdot4(w0, x0, acc));
                };
                int32_t d0 = pair4(qv.y, xa.z, xa.w, pair4(qv.x, xa.x, xa.y, 0));
                int32_t d1 = pair4(qv.w, xb.z, xb.w, pair4(qv.z, xb.x, xb.y, 0));
                return dl * fmaf(xda, static_cast<float>(d0), xdb * static_cast<float>(d1));
            };
            #pragma nounroll
            for (uint32_t it = 0; it < 5u; ++it) {
                uint32_t ib = it * 16u + lane16;
                uint4 gq = ldg_u32x4_stream(q_p + ib * 2u);
                uint4 uq = ldg_u32x4_stream(q_p + ib * 2u + 1u);
                uint32_t d2 = d_p[ib];
                uint4 xa = xq4[ib * 2u], xb = xq4[ib * 2u + 1u];
                float xda = xd[ib * 2u], xdb = xd[ib * 2u + 1u];
                ag += dp_u4(gq, xa, xb, xda, xdb, d_fp16_to_f32(static_cast<uint16_t>(d2 & 0xFFFFu)));
                au += dp_u4(uq, xa, xb, xda, xdb, d_fp16_to_f32(static_cast<uint16_t>(d2 >> 16)));
            }
        }
        float gs = subwave16_sum(ag), us = subwave16_sum(au);
        if (lane16 == 0u) sm.moe.out16[sub_id] = d_silu(gs) * us;
        __syncthreads();
        if (tid < 16u) {
            float ov = sm.moe.out16[tid];
            uint32_t idx = slot * 320u + r_base + tid;
            reinterpret_cast<float*>(S->moe_inter)[idx] = ov;
            quantize_q8_1_16_sub16(ov, tid, idx >> 4,
                                   reinterpret_cast<int8_t*>(S->moe_inter_q8),
                                   reinterpret_cast<float*>(S->moe_inter_d), nullptr);
        }
    }
    grid_barrier_n(bar, 240u, gen); // Barrier 6
    if (bid == 0u && tid == 0u) tr[7] = __builtin_amdgcn_s_memrealtime();

    // Phase 6: MoE Down + Shared Down (ALL 48 layers: 960-Wave 3-Way Balanced Split-E dwordx4!)
    // DOWN_TYPE == 0: IQ4_NL (45L) | DOWN_TYPE == 1: VJ_Q4_DOT8 (3L lossless repacked from Q2_0!)
    {
        if constexpr (DOWN_TYPE == 0) {
            uint8_t lo = static_cast<uint8_t>(kvalues_iq4nl[tid & 0xFu]);
            uint8_t hi = static_cast<uint8_t>(kvalues_iq4nl[tid >> 4]);
            sm.moe.iq4_pair[tid] = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
        } else {
            int8_t lo_s = static_cast<int8_t>((tid & 0xFu) << 4) >> 4;
            int8_t hi_s = static_cast<int8_t>(tid & 0xF0u) >> 4;
            sm.moe.iq4_pair[tid] = static_cast<uint16_t>(static_cast<uint8_t>(lo_s)) |
                                   (static_cast<uint16_t>(static_cast<uint8_t>(hi_s)) << 8);
        }
        __syncthreads();
        const uint32_t grp   = g_wave / 3u;       // 0..319
        const uint32_t sl    = g_wave - grp * 3u; // 0, 1, 2
        const uint32_t r_loc = lane >> 3;
        const uint32_t sub   = lane & 7u;
        const uint32_t row   = grp * 8u + r_loc;
        const uint16_t* wd_ds    = reinterpret_cast<const uint16_t*>(L->exps_down_ds);
        const uint32_t* mi_q8_32 = reinterpret_cast<const uint32_t*>(S->moe_inter_q8);
        const float*    mi_d     = reinterpret_cast<const float*>(S->moe_inter_d);
        const int32_t*  e_ids    = reinterpret_cast<const int32_t*>(S->expert_ids);
        const float*    e_wts    = reinterpret_cast<const float*>(S->expert_wts);

        const uint32_t s_beg = sl * 4u;
        const uint32_t s_end = (sl < 2u) ? (s_beg + 4u) : 10u;
        const uint4*   mi_q8_4 = reinterpret_cast<const uint4*>(S->moe_inter_q8);
        float lane_total = 0.0f;
        #pragma nounroll
        for (uint32_t slot = s_beg; slot < s_end; ++slot) {
            uint64_t exp_id = static_cast<uint64_t>(e_ids[slot]);
            const uint8_t*  grp_base = reinterpret_cast<const uint8_t*>(L->exps_down_qs) + (exp_id * 320ULL + grp) * 1280ULL;
            const uint16_t* row_ds   = wd_ds + (exp_id * 2560ULL + row) * 10ULL;
            const uint4*    xq4      = mi_q8_4 + slot * 20u;
            const uint32_t* xq32     = mi_q8_32 + slot * 80u;
            const float*    xd       = mi_d + slot * 20u;
            // Burst 0: ONE single dwordx4 (1,024 B/wave!) loads full 32-weight block ib=sub (0..7)!
            // Burst 1: ONE single dword   (  256 B/wave!) loads blocks 8..9 (8 weights/lane)!
            uint4    q0 = ldg_u32x4_stream(reinterpret_cast<const uint4*>(grp_base) + lane);
            uint32_t q1 = ldg_u32_stream(reinterpret_cast<const uint32_t*>(grp_base + 1024u) + lane);
            auto eval_u32 = [&](uint32_t v, uint32_t x0, uint32_t x1, int32_t acc) -> int32_t {
                uint32_t w0 = static_cast<uint32_t>(sm.moe.iq4_pair[v & 0xFFu]) |
                             (static_cast<uint32_t>(sm.moe.iq4_pair[(v >> 8) & 0xFFu]) << 16);
                uint32_t w1 = static_cast<uint32_t>(sm.moe.iq4_pair[(v >> 16) & 0xFFu]) |
                             (static_cast<uint32_t>(sm.moe.iq4_pair[v >> 24]) << 16);
                return d_sdot4(w1, x1, d_sdot4(w0, x0, acc));
            };
            uint4 xa = xq4[sub * 2u], xb = xq4[sub * 2u + 1u];
            int32_t d0 = eval_u32(q0.y, xa.z, xa.w, eval_u32(q0.x, xa.x, xa.y, 0));
            int32_t d1 = eval_u32(q0.w, xb.z, xb.w, eval_u32(q0.z, xb.x, xb.y, 0));
            float p = d_fp16_to_f32(row_ds[sub]) * fmaf(xd[sub * 2u], static_cast<float>(d0), xd[sub * 2u + 1u] * static_cast<float>(d1));
            uint32_t widx1 = 32u + sub;
            int32_t d2 = eval_u32(q1, xq32[widx1 * 2u], xq32[widx1 * 2u + 1u], 0);
            p = fmaf(d_fp16_to_f32(row_ds[8u + (sub >> 2)]) * xd[16u + (sub >> 1)], static_cast<float>(d2), p);
            lane_total = fmaf(e_wts[slot], p, lane_total);
        }
        if (sl == 2u) {
            const uint32_t* sh_qs32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(L->sh_down_qs) + static_cast<uint64_t>(row) * 320ULL);
            const uint16_t* sh_ds   = reinterpret_cast<const uint16_t*>(L->sh_down_ds) + static_cast<uint64_t>(row) * 10ULL;
            const uint32_t* sxq32   = reinterpret_cast<const uint32_t*>(S->sh_inter_q8);
            const float*    sxd     = reinterpret_cast<const float*>(S->sh_inter_d);
            float sh_p = 0.0f;
            #pragma nounroll
            for (uint32_t ib = 0u; ib < 10u; ++ib) {
                uint32_t widx = ib * 8u + sub;
                uint32_t wv   = ldg_u32_stream(sh_qs32 + widx);
                int32_t  dp   = d_sdot4(wv, sxq32[widx], 0);
                sh_p = fmaf(d_fp16_to_f32(sh_ds[ib]) * sxd[ib * 2u + (sub >> 2)], static_cast<float>(dp), sh_p);
            }
            lane_total = fmaf(reinterpret_cast<const float*>(S->sh_gate)[0], sh_p, lane_total);
        }
        float wsum = subwave8_sum(lane_total);
        if (sub == 0u) reinterpret_cast<float*>(S->branch)[sl * 2560u + row] = wsum;
    }
    __syncthreads();
    if (bid == 0u && tid == 0u) {
        tr[8] = tr[7];
        tr[9] = __builtin_amdgcn_s_memrealtime();
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void layer_moe_super_iq2s_iq4nl(const LayerMoeDesc* L, const SuperRuntimeDesc* S, uint32_t bg, uint32_t rk, uint32_t ep, uint32_t wm) { layer_moe_super_impl<0, 0>(L, S, bg, rk, ep, wm); }
extern "C" __global__ __launch_bounds__(256, 4) void layer_moe_super_iq3xxs_iq4nl(const LayerMoeDesc* L, const SuperRuntimeDesc* S, uint32_t bg, uint32_t rk, uint32_t ep, uint32_t wm) { layer_moe_super_impl<1, 0>(L, S, bg, rk, ep, wm); }
extern "C" __global__ __launch_bounds__(256, 4) void layer_moe_super_iq4xs_iq4nl(const LayerMoeDesc* L, const SuperRuntimeDesc* S, uint32_t bg, uint32_t rk, uint32_t ep, uint32_t wm) { layer_moe_super_impl<2, 0>(L, S, bg, rk, ep, wm); }
extern "C" __global__ __launch_bounds__(256, 4) void layer_moe_super_iq2s_q2_0(const LayerMoeDesc* L, const SuperRuntimeDesc* S, uint32_t bg, uint32_t rk, uint32_t ep, uint32_t wm) { layer_moe_super_impl<0, 1>(L, S, bg, rk, ep, wm); }
extern "C" __global__ __launch_bounds__(256, 4) void layer_moe_super_iq3xxs_q2_0(const LayerMoeDesc* L, const SuperRuntimeDesc* S, uint32_t bg, uint32_t rk, uint32_t ep, uint32_t wm) { layer_moe_super_impl<1, 1>(L, S, bg, rk, ep, wm); }
extern "C" __global__ __launch_bounds__(256, 4) void layer_moe_super_iq4xs_q2_0(const LayerMoeDesc* L, const SuperRuntimeDesc* S, uint32_t bg, uint32_t rk, uint32_t ep, uint32_t wm) { layer_moe_super_impl<2, 1>(L, S, bg, rk, ep, wm); }

#include "qwen4exp_batch_mtp.hiph"
#include "vj_prefill_ops.hiph"
