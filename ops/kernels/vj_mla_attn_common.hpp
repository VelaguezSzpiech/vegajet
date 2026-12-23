// SPDX-License-Identifier: AGPL-3.0-only
// Shared device leaves for the DS-style sparse MLA attention kernels on gfx906 (wave64, 512-wide
// shared K=V rows, sliding window of 128 + up to 512 selected compressed rows).
//
// Cache row formats (byte exact):
//   window row     528 B : 512 E4M3 codes, then 16 E8M0 block scales (one per 32 dims)
//   compressed row 288 B : 256 B of 8 pair-packed E2M1 nibbles (element 2p in the low nibble), then
//                          32 E4M3 block scales (one per 16 dims)
// Both rows are K and V at once: the attention output is sum_t p_t * kv_t[d].
//
// Every row is decoded per lane over 8 dims (wave64: 64 lanes * 8 = 512). Lane l owns dims
// [8l, 8l+8); its 8 dims fall inside one 32-block (window) or one 16-block (compressed), so the
// block scale is a single scalar per lane and never folded into the FP16 value (the E4M3->FP16
// bit trick carries a 2^-8 factor that is multiplied back in fp32 after the dot).
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace vjmla {

constexpr uint32_t kD = 512u;
constexpr uint32_t kRope = 64u;
constexpr uint32_t kMaxWin = 128u;
constexpr uint32_t kMaxCmp = 512u;
constexpr uint32_t kMaxRows = kMaxWin + kMaxCmp;  // 640
constexpr uint32_t kWinRow = 528u;
constexpr uint32_t kCmpRow = 288u;
constexpr float kNegBig = -1.0e30f;

// ---- scalar leaves (host-testable, kept free of intrinsics) --------------------------------------
#ifdef __HIPCC__
#define VJMLA_HD __host__ __device__ __forceinline__
#else
#define VJMLA_HD inline
#endif

// E4M3 code -> fp32 value * 2^-8 (the 2^8 is folded into the block scale in fp32).
// Exact for all 254 finite E4M3 codes (the h-bit pattern is a valid fp16 for every code <= 0x7E).
VJMLA_HD uint32_t e4m3_f16bits(uint32_t c) { return ((c & 0x80u) << 8) | ((c & 0x7Fu) << 7); }
// E8M0 byte -> 2^(e - 127).
VJMLA_HD float e8m0_val(uint32_t e) { return __builtin_bit_cast(float, (e & 0xFFu) << 23); }
// E2M1 nibble (sign | e1 e0 | m) -> fp32. Code order 0, .5, 1, 1.5, 2, 3, 4, 6 (|sign|).
VJMLA_HD float e2m1_val(uint32_t n) {
    const uint32_t mag = n & 0x7u;
    const uint32_t e = (mag >> 1) & 0x3u;
    const uint32_t m = mag & 0x1u;
    float v = (e == 0u) ? (m ? 0.5f : 0.0f)
                        : __builtin_bit_cast(float, ((e + 126u) << 23) | (m << 22));
    return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, v) ^ ((n & 8u) << 28));
}

// Exact float32 -> E4M3FN (round-to-nearest-even, saturating at +-448). Direct from the fp32 bits,
// so there is no double-rounding path through fp16.
VJMLA_HD uint32_t f32_to_e4m3(float x) {
    const uint32_t b = __builtin_bit_cast(uint32_t, x);
    const uint32_t sign = (b >> 24) & 0x80u;
    const uint32_t absb = b & 0x7FFFFFFFu;
    if (absb == 0u) return sign;
    if (absb >= 0x43E00000u) return sign | 0x7Eu;  // >= 448 saturates to the max finite code
    const int32_t e = static_cast<int32_t>(absb >> 23) - 127;
    if (e < -6) {
        // subnormal E4M3: value = m * 2^-9, code = round-even(x * 512); m == 8 carries to the
        // smallest normal code 0x08 (2^-6), not to 0x07.
        const float xs = __builtin_bit_cast(float, absb) * 512.0f;
        uint32_t m = static_cast<uint32_t>(__builtin_rintf(xs));
        if (m >= 8u) m = 8u;
        return sign | m;
    }
    // significand with the implicit bit at bit 23; keep 4 bits (implicit + 3 mantissa) and round even
    uint32_t sig = (absb & 0x7FFFFFu) | 0x800000u;
    uint32_t q = sig >> 20;  // 8..15
    const uint32_t rem = sig & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ++q;
    int32_t eo = e;
    if (q == 16u) {
        q = 8u;
        ++eo;
    }
    int32_t e4 = eo + 7;  // E4M3 bias 7
    uint32_t m = q - 8u;
    if (e4 >= 15) {
        e4 = 15;
        if (m > 6u) m = 6u;  // saturate to 448 = 0x7E
    }
    if (e4 <= 0) {
        const float xs = __builtin_bit_cast(float, absb) * 512.0f;
        uint32_t sm = static_cast<uint32_t>(__builtin_rintf(xs));
        if (sm >= 8u) sm = 8u;
        return sign | sm;
    }
    return sign | (static_cast<uint32_t>(e4) << 3) | m;
}

// exact ceil(log2(x)) from the fp32 bits -> {exponent bias 127, E8M0 byte}
VJMLA_HD int32_t ceil_log2_bits(uint32_t bits) {
    const int32_t e = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    return e + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
}

// ---- wave64 helpers (device only) ----------------------------------------------------------------
#ifdef __HIPCC__
template <int PAT>
__device__ __forceinline__ float swz(float v) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), PAT));
}
// fixed-order 64-lane sum: xor 16, 8, 4, 2, 1 inside the half wave, then xor 32 across the wave
__device__ __forceinline__ float wave_sum64(float v) {
    v += swz<0x401F>(v);
    v += swz<0x201F>(v);
    v += swz<0x101F>(v);
    v += swz<0x081F>(v);
    v += swz<0x041F>(v);
    return v + __shfl_xor(v, 32, 64);
}
__device__ __forceinline__ float wave_max64(float v) {
    v = fmaxf(v, swz<0x401F>(v));
    v = fmaxf(v, swz<0x201F>(v));
    v = fmaxf(v, swz<0x101F>(v));
    v = fmaxf(v, swz<0x081F>(v));
    v = fmaxf(v, swz<0x041F>(v));
    return fmaxf(v, __shfl_xor(v, 32, 64));
}

// ---- MUBUF plane view: all accesses are tracked buffer loads (never AS0 flat) ---------------------
struct Buf {
    __amdgpu_buffer_rsrc_t r;
    __device__ __forceinline__ explicit Buf(uint64_t va)
        : r(__builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(va), static_cast<short>(0), 0x7fffffff,
                                             0x00027000)) {}
    __device__ __forceinline__ uint32_t u32(uint32_t off) const {
        return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0u, 0u);
    }
    __device__ __forceinline__ float f32(uint32_t off) const { return __uint_as_float(u32(off)); }
    __device__ __forceinline__ uint32_t u8(uint32_t off) const {
        return __builtin_amdgcn_raw_buffer_load_b8(r, off, 0u, 0u);
    }
    // cache policy 3 = glc|slc: cross-workgroup producer/consumer visibility without L1 trust
    __device__ __forceinline__ uint32_t u32cs(uint32_t off) const {
        return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0u, 3u);
    }
    __device__ __forceinline__ float f32cs(uint32_t off) const { return __uint_as_float(u32cs(off)); }
    __device__ __forceinline__ uint4 v4(uint32_t off) const {
        return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 0u));
    }
};

// Descriptor fields live in uploaded device memory that is constant for the whole launch: read them
// through the constant address space so the compiler emits uniform scalar loads (s_load_dword) and
// every MUBUF resource is built from SGPRs (no waterfall loop, no per-lane rsrc copies).
using CU32 = const uint32_t __attribute__((address_space(4)))*;
using CU64 = const uint64_t __attribute__((address_space(4)))*;
__device__ __forceinline__ uint32_t c_u32(uint64_t base, uint32_t off) {
    return *reinterpret_cast<CU32>(base + off);
}
__device__ __forceinline__ uint64_t c_u64(uint64_t base, uint32_t off) {
    return *reinterpret_cast<CU64>(base + off);
}
__device__ __forceinline__ float c_f32(uint64_t base, uint32_t off) {
    return __uint_as_float(c_u32(base, off));
}

#ifndef VJMLA_NO_LEGACY_ASM
// Deterministic cross-WG handoff leaves (gfx906): producer stores with glc slc, drain, fence, then
// release; consumer drains + threadfence_system (emits buffer_wbinvl1_vol) before reading partials.
__device__ __forceinline__ void st_glc_slc(uint64_t va, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off glc slc" ::"v"(va), "v"(v) : "memory");
}
__device__ __forceinline__ void drain_all() {
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
}
__device__ __forceinline__ uint32_t ld_glc_slc(uint64_t va) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(v) : "v"(va) : "memory");
    return v;
}
__device__ __forceinline__ void mla_refuse(uint32_t* status, uint32_t bit) {
    if (threadIdx.x == 0u && status) st_glc_slc(reinterpret_cast<uint64_t>(status), bit);
}
#endif

// ---- row decodes: 8 dims for lane l -> kv[0..7] with block scale already applied ----------------
// Window row (E4M3 + E8M0 per 32): lane l -> 8 bytes at 8l, scale byte at 512 + (l >> 2).
__device__ __forceinline__ void load_win8(const Buf& kv, uint32_t row_off, uint32_t lane, float kvf[8]) {
    const uint32_t w0 = kv.u32(row_off + lane * 8u);
    const uint32_t w1 = kv.u32(row_off + lane * 8u + 4u);
    const uint32_t eb = kv.u8(row_off + 512u + (lane >> 2));
    const float bscale = e8m0_val(eb) * 256.0f;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t c0 = (w0 >> (8u * i)) & 0xFFu;
        const uint32_t c1 = (w1 >> (8u * i)) & 0xFFu;
        kvf[i] = __half2float(__ushort_as_half(static_cast<uint16_t>(e4m3_f16bits(c0)))) * bscale;
        kvf[4u + i] = __half2float(__ushort_as_half(static_cast<uint16_t>(e4m3_f16bits(c1)))) * bscale;
    }
}
// Compressed row (E2M1 nibbles + E4M3 per 16): lane l -> dword at 4l (dims 8l..8l+7), scale byte at
// 256 + (l >> 1).
__device__ __forceinline__ void load_cmp8(const Buf& kv, uint32_t row_off, uint32_t lane, float kvf[8]) {
    const uint32_t w = kv.u32(row_off + lane * 4u);
    const uint32_t sc = kv.u8(row_off + 256u + (lane >> 1));
    const float bscale =
        __half2float(__ushort_as_half(static_cast<uint16_t>(e4m3_f16bits(sc)))) * 256.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) kvf[i] = e2m1_val((w >> (4u * i)) & 0xFu) * bscale;
}

// ---- epilogue: inverse RoPE on dims [448,512), then E4M3/E8M0 activation quant of each 32-block ----
// out[0..7] holds final dims 8l..8l+7. rope points at 64 f32 {cos,sin} x 32 for this query.
__device__ __forceinline__ void inv_rope8(float out[8], uint32_t lane, const Buf& rope, uint32_t rope_off) {
    if (lane >= 56u) {
        const uint32_t p0 = (lane - 56u) * 4u;
#pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const float c = rope.f32(rope_off + (p0 + k) * 8u);
            const float s = rope.f32(rope_off + (p0 + k) * 8u + 4u);
            const float re = out[2u * k], im = out[2u * k + 1u];
            out[2u * k] = re * c + im * s;
            out[2u * k + 1u] = im * c - re * s;
        }
    }
}

// Quantise out[0..7] (4-lane 32-block) and store 8 E4M3 bytes + one E8M0 scale byte (lane & 3 == 0).
__device__ __forceinline__ void quant_store8(float out[8], uint32_t lane, const Buf& oq, uint32_t oq_off,
                                             const Buf& os, uint32_t os_off) {
    float amax = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) amax = fmaxf(amax, fabsf(out[i]));
    amax = fmaxf(amax, swz<0x041F>(amax));
    amax = fmaxf(amax, swz<0x081F>(amax));  // xor 1 then xor 2: the 4 lanes of one 32-block
    amax = fmaxf(amax, 1.0e-4f);
    const float x = amax * (1.0f / 448.0f);
    const int32_t e = ceil_log2_bits(__float_as_uint(x));
    const float scale = __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
    const float inv_s = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
    uint32_t c0 = 0u, c1 = 0u;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        c0 |= f32_to_e4m3(out[i] * inv_s) << (8u * i);
        c1 |= f32_to_e4m3(out[4u + i] * inv_s) << (8u * i);
    }
    __builtin_amdgcn_raw_buffer_store_b32(c0, oq.r, oq_off + lane * 8u, 0u, 0u);
    __builtin_amdgcn_raw_buffer_store_b32(c1, oq.r, oq_off + lane * 8u + 4u, 0u, 0u);
    if ((lane & 3u) == 0u)
        __builtin_amdgcn_raw_buffer_store_b8(static_cast<uint32_t>(e + 127), os.r, os_off + (lane >> 2), 0u, 0u);
}
#endif

#undef VJMLA_HD
}  // namespace vjmla
