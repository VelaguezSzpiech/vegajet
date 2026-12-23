// SPDX-License-Identifier: AGPL-3.0-only
// gfx906 (MI50) delta kernels for the cross-layer-KV-sharing / grouped-low-rank-output / sliding-window latent
// attention family (DS41 shape: 1 KV head of 512, o_groups x o_lora_rank block-diagonal wo_a, ring window,
// compressed KV owned by a few "source" layers and read by every consumer layer).
//
// This file is ONLY the delta on top of the base latent-attention path (HcaCompress / indexer / FlashLatent):
//   1. vj_olora_wo_a_*      block-diagonal grouped output projection (wo_a) with fused fp8 activation quantisation
//   2. vj_window_ring_write window KV: quantise + store into the per-layer ring (slot = pos % W)
//   3. vj_attn_idx_build    per-query gather list: sliding window (ring order) ++ shared compressed-index list
//   4. vj_kv_gather_*       resolve a virtual index -> window row (this layer) | compressed row (SOURCE layer's cache)
//
// Every dimension is a runtime argument (nothing model specific). The only compile-time constants are the
// tile shapes. Numerics follow the reference exactly: act_quant = per-32 block, ue8m0 (power of two) scale,
// e4m3 round-to-nearest-even; weights bf16; accumulation fp32; stores bf16 (RNE) or fp32.
//
// The same source builds two ways:
//   device : hipcc --offload-arch=gfx906 -O3 -c           (audited: 0 scratch)
//   host   : g++ -DVJ_CPU_EMU -include emu_shim.h -shared (CPU emulation of the launch grid, used for parity)
#ifndef VJ_CPU_EMU
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#endif
#include <stdint.h>
#ifdef VJ_CPU_EMU
#include <math.h>
#endif

#ifdef VJ_CPU_EMU
#define VJ_HD inline
#else
#define VJ_HD __host__ __device__ inline
#endif


// ---- object split (gfx906 gate: every code object must stay < 24,576 B of .text) -----------------------------
// VJ_MLA_PART        0 (default) all kernels in one object (CPU emulation / legacy), 1 o_lora wo_a only, 2 KV ring only,
//                    3 native-FP8 o_lora wo_a only (vj_mla_olora_fp8_mt*), 4 native-W4 o_lora wo_a only (vj_mla_olora_w4)
// VJ_MLA_ONLY_MT     with VJ_MLA_PART=1: 0 = all four token tiles, else only that MT (1, 2, 4 or 8)
#ifndef VJ_MLA_PART
#define VJ_MLA_PART 0
#endif
#ifndef VJ_MLA_ONLY_MT
#define VJ_MLA_ONLY_MT 0
#endif
#define VJ_MLA_WANT_OLORA (VJ_MLA_PART == 0 || VJ_MLA_PART == 1)
#define VJ_MLA_WANT_OLORA_FP8 (VJ_MLA_PART == 0 || VJ_MLA_PART == 3)
#define VJ_MLA_WANT_OLORA_W4 (VJ_MLA_PART == 0 || VJ_MLA_PART == 4)
#define VJ_MLA_WANT_KVRING (VJ_MLA_PART == 0 || VJ_MLA_PART == 2)
#define VJ_MLA_WANT_MT(n) (VJ_MLA_WANT_OLORA && (VJ_MLA_ONLY_MT == 0 || VJ_MLA_ONLY_MT == (n)))
#define VJ_MLA_WANT_MT_FP8(n) (VJ_MLA_WANT_OLORA_FP8 && (VJ_MLA_ONLY_MT == 0 || VJ_MLA_ONLY_MT == (n)))

namespace vjdelta {

constexpr int kKC = 1024;  // K elements staged in LDS per pass (multiple of 32)

enum Fmt : uint32_t {
    kFmtBf16 = 0,       // bf16 container: D * 2 bytes / row (values already quantised, as the reference stores them)
    kFmtFp8E4m3 = 1,    // window ring row: D e4m3 bytes ++ D/32 e8m0 scale bytes
    kFmtFp4E2m1 = 2,    // compressed row:  D/2 bytes (2 x e2m1, low nibble = even element) ++ D/16 e4m3 scale bytes
};
constexpr uint32_t kFlagQuantAct = 1u;   // fp8-quantise the activation (reference: act_quant(o, 32, ue8m0))
constexpr uint32_t kFlagOutF32 = 2u;     // write fp32 instead of bf16

// ---- numeric helpers (identical on host emulation and device) ---------------------------------------------------
VJ_HD float bf2f(uint16_t h) { return __builtin_bit_cast(float, (uint32_t)h << 16); }
VJ_HD uint16_t f2bf(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
VJ_HD float absf(float x) { return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, x) & 0x7fffffffu); }
VJ_HD float pow2i(int e) { return __builtin_bit_cast(float, (uint32_t)(e + 127) << 23); }

// nearest e4m3fn value (RNE, input already clamped to +-448)
VJ_HD float e4m3_rne(float v) {
    const float a = absf(v);
    const uint32_t bits = __builtin_bit_cast(uint32_t, a);
    int e = (int)((bits >> 23) & 0xffu) - 127;
    int qe = e - 3;
    if (qe < -9) qe = -9;  // subnormal quantum 2^-9
    const float q = pow2i(qe);
    const float r = __builtin_rintf(a / q) * q;
    return v < 0.0f ? -r : r;
}
// one scale + the e4m3-rounded values of a 32 block. y[i] receives the dequantised value, code[i] the e4m3 byte.
VJ_HD uint8_t e4m3_code(float r) {  // r is an exact e4m3fn value
    const uint32_t s = r < 0.0f ? 0x80u : 0u;
    const float a = absf(r);
    if (a == 0.0f) return (uint8_t)s;
    const int e = (int)((__builtin_bit_cast(uint32_t, a) >> 23) & 0xffu) - 127;
    if (e < -6) return (uint8_t)(s | (uint32_t)__builtin_rintf(a * 512.0f));  // subnormal: m/8 * 2^-6
    const uint32_t m = (uint32_t)__builtin_rintf((a / pow2i(e) - 1.0f) * 8.0f);
    return (uint8_t)(s | ((uint32_t)(e + 7) << 3) | m);
}
VJ_HD float dec_e4m3(uint8_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    const float mag = e == 0 ? (float)m * (1.0f / 512.0f) : (1.0f + (float)m * 0.125f) * pow2i((int)e - 7);
    return (b & 0x80u) ? -mag : mag;
}
VJ_HD float dec_e8m0(uint8_t b) {
    return __builtin_bit_cast(float, b == 0 ? 0x00400000u : ((uint32_t)b << 23));
}
VJ_HD float dec_e2m1(uint32_t c) {  // 4 bit code: s e1 e0 m
    const uint32_t e = (c >> 1) & 3u, m = c & 1u;
    const float mag = e == 0 ? (float)m * 0.5f : (1.0f + 0.5f * (float)m) * pow2i((int)e - 1);
    return (c & 8u) ? -mag : mag;
}

// act_quant for one 32 block: x[32] (floats) -> scale byte (e8m0) and dequantised values written back to x.
// codes (optional) receives the e4m3 bytes. Matches kernel.py act_quant_kernel(round_scale=True).
VJ_HD uint8_t quant_block32(float* x, uint8_t* codes) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = absf(x[i]) > amax ? absf(x[i]) : amax;
    amax = amax > 1e-4f ? amax : 1e-4f;
    const float sc = amax * (1.0f / 448.0f);
    const uint32_t b = __builtin_bit_cast(uint32_t, sc);
    const int ce = (int)((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0 ? 1 : 0);  // ceil(log2 sc)
    const float s = pow2i(ce);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        float t = x[i] / s;
        t = t > 448.0f ? 448.0f : (t < -448.0f ? -448.0f : t);
        const float r = e4m3_rne(t);
        if (codes) codes[i] = e4m3_code(r);
        x[i] = r * s;
    }
    return (uint8_t)(ce + 127);
}

#if VJ_MLA_WANT_OLORA
// ============================================================================================================
// 1. grouped output projection: out[t, g*R + r] = sum_k act(o[t, g*dg + k]) * wo_a[g*R + r, k]
//    wo_a is block diagonal over groups (reference: einsum('bsgd,grd->bsgr')). On a TP rank `groups` is the
//    number of groups that rank owns and `o` / `wo_a` / `out` hold only those groups, so an uneven split
//    (8 groups over 3 ranks = 3/3/2) needs no special casing.
//    grid = (ceil(R/4), groups, ceil(m/MT)), block = 256 (4 waves, one weight row per wave, MT tokens per row).
// ============================================================================================================
template <int MT>
__global__ __launch_bounds__(256) void olora_wo_a_kernel(const uint16_t* __restrict__ o, const uint16_t* __restrict__ wo_a,
                                                         void* __restrict__ out, uint32_t m, uint32_t R, uint32_t dg,
                                                         uint32_t o_stride, uint32_t out_stride, uint32_t flags) {
    __shared__ __attribute__((aligned(16))) uint16_t xs[MT * kKC];
    const uint32_t tid = threadIdx.x, wave = tid >> 6, lane = tid & 63u;
    const uint32_t g = blockIdx.y, t0 = blockIdx.z * MT;
    const uint32_t row = blockIdx.x * 4u + wave;
    const bool row_ok = row < R;
    const uint16_t* __restrict__ wrow = wo_a + ((size_t)g * R + (row_ok ? row : 0u)) * dg;
    float acc[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = 0.0f;

    for (uint32_t k0 = 0; k0 < dg; k0 += kKC) {
        const uint32_t kc = (dg - k0) < (uint32_t)kKC ? (dg - k0) : (uint32_t)kKC;
        const uint32_t nblk = kc >> 5;
        for (uint32_t b = tid; b < MT * nblk; b += 256u) {  // one 32-block per thread: quantise, stage in LDS
            const uint32_t tt = b / nblk, blk = b - tt * nblk, tok = t0 + tt;
            float v[32];
            if (tok < m) {
                const uint4* src = reinterpret_cast<const uint4*>(o + (size_t)tok * o_stride + (size_t)g * dg + k0 + blk * 32u);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 w = src[q];
                    v[q * 8 + 0] = bf2f((uint16_t)(w.x & 0xffffu)); v[q * 8 + 1] = bf2f((uint16_t)(w.x >> 16));
                    v[q * 8 + 2] = bf2f((uint16_t)(w.y & 0xffffu)); v[q * 8 + 3] = bf2f((uint16_t)(w.y >> 16));
                    v[q * 8 + 4] = bf2f((uint16_t)(w.z & 0xffffu)); v[q * 8 + 5] = bf2f((uint16_t)(w.z >> 16));
                    v[q * 8 + 6] = bf2f((uint16_t)(w.w & 0xffffu)); v[q * 8 + 7] = bf2f((uint16_t)(w.w >> 16));
                }
                if (flags & kFlagQuantAct) quant_block32(v, nullptr);
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) v[i] = 0.0f;
            }
            uint16_t* dst = xs + tt * kKC + blk * 32u;
#pragma unroll
            for (int i = 0; i < 32; ++i) dst[i] = f2bf(v[i]);
        }
        __syncthreads();
        for (uint32_t e0 = lane * 8u; e0 < kc; e0 += 512u) {
            const uint4 w = *reinterpret_cast<const uint4*>(wrow + k0 + e0);
            float wf[8];
            wf[0] = bf2f((uint16_t)(w.x & 0xffffu)); wf[1] = bf2f((uint16_t)(w.x >> 16));
            wf[2] = bf2f((uint16_t)(w.y & 0xffffu)); wf[3] = bf2f((uint16_t)(w.y >> 16));
            wf[4] = bf2f((uint16_t)(w.z & 0xffffu)); wf[5] = bf2f((uint16_t)(w.z >> 16));
            wf[6] = bf2f((uint16_t)(w.w & 0xffffu)); wf[7] = bf2f((uint16_t)(w.w >> 16));
#pragma unroll
            for (int tt = 0; tt < MT; ++tt) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xs + tt * kKC + e0);
                float a = acc[tt];
                a += wf[0] * bf2f((uint16_t)(xv.x & 0xffffu)); a += wf[1] * bf2f((uint16_t)(xv.x >> 16));
                a += wf[2] * bf2f((uint16_t)(xv.y & 0xffffu)); a += wf[3] * bf2f((uint16_t)(xv.y >> 16));
                a += wf[4] * bf2f((uint16_t)(xv.z & 0xffffu)); a += wf[5] * bf2f((uint16_t)(xv.z >> 16));
                a += wf[6] * bf2f((uint16_t)(xv.w & 0xffffu)); a += wf[7] * bf2f((uint16_t)(xv.w >> 16));
                acc[tt] = a;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int tt = 0; tt < MT; ++tt) {
        float a = acc[tt];
#pragma unroll
        for (int mask = 32; mask >= 1; mask >>= 1) a += __shfl_xor(a, mask, 64);
        const uint32_t tok = t0 + tt;
        if (lane == 0 && row_ok && tok < m) {
            const size_t oi = (size_t)tok * out_stride + (size_t)g * R + row;
            if (flags & kFlagOutF32) reinterpret_cast<float*>(out)[oi] = a;
            else reinterpret_cast<uint16_t*>(out)[oi] = f2bf(a);
        }
    }
}

#endif  // VJ_MLA_WANT_OLORA
#if VJ_MLA_WANT_OLORA_FP8
// ============================================================================================================
// 1b. the same grouped projection with the weight kept NATIVE in VRAM (no bf16 expansion; half the HBM2 bytes):
//     wo_a image = E4M3 codes [groups * R][dg] (1 B each) ++ UE8M0 scale grid [ceil(groups * R / 32)][dg / 32] (1 B each,
//     32 x 32 blocks). The grid starts right after the codes: wo_a + groups * R * dg, groups = gridDim.y (the rank holds
//     every group), so the kernarg block is byte-identical to olora_wo_a_kernel.
//     Decode in register: value = e4m3(code) * 2^(e8m0 - 127). Every product is exact in fp32 and the bf16 image of the
//     same weight is exact too (3 mantissa bits), so the result equals olora_wo_a_kernel on the dequantised image bit for bit.
// ============================================================================================================
VJ_HD float dec_e4m3_fast(uint32_t b) {  // branch-free E4M3FN decode of the low 8 bits of b (no NaN handling: 0x7f / 0xff are never stored)
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    const float nrm = __builtin_bit_cast(float, ((e + 120u) << 23) | (m << 20));  // (1 + m/8) * 2^(e-7)
    const float sub = (float)m * (1.0f / 512.0f);                                 // m/8 * 2^-6
    const float mag = e == 0u ? sub : nrm;
    return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, mag) | ((b & 0x80u) << 24));
}
// Compact MT=1 decode: bits 0..6 shifted by 20 are already (m << 20) | (e << 23); adding 120 << 23 completes
// the fp32 exponent. The e == 0 path is 2*nrm - 2^-6 = m * 2^-9 (one FMA), saving two ops per code.
VJ_HD float dec_e4m3_fast_v2(uint32_t b) {
    const uint32_t magbits = b & 0x7fu;
    const float nrm = __builtin_bit_cast(float, (magbits << 20) + 0x3c000000u);
    const float sub = nrm * 2.0f - 0.015625f;
    const float mag = magbits < 8u ? sub : nrm;
    return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, mag) | ((b & 0x80u) << 24));
}

// E4M3 rounding without the two IEEE divisions: quant_block32's (t / s) and (a / q) both divide by an exact power
// of two, so multiplying by the reciprocal power of two is bit-identical and compiles to one v_mul instead of a
// 12-instruction v_div_scale sequence.
VJ_HD float e4m3_rne_pow2(float v) {
    const float a = absf(v);
    const uint32_t bits = __builtin_bit_cast(uint32_t, a);
    int e = (int)((bits >> 23) & 0xffu) - 127;
    int qe = e - 3;
    if (qe < -9) qe = -9;  // subnormal quantum 2^-9
    const float r = __builtin_rintf(a * pow2i(-qe)) * pow2i(qe);
    return v < 0.0f ? -r : r;
}

VJ_HD uint16_t quant_act_bf16(float v, float s, float inv_s) {
    float t = v * inv_s;
    t = t > 448.0f ? 448.0f : (t < -448.0f ? -448.0f : t);
    // The rounded E4M3 value has 4 significant bits and s is a power of two, so the product is exact in
    // bf16 (its low 20 fp32 mantissa bits are zero): the bf16 image is simply the high half, no RNE needed.
    return (uint16_t)(__builtin_bit_cast(uint32_t, e4m3_rne_pow2(t) * s) >> 16);
}

// One dword of the weight (4 E4M3 codes) dotted against 4 staged bf16 activations in ascending element order.
VJ_HD float fp8_dot4(float a, uint32_t word, uint2 x, float sc) {
    a += (dec_e4m3_fast_v2(word) * sc) * bf2f((uint16_t)(x.x & 0xffffu));
    a += (dec_e4m3_fast_v2(word >> 8) * sc) * bf2f((uint16_t)(x.x >> 16));
    a += (dec_e4m3_fast_v2(word >> 16) * sc) * bf2f((uint16_t)(x.y & 0xffffu));
    a += (dec_e4m3_fast_v2(word >> 24) * sc) * bf2f((uint16_t)(x.y >> 16));
    return a;
}

#ifdef VJ_CPU_EMU
typedef const uint8_t* vj_fp8_src_t;
static inline vj_fp8_src_t vj_fp8_make_src(const uint8_t* p) { return p; }
static inline uint4 vj_fp8_load_b128(vj_fp8_src_t r, uint32_t off) { return *reinterpret_cast<const uint4*>(r + off); }
static inline uint32_t vj_fp8_load_b8(vj_fp8_src_t r, uint32_t off) { return r[off]; }
#else
typedef __amdgpu_buffer_rsrc_t vj_fp8_src_t;
__device__ __forceinline__ vj_fp8_src_t vj_fp8_make_src(const uint8_t* p) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)reinterpret_cast<uintptr_t>(p));
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t)(reinterpret_cast<uint64_t>(p) >> 32));
    const uint64_t u = ((uint64_t)hi << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF, 0x00027000);
}
// 128-bit streaming (glc+slc) MUBUF load; LLVM tracks its vmcnt slot, no manual wait is needed.
__device__ __forceinline__ uint4 vj_fp8_load_b128(vj_fp8_src_t r, uint32_t off) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 3u));
}
// UE8M0 scale is reused by every row of a 32-row block: keep it cacheable (glc/slc clear), one byte per lane.
__device__ __forceinline__ uint32_t vj_fp8_load_b8(vj_fp8_src_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b8(r, off, 0u, 0u);
}
#endif

template <int MT>
__global__ __launch_bounds__(256) void olora_wo_a_fp8_kernel(const uint16_t* __restrict__ o, const uint8_t* __restrict__ wo_a,
                                                             void* __restrict__ out, uint32_t m, uint32_t R, uint32_t dg,
                                                             uint32_t o_stride, uint32_t out_stride, uint32_t flags) {
  if constexpr (MT == 1) {
    // Decode path: 4 waves/WG x 4 rows/wave = 16 weight rows share ONE activation quantisation per K tile.
    // The old 4-row WG re-quantised the same activation 256x per group and spent two IEEE divisions per element,
    // which was the 90 GB/s bottleneck. Activation is staged in a conflict-free SoA layout [4][64] uint2: lane l
    // reads xs2[j*64+l] (consecutive 8 B across lanes, all 32 LDS banks used uniformly), matching the 16 codes
    // of its raw_buffer_load_b128 weight chunk one dword at a time.
    __shared__ __attribute__((aligned(16))) uint2 xs2[4 * 64];
    const uint32_t tid = threadIdx.x, lane = tid & 63u;
#ifdef VJ_CPU_EMU
    const uint32_t wave = tid >> 6;
#else
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
#endif
    const uint32_t g = blockIdx.y, tok = blockIdx.z;
    const bool tok_ok = tok < m;
    const uint32_t block_row = blockIdx.x * 16u;
    const uint32_t sc_cols = dg >> 5;
    const uint32_t qb = tid >> 3, sub = tid & 7u;
    const vj_fp8_src_t srd_w = vj_fp8_make_src(wo_a);
    const vj_fp8_src_t srd_s = vj_fp8_make_src(wo_a + (size_t)gridDim.y * R * dg);
    float acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = 0.0f;

    for (uint32_t k0 = 0; k0 < dg; k0 += kKC) {
        const uint32_t kc = (dg - k0) < (uint32_t)kKC ? (dg - k0) : (uint32_t)kKC;
        const uint32_t nblk = kc >> 5;
        const bool valid = qb < nblk;
        uint2 raw = {0u, 0u};
        if (tok_ok && valid)
            raw = *reinterpret_cast<const uint2*>(o + (size_t)tok * o_stride + (size_t)g * dg + k0 + qb * 32u + sub * 4u);
        uint2 outv = raw;
        if (flags & kFlagQuantAct) {
            const float v0 = bf2f((uint16_t)(raw.x & 0xffffu));
            const float v1 = bf2f((uint16_t)(raw.x >> 16));
            const float v2 = bf2f((uint16_t)(raw.y & 0xffffu));
            const float v3 = bf2f((uint16_t)(raw.y >> 16));
            float amax = 0.0f;
            const float a0 = absf(v0), a1 = absf(v1), a2 = absf(v2), a3 = absf(v3);
            amax = a0 > amax ? a0 : amax;
            amax = a1 > amax ? a1 : amax;
            amax = a2 > amax ? a2 : amax;
            amax = a3 > amax ? a3 : amax;
            // 8 threads own one 32-element block; masks 1/2/4 stay inside the 8-lane subgroup.
            const float m1 = __shfl_xor(amax, 1, 64); amax = m1 > amax ? m1 : amax;
            const float m2 = __shfl_xor(amax, 2, 64); amax = m2 > amax ? m2 : amax;
            const float m4 = __shfl_xor(amax, 4, 64); amax = m4 > amax ? m4 : amax;
            amax = amax > 1e-4f ? amax : 1e-4f;
            const float sc0 = amax * (1.0f / 448.0f);
            const uint32_t sb = __builtin_bit_cast(uint32_t, sc0);
            const int ce = (int)((sb >> 23) & 0xffu) - 127 + ((sb & 0x7fffffu) != 0 ? 1 : 0);  // ceil(log2 sc)
            const float s = pow2i(ce), inv_s = pow2i(-ce);
            const uint16_t b0 = quant_act_bf16(v0, s, inv_s), b1 = quant_act_bf16(v1, s, inv_s);
            const uint16_t b2 = quant_act_bf16(v2, s, inv_s), b3 = quant_act_bf16(v3, s, inv_s);
            outv.x = (uint32_t)b0 | ((uint32_t)b1 << 16);
            outv.y = (uint32_t)b2 | ((uint32_t)b3 << 16);
        }
        xs2[(sub & 3u) * 64u + (2u * qb + (sub >> 2))] = outv;
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const uint32_t row = block_row + (uint32_t)rr * 4u + wave;
            const uint32_t grow = g * R + (row < R ? row : 0u);
            const uint32_t wbase = (uint32_t)((uint64_t)grow * dg);
            const uint32_t sbase = (grow >> 5) * sc_cols;
            const uint32_t e0 = lane * 16u;
            float a = acc[rr];
            if (e0 < kc) {
                const uint32_t sb = vj_fp8_load_b8(srd_s, sbase + ((k0 + e0) >> 5));
                const uint4 wv = vj_fp8_load_b128(srd_w, wbase + k0 + e0);
                const float sc = dec_e8m0((uint8_t)sb);
                a = fp8_dot4(a, wv.x, xs2[lane], sc);
                a = fp8_dot4(a, wv.y, xs2[64u + lane], sc);
                a = fp8_dot4(a, wv.z, xs2[128u + lane], sc);
                a = fp8_dot4(a, wv.w, xs2[192u + lane], sc);
            }
            acc[rr] = a;
        }
        __syncthreads();
    }
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        float a = acc[rr];
#pragma unroll
        for (int mask = 32; mask >= 1; mask >>= 1) a += __shfl_xor(a, mask, 64);
        const uint32_t row = block_row + (uint32_t)rr * 4u + wave;
        if (lane == 0u && row < R && tok_ok) {
            const size_t oi = (size_t)tok * out_stride + (size_t)g * R + row;
            if (flags & kFlagOutF32) reinterpret_cast<float*>(out)[oi] = a;
            else reinterpret_cast<uint16_t*>(out)[oi] = f2bf(a);
        }
    }
  } else {
    __shared__ __attribute__((aligned(16))) uint16_t xs[MT * kKC];
    const uint32_t tid = threadIdx.x, lane = tid & 63u;
#ifdef VJ_CPU_EMU
    const uint32_t wave = tid >> 6;
#else
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);  // wave-uniform: row / weight / scale pointers live in SGPRs
#endif
    const uint32_t g = blockIdx.y, t0 = blockIdx.z * MT;
    const uint32_t row = blockIdx.x * 4u + wave;
    const bool row_ok = row < R;
    const size_t grow = (size_t)g * R + (row_ok ? row : 0u);
    const uint8_t* __restrict__ wrow = wo_a + grow * dg;
    const uint32_t sc_cols = dg >> 5;
    const uint8_t* __restrict__ srow = wo_a + (size_t)gridDim.y * R * dg + (grow >> 5) * sc_cols;
    float acc[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = 0.0f;

    for (uint32_t k0 = 0; k0 < dg; k0 += kKC) {
        const uint32_t kc = (dg - k0) < (uint32_t)kKC ? (dg - k0) : (uint32_t)kKC;
        const uint32_t nblk = kc >> 5;
        for (uint32_t b = tid; b < MT * nblk; b += 256u) {  // one 32-block per thread: quantise, stage in LDS
            const uint32_t tt = b / nblk, blk = b - tt * nblk, tok = t0 + tt;
            // Two passes over the 16 packed bf16 words of the block (16 live VGPRs instead of 32 floats): pass 1 = amax -> e8m0
            // scale, pass 2 = per-element quantise (same expression sequence as quant_block32, bit for bit) -> bf16 LDS.
            uint32_t pw[16];
            if (tok < m) {
                const uint4* src = reinterpret_cast<const uint4*>(o + (size_t)tok * o_stride + (size_t)g * dg + k0 + blk * 32u);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 w = src[q];
                    pw[q * 4 + 0] = w.x; pw[q * 4 + 1] = w.y; pw[q * 4 + 2] = w.z; pw[q * 4 + 3] = w.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) pw[i] = 0u;
            }
            uint16_t* dst = xs + tt * kKC + blk * 32u;
            if (flags & kFlagQuantAct) {
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float lo = absf(bf2f((uint16_t)(pw[i] & 0xffffu))), hi = absf(bf2f((uint16_t)(pw[i] >> 16)));
                    amax = lo > amax ? lo : amax;
                    amax = hi > amax ? hi : amax;
                }
                amax = amax > 1e-4f ? amax : 1e-4f;
                const float sc0 = amax * (1.0f / 448.0f);
                const uint32_t sb = __builtin_bit_cast(uint32_t, sc0);
                const int ce = (int)((sb >> 23) & 0xffu) - 127 + ((sb & 0x7fffffu) != 0 ? 1 : 0);  // ceil(log2 sc)
                const float s = pow2i(ce);
#pragma unroll 4
                for (int j = 0; j < 32; ++j) {
                    float t = bf2f((uint16_t)((j & 1) ? (pw[j >> 1] >> 16) : (pw[j >> 1] & 0xffffu))) / s;
                    t = t > 448.0f ? 448.0f : (t < -448.0f ? -448.0f : t);
                    dst[j] = f2bf(e4m3_rne(t) * s);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) dst[j] = (uint16_t)((j & 1) ? (pw[j >> 1] >> 16) : (pw[j >> 1] & 0xffffu));
            }
        }
        __syncthreads();
        for (uint32_t e0 = lane * 8u; e0 < kc; e0 += 512u) {
            const uint2 w = *reinterpret_cast<const uint2*>(wrow + k0 + e0);  // 8 codes (dg % 8 == 0, 8 B aligned)
            const float sc = dec_e8m0(srow[(k0 + e0) >> 5]);                  // the 8 codes share one 32-column block
            // two halves of 4 weights keep the live set under 64 VGPRs at MT = 8; the per-token accumulation order
            // (elements 0..7 in sequence) is the same as olora_wo_a_kernel
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t wh = h ? w.y : w.x;
                float wf[4];
                wf[0] = dec_e4m3_fast(wh) * sc;       wf[1] = dec_e4m3_fast(wh >> 8) * sc;
                wf[2] = dec_e4m3_fast(wh >> 16) * sc; wf[3] = dec_e4m3_fast(wh >> 24) * sc;
#pragma unroll
                for (int tt = 0; tt < MT; ++tt) {
                    const uint2 xv = *reinterpret_cast<const uint2*>(xs + tt * kKC + e0 + 4 * h);
                    float a = acc[tt];
                    a += wf[0] * bf2f((uint16_t)(xv.x & 0xffffu)); a += wf[1] * bf2f((uint16_t)(xv.x >> 16));
                    a += wf[2] * bf2f((uint16_t)(xv.y & 0xffffu)); a += wf[3] * bf2f((uint16_t)(xv.y >> 16));
                    acc[tt] = a;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int tt = 0; tt < MT; ++tt) {
        float a = acc[tt];
#pragma unroll
        for (int mask = 32; mask >= 1; mask >>= 1) a += __shfl_xor(a, mask, 64);
        const uint32_t tok = t0 + tt;
        if (lane == 0 && row_ok && tok < m) {
            const size_t oi = (size_t)tok * out_stride + (size_t)g * R + row;
            if (flags & kFlagOutF32) reinterpret_cast<float*>(out)[oi] = a;
            else reinterpret_cast<uint16_t*>(out)[oi] = f2bf(a);
        }
    }
  }
}

// VJ_DS41_WOA_37V=1 (default 0): MT = 1 decode with the 37 VGPR persistent-row 240-WG kernel (30 x 8 WGs at groups=8
// on DS41, keeping the 48 B kernarg ABI and gridDim.y = groups). The existing 39 VGPR 16-rows/WG kernel above stays the
// default so the two can be A/B-ed on silicon with the same object.
#if VJ_MLA_WANT_MT_FP8(1)
constexpr uint32_t kOloChunk = 1024u;
constexpr uint32_t kOloMaxChunks = 4u;
constexpr uint32_t kOloStageElems = kOloChunk * kOloMaxChunks;  // 4096 bf16 = whole DS41 group slice
constexpr uint32_t kOloRegionBytes = kOloMaxChunks * 1024u;      // 4096 B per low/high region (8192 B total)

#if defined(VJ_CPU_EMU)
#define OLO_HD inline
#else
#define OLO_HD __device__ __forceinline__
#endif

OLO_HD uint32_t olo_gray(uint32_t lane) { return lane ^ (lane >> 1); }
// Bit-identical wave64 xor reduction: only the cross-half step needs __shfl_xor; the five in-wave steps use
// ds_swizzle (which avoids the precomputed 6-address VGPR vector clang's shuffles otherwise keep live).
#ifdef VJ_CPU_EMU
OLO_HD float olo_wsum64(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    return v + __shfl_xor(v, 1, 64);
}
#else
OLO_HD float olo_wsum64(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F));
    return v + __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F));
}
#endif
#if defined(VJ_CPU_EMU)
using OloSrd = const void*;
OLO_HD OloSrd olo_make_srd(const void* p) { return p; }
OLO_HD uint4 olo_ld_b128(OloSrd r, uint32_t off) {
    uint4 v;
    __builtin_memcpy(&v, reinterpret_cast<const uint8_t*>(r) + off, sizeof(v));
    return v;
}
OLO_HD uint32_t olo_ld_b8(OloSrd r, uint32_t off) { return reinterpret_cast<const uint8_t*>(r)[off]; }
#else
using OloSrd = __amdgpu_buffer_rsrc_t;
OLO_HD OloSrd olo_make_srd(const void* p) {
    const uint64_t va = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF, 0x00027000u);
}
OLO_HD uint4 olo_ld_b128(OloSrd r, uint32_t off) {  // streaming weight codes: glc|slc (aux 3)
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 3u));
}
OLO_HD uint32_t olo_ld_b8(OloSrd r, uint32_t off) {  // scale grid is shared 32 ways per block row: cache it (aux 0)
    return __builtin_amdgcn_raw_buffer_load_b8(r, off, 0u, 0u);
}
#endif

// Stage one K chunk [k0, k0 + kc) of group g's (token 0) activation into the swizzled bf16 LDS layout.
// 16B piece address = region(half) * 4096 + chunk * 1024 + gray(lane-slot) * 16; the two bf16 of word i go to
// offset (i & 3) * 4 inside that piece. Compact runtime loops keep this helper at ~20 VGPRs and small code.
OLO_HD uint16_t olo_quant_one(uint16_t h, float s) {
    float t = bf2f(h) / s;
    t = t > 448.0f ? 448.0f : (t < -448.0f ? -448.0f : t);
    return f2bf(e4m3_rne(t) * s);
}
OLO_HD void olo_stage_chunk(uint8_t* __restrict__ s_act, const uint16_t* __restrict__ o, uint32_t g, uint32_t k0,
                            uint32_t kc, uint32_t dg, uint32_t flags, uint32_t tid) {
    const uint32_t nblk = kc >> 5;
    const uint16_t* src_row = o + (size_t)g * dg + k0;
    for (uint32_t b = tid; b < nblk; b += 256u) {  // one 32-element block per thread
        const uint32_t* wsrc = reinterpret_cast<const uint32_t*>(src_row + b * 32u);
        const uint32_t chunk = b >> 5, bb = b & 31u;
        const uint32_t g_l0 = olo_gray(bb * 2u) * 16u, g_l1 = olo_gray(bb * 2u + 1u) * 16u;
        const uint32_t chunk_off = chunk * 1024u;
        float s = 1.0f;
        if (flags & kFlagQuantAct) {
            float amax = 0.0f;
#pragma unroll 1
            for (int i = 0; i < 16; ++i) {
                const uint32_t w = wsrc[i];
                const float lo = absf(bf2f((uint16_t)(w & 0xffffu))), hi = absf(bf2f((uint16_t)(w >> 16)));
                amax = lo > amax ? lo : amax;
                amax = hi > amax ? hi : amax;
            }
            amax = amax > 1e-4f ? amax : 1e-4f;
            const float sc0 = amax * (1.0f / 448.0f);
            const uint32_t sb = __builtin_bit_cast(uint32_t, sc0);
            const int ce = (int)((sb >> 23) & 0xffu) - 127 + ((sb & 0x7fffffu) != 0 ? 1 : 0);
            s = pow2i(ce);
        }
#pragma unroll 1
        for (int i = 0; i < 16; ++i) {
            uint32_t w = wsrc[i];
            if (flags & kFlagQuantAct) {
                const uint16_t lo = olo_quant_one((uint16_t)(w & 0xffffu), s);
                const uint16_t hi = olo_quant_one((uint16_t)(w >> 16), s);
                w = (uint32_t)lo | ((uint32_t)hi << 16);
            }
            const uint32_t off = chunk_off + (((i >> 2) & 1) ? kOloRegionBytes : 0u) + ((i < 8) ? g_l0 : g_l1) +
                                 (uint32_t)(i & 3) * 4u;
            *reinterpret_cast<uint32_t*>(s_act + off) = w;
        }
    }
}

// Folded E4M3 * UE8M0 decode for 10 <= e8m0 <= 246 (bitwise equal to dec_e4m3_fast(code) * dec_e8m0(e8m0)):
// `sadd` = (e8m0 - 7) << 23 adds the UE8M0 exponent to the E4M3 exponent field in integer bits. Subnormal
// codes (E4M3 e == 0) are (float)m * 2^(e8m0-136): the normalized float bits of m receive the same exponent
// offset (sadd - 129 << 23), so no second float scale register is needed.
OLO_HD float olo_dec_e4m3_ue8m0(uint32_t c, uint32_t sadd) {
    const uint32_t sign = (c & 0x80u) << 24;
    const uint32_t nrm = sign | (((c & 0x7fu) << 20) + sadd);
    const uint32_t m = c & 7u;
    const uint32_t mfb = __builtin_bit_cast(uint32_t, (float)m);
    const uint32_t sub = m ? (mfb + (sadd - 0x40800000u)) : 0u;
    return __builtin_bit_cast(float, (c & 0x78u) ? nrm : (sub | sign));
}
OLO_HD float olo_acc4_fast(uint32_t w, uint32_t xa, uint32_t xb, uint32_t sadd, float acc) {
    acc += olo_dec_e4m3_ue8m0(w, sadd) * __builtin_bit_cast(float, xa << 16);
    acc += olo_dec_e4m3_ue8m0(w >> 8, sadd) * __builtin_bit_cast(float, xa & 0xffff0000u);
    acc += olo_dec_e4m3_ue8m0(w >> 16, sadd) * __builtin_bit_cast(float, xb << 16);
    acc += olo_dec_e4m3_ue8m0(w >> 24, sadd) * __builtin_bit_cast(float, xb & 0xffff0000u);
    return acc;
}
OLO_HD float olo_acc4_slow(uint32_t w, uint32_t xa, uint32_t xb, float sc, float acc) {
    acc += (dec_e4m3_fast(w) * sc) * __builtin_bit_cast(float, xa << 16);
    acc += (dec_e4m3_fast(w >> 8) * sc) * __builtin_bit_cast(float, xa & 0xffff0000u);
    acc += (dec_e4m3_fast(w >> 16) * sc) * __builtin_bit_cast(float, xb << 16);
    acc += (dec_e4m3_fast(w >> 24) * sc) * __builtin_bit_cast(float, xb & 0xffff0000u);
    return acc;
}

OLO_HD float olo_dot_chunk(OloSrd rcode, OloSrd rscale, uint32_t roff, uint32_t srow, const uint8_t* __restrict__ s_act,
                           uint32_t k0, uint32_t kc, uint32_t lane, float acc) {
    const uint32_t lane16 = lane << 4;
    for (uint32_t co = 0; co < kc; co += kOloChunk) {
        if (lane16 < kc - co) {  // kc is a multiple of 32: a valid 16-column lane slot is complete
            const uint32_t col = k0 + co;
            const uint4 w = olo_ld_b128(rcode, roff + col + lane16);
            const uint32_t sbyte = olo_ld_b8(rscale, srow + (col >> 5) + (lane >> 1)) & 0xffu;
            const uint32_t aoff = (co >> 10) * 1024u + olo_gray(lane) * 16u;
            if (sbyte >= 10u && sbyte <= 246u) {
                const uint32_t sadd = (sbyte - 7u) << 23;
#pragma unroll 1
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(s_act + aoff + h * kOloRegionBytes);
#pragma unroll 1
                    for (uint32_t q = 0; q < 2u; ++q) {
                        const uint32_t ww = h ? (q ? w.w : w.z) : (q ? w.y : w.x);
                        const uint32_t xa = q ? xv.z : xv.x;
                        const uint32_t xb = q ? xv.w : xv.y;
                        acc = olo_acc4_fast(ww, xa, xb, sadd, acc);
                    }
                }
            } else {
                const float sc = dec_e8m0((uint8_t)sbyte);
#pragma unroll 1
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(s_act + aoff + h * kOloRegionBytes);
#pragma unroll 1
                    for (uint32_t q = 0; q < 2u; ++q) {
                        const uint32_t ww = h ? (q ? w.w : w.z) : (q ? w.y : w.x);
                        const uint32_t xa = q ? xv.z : xv.x;
                        const uint32_t xb = q ? xv.w : xv.y;
                        acc = olo_acc4_slow(ww, xa, xb, sc, acc);
                    }
                }
            }
        }
    }
    return acc;
}


__global__ __launch_bounds__(256) void olora_wo_a_fp8_37v_kernel(const uint16_t* __restrict__ o, const uint8_t* __restrict__ wo_a,
                                                                  void* __restrict__ out, uint32_t m, uint32_t R, uint32_t dg,
                                                                  uint32_t o_stride, uint32_t out_stride, uint32_t flags) {
        __shared__ __attribute__((aligned(16))) uint8_t s_act[2u * kOloRegionBytes];
        const uint32_t tid = threadIdx.x, lane = tid & 63u;
#ifdef VJ_CPU_EMU
        const uint32_t wave = tid >> 6;
#else
        const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
#endif
        const uint32_t g = blockIdx.y;
        const uint32_t nw = gridDim.x;
        const uint32_t slots = nw * 4u;
        if (blockIdx.x * 4u >= R) return;  // this work-group has no row at all (block-uniform)
        const bool staged_all = dg <= kOloStageElems;
        if (staged_all) {
            olo_stage_chunk(s_act, o, g, 0u, dg, dg, flags, tid);
            __syncthreads();
        }
        const uint32_t sc_cols = dg >> 5;
        const OloSrd rcode = olo_make_srd(wo_a);
        const OloSrd rscale = olo_make_srd(wo_a + (size_t)gridDim.y * R * dg);
        const uint32_t slot = blockIdx.x * 4u + wave;
        const uint32_t iters = (R + slots - 1u) / slots;
        for (uint32_t it = 0; it < iters; ++it) {
            const uint32_t row = slot + it * slots;
            const bool row_ok = row < R;
            float acc = 0.0f;
            if (staged_all) {
                if (row_ok) {
                    const uint32_t grow = g * R + row;
                    acc = olo_dot_chunk(rcode, rscale, grow * dg, (grow >> 5) * sc_cols, s_act, 0u, dg, lane, acc);
                }
            } else {
                for (uint32_t k0 = 0; k0 < dg; k0 += kOloStageElems) {
                    const uint32_t kc = (dg - k0) < kOloStageElems ? (dg - k0) : kOloStageElems;
                    olo_stage_chunk(s_act, o, g, k0, kc, dg, flags, tid);
                    __syncthreads();
                    if (row_ok) {
                        const uint32_t grow = g * R + row;
                        acc = olo_dot_chunk(rcode, rscale, grow * dg, (grow >> 5) * sc_cols, s_act, k0, kc, lane, acc);
                    }
                    __syncthreads();
                }
            }
            const float a = olo_wsum64(acc);
            if (row_ok && lane == 0u) {
                const size_t oi = (size_t)g * R + row;
                if (flags & kFlagOutF32) reinterpret_cast<float*>(out)[oi] = a;
                else reinterpret_cast<uint16_t*>(out)[oi] = f2bf(a);
            }
        }
        return;
}

#endif  // VJ_MLA_WANT_MT_FP8(1)

#endif  // VJ_MLA_WANT_OLORA_FP8

#if VJ_MLA_WANT_OLORA_W4 || VJ_MLA_PART == 5 || VJ_MLA_PART == 6 || VJ_MLA_PART == 7
// ============================================================================================================
// 1c. grouped output projection with the weight stored natively as VJ_Q4_DOT8 (VJ_DS41_WOA_W4=1):
//     plane 0: signed nibble words [groups * R][dg / 8] uint32 (element e = nibble e&7 of word e>>3, range [-7,7])
//     plane 1: FP16 block scale [groups * R][dg / 32] at wo_a + gridDim.y * R * (dg / 2) bytes.
//     The FP8+E8M0 checkpoint weight is transcoded at upload time; default 0 keeps olora_wo_a_fp8_kernel untouched.
//     One 256-thread WG owns 16 rows (4 waves x 4 rows) sharing one Q8 activation tile staged in LDS. Each lane
//     reads one 16-byte nibble block (32 weights) with raw_buffer_load_b128 and runs the XOR-8 v_dot4_i32_i8
//     nibble dot against 8 pre-permuted activation dwords, then one fp32 fmaf per 32-column block.
// ============================================================================================================
VJ_HD float w4_f16_to_f32(uint16_t h) {
#ifdef VJ_CPU_EMU
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    if (exp == 0u) {
        if (frac == 0u) return __builtin_bit_cast(float, sign);
        const uint32_t sh = (uint32_t)__builtin_clz(frac) - 10u;
        exp = 113u - sh;
        frac = (frac << sh) & 0x3ffu;
    } else if (exp == 31u) {
        return __builtin_bit_cast(float, sign | 0x7f800000u | (frac << 13));
    } else {
        exp += 112u;
    }
    return __builtin_bit_cast(float, sign | (exp << 23) | (frac << 13));
#else
    return __half2float(__ushort_as_half(h));
#endif
}
VJ_HD int32_t w4_dot4(uint32_t a, uint32_t b, int32_t c) {
#ifdef VJ_CPU_EMU
    int32_t acc = c;
    for (int i = 0; i < 4; ++i)
        acc += (int32_t)(int8_t)((a >> (8 * i)) & 0xffu) * (int32_t)(int8_t)((b >> (8 * i)) & 0xffu);
    return acc;
#else
    return __builtin_amdgcn_sdot4((int32_t)a, (int32_t)b, c, false);
#endif
}
VJ_HD int32_t w4_dot_word(uint32_t w, uint32_t x0, uint32_t x1, int32_t d) {
    const uint32_t m = 0x0f0f0f0fu;
    const uint32_t u = w ^ 0x88888888u;
    d = w4_dot4(u & m, x0, d);
    return w4_dot4((u >> 4) & m, x1, d);
}
template <int M>
VJ_HD float w4_xor_f(float v) {
#ifdef VJ_CPU_EMU
    return __shfl_xor(v, M, 64);
#else
    if constexpr (M == 1) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F));
    else if constexpr (M == 2) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F));
    else if constexpr (M == 4) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    else if constexpr (M == 8) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
    else if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    else return __shfl_xor(v, M, 64);
#endif
}
template <int M>
VJ_HD int32_t w4_xor_i(int32_t v) {
    return __builtin_bit_cast(int32_t, w4_xor_f<M>(__builtin_bit_cast(float, v)));
}
VJ_HD void w4_drain_all() {
#ifdef VJ_CPU_EMU
    // Host emulation has no asynchronous VMEM/LGKM queue.
#else
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
}
VJ_HD void w4_sched_fence() {
#ifndef VJ_CPU_EMU
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" ::: "memory");
#endif
}
#ifdef VJ_CPU_EMU
typedef const uint8_t* vj_w4_src_t;
static inline vj_w4_src_t vj_w4_make_src(const uint8_t* p) { return p; }
static inline uint4 vj_w4_load_b128(vj_w4_src_t r, uint32_t off) { return *reinterpret_cast<const uint4*>(r + off); }
static inline uint32_t vj_w4_load_b16(vj_w4_src_t r, uint32_t off) {
    uint16_t v; __builtin_memcpy(&v, r + off, 2); return v;
}
#else
typedef __amdgpu_buffer_rsrc_t vj_w4_src_t;
__device__ __forceinline__ vj_w4_src_t vj_w4_make_src(const uint8_t* p) {
    const uint64_t va = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)va);
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t)(va >> 32));
    const uint64_t u = ((uint64_t)hi << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF, 0x00027000);
}
__device__ __forceinline__ uint4 vj_w4_load_b128(vj_w4_src_t r, uint32_t off) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 3u));
}
__device__ __forceinline__ uint32_t vj_w4_load_b16(vj_w4_src_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, 3u);
}
#endif

#ifdef VJ_CPU_EMU
#define VJ_W4_BODY inline
#else
#define VJ_W4_BODY __device__ __forceinline__
#endif
// Both grids quantize each 32-column block with the same half-wave reduction.
VJ_W4_BODY float w4_input(uint16_t x) { return bf2f(x); }
VJ_W4_BODY float w4_input(float x) { return bf2f(f2bf(x)); }
template <uint32_t Pitch, typename T>
VJ_W4_BODY void w4_stage(const T* x, size_t base, uint32_t nblk, uint32_t* q, float* scales, int32_t* sums) {
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t it = 0; it < ((nblk + 7u) >> 3); ++it) {
        const uint32_t b = (threadIdx.x >> 5) + (it << 3);
        const float v = b < nblk ? w4_input(x[base + b * 32u + lane]) : 0.0f;
        float amax = v < 0.0f ? -v : v;
        const float m1 = w4_xor_f<1>(amax); amax = m1 > amax ? m1 : amax;
        const float m2 = w4_xor_f<2>(amax); amax = m2 > amax ? m2 : amax;
        const float m4 = w4_xor_f<4>(amax); amax = m4 > amax ? m4 : amax;
        const float m8 = w4_xor_f<8>(amax); amax = m8 > amax ? m8 : amax;
        const float m16 = w4_xor_f<16>(amax); amax = m16 > amax ? m16 : amax;
        const float scale = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int32_t c = (int32_t)__builtin_rintf(v * inv);
        c = c > 127 ? 127 : (c < -127 ? -127 : c);
        int32_t isum = c;
        isum += w4_xor_i<1>(isum);
        isum += w4_xor_i<2>(isum);
        isum += w4_xor_i<4>(isum);
        isum += w4_xor_i<8>(isum);
        isum += w4_xor_i<16>(isum);
        const uint32_t dw = ((lane >> 3) << 1) + (lane & 1u);
        const uint32_t bk = (lane & 7u) >> 1;
        if (b < nblk) {
            reinterpret_cast<uint8_t*>(q)[dw * (4u * Pitch) + b * 4u + bk] = (uint8_t)(int8_t)c;
            if (lane == 0u) {
                scales[b] = scale;
                sums[b] = isum * 8;
            }
        }
    }
}
#if VJ_MLA_WANT_OLORA_W4
VJ_W4_BODY void olora_wo_a_w4_body(const uint16_t* __restrict__ o, const uint8_t* __restrict__ wo_a,
                                   void* __restrict__ out, uint32_t m, uint32_t R, uint32_t dg,
                                   uint32_t o_stride, uint32_t out_stride, uint32_t flags) {
    constexpr uint32_t kChunk = 4096u;  // <=128 blocks: each lane owns up to two 32-column W4 blocks
    __shared__ __attribute__((aligned(16))) uint32_t s_x[8u * 128u];
    __shared__ float s_xs[128u];
    __shared__ int32_t s_xsum8[128u];
    const uint32_t tid = threadIdx.x, lane = tid & 63u;
#ifdef VJ_CPU_EMU
    const uint32_t wave = tid >> 6;
#else
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
#endif
    const uint32_t g = blockIdx.y;
    const uint32_t tok = blockIdx.z;
    if (tok >= m) return;
    const uint32_t block_row = blockIdx.x * 16u;
    const vj_w4_src_t srd_w = vj_w4_make_src(wo_a);
    const vj_w4_src_t srd_s = vj_w4_make_src(wo_a + (size_t)gridDim.y * R * (dg >> 1));
    float acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = 0.0f;

    for (uint32_t k0 = 0; k0 < dg; k0 += kChunk) {
        const uint32_t kc = (dg - k0) < kChunk ? (dg - k0) : kChunk;
        const uint32_t nblk = kc >> 5;
        w4_stage<128>(o, (size_t)tok * o_stride + (size_t)g * dg + k0, nblk, s_x, s_xs, s_xsum8);
        __syncthreads();
        const bool ok0 = lane < nblk;
        const bool ok1 = (lane + 64u) < nblk;
        const uint32_t b0 = ok0 ? lane : 0u;
        const uint32_t b1 = ok1 ? (lane + 64u) : 0u;

        // Software-pipelined rows: each row's two dwordx4 weight loads and two fp16 block scales are issued
        // one row ahead, so consuming row rr waits only for its own loads (compiler vmcnt(N>0)) and only the
        // final row needs a count-0 drain.
        uint4 cw0, cw1;
        uint32_t cs0, cs1;
        {
            const uint32_t row = block_row + wave;
            const uint32_t grow = g * R + (row < R ? row : R - 1u);
            const uint32_t wb = (uint32_t)((uint64_t)grow * (dg >> 1)) + (k0 >> 1);
            const uint32_t sb = (uint32_t)((uint64_t)grow * (dg >> 5)) + (k0 >> 5);
            cw0 = vj_w4_load_b128(srd_w, wb + b0 * 16u);
            cs0 = vj_w4_load_b16(srd_s, (sb + b0) * 2u);
            cw1 = vj_w4_load_b128(srd_w, wb + b1 * 16u);
            cs1 = vj_w4_load_b16(srd_s, (sb + b1) * 2u);
            if (!ok0) cs0 = 0u;
            if (!ok1) cs1 = 0u;
        }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            uint4 nw0, nw1;
            uint32_t ns0 = 0u, ns1 = 0u;
            const uint32_t nrow = block_row + (uint32_t)(rr + 1) * 4u + wave;
            const uint32_t ngrow = g * R + (nrow < R ? nrow : R - 1u);
            const uint32_t nwb = (uint32_t)((uint64_t)ngrow * (dg >> 1)) + (k0 >> 1);
            const uint32_t nsb = (uint32_t)((uint64_t)ngrow * (dg >> 5)) + (k0 >> 5);
            if (rr < 3) {
                nw0 = vj_w4_load_b128(srd_w, nwb + b0 * 16u);
                ns0 = vj_w4_load_b16(srd_s, (nsb + b0) * 2u);
                if (!ok0) ns0 = 0u;
            }
            w4_sched_fence();
            int32_t d0 = 0;
            d0 = w4_dot_word(cw0.x, s_x[0u * 128u + b0], s_x[1u * 128u + b0], d0);
            d0 = w4_dot_word(cw0.y, s_x[2u * 128u + b0], s_x[3u * 128u + b0], d0);
            d0 = w4_dot_word(cw0.z, s_x[4u * 128u + b0], s_x[5u * 128u + b0], d0);
            d0 = w4_dot_word(cw0.w, s_x[6u * 128u + b0], s_x[7u * 128u + b0], d0);
            d0 -= s_xsum8[b0];
            acc[rr] = fmaf(static_cast<float>(d0),
                            w4_f16_to_f32((uint16_t)cs0) * s_xs[b0], acc[rr]);
            w4_sched_fence();
            if (rr < 3) {
                nw1 = vj_w4_load_b128(srd_w, nwb + b1 * 16u);
                ns1 = vj_w4_load_b16(srd_s, (nsb + b1) * 2u);
                if (!ok1) ns1 = 0u;
            }
            w4_sched_fence();
            int32_t d1 = 0;
            d1 = w4_dot_word(cw1.x, s_x[0u * 128u + b1], s_x[1u * 128u + b1], d1);
            d1 = w4_dot_word(cw1.y, s_x[2u * 128u + b1], s_x[3u * 128u + b1], d1);
            d1 = w4_dot_word(cw1.z, s_x[4u * 128u + b1], s_x[5u * 128u + b1], d1);
            d1 = w4_dot_word(cw1.w, s_x[6u * 128u + b1], s_x[7u * 128u + b1], d1);
            d1 -= s_xsum8[b1];
            acc[rr] = fmaf(static_cast<float>(d1),
                            w4_f16_to_f32((uint16_t)cs1) * s_xs[b1], acc[rr]);
            if (rr < 3) {
                cw0 = nw0; cw1 = nw1;
                cs0 = ns0; cs1 = ns1;
            }
            w4_sched_fence();
        }
        __syncthreads();
    }
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        float a = acc[rr];
        a += __shfl_xor(a, 32, 64);
        a += w4_xor_f<16>(a);
        a += w4_xor_f<8>(a);
        a += w4_xor_f<4>(a);
        a += w4_xor_f<2>(a);
        a += w4_xor_f<1>(a);
        const uint32_t row = block_row + (uint32_t)rr * 4u + wave;
        if (lane == 0u && row < R) {
            const size_t oi = (size_t)tok * out_stride + (size_t)g * R + row;
            if (flags & kFlagOutF32) reinterpret_cast<float*>(out)[oi] = a;
            else reinterpret_cast<uint16_t*>(out)[oi] = f2bf(a);
        }
    }
}
__global__ __launch_bounds__(256) void olora_wo_a_w4_kernel(const uint16_t* __restrict__ o, const uint8_t* __restrict__ wo_a,
                                                            void* __restrict__ out, uint32_t m, uint32_t R, uint32_t dg,
                                                            uint32_t o_stride, uint32_t out_stride, uint32_t flags) {
    olora_wo_a_w4_body(o, wo_a, out, m, R, dg, o_stride, out_stride, flags);
    w4_drain_all();
}

// Separate entry preserves the decode grid and resource allocation. Split the
// 4096-column decode tile in half, retaining its exact per-lane FMA order.
extern "C" __global__ __launch_bounds__(256) void vj_woa_w4_verify(const uint16_t* __restrict__ o,
        const uint8_t* __restrict__ wo_a, void* __restrict__ out, uint32_t m, uint32_t R, uint32_t dg,
        uint32_t o_stride, uint32_t out_stride, uint32_t flags) {
    if (m < 2u || m > 6u) return;
    constexpr uint32_t pitch = 6u * 64u;
    __shared__ uint32_t x[8u * pitch];
    __shared__ float xs[pitch];
    __shared__ int32_t sum8[pitch];
    const uint32_t lane = threadIdx.x & 63u, g = blockIdx.y;
#ifdef VJ_CPU_EMU
    const uint32_t wave = threadIdx.x >> 6;
#else
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
#endif
    const uint32_t first = blockIdx.x * 8u + wave;
    const auto weights = vj_w4_make_src(wo_a);
    const auto scales = vj_w4_make_src(wo_a + (size_t)gridDim.y * R * (dg >> 1));
    float acc[2][6] = {};
    for (uint32_t k = 0; k < dg; k += 2048u) {
        const uint32_t nb = (dg - k < 2048u ? dg - k : 2048u) >> 5;
        for (uint32_t t = 0; t < m; ++t)
            w4_stage<64>(o, (size_t)t * o_stride + (size_t)g * dg + k, nb,
                         x + t * 512u, xs + t * 64u, sum8 + t * 64u);
        __syncthreads();
        // Two rows per wave. No duplicate loads on partial rows or K tails.
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t row = first + r * 4u;
            if (row < R && lane < nb) {
                const uint32_t wb = (g * R + row) * (dg >> 5) + (k >> 5) + lane;
                const uint4 w = vj_w4_load_b128(weights, wb << 4);
                const float scale = w4_f16_to_f32((uint16_t)vj_w4_load_b16(scales, wb << 1));
#pragma unroll
                for (int t = 0; t < 6; ++t) {
                    if ((uint32_t)t < m) {
                        const uint32_t b = t * 64u + lane;
                        const uint32_t* q = x + t * 512u + lane;
                        int32_t d = w4_dot_word(w.x, q[0], q[64], 0);
                        d = w4_dot_word(w.y, q[128], q[192], d);
                        d = w4_dot_word(w.z, q[256], q[320], d);
                        d = w4_dot_word(w.w, q[384], q[448], d);
                        acc[r][t] = fmaf((float)(d - sum8[b]), scale * xs[b], acc[r][t]);
                    }
                    w4_sched_fence();
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uint32_t row = first + r * 4u;
#pragma unroll
        for (int t = 0; t < 6; ++t) {
            if ((uint32_t)t >= m) continue;
            float a = acc[r][t];
            a += __shfl_xor(a, 32, 64);
            a += w4_xor_f<16>(a);
            a += w4_xor_f<8>(a);
            a += w4_xor_f<4>(a);
            a += w4_xor_f<2>(a);
            a += w4_xor_f<1>(a);
            if (!lane && row < R) {
                const size_t oi = (size_t)t * out_stride + (size_t)g * R + row;
                if (flags & kFlagOutF32) reinterpret_cast<float*>(out)[oi] = a;
                else reinterpret_cast<uint16_t*>(out)[oi] = f2bf(a);
            }
        }
    }
    w4_drain_all();
}
#endif  // VJ_MLA_WANT_OLORA_W4

#if VJ_MLA_PART == 5 || (defined(VJ_CPU_EMU) && VJ_MLA_PART != 6)
#include "vj_mla_olora_w4_ultra.hiph"
#endif
#if VJ_MLA_PART == 6
#include "vj_mla_olora_w4_v2.hiph"
#endif
#endif  // W4 common

#if VJ_MLA_WANT_KVRING
// ============================================================================================================
// 2. window ring write: quantise one K/V row per token (act_quant 32 / ue8m0 / e4m3, whole row incl. RoPE tail)
//    and store it in slot (pos % ring_slots). ring_slots == 0: no ring, row index = pos - start_pos (a prefill
//    chunk buffer). With a ring, only the last `ring_slots` positions of the step survive (reference seeds the
//    ring from kv[-win:]). One thread per (token, 32-block).
// ============================================================================================================
__global__ __launch_bounds__(256) void window_ring_write_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst,
                                                                uint32_t m, uint32_t D, uint32_t start_pos,
                                                                uint32_t ring_slots, uint32_t fmt) {
    const uint32_t nb = D >> 5;
    const uint32_t total = m * nb;
    const uint32_t end_pos = start_pos + m;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < total; i += gridDim.x * 256u) {
        const uint32_t t = i / nb, b = i - t * nb, pos = start_pos + t;
        if (ring_slots && end_pos > ring_slots && pos < end_pos - ring_slots) continue;  // overwritten within this step
        const uint32_t slot = ring_slots ? pos % ring_slots : t;
        // Two passes over the 16 packed bf16 words of this 32-block (16 live VGPRs, not 32 expanded floats plus 32
        // codes, which was 88 VGPR): pass 1 = amax -> e8m0 scale, pass 2 = per-element quantise + store.
        // Arithmetic is the same expression sequence as quant_block32 (act_quant, round_scale=True), bit for bit.
        uint32_t w[16];
        const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)t * D + b * 32u);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 x = s4[q];
            w[q * 4 + 0] = x.x; w[q * 4 + 1] = x.y; w[q * 4 + 2] = x.z; w[q * 4 + 3] = x.w;
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float lo = absf(bf2f((uint16_t)(w[i] & 0xffffu))), hi = absf(bf2f((uint16_t)(w[i] >> 16)));
            amax = lo > amax ? lo : amax;
            amax = hi > amax ? hi : amax;
        }
        amax = amax > 1e-4f ? amax : 1e-4f;
        const uint32_t sb32 = __builtin_bit_cast(uint32_t, amax * (1.0f / 448.0f));
        const int ce = (int)((sb32 >> 23) & 0xffu) - 127 + ((sb32 & 0x7fffffu) != 0 ? 1 : 0);  // ceil(log2 sc)
        const float sc = pow2i(ce);
        if (fmt == kFmtBf16) {
            uint16_t* d = reinterpret_cast<uint16_t*>(dst + (size_t)slot * D * 2u) + b * 32u;
#pragma unroll 4
            for (int j = 0; j < 32; ++j) {
                const uint32_t word = w[j >> 1];
                float t2 = bf2f((uint16_t)((j & 1) ? (word >> 16) : (word & 0xffffu))) / sc;
                t2 = t2 > 448.0f ? 448.0f : (t2 < -448.0f ? -448.0f : t2);
                d[j] = f2bf(e4m3_rne(t2) * sc);
            }
        } else {  // kFmtFp8E4m3: [D e4m3][D/32 e8m0]
            uint8_t* row = dst + (size_t)slot * (D + nb);
#pragma unroll 4
            for (int j = 0; j < 32; ++j) {
                const uint32_t word = w[j >> 1];
                float t2 = bf2f((uint16_t)((j & 1) ? (word >> 16) : (word & 0xffffu))) / sc;
                t2 = t2 > 448.0f ? 448.0f : (t2 < -448.0f ? -448.0f : t2);
                row[b * 32u + j] = e4m3_code(e4m3_rne(t2));
            }
            row[D + b] = (uint8_t)(ce + 127);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 2b. fused ring write: read the fp32 KV row, apply the exact vj_ds41_f32_to_bf16 RNE/NaN-quiet cast on
//     every element, then quantise/store the row into the ring in one launch (replaces vj_ds41_f32_to_bf16
//     followed by window_ring_write_kernel; identical bytes, no intermediate bf16 image).
//     8 lanes own one 32-element block (4 contiguous fp32 = one uint4 load per lane; xor masks 1/2/4 reduce
//     amax inside the aligned 8-lane subgroup, no LDS). Stores are 4-wide coalesced: uint2 for 4 bf16 codes
//     and one packed uint32 for 4 e4m3 codes when the ring row is dword aligned (DS41 D=512 row = 528 B).
//     Grid is the exact ceil(m * D / 1024) workgroups of 256 threads (1 WG for the m=1, D=512 decode case).
// ------------------------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void vj_ds41_ring_fuse(
    const float* __restrict__ src, uint8_t* __restrict__ dst,
    uint32_t m, uint32_t D, uint32_t start_pos, uint32_t ring_slots, uint32_t fmt) {
    const uint32_t nb = D >> 5;
    const uint32_t nvec = m * (D >> 2);  // 4-element groups = m * nb * 8
    const uint32_t end_pos = start_pos + m;
    // Launcher / dispatch grid covers nvec in one pass (one 256-thread WG per 1024 elements).
    const uint32_t j = blockIdx.x * 256u + threadIdx.x;
    const bool active = j < nvec;
    const uint32_t jj = active ? j : 0u;
    const uint32_t gb = jj >> 3;   // global 32-block index (token * nb + block)
    const uint32_t sub = jj & 7u;  // lane inside the 8-lane block subgroup (4 contiguous elements)
    const uint32_t t = gb / nb;
    const uint32_t b = gb - t * nb;
    const uint32_t pos = start_pos + t;
    // A token overwritten later in this step is skipped; all lanes of its subgroup have the same decision.
    const bool keep = active && !(ring_slots && end_pos > ring_slots && pos < end_pos - ring_slots);
    // Keep the exact f32_to_bf16 RNE/NaN-quiet casts as two packed words (4 bf16 values) instead of 4 floats.
    uint32_t w01 = 0u, w23 = 0u;
    if (keep) {
        const uint4 x = reinterpret_cast<const uint4*>(src)[jj];
        w01 = (uint32_t)f2bf(__builtin_bit_cast(float, x.x)) |
              ((uint32_t)f2bf(__builtin_bit_cast(float, x.y)) << 16);
        w23 = (uint32_t)f2bf(__builtin_bit_cast(float, x.z)) |
              ((uint32_t)f2bf(__builtin_bit_cast(float, x.w)) << 16);
    }
    // Pass 1: amax over the bf16-rounded values (same expression sequence as the reference kernel).
    float amax = 0.0f;
    {
        float a = absf(bf2f((uint16_t)(w01 & 0xffffu))); amax = a > amax ? a : amax;
        a = absf(bf2f((uint16_t)(w01 >> 16))); amax = a > amax ? a : amax;
        a = absf(bf2f((uint16_t)(w23 & 0xffffu))); amax = a > amax ? a : amax;
        a = absf(bf2f((uint16_t)(w23 >> 16))); amax = a > amax ? a : amax;
    }
    // 8 lanes own one 32-element block; masks 1/2/4 stay inside the aligned 8-lane subgroup.
    float mm = __shfl_xor(amax, 1, 64); amax = mm > amax ? mm : amax;
    mm = __shfl_xor(amax, 2, 64); amax = mm > amax ? mm : amax;
    mm = __shfl_xor(amax, 4, 64); amax = mm > amax ? mm : amax;
    if (!keep) return;
    amax = amax > 1e-4f ? amax : 1e-4f;
    const uint32_t sb32 = __builtin_bit_cast(uint32_t, amax * (1.0f / 448.0f));
    const int ce = (int)((sb32 >> 23) & 0xffu) - 127 + ((sb32 & 0x7fffffu) != 0 ? 1 : 0);  // ceil(log2 sc)
    const float sc = pow2i(ce), inv_sc = pow2i(-ce);  // exact power-of-two scale: multiply == divide
    const uint32_t slot = ring_slots ? pos % ring_slots : t;
    // Pass 2: quantise the 4 elements and write them as one 4-wide vector (bit-exact to the scalar chain).
    if (fmt == kFmtBf16) {
        float q = bf2f((uint16_t)(w01 & 0xffffu)) * inv_sc; q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
        uint32_t lo = (uint32_t)f2bf(e4m3_rne(q) * sc);
        q = bf2f((uint16_t)(w01 >> 16)) * inv_sc; q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
        lo |= (uint32_t)f2bf(e4m3_rne(q) * sc) << 16;
        q = bf2f((uint16_t)(w23 & 0xffffu)) * inv_sc; q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
        uint32_t hi = (uint32_t)f2bf(e4m3_rne(q) * sc);
        q = bf2f((uint16_t)(w23 >> 16)) * inv_sc; q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
        hi |= (uint32_t)f2bf(e4m3_rne(q) * sc) << 16;
        uint16_t* d = reinterpret_cast<uint16_t*>(dst + (size_t)slot * D * 2u) + b * 32u + sub * 4u;
        const uint2 out = {lo, hi};
        *reinterpret_cast<uint2*>(d) = out;
    } else {  // kFmtFp8E4m3: [D e4m3][D/32 e8m0]
        float q = bf2f((uint16_t)(w01 & 0xffffu)) * inv_sc; q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
        uint32_t packed = (uint32_t)e4m3_code(e4m3_rne(q));
        q = bf2f((uint16_t)(w01 >> 16)) * inv_sc; q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
        packed |= (uint32_t)e4m3_code(e4m3_rne(q)) << 8;
        q = bf2f((uint16_t)(w23 & 0xffffu)) * inv_sc; q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
        packed |= (uint32_t)e4m3_code(e4m3_rne(q)) << 16;
        q = bf2f((uint16_t)(w23 >> 16)) * inv_sc; q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
        packed |= (uint32_t)e4m3_code(e4m3_rne(q)) << 24;
        uint8_t* row = dst + (size_t)slot * (D + nb);
        uint8_t* d = row + b * 32u + sub * 4u;
        if ((reinterpret_cast<uintptr_t>(d) & 3u) == 0u) {
            *reinterpret_cast<uint32_t*>(d) = packed;
        } else {  // odd ring row length (e.g. D=64 -> 66 B rows): safe byte fallback
            d[0] = (uint8_t)packed; d[1] = (uint8_t)(packed >> 8);
            d[2] = (uint8_t)(packed >> 16); d[3] = (uint8_t)(packed >> 24);
        }
        if (sub == 0u) row[D + b] = (uint8_t)(ce + 127);
    }
}

// ============================================================================================================
// 3. per-query gather list. Row t of `out` = [ window part (win_w) | compressed part (cmp_w) ].
//    window part: reference get_window_topk_idxs.
//      prefill (start_pos == 0, m queries): idx = max(t-W+1, 0) + c, c < min(m, W); idx > t -> -1
//      decode  (start_pos  > 0, m == 1)   : ring order oldest first, slot = (start%W + 1 + c) % W; slot > start -> -1
//    compressed part: the shared index list published by the layer's index source (raw compressed positions,
//    -1 = unreachable); every entry >= 0 is moved by cmp_base (= number of window rows the attention sees:
//    prefill m, decode W) into the virtual address space [window rows | compressed rows].
// ============================================================================================================
__global__ __launch_bounds__(256) void attn_idx_build_kernel(int32_t* __restrict__ out, const int32_t* __restrict__ cmp_idx,
                                                             uint32_t m, uint32_t start_pos, uint32_t W, uint32_t cmp_w,
                                                             uint32_t cmp_base) {
    const uint32_t win_w = start_pos == 0 ? (m < W ? m : W) : W;
    const uint32_t row_w = win_w + cmp_w;
    const uint32_t total = m * row_w;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < total; i += gridDim.x * 256u) {
        const uint32_t t = i / row_w, c = i - t * row_w;
        int32_t v;
        if (c < win_w) {
            if (start_pos == 0) {
                const int32_t lo = (int32_t)t - (int32_t)W + 1;
                v = (lo > 0 ? lo : 0) + (int32_t)c;
                if (v > (int32_t)t) v = -1;
            } else {
                v = (int32_t)((start_pos % W + 1u + c) % W);
                if (v > (int32_t)start_pos) v = -1;
            }
        } else {
            v = cmp_idx[(size_t)t * cmp_w + (c - win_w)];
            if (v >= 0) v += (int32_t)cmp_base;
        }
        out[i] = v;
    }
}

// ============================================================================================================
// 4. KV-source indirection gather: virtual index v -> row. v < cmp_base: window row v of THIS layer (ring slot or
//    chunk row); v >= cmp_base: compressed row (v - cmp_base) of the SOURCE layer's compressed cache; v < 0: zeros.
//    The host resolves `cmp` through the per-layer kv_source table, so consumer layers never own a cache.
//    grid = (m, ceil(topk/4)), block = 256 (one wave per gathered row), output bf16 [m, topk, D].
// ============================================================================================================
struct GatherArgs {
    const uint8_t* win;       // this layer's window rows (ring or chunk buffer)
    const uint8_t* cmp;       // kv-source layer's compressed cache (may be null when the layer has none)
    const int32_t* idx;       // [m, topk]
    uint16_t* out;            // [m, topk, D] bf16
    uint32_t m, topk, D, cmp_base, win_fmt, cmp_fmt;
};
VJ_HD float load_elem(const uint8_t* row, uint32_t fmt, uint32_t D, uint32_t d) {
    if (fmt == kFmtBf16) return bf2f(reinterpret_cast<const uint16_t*>(row)[d]);
    if (fmt == kFmtFp8E4m3) return dec_e4m3(row[d]) * dec_e8m0(row[D + (d >> 5)]);
    const uint32_t byte = row[d >> 1];
    const uint32_t code = (d & 1u) ? (byte >> 4) : (byte & 15u);
    return dec_e2m1(code) * dec_e4m3(row[(D >> 1) + (d >> 4)]);
}
VJ_HD size_t row_bytes(uint32_t fmt, uint32_t D) {
    return fmt == kFmtBf16 ? (size_t)D * 2u : (fmt == kFmtFp8E4m3 ? (size_t)D + (D >> 5) : (size_t)(D >> 1) + (D >> 4));
}
__global__ __launch_bounds__(256) void kv_gather_kernel(GatherArgs a) {
    const uint32_t wave = threadIdx.x >> 6, lane = threadIdx.x & 63u;
    const uint32_t t = blockIdx.x, j = blockIdx.y * 4u + wave;
    if (j >= a.topk) return;
    const int32_t v = a.idx[(size_t)t * a.topk + j];
    uint16_t* o = a.out + ((size_t)t * a.topk + j) * a.D;
    const uint8_t* row = nullptr;
    uint32_t fmt = 0;
    if (v >= 0) {
        if ((uint32_t)v < a.cmp_base) { row = a.win + (size_t)v * row_bytes(a.win_fmt, a.D); fmt = a.win_fmt; }
        else { row = a.cmp + (size_t)((uint32_t)v - a.cmp_base) * row_bytes(a.cmp_fmt, a.D); fmt = a.cmp_fmt; }
    }
    for (uint32_t d = lane; d < a.D; d += 64u) o[d] = row ? f2bf(load_elem(row, fmt, a.D, d)) : (uint16_t)0;
}

#endif  // VJ_MLA_WANT_KVRING
}  // namespace vjdelta

// ---------------------------------------------------------------------------------------------------------------
// Host launchers (C ABI). Return 0 on success. `stream` is a hipStream_t (ignored by the CPU emulation).
// ---------------------------------------------------------------------------------------------------------------
#ifdef VJ_CPU_EMU
// VJ_LAUNCH: kernel has no barrier / shuffle (threads run one after another); VJ_LAUNCH_SYNC: real threads per block.
#define VJ_LAUNCH(kernel, grid, block, stream, ...) vj_emu_launch(grid, block, false, [&]() { kernel(__VA_ARGS__); })
#define VJ_LAUNCH_SYNC(kernel, grid, block, stream, ...) vj_emu_launch(grid, block, true, [&]() { kernel(__VA_ARGS__); })
#else
#define VJ_LAUNCH(kernel, grid, block, stream, ...) \
    hipLaunchKernelGGL(kernel, grid, block, 0, (hipStream_t)(stream), __VA_ARGS__)
#define VJ_LAUNCH_SYNC VJ_LAUNCH
#endif

#if VJ_MLA_WANT_OLORA
extern "C" int vj_olora_wo_a_launch(const void* o, const void* wo_a, void* out, uint32_t m, uint32_t groups, uint32_t R,
                                    uint32_t dg, uint32_t o_stride, uint32_t out_stride, uint32_t flags, void* stream) {
    using namespace vjdelta;
    if (!m || !groups || !R || (dg & 31u) || (o_stride & 7u) || (dg & 7u)) return 1;
    const uint32_t MT = m <= 1 ? 1 : (m <= 2 ? 2 : (m <= 4 ? 4 : 8));
    const dim3 block(256, 1, 1), grid((R + 3) / 4, groups, (m + MT - 1) / MT);
    const uint16_t* op = static_cast<const uint16_t*>(o);
    const uint16_t* wp = static_cast<const uint16_t*>(wo_a);
    switch (MT) {
#if VJ_MLA_WANT_MT(1)
        case 1: VJ_LAUNCH_SYNC(olora_wo_a_kernel<1>, grid, block, stream, op, wp, out, m, R, dg, o_stride, out_stride, flags); break;
#endif
#if VJ_MLA_WANT_MT(2)
        case 2: VJ_LAUNCH_SYNC(olora_wo_a_kernel<2>, grid, block, stream, op, wp, out, m, R, dg, o_stride, out_stride, flags); break;
#endif
#if VJ_MLA_WANT_MT(4)
        case 4: VJ_LAUNCH_SYNC(olora_wo_a_kernel<4>, grid, block, stream, op, wp, out, m, R, dg, o_stride, out_stride, flags); break;
#endif
#if VJ_MLA_WANT_MT(8)
        case 8: VJ_LAUNCH_SYNC(olora_wo_a_kernel<8>, grid, block, stream, op, wp, out, m, R, dg, o_stride, out_stride, flags); break;
#endif
        default: return 3;  // the tile for this m is not carried by this code object
    }
    return 0;
}
#endif  // VJ_MLA_WANT_OLORA

#if VJ_MLA_WANT_OLORA_FP8
// wo_a: native image (E4M3 codes [groups * R][dg] ++ UE8M0 grid [ceil(groups * R / 32)][dg / 32]); same arguments otherwise.
extern "C" int vj_olora_wo_a_fp8_launch(const void* o, const void* wo_a, void* out, uint32_t m, uint32_t groups, uint32_t R,
                                        uint32_t dg, uint32_t o_stride, uint32_t out_stride, uint32_t flags, void* stream) {
    using namespace vjdelta;
    if (!m || !groups || !R || (dg & 31u) || (o_stride & 7u) || (dg & 7u)) return 1;
    const uint32_t MT = m <= 1 ? 1 : (m <= 2 ? 2 : (m <= 4 ? 4 : 8));
    const uint32_t rows_wg = MT == 1 ? 16u : 4u;  // MT=1: 4 waves x 4 rows share one activation tile
    const dim3 block(256, 1, 1), grid((R + rows_wg - 1) / rows_wg, groups, (m + MT - 1) / MT);
    const uint16_t* op = static_cast<const uint16_t*>(o);
    const uint8_t* wp = static_cast<const uint8_t*>(wo_a);
    switch (MT) {
#if VJ_MLA_WANT_MT_FP8(1)
        case 1: VJ_LAUNCH_SYNC(olora_wo_a_fp8_kernel<1>, grid, block, stream, op, wp, out, m, R, dg, o_stride, out_stride, flags); break;
#endif
#if VJ_MLA_WANT_MT_FP8(2)
        case 2: VJ_LAUNCH_SYNC(olora_wo_a_fp8_kernel<2>, grid, block, stream, op, wp, out, m, R, dg, o_stride, out_stride, flags); break;
#endif
#if VJ_MLA_WANT_MT_FP8(4)
        case 4: VJ_LAUNCH_SYNC(olora_wo_a_fp8_kernel<4>, grid, block, stream, op, wp, out, m, R, dg, o_stride, out_stride, flags); break;
#endif
#if VJ_MLA_WANT_MT_FP8(8)
        case 8: VJ_LAUNCH_SYNC(olora_wo_a_fp8_kernel<8>, grid, block, stream, op, wp, out, m, R, dg, o_stride, out_stride, flags); break;
#endif
        default: return 3;
    }
    return 0;
}

#if VJ_MLA_WANT_MT_FP8(1)
// VJ_DS41_WOA_37V=1: 240-WG persistent-row MT=1 decode (m = 1 only; the packed / larger-M tile paths keep 39V).
extern "C" int vj_olora_wo_a_fp8_37v_launch(const void* o, const void* wo_a, void* out, uint32_t m, uint32_t groups, uint32_t R,
                                            uint32_t dg, uint32_t o_stride, uint32_t out_stride, uint32_t flags, void* stream) {
    using namespace vjdelta;
    if (m != 1u || !groups || !R || (dg & 31u) || (o_stride & 7u) || (dg & 7u)) return 1;
    const uint32_t gx = groups >= 240u ? 1u : 240u / groups;
    const dim3 block(256, 1, 1), grid(gx, groups, 1);
    VJ_LAUNCH_SYNC(olora_wo_a_fp8_37v_kernel, grid, block, stream, static_cast<const uint16_t*>(o),
                   static_cast<const uint8_t*>(wo_a), out, m, R, dg, o_stride, out_stride, flags);
    return 0;
}
#endif  // VJ_MLA_WANT_MT_FP8(1)
#endif  // VJ_MLA_WANT_OLORA_FP8

#if VJ_MLA_WANT_OLORA_W4
// wo_a: native VJ_Q4_DOT8 image (nibble plane [groups * R][dg / 2] then FP16 scale plane [groups * R][dg / 32] * 2);
// Verify uses one z slab of 2..6 tokens; decode and large batches retain one token per blockIdx.z.
extern "C" int vj_olora_wo_a_w4_launch(const void* o, const void* wo_a, void* out, uint32_t m, uint32_t groups, uint32_t R,
                                       uint32_t dg, uint32_t o_stride, uint32_t out_stride, uint32_t flags, void* stream) {
    using namespace vjdelta;
    if (!m || !groups || !R || (dg & 31u) || (o_stride & 7u) || (dg & 7u)) return 1;
    if (m >= 2u && m <= 6u) {
        const dim3 block(256, 1, 1), grid((R + 7u) / 8u, groups, 1);
        VJ_LAUNCH_SYNC(vj_woa_w4_verify, grid, block, stream, static_cast<const uint16_t*>(o),
                       static_cast<const uint8_t*>(wo_a), out, m, R, dg, o_stride, out_stride, flags);
        return 0;
    }
    const dim3 block(256, 1, 1), grid((R + 15u) / 16u, groups, m);
    VJ_LAUNCH_SYNC(olora_wo_a_w4_kernel, grid, block, stream, static_cast<const uint16_t*>(o),
                   static_cast<const uint8_t*>(wo_a), out, m, R, dg, o_stride, out_stride, flags);
    return 0;
}
#endif  // VJ_MLA_WANT_OLORA_W4

#if VJ_MLA_WANT_KVRING
extern "C" int vj_window_ring_write_launch(const void* src, void* dst, uint32_t m, uint32_t D, uint32_t start_pos,
                                           uint32_t ring_slots, uint32_t fmt, void* stream) {
    using namespace vjdelta;
    if (!m || (D & 31u) || fmt == kFmtFp4E2m1) return 1;
    const uint32_t total = m * (D >> 5);
    const dim3 block(256, 1, 1), grid((total + 255) / 256, 1, 1);
    VJ_LAUNCH(window_ring_write_kernel, grid, block, stream, static_cast<const uint16_t*>(src), static_cast<uint8_t*>(dst), m, D,
              start_pos, ring_slots, fmt);
    return 0;
}

extern "C" int vj_ds41_ring_fuse_launch(const void* src, void* dst, uint32_t m, uint32_t D, uint32_t start_pos,
                                       uint32_t ring_slots, uint32_t fmt, void* stream) {
    using namespace vjdelta;
    if (!m || (D & 31u) || fmt == kFmtFp4E2m1) return 1;
    const uint32_t nvec = m * (D >> 2);  // 8 lanes x 4 elements per 32-element block; 256 threads = 1024 elements
    const dim3 block(256, 1, 1), grid((nvec + 255) / 256, 1, 1);
    VJ_LAUNCH_SYNC(vj_ds41_ring_fuse, grid, block, stream, static_cast<const float*>(src), static_cast<uint8_t*>(dst), m, D,
                   start_pos, ring_slots, fmt);
    return 0;
}

extern "C" int vj_attn_idx_build_launch(int32_t* out, const int32_t* cmp_idx, uint32_t m, uint32_t start_pos, uint32_t W,
                                        uint32_t cmp_w, uint32_t cmp_base, void* stream) {
    using namespace vjdelta;
    if (!m || !W || (cmp_w && !cmp_idx)) return 1;
    if (start_pos > 0 && m != 1) return 2;  // reference semantics: prefill from 0, then single-token decode
    const uint32_t win_w = start_pos == 0 ? (m < W ? m : W) : W;
    const uint32_t total = m * (win_w + cmp_w);
    const dim3 block(256, 1, 1), grid((total + 255) / 256, 1, 1);
    VJ_LAUNCH(attn_idx_build_kernel, grid, block, stream, out, cmp_idx, m, start_pos, W, cmp_w, cmp_base);
    return 0;
}

// `cmp` must already be the kv-SOURCE layer's cache (host: table.cmp[table.kv_src[layer]]).
extern "C" int vj_kv_gather_launch(const void* win, const void* cmp, const int32_t* idx, void* out, uint32_t m,
                                   uint32_t topk, uint32_t D, uint32_t cmp_base, uint32_t win_fmt, uint32_t cmp_fmt,
                                   void* stream) {
    using namespace vjdelta;
    if (!m || !topk || !D) return 1;
    GatherArgs a{static_cast<const uint8_t*>(win), static_cast<const uint8_t*>(cmp), idx, static_cast<uint16_t*>(out),
                 m, topk, D, cmp_base, win_fmt, cmp_fmt};
    const dim3 block(256, 1, 1), grid(m, (topk + 3) / 4, 1);
    VJ_LAUNCH(kv_gather_kernel, grid, block, stream, a);
    return 0;
}
#endif  // VJ_MLA_WANT_KVRING
