// SPDX-License-Identifier: AGPL-3.0-only
// DS41-1214 k=7 MoE staged VJ_Q2_DOT8 gate/up kernel (no Hadamard rotation).
//
// Routed gate/up weights are the native two-plane VJ_Q2_DOT8 format (docs/specs/VJQ_SUB4.md):
//   32 weights = 2 code words (8 B) with two unsigned 2-bit fields per nibble; metadata is one
//   {fp16 scale, fp16 zero} word per 64 weights.  Row-interleaved image stride = dim/32*8 + dim/64*4.
// Activations use the Dot8 Sub4Activation layout: packed signed int4 codes (low nibble = even column)
// plus float2{scale, scale * sum(codes)} per 32 columns.
//
// The inner dot is the zero-LUT bit-plane unpack into v_dot8_i32_i4 (sdot8): no codebook, no LUT,
// no permutation table.  The kernel fuses Gate+Up -> SwiGLU clamp -> inline Q8 quantise and writes only
// the Q8 activation image (eaq/eas/easum) to HBM, exactly like vj_ds41_k7_gu, so no FP32/BF16 gate/up
// intermediate ever round-trips through memory.
//
// Geometry follows the k7 6-wave target: 512 threads (16 half-waves), 3 work-groups per CU
// (<= 40 VGPR, 0 spills), grid = slots * (inter / 32).  Every half-wave owns two output rows and
// sweeps K with 32 lanes, one 32-weight block per lane.
//
// The shared host/device dot helpers below let tests/test_ds41_k7_q2_cpu.cpp prove bit-exact parity
// against the production pack_f32_to_vj_sub4(VJ_Q2_DOT8) layout and the scalar VJ_Q2_DOT8 dot product.
#ifndef VJ_DS41_K7_Q2_HIP
#define VJ_DS41_K7_Q2_HIP

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

#include "ops/kernels/vj_ds41_spec_abi.hpp"

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define VJ_Q2_HD __host__ __device__ __forceinline__
#define VJ_Q2_DEV __device__ __forceinline__
#else
#define VJ_Q2_HD inline
#define VJ_Q2_DEV
#endif

namespace vjds41q2 {

constexpr uint32_t kThreads = 512u;
constexpr uint32_t kMaxBlocks = 160u;  // dim <= 5120
constexpr uint32_t kSlotsMax = 7u;

using K7Q2Args = vjds41spec::K7Q2Args;

// ------------------------------------------------------------------------------------------------
// Host + device shared bit-plane unpack and block arithmetic
// ------------------------------------------------------------------------------------------------
// Pack the even/odd nibbles of four bytes from two words into eight signed-int4 nibbles.
VJ_Q2_HD uint32_t q2_compact(uint32_t a, uint32_t b) {
    a &= 0x0f0f0f0fu;
    b &= 0x0f0f0f0fu;
    a = (a | (a >> 4)) & 0x00ff00ffu;
    b = (b | (b >> 4)) & 0x00ff00ffu;
    return ((a | (a >> 8)) & 65535u) | (((b | (b >> 8)) & 65535u) << 16);
}

VJ_Q2_HD int32_t q2_sdot8(uint32_t a, uint32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
#else
    int32_t acc = c;
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t an = (a >> (4u * i)) & 0xFu;
        uint32_t bn = (b >> (4u * i)) & 0xFu;
        if (an & 8u) an |= 0xFFFFFFF0u;
        if (bn & 8u) bn |= 0xFFFFFFF0u;
        acc += static_cast<int32_t>(an) * static_cast<int32_t>(bn);
    }
    return acc;
#endif
}

// One 32-weight VJ_Q2_DOT8 block dot against 32 packed signed int4 activation codes.
// zero-LUT bit-plane unpack:
//   p = even weights 0,2,..14   (word 0 low fields)
//   q = odd  weights 1,3,..15   (word 0 high fields)
//   r = even weights 16,18,..30 (word 1 low fields)
//   s = odd  weights 17,19,..31 (word 1 high fields)
VJ_Q2_HD int32_t q2_dot_block(uint32_t w0, uint32_t w1,
                              uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) {
    const uint32_t p = w0 & 0x33333333u;
    const uint32_t q = (w0 >> 2) & 0x33333333u;
    const uint32_t r = w1 & 0x33333333u;
    const uint32_t s = (w1 >> 2) & 0x33333333u;
    int32_t d = q2_sdot8(p, q2_compact(x0, x1), 0);
    d = q2_sdot8(q, q2_compact(x0 >> 4, x1 >> 4), d);
    d = q2_sdot8(r, q2_compact(x2, x3), d);
    return q2_sdot8(s, q2_compact(x2 >> 4, x3 >> 4), d);
}

// Bit-exact FP16 -> FP32 (host and device).
VJ_Q2_HD float q2_f16_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((frac & 0x400u) == 0u) {
                frac <<= 1;
                --exp;
            }
            frac &= 0x3FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
#endif
}

// Affine VJ_Q2_DOT8 block epilogue: w_scale * (x_scale * dot - w_zero * x_scale_sum).
// xss is the stored float2.y = x_scale * sum(activation codes), matching the Dot8 producers.
VJ_Q2_HD float q2_block_acc(uint32_t meta, float xsc, float xss, int32_t dot, float acc) {
    const float wsc = q2_f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
    const float wzp = q2_f16_to_f32(static_cast<uint16_t>(meta >> 16));
    return fmaf(wsc, fmaf(xsc, static_cast<float>(dot), -wzp * xss), acc);
}

VJ_Q2_HD float q2_swiglu(float g, float u, float limit) {
    const float gc = (g < limit) ? g : limit;
    const float uc = (u > limit) ? limit : ((u < -limit) ? -limit : u);
#if defined(__HIP_DEVICE_COMPILE__)
    return (gc / (1.0f + __expf(-gc))) * uc;
#else
    return (gc / (1.0f + expf(-gc))) * uc;
#endif
}

VJ_Q2_HD int32_t q2_q8_round(float v, float inv) {
#if defined(__HIP_DEVICE_COMPILE__)
    int32_t q = __float2int_rn(v * inv);
#else
    int32_t q = static_cast<int32_t>(nearbyintf(v * inv));
#endif
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}
VJ_Q2_HD float q2_q8_scale(float mx) { return mx * (1.0f / 127.0f); }
VJ_Q2_HD float q2_q8_inv(float mx) { return (mx > 0.0f) ? (127.0f / mx) : 0.0f; }

// Host/device block quantisers used by the fused LDS path and its CPU parity gate.  Keeping these
// as scalar helpers makes the fused and standalone producers share the exact rounding contract.
VJ_Q2_HD void q2_quant_sub4_block(const float x[32], uint8_t packed[16], float* scale, float* scale_sum) {
    float mx = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) mx = fmaxf(mx, fabsf(x[i]));
    const float d = mx * (1.0f / 7.0f), inv = mx > 0.0f ? 7.0f / mx : 0.0f;
    int32_t sum = 0;
    for (uint32_t i = 0; i < 32u; ++i) {
        int32_t q = q2_q8_round(x[i], inv);
        if (q < -8) q = -8;
        if (q > 7) q = 7;
        sum += q;
        if ((i & 1u) == 0u) packed[i >> 1] = static_cast<uint8_t>(q) & 0xFu;
        else packed[i >> 1] |= static_cast<uint8_t>((static_cast<uint8_t>(q) & 0xFu) << 4);
    }
    *scale = d;
    *scale_sum = d * static_cast<float>(sum);
}
VJ_Q2_HD void q2_quant_q8_block(const float x[32], int8_t q[32], float* scale, int32_t* sum) {
    float mx = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) mx = fmaxf(mx, fabsf(x[i]));
    const float inv = q2_q8_inv(mx);
    int32_t s = 0;
    for (uint32_t i = 0; i < 32u; ++i) {
        const int32_t c = q2_q8_round(x[i], inv);
        q[i] = static_cast<int8_t>(c);
        s += c;
    }
    *scale = q2_q8_scale(mx);
    *sum = s;
}

// Inverse stripe permutation shared with vj_ds41_k7_gu / k7_down (source element -> byte position).
VJ_Q2_HD uint32_t q2_perm_stripe(uint32_t e) {
    const uint32_t j = (e & 3u) + 4u * (e >> 4);
    const uint32_t k = (e & 15u) >> 2;
    return 4u * j + k;
}
// Inverse nibble permutation for the shared W4 slot 6 (source element -> byte position).
VJ_Q2_HD uint32_t q2_perm_nibble(uint32_t e) {
    const uint32_t j = 2u * (e >> 3) + (e & 1u);
    const uint32_t k = (e >> 1) & 3u;
    return 4u * j + k;
}

// Host replay of one row dot over a row-interleaved VJ_Q2_DOT8 image (identical arithmetic to the kernel).
#ifndef __HIP__
inline float q2_dot_row_host(const uint8_t* row, uint32_t cols,
                             const uint32_t* xwords, const float* xfs) {
    if (!row || !xwords || !xfs || cols == 0u || (cols & 31u) != 0u) return 0.0f;
    const uint32_t nblk = cols >> 5;
    const uint8_t* meta = row + static_cast<size_t>(nblk) * 8u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nblk; ++b) {
        uint32_t w0, w1, mt;
        memcpy(&w0, row + static_cast<size_t>(b) * 8u, 4);
        memcpy(&w1, row + static_cast<size_t>(b) * 8u + 4u, 4);
        memcpy(&mt, meta + static_cast<size_t>(b >> 1) * 4u, 4);
        const uint32_t* xw = xwords + static_cast<size_t>(b) * 4u;
        const int32_t dot = q2_dot_block(w0, w1, xw[0], xw[1], xw[2], xw[3]);
        acc = q2_block_acc(mt, xfs[2u * b], xfs[2u * b + 1u], dot, acc);
    }
    return acc;
}
#endif

}  // namespace vjds41q2

// ================================================================================================
// gfx906 device code
// ================================================================================================
#if defined(__HIP__) || defined(__HIPCC__)

namespace vjds41q2 {
namespace dev {

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;

template <typename T>
VJ_Q2_DEV GPtr<T> gptr(uint64_t va) { return reinterpret_cast<GPtr<T>>(va); }

VJ_Q2_DEV uint64_t uniform_u64(uint64_t v) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}
VJ_Q2_DEV float uniform_f32(float v) {
    return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(v)));
}
VJ_Q2_DEV __amdgpu_buffer_rsrc_t make_srd(uint64_t base) {
    const uint64_t u = uniform_u64(base);
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
}
VJ_Q2_DEV uint2 ld_b64(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(r, off, 0u, 3u));
}
VJ_Q2_DEV uint32_t ld_b32(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0u, 3u);
}
VJ_Q2_DEV uint4 ld_b128(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 3u));
}
VJ_Q2_DEV uint32_t ld_b16(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, 3u);
}

VJ_Q2_DEV float sum32(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F));
    return v;
}
VJ_Q2_DEV float max32(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F)));
    return v;
}
VJ_Q2_DEV int32_t sum32_i32(int32_t v) {
    v += __builtin_amdgcn_ds_swizzle(v, 0x401F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x201F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x101F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x081F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x041F);
    return v;
}
VJ_Q2_DEV void mark_status(uint64_t status_va) {
    if (status_va != 0ull) atomicOr(gptr<uint32_t>(status_va), 1u);
}

VJ_Q2_DEV float h2f(uint32_t h) { return q2_f16_to_f32(static_cast<uint16_t>(h & 0xFFFFu)); }

VJ_Q2_DEV int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
VJ_Q2_DEV int32_t dot_q4_bias_lo(const uint4 w, const uint4 xa) {
    const uint32_t x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    int32_t d = sdot4(x0 & 0x0F0F0F0Fu, xa.x, 0);
    d = sdot4((x0 >> 4) & 0x0F0F0F0Fu, xa.y, d);
    d = sdot4(x1 & 0x0F0F0F0Fu, xa.z, d);
    d = sdot4((x1 >> 4) & 0x0F0F0F0Fu, xa.w, d);
    return d;
}
VJ_Q2_DEV int32_t dot_q4_bias_hi(const uint4 w, const uint4 xb, int32_t d) {
    const uint32_t x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
    d = sdot4(x2 & 0x0F0F0F0Fu, xb.x, d);
    d = sdot4((x2 >> 4) & 0x0F0F0F0Fu, xb.y, d);
    d = sdot4(x3 & 0x0F0F0F0Fu, xb.z, d);
    d = sdot4((x3 >> 4) & 0x0F0F0F0Fu, xb.w, d);
    return d;
}

VJ_Q2_DEV void q2_gu_body(const K7Q2Args& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t dim = a.dim, inter = a.inter;
    const bool shared_last = (a.flags & vjds41spec::kK7Q2SharedLast) != 0u;  // DSpark mtp slots: shared expert sits at slot slots-1
    const bool fuse_q = (a.flags & vjds41spec::kK7Q2FuseQ) != 0u;
    const bool need_shared = a.slots > 6u || (shared_last && a.slots >= 2u);
    const uint32_t shared_slot = shared_last ? (a.slots - 1u) : 6u;
    if (dim == 0u || dim > 5120u || (dim & 63u) != 0u || inter == 0u || (inter & 31u) != 0u ||
        a.slots == 0u || a.slots > kSlotsMax || (shared_last && a.slots < 2u) ||
        a.experts == 0u || !(a.swiglu_limit > 0.0f) ||
        a.q2_stride < (dim >> 5) * 8u + (dim >> 6) * 4u || a.gate_img == 0ull || a.up_img == 0ull ||
        a.expert_stride == 0ull || a.xq == 0ull || (!fuse_q && a.xs == 0ull) || a.idx == 0ull ||
        a.eaq == 0ull || a.eas == 0ull || a.easum == 0ull ||
        (need_shared && (a.sh_gate_img == 0ull || a.sh_up_img == 0ull ||
                         (!fuse_q && (a.sh_xq == 0ull || a.sh_xs == 0ull || a.sh_xsum == 0ull)) ||
                         a.w4_stride < dim / 2u + (dim >> 5) * 2u))) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    const uint32_t nblk = dim >> 5;
    const uint32_t nblk_out = inter >> 5;
    const uint32_t slot = blockIdx.x / nblk_out;
    const uint32_t oblk = blockIdx.x - slot * nblk_out;
    if (slot >= a.slots || oblk >= nblk_out) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    const bool shared = (slot == shared_slot);

    uint32_t eid = 0u;
    if (!shared) {
        const int32_t eid_raw = gptr<const int32_t>(a.idx)[slot];
        if (eid_raw < 0) {
            // VEGAJET_DS41_TOPP / VEGAJET_DS41_MAX_EXPERTS inactive tail slot: no weight reads, clean zero contribution.
            if (tid < 32u) gptr<int8_t>(a.eaq)[static_cast<uint64_t>(slot) * inter + oblk * 32u + tid] = 0;
            if (tid == 0u) {
                const uint64_t oi = static_cast<uint64_t>(slot) * nblk_out + oblk;
                gptr<float>(a.eas)[oi] = 0.0f;
                gptr<int32_t>(a.easum)[oi] = 0;
            }
            return;
        }
        eid = static_cast<uint32_t>(eid_raw);
        if (eid >= a.experts) {
            if (tid == 0u) mark_status(a.status);
            return;
        }
    }

    // Padded LDS staging: routed Q2 uses 4 code words + float2 meta per 32-block (8 words), while
    // shared W4 uses 32 B Q8 codes + f32 scale + i32 sum (12 words).  A common 12-word stride
    // lets the fused path quantise fr directly without a second activation image or launch.
    __shared__ __align__(16) uint32_t s_pack[kMaxBlocks * 12u];
    __shared__ float s_act[32];

    const uint32_t lane32 = tid & 31u;
    const uint32_t half = tid >> 5;
    const uint32_t ridx0 = half << 1;

    if (fuse_q) {
        // Fused Q path: xq is fr[dim].  Each half-wave owns a block and emits the one format
        // needed by this work-group (Q2 for routed slots, Q8 for the shared slot).  This is the
        // same round/max/sum math as the standalone producers, only the image destination is LDS.
        GPtr<const float> xp = gptr<const float>(a.xq);
        const uint32_t hw = tid >> 5;
        const uint32_t lane = lane32;
        for (uint32_t b = hw; b < nblk; b += 16u) {
            const float v = xp[b * 32u + lane];
            const float mx = max32(fabsf(v));
            if (shared) {
                const float inv = q2_q8_inv(mx);
                const int32_t code = q2_q8_round(v, inv);
                const int32_t sum_q8 = sum32_i32(code);
                reinterpret_cast<int8_t*>(s_pack)[b * 48u + lane] = static_cast<int8_t>(code);
                if (lane == 0u) {
                    s_pack[b * 12u + 8u] = __float_as_uint(q2_q8_scale(mx));
                    s_pack[b * 12u + 9u] = static_cast<uint32_t>(sum_q8);
                }
            } else {
                const float d = mx * (1.0f / 7.0f);
                const float inv = mx > 0.0f ? 7.0f / mx : 0.0f;
                int32_t code = q2_q8_round(v, inv);
                if (code < -8) code = -8;
                if (code > 7) code = 7;
                const int32_t sum_q4 = sum32_i32(code);
                if ((lane & 1u) == 0u) {
                    const float odd_v = xp[b * 32u + lane + 1u];
                    int32_t odd = q2_q8_round(odd_v, inv);
                    if (odd < -8) odd = -8;
                    if (odd > 7) odd = 7;
                    reinterpret_cast<uint8_t*>(s_pack)[b * 48u + (lane >> 1)] =
                        static_cast<uint8_t>((static_cast<uint32_t>(code) & 0xFu) |
                                             ((static_cast<uint32_t>(odd) & 0xFu) << 4));
                }
                if (lane == 0u) {
                    s_pack[b * 12u + 4u] = __float_as_uint(d);
                    s_pack[b * 12u + 5u] = __float_as_uint(d * static_cast<float>(sum_q4));
                }
            }
        }
    } else if (shared) {
        const uint32_t nwords = nblk * 8u;
        GPtr<const uint8_t> xp = gptr<const uint8_t>(a.sh_xq);
        for (uint32_t w = tid; w < nwords; w += kThreads) {
            const uint32_t b = w >> 3;
            const uint32_t j = w & 7u;
            const uint32_t base = 8u * (j >> 1) + (j & 1u);
            const uint32_t e0 = base, e1 = base + 2u, e2 = base + 4u, e3 = base + 6u;
            const uint32_t off = b * 32u;
            const uint32_t p0 = xp[off + e0], p1 = xp[off + e1], p2 = xp[off + e2], p3 = xp[off + e3];
            s_pack[b * 12u + j] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        }
        if (tid < nblk) {
            s_pack[tid * 12u + 8u] = __float_as_uint(gptr<const float>(a.sh_xs)[tid]);
            s_pack[tid * 12u + 9u] = static_cast<uint32_t>(gptr<const int32_t>(a.sh_xsum)[tid]);
        }
    } else {
        GPtr<const uint32_t> xwp = gptr<const uint32_t>(a.xq);
        GPtr<const uint2> xsp = gptr<const uint2>(a.xs);
        const uint32_t nwords = nblk * 4u;
        for (uint32_t t = tid; t < nwords; t += kThreads)
            s_pack[(t >> 2) * 12u + (t & 3u)] = xwp[t];
        for (uint32_t b = tid; b < nblk; b += kThreads) {
            const uint2 sc = xsp[b];
            s_pack[b * 12u + 4u] = sc.x;
            s_pack[b * 12u + 5u] = sc.y;
        }
    }
    __syncthreads();

    if (shared) {
        const uint32_t code_bytes = nblk * 16u;
        const uint4* sb4 = reinterpret_cast<const uint4*>(s_pack);
        const __amdgpu_buffer_rsrc_t rs_g = make_srd(a.sh_gate_img);
        const __amdgpu_buffer_rsrc_t rs_u = make_srd(a.sh_up_img);
#pragma unroll 1
        for (uint32_t e = 0u; e < 2u; ++e) {
            const uint32_t ridx = ridx0 + e;
            const uint32_t roff = (oblk * 32u + ridx) * a.w4_stride;
            float gv = 0.0f;
#pragma unroll 1
            for (uint32_t phase = 0u; phase < 2u; ++phase) {
                const __amdgpu_buffer_rsrc_t rs = (phase == 0u) ? rs_g : rs_u;
                float acc = 0.0f;
                uint32_t b = lane32;
                uint4 wc = make_uint4(0u, 0u, 0u, 0u);
                uint32_t mc = 0u;
                if (b < nblk) {
                    wc = ld_b128(rs, roff + b * 16u);
                    mc = ld_b16(rs, roff + code_bytes + b * 2u);
                }
#pragma unroll 1
                while (b < nblk) {
                    const uint32_t bn = b + 32u;
                    uint4 wn = wc;
                    uint32_t mn = mc;
                    if (bn < nblk) {
                        wn = ld_b128(rs, roff + bn * 16u);
                        mn = ld_b16(rs, roff + code_bytes + bn * 2u);
                    }
                    int32_t dg = dot_q4_bias_lo(wc, sb4[3u * b]);
                    asm volatile("" ::: "memory");
                    dg = dot_q4_bias_hi(wc, sb4[3u * b + 1u], dg);
                    asm volatile("" ::: "memory");
                    const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[b * 12u + 8u]);
                    const float xs = __uint_as_float(xm.x);
                    dg -= 8 * static_cast<int32_t>(xm.y);
                    acc = fmaf(h2f(mc) * xs, static_cast<float>(dg), acc);
                    wc = wn; mc = mn; b = bn;
                }
                const float rv = sum32(acc);
                if (phase == 0u) gv = rv;
                else if (lane32 == 0u) s_act[ridx] = q2_swiglu(gv, rv, a.swiglu_limit);
            }
        }
    } else {
        const uint32_t code_bytes = nblk * 8u;
        const __amdgpu_buffer_rsrc_t rs_g = make_srd(a.gate_img + static_cast<uint64_t>(eid) * a.expert_stride);
        const __amdgpu_buffer_rsrc_t rs_u = make_srd(a.up_img + static_cast<uint64_t>(eid) * a.expert_stride);
#pragma unroll 1
        for (uint32_t e = 0u; e < 2u; ++e) {
            const uint32_t ridx = ridx0 + e;
            const uint32_t roff = (oblk * 32u + ridx) * a.q2_stride;
            float gv = 0.0f;
#pragma unroll 1
            for (uint32_t phase = 0u; phase < 2u; ++phase) {
                const __amdgpu_buffer_rsrc_t rs = (phase == 0u) ? rs_g : rs_u;
                float acc = 0.0f;
                uint32_t b = lane32;
                uint2 wc = make_uint2(0u, 0u);
                uint32_t mc = 0u;
                if (b < nblk) {
                    wc = ld_b64(rs, roff + b * 8u);
                    mc = ld_b32(rs, roff + code_bytes + (b >> 1) * 4u);
                }
#pragma unroll 1
                while (b < nblk) {
                    const uint32_t bn = b + 32u;
                    uint2 wn = wc;
                    uint32_t mn = mc;
                    if (bn < nblk) {
                        wn = ld_b64(rs, roff + bn * 8u);
                        mn = ld_b32(rs, roff + code_bytes + (bn >> 1) * 4u);
                    }
                    const uint4 xa = *reinterpret_cast<const uint4*>(&s_pack[b * 12u]);
                    const int32_t dot = q2_dot_block(wc.x, wc.y, xa.x, xa.y, xa.z, xa.w);
                    const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[b * 12u + 4u]);
                    acc = q2_block_acc(mc, __uint_as_float(xm.x), __uint_as_float(xm.y), dot, acc);
                    wc = wn; mc = mn; b = bn;
                }
                const float rv = sum32(acc);
                if (phase == 0u) gv = rv;
                else if (lane32 == 0u) s_act[ridx] = q2_swiglu(gv, rv, a.swiglu_limit);
            }
        }
    }
    __syncthreads();

    // Inline Q8 quantisation of this 32-row block, written pre-permuted for the routed k7_down consumer.
    const float v = s_act[lane32];
    const float mx = max32(fabsf(v));
    const float scale = q2_q8_scale(mx);
    const float inv = q2_q8_inv(mx);
    const int32_t code = q2_q8_round(v, inv);
    const int32_t isum = sum32_i32(code);
    if (tid < 32u) {
        const uint32_t p = shared ? q2_perm_nibble(tid) : q2_perm_stripe(tid);
        gptr<int8_t>(a.eaq)[static_cast<uint64_t>(slot) * inter + oblk * 32u + p] = static_cast<int8_t>(code);
        if (tid == 0u) {
            const uint64_t oi = static_cast<uint64_t>(slot) * nblk_out + oblk;
            gptr<float>(a.eas)[oi] = scale;
            gptr<int32_t>(a.easum)[oi] = isum;
        }
    }
}

}  // namespace dev
}  // namespace vjds41q2

extern "C" __global__ __launch_bounds__(512, 3)
void vj_ds41_k7_q2(const vjds41q2::K7Q2Args a) {
    vjds41q2::dev::q2_gu_body(a);
}

#undef VJ_Q2_HD
#undef VJ_Q2_DEV
#endif  // __HIP__ || __HIPCC__

#endif  // VJ_DS41_K7_Q2_HIP
