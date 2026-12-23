// SPDX-License-Identifier: AGPL-3.0-only
// Shared host / device numerics of the w30 DS41 fused kernels. Every arithmetic expression that a kernel uses lives
// here as a `VJ_FHD` (host + device) function, so `test/test_fused_parity.cpp` compiles the SAME code and can prove
// the kernels' arithmetic against a float64 transcription of `inference/model.py` + `vj_ds41_hc_math.hpp`.
//
// Reference semantics (bit-for-bit targets):
//   model.py RMSNorm          : var = mean(x^2) over the row; x * rsqrt(var + eps) * w,  eps = 1e-20 for DS41
//   model.py hc_mixes         : rsqrt = rsqrt(mean(x^2 over the whole flattened hc*dim) + norm_eps); mixes = W x * rsqrt
//   model.py hc_pre           : y[d] = sum_k pre[k] * x[k][d]
//   model.py hc_post          : y[k][d] = post[k] * f[d] + sum_j comb[j][k] * res[j][d]
//   kernel.py act_quant       : per-32 act quant, ue8m0 (power of two) scale, e4m3 RNE codes, amax floor 1e-4
//   vj_ds41_hc_math.hpp       : hc_split_sinkhorn (sigmoid pre/post, softmax rows + eps, 20 Sinkhorn sweeps)
//   VM quant_q8_32            : d = amax / 127, code = round(v * 127 / amax) clamped to [-127, 127], fp32 scale
//
// Reduction order is part of the ABI (ledger rule: never change a reduction tree). The canonical DS41 orders are:
//   * hc mixes GEMV  : per-lane 4-way unrolled partials over c = lane + 32*(j + 4*i), j = 0..3, combined (a0+a1)+(a2+a3)
//                      then a 5-level warp tree (lane 0 ^ 16, 8, 4, 2, 1).
//   * sum of squares : per-thread 4-way unrolled partials, warp tree, then a cross-warp tree in lane order.
// Both are reproduced verbatim by the parity harness through `vj_hc_dot_lane` / `vj_ss_lane`.
#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(__HIPCC__)
#define VJ_FHD __host__ __device__ __forceinline__
#define VJ_HD_ONLY __device__
// Address-space-1 (global) pointers: a plain dereference of these emits `global_load_*` / `global_store_*`
// rather than a generic `flat_load_*` / `flat_store_*`, which the strict gfx906 gate rejects (flat_ops == 0).
// Host builds see plain pointers so the CPU parity harness still compiles the same header.
template <class T> using VJG  = T __attribute__((address_space(1)))*;
template <class T> using VJGC = const T __attribute__((address_space(1)))*;
#else
#define VJ_FHD inline
#define VJ_HD_ONLY
#include <string.h>
template <class T> using VJG  = T*;
template <class T> using VJGC = const T*;
#endif

template <class T>
VJ_FHD VJG<T> vjg(uint64_t va) { return reinterpret_cast<VJG<T>>(va); }
template <class T>
VJ_FHD VJGC<T> vjgc(uint64_t va) { return reinterpret_cast<VJGC<T>>(va); }

// Ledger BAR0 rule: drain this thread's VMEM stores, then a SYSTEM-scope fence (gfx906 lowers
// __threadfence_system() to buffer_wbinvl1_vol), on the flag-publishing thread only. A RELEASE fence is not
// sufficient on this toolchain (w30 fence probe).
VJ_HD_ONLY inline void ar_fence_system() {
#if defined(__HIPCC__)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __threadfence_system();
#endif
}

namespace vjf {

// ---- constants -------------------------------------------------------------------------------------------------
constexpr uint32_t kHc = 4u;          // hc_mult of DS41 (vj_ds41_hc_math.hpp is hc_mult 4 only)
constexpr uint32_t kMix = 24u;        // (2 + hc) * hc
constexpr uint32_t kQ8Block = 32u;    // act quant block
constexpr uint32_t kThreads = 256u;   // every w30 kernel runs 256-thread workgroups

template <typename Args>
VJ_FHD void hc_verify_row(Args& a, uint32_t m) {
    const uint32_t off = m * a.dim;
    a.x += off * 16u;
    a.pre_in += m * 16u;
    a.pre += m * 16u;
    a.post += m * 16u;
    a.comb += m * 64u;
    if (a.y) a.y += off * 4u;
    if (a.ybf16) a.ybf16 += off * 2u;
    if (a.yq8) a.yq8 += off;
    if (a.yq8s) a.yq8s += off / 8u;
    if (a.yq1) a.yq1 += off / 32u * 36u;
    a.status += m * 4u;
}

// Verify streams the collapse twice: vector lanes for RMS, scalar lanes for Q8.
// Keep the pairwise grouping identical in both passes and in CPU replay.
VJ_FHD float hc_verify_collapse(float a, float b, float c, float d,
                                float x, float y, float z, float w) {
    return (a * x + b * y) + (c * z + d * w);
}

// ---- bf16 ------------------------------------------------------------------------------------------------------
VJ_FHD float bf2f(uint16_t h) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(float, static_cast<uint32_t>(h) << 16);
#else
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
#endif
}
VJ_FHD uint32_t as_u32(float f) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(uint32_t, f);
#else
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
#endif
}
VJ_FHD float as_f32(uint32_t u) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(float, u);
#else
    float f;
    memcpy(&f, &u, 4);
    return f;
#endif
}
// fp32 -> bf16, round to nearest even, NaN quieted (vj_ds41_f32_to_bf16's exact rule)
VJ_FHD uint16_t f2bf(float f) {
    uint32_t u = as_u32(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
VJ_FHD float absf(float x) { return as_f32(as_u32(x) & 0x7fffffffu); }
VJ_FHD float pow2i(int e) { return as_f32(static_cast<uint32_t>(e + 127) << 23); }

// ---- fp16 (the Q8_1 canonical block stores d and s as fp16, and the VM's Q8 scale plane is fp32) ----------------
// IEEE binary16 round-to-nearest-even + exact widening, identical on host and device (matches
// __float2half_rn / __half2float used by the direct-push header on gfx906, including subnormals).
VJ_FHD uint16_t f2h(float f) {
    const uint32_t u = as_u32(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    uint32_t m = u & 0x7fffffu;
    if (exp == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (m ? 0x200u : 0u));
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        m |= 0x800000u;
        const uint32_t sh = static_cast<uint32_t>(14 - e);
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (r & 1u))) ++r;  // RNE
        return static_cast<uint16_t>(sign | r);
    }
    uint32_t r = (static_cast<uint32_t>(e) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;  // RNE
    return static_cast<uint16_t>(sign | r);
}
VJ_FHD float h2f(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0x1fu) return as_f32(sign | 0x7f800000u | (m << 13));
    if (e == 0u) {
        if (m == 0u) return as_f32(sign);
        e = 113u;  // fp32 bias - 14 (fp16 subnormal unit is 2^-24): (m * 2^-24) normalised
        while ((m & 0x400u) == 0u) { m <<= 1u; --e; }
        return as_f32(sign | (e << 23) | ((m & 0x3ffu) << 13));
    }
    return as_f32(sign | ((e + 112u) << 23) | (m << 13));
}

// ---- loads -----------------------------------------------------------------------------------------------------
// `kGlc = true` marks a buffer that another kernel (or a peer card) wrote: it is read with `glc` (+`slc`) so no stale
// L1 line can serve it. Ledger rule: never read a mutable byte with a caching load -- a launch boundary does not
// invalidate the vector L1, so a plain load of a buffer the previous layer wrote is a silent correctness bug.
// Read-only operands (weights, gammas, bases) and LDS arrays use the plain path.
template <bool kGlc>
VJ_FHD float ld_f32(VJGC<float> p) {
#if defined(__HIPCC__)
    if (kGlc) return __builtin_nontemporal_load(p);  // AS1 + nontemporal -> global_load_dword glc slc
    return *p;
#else
    (void)kGlc;
    return *p;
#endif
}
// Raw u32 mutable load (the FP16-wire receive buffer words are packed pairs, not floats).
template <bool kGlc>
VJ_FHD uint32_t ld_u32(VJGC<uint32_t> p) {
#if defined(__HIPCC__)
    if (kGlc) return __builtin_nontemporal_load(p);  // global_load_dword glc slc
    return *p;
#else
    (void)kGlc;
    return *p;
#endif
}

// One `global_load_dwordx4 glc slc` (4 mutable floats at once). Handing the scheduler a single wide load keeps the
// register cost of a `glc` read at 4 VGPR; 32 scalar `glc` loads in an unrolled 32-block loop cost 90 VGPR and blew
// the 64-VGPR gate on this hardware.
struct F4 { float x, y, z, w; };
template <bool kGlc>
VJ_FHD F4 ld4_f32(VJGC<float> p) {
    F4 r;
#if defined(__HIPCC__)
    if (kGlc) {
        using U4 = uint32_t __attribute__((ext_vector_type(4)));
        const U4 w = __builtin_nontemporal_load(reinterpret_cast<VJGC<U4>>(reinterpret_cast<uint64_t>(p)));
        r.x = as_f32(w.x); r.y = as_f32(w.y); r.z = as_f32(w.z); r.w = as_f32(w.w);
        return r;
    }
#else
    (void)kGlc;
#endif
    r.x = p[0]; r.y = p[1]; r.z = p[2]; r.w = p[3];
    return r;
}

// ---- e4m3 (ue8m0-scaled act quant) -----------------------------------------------------------------------------
// nearest e4m3fn value (RNE, input already clamped to +-448), as vj_mla_olora_sliding_delta.hip's e4m3_rne
VJ_FHD float e4m3_rne(float v) {
    const float a = absf(v);
    const uint32_t bits = as_u32(a);
    const int e = static_cast<int>((bits >> 23) & 0xffu) - 127;
    int qe = e - 3;
    if (qe < -9) qe = -9;  // subnormal quantum 2^-9
    const float q = pow2i(qe);
    const float r = rintf(a / q) * q;
    return v < 0.0f ? -r : r;
}
VJ_FHD uint8_t e4m3_code(float r) {  // r is an exact e4m3fn value
    const uint32_t s = r < 0.0f ? 0x80u : 0u;
    const float a = absf(r);
    if (a == 0.0f) return static_cast<uint8_t>(s);
    const int e = static_cast<int>((as_u32(a) >> 23) & 0xffu) - 127;
    if (e < -6) return static_cast<uint8_t>(s | static_cast<uint32_t>(rintf(a * 512.0f)));
    const uint32_t m = static_cast<uint32_t>(rintf((a / pow2i(e) - 1.0f) * 8.0f));
    return static_cast<uint8_t>(s | (static_cast<uint32_t>(e + 7) << 3) | m);
}
VJ_FHD float dec_e4m3(uint8_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    const float mag = e == 0u ? static_cast<float>(m) * (1.0f / 512.0f)
                              : (1.0f + static_cast<float>(m) * 0.125f) * pow2i(static_cast<int>(e) - 7);
    return (b & 0x80u) ? -mag : mag;
}
VJ_FHD float dec_e8m0(uint8_t b) { return as_f32(b == 0u ? 0x00400000u : (static_cast<uint32_t>(b) << 23)); }

// act_quant for one 32 block (kernel.py act_quant, round_scale=True, inplace=True), split into the passes a
// register-tight kernel needs: quant_block32_ce = amax -> power-of-two scale exponent, quant_block32_elem = the e4m3
// round-trip of one element. quant_block32() applies both over a 32-float array and is what the parity harness uses,
// so the two-pass kernel form can never drift from it.
// exponent-only form (cheaper in a kernel that keeps one accumulator): ceil(log2(amax / 448)) with the 1e-4 floor
VJ_FHD int quant_block32_ce(float amax_raw) {
    const float amax = amax_raw > 1e-4f ? amax_raw : 1e-4f;
    const uint32_t b = as_u32(amax * (1.0f / 448.0f));
    return static_cast<int>((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
}
VJ_FHD float quant_block32_elem(float x, float s) {
    float t = x / s;
    t = t > 448.0f ? 448.0f : (t < -448.0f ? -448.0f : t);
    return e4m3_rne(t) * s;
}
VJ_FHD uint8_t quant_block32_code(float x, float s) {
    float t = x / s;
    t = t > 448.0f ? 448.0f : (t < -448.0f ? -448.0f : t);
    return e4m3_code(e4m3_rne(t));
}
// returns the e8m0 scale byte and overwrites x[0..31] with the dequantised (exact e4m3) values.
VJ_FHD uint8_t quant_block32(float* x, uint8_t* codes) {
    const int ce = quant_block32_ce([&] {
        float m = 0.0f;
        for (int i = 0; i < 32; ++i) m = absf(x[i]) > m ? absf(x[i]) : m;
        return m;
    }());
    const float s = pow2i(ce);
    for (int i = 0; i < 32; ++i) {
        if (codes) codes[i] = quant_block32_code(x[i], s);
        x[i] = quant_block32_elem(x[i], s);
    }
    return static_cast<uint8_t>(ce + 127);
}

// ---- Q8 (the VM's quant_q8_32 convention: d = amax / 127, codes clamped to [-127, 127]) ------------------------
VJ_FHD float q8_scale(float amax) { return amax * (1.0f / 127.0f); }
VJ_FHD int8_t q8_code(float v, float amax) {
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const float r = rintf(v * inv);
    const int32_t i = static_cast<int32_t>(r);
    return static_cast<int8_t>(i > 127 ? 127 : (i < -127 ? -127 : i));
}

// ---- canonical reduction helpers (identical on host and device) -------------------------------------------------
// One lane's share of a dot product of length `cols` (cols % 128 == 0 in the DS41 shapes): 4 accumulators over
// c = lane + 32*(j + 4*i), combined (a0 + a1) + (a2 + a3), then a 5-level 32-lane tree.
template <bool kGlc>
VJ_FHD float hc_dot_lane(VJGC<float> x, VJGC<float> row, uint32_t cols, uint32_t lane) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint32_t c = lane;
    for (; c + 96u < cols; c += 128u) {
        a0 = ld_f32<kGlc>(x + c) * ld_f32<false>(row + c) + a0;
        a1 = ld_f32<kGlc>(x + c + 32u) * ld_f32<false>(row + c + 32u) + a1;
        a2 = ld_f32<kGlc>(x + c + 64u) * ld_f32<false>(row + c + 64u) + a2;
        a3 = ld_f32<kGlc>(x + c + 96u) * ld_f32<false>(row + c + 96u) + a3;
    }
    for (; c < cols; c += 32u) a0 = ld_f32<kGlc>(x + c) * ld_f32<false>(row + c) + a0;
    return (a0 + a1) + (a2 + a3);
}
// Host-side mirror of the device's 32-lane tree: `part[0..31]` -> lane 0's total.
VJ_FHD float hc_dot_tree_host(float* part) {
    for (uint32_t stride = 16u; stride >= 1u; stride >>= 1u)
        for (uint32_t l = 0; l < stride; ++l) part[l] += part[l + stride];
    return part[0];
}
// One thread's share of a sum of squares / sum of the first `n` elements: 4-way unrolled, stride kThreads.
template <bool kGlc>
VJ_FHD float ss_lane(VJGC<float> x, uint32_t n, uint32_t tid, uint32_t stride_threads) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint32_t c = tid;
    for (; c + 3u * stride_threads < n; c += 4u * stride_threads) {
        const float v0 = ld_f32<kGlc>(x + c);
        const float v1 = ld_f32<kGlc>(x + c + stride_threads);
        const float v2 = ld_f32<kGlc>(x + c + 2u * stride_threads);
        const float v3 = ld_f32<kGlc>(x + c + 3u * stride_threads);
        a0 = v0 * v0 + a0;
        a1 = v1 * v1 + a1;
        a2 = v2 * v2 + a2;
        a3 = v3 * v3 + a3;
    }
    for (; c < n; c += stride_threads) {
        const float v = ld_f32<kGlc>(x + c);
        a0 = v * v + a0;
    }
    return (a0 + a1) + (a2 + a3);
}
// Shared-memory (LDS) form: plain generic pointer so the compiler emits ds_read_* (not a flat_load / global_load).
VJ_FHD float ss_lane_shared(const float* x, uint32_t n, uint32_t tid, uint32_t stride_threads) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint32_t c = tid;
    for (; c + 3u * stride_threads < n; c += 4u * stride_threads) {
        const float v0 = x[c];
        const float v1 = x[c + stride_threads];
        const float v2 = x[c + 2u * stride_threads];
        const float v3 = x[c + 3u * stride_threads];
        a0 = v0 * v0 + a0; a1 = v1 * v1 + a1; a2 = v2 * v2 + a2; a3 = v3 * v3 + a3;
    }
    for (; c < n; c += stride_threads) {
        const float v = x[c];
        a0 = v * v + a0;
    }
    return (a0 + a1) + (a2 + a3);
}
// Host-side mirror of the device's cross-thread tree (warp tree then lane-ordered warp sums).
VJ_FHD float ss_tree_host(float* part, uint32_t threads) {
    for (uint32_t stride = threads >> 1; stride >= 1u; stride >>= 1u)
        for (uint32_t l = 0; l < stride; ++l) part[l] += part[l + stride];
    return part[0];
}

// ---- the three DS41 stencil stages that the fused kernels own ---------------------------------------------------
// hc_pre: y[d] = sum_k pre[k] * x[k][d] with x = [hc][dim] (the reference's torch.sum over dim 2).
template <bool kGlc>
VJ_FHD float hc_pre_elem(VJGC<float> xs, uint32_t dim, uint32_t d, VJGC<float> pre) {
    const float b0 = ld_f32<kGlc>(pre + 0u), b1 = ld_f32<kGlc>(pre + 1u);
    const float b2 = ld_f32<kGlc>(pre + 2u), b3 = ld_f32<kGlc>(pre + 3u);
    const float p0 = b0 * ld_f32<kGlc>(xs + d);
    const float p1 = b1 * ld_f32<kGlc>(xs + dim + d);
    const float p2 = b2 * ld_f32<kGlc>(xs + 2u * dim + d);
    const float p3 = b3 * ld_f32<kGlc>(xs + 3u * dim + d);
    return (p0 + p1) + (p2 + p3);
}
// hc_post: y[k] = post[k] * f + sum_j comb[j][k] * res[j] (comb is row j, column k).
template <bool kGlc>
VJ_FHD float hc_post_elem(VJGC<float> res, uint32_t dim, uint32_t d, VJGC<float> post,
                          VJGC<float> comb, float f, uint32_t k) {
    const float c0 = ld_f32<false>(comb + 0u * 4u + k) * ld_f32<kGlc>(res + d);
    const float c1 = ld_f32<false>(comb + 1u * 4u + k) * ld_f32<kGlc>(res + dim + d);
    const float c2 = ld_f32<false>(comb + 2u * 4u + k) * ld_f32<kGlc>(res + 2u * dim + d);
    const float c3 = ld_f32<false>(comb + 3u * 4u + k) * ld_f32<kGlc>(res + 3u * dim + d);
    return ld_f32<false>(post + k) * f + ((c0 + c1) + (c2 + c3));
}

}  // namespace vjf
