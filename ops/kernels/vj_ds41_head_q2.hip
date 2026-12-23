// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_head_q2 -- lean 2-bit (VJ_Q2_DOT8, group 64) DSpark draft LM head (gfx906).
//
// One launch per hidden row per rank: RmsF32(hidden, gamma) -> Sub4Activation (packed signed int4 +
// float2{scale, scale*sum}) staged in LDS, then a persistent 6-wave row stream over this rank's
// VJ_Q2_DOT8 vocab shard (zero-LUT bit-plane unpack into native v_dot8_i32_i4), local tropical argmax,
// a glc grid barrier, and an 8-byte BAR0 (float max, u32 global id) tropical argmax across the TP ranks.
//
// Weights are the planar VJ_Q2_DOT8 group-64 image produced by quant::pack_f32_to_vj_sub4 (and by
// core/quant_repacker.hpp's WeightStreamer transcode):
//   w  (code plane):  per 32-weight block two uint32 words (8 B), row stride dim/4 B;
//   ws (meta plane):  per 64-weight group one uint32 (fp16(scale) | fp16(zero) << 16), row stride dim/16 B.
// The four trailing zero guard words of the code plane are permitted but never read past the last block.
//
// The argument ABI is the same 160 B vjds41spec::HeadArgs as vj_ds41_head (w/ws reinterpreted as the two Q2
// planes).  Offline CPU replay (head_cpu_activation / head_cpu_row / head_cpu_local_pair) is compiled for
// host builds and shares the exact bit-plane dot + affine epilogue with the device kernel.
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

#include "ops/kernels/vj_ds41_spec_abi.hpp"

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "ops/kernels/vj_vm_ar.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#define VJ_HQ2_DEV __device__ __forceinline__
#define VJ_HQ2_HD __host__ __device__ __forceinline__
#define VJ_HQ2_CPU 0
#else
#define VJ_HQ2_DEV inline
#define VJ_HQ2_HD inline
#define VJ_HQ2_CPU 1
#endif

namespace vjds41headq2 {

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kMaxBlocks = 256u;   // dim <= 8192
constexpr uint32_t kMaxWgs = 360u;
constexpr uint64_t kTimeoutTicks = 200000000ull;
// Two-stage screen (VJ_DS41_HEAD_Q2_SCREEN=1): top-256 per position, M = 1..6, dim <= 5120.
constexpr uint32_t kScreenTopK = 256u;
constexpr uint32_t kScreenMaxM = 6u;
constexpr uint32_t kScreenMaxBlocks = 160u;   // dim <= 5120 (fits the 6-wave LDS budget)
constexpr uint64_t kScreenPeerBankBytes = vjds41spec::kHeadScreenPeerBankBytes;  // >= 6 * 256 * 8 = 12288 B, ping-ponged by (epoch & 1)

VJ_HQ2_HD uint32_t as_u32(float f) {
#if VJ_HQ2_CPU
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
#else
    return __float_as_uint(f);
#endif
}
VJ_HQ2_HD float as_f32(uint32_t u) {
#if VJ_HQ2_CPU
    float f;
    memcpy(&f, &u, 4);
    return f;
#else
    return __uint_as_float(u);
#endif
}

// Order-preserving tropical key: NaN loses to every number, -0 == +0, ties break by the
// smaller global vocabulary id (the low 32 bits hold ~id so a larger key is a better pair).
VJ_HQ2_HD uint64_t head_key64(float v, uint32_t id) {
    uint32_t u = as_u32(v);
    uint32_t k;
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        k = 0u;                              // NaN: below -inf (and never beats a finite logit)
    } else {
        if (u == 0x80000000u) u = 0u;        // canonicalize -0 to +0
        k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }
    return (static_cast<uint64_t>(k) << 32) | static_cast<uint64_t>(~id);
}

// ---- zero-LUT VJ_Q2_DOT8 bit-plane unpack + native v_dot8_i32_i4 -----------------------------------------
// Pack the low nibbles of eight bytes (four in a, four in b) into one 8-nibble int4 word.
VJ_HQ2_HD uint32_t q2_compact(uint32_t a, uint32_t b) {
    a &= 0x0f0f0f0fu;
    b &= 0x0f0f0f0fu;
    a = (a | (a >> 4)) & 0x00ff00ffu;
    b = (b | (b >> 4)) & 0x00ff00ffu;
    return ((a | (a >> 8)) & 65535u) | (((b | (b >> 8)) & 65535u) << 16);
}

VJ_HQ2_HD int32_t q2_sdot8(uint32_t a, uint32_t b, int32_t c) {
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

// One 32-weight Q2 block x 32 signed int4 activation codes (x0..x3 are the packed nibble words,
// low nibble = even column).  Same zero-LUT bit-plane unpack as vj_ds41_k7_q2.
VJ_HQ2_HD int32_t q2_dot_block(uint32_t w0, uint32_t w1,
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
VJ_HQ2_HD float q2_f16_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) bits = sign;
        else {
            exp = 127u - 14u;
            while ((frac & 0x400u) == 0u) { frac <<= 1; --exp; }
            frac &= 0x3FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return as_f32(bits);
#endif
}

// Affine Q2 block epilogue: w_scale * (x_scale * dot - w_zero * x_scale_sum), accumulated with fmaf.
VJ_HQ2_HD float q2_block_acc(uint32_t meta, float xsc, float xss, int32_t dot, float acc) {
    const float wsc = q2_f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
    const float wzp = q2_f16_to_f32(static_cast<uint16_t>(meta >> 16));
    return fmaf(wsc, fmaf(xsc, static_cast<float>(dot), -wzp * xss), acc);
}

// ---- tropical (max, +) semiring 8-byte record --------------------------------------------------------------
VJ_HQ2_HD bool head_wins(float av, uint32_t ai, float bv, uint32_t bi) {
    const uint32_t ab = as_u32(av), bb = as_u32(bv);
    const bool an = (ab & 0x7fffffffu) > 0x7f800000u;
    const bool bn = (bb & 0x7fffffffu) > 0x7f800000u;
    if (an || bn) return an != bn ? bn : ai < bi;
    return av > bv || (av == bv && ai < bi);
}
VJ_HQ2_HD void head_merge(float& v, uint32_t& i, float ov, uint32_t oi) {
    if (head_wins(ov, oi, v, i)) { v = ov; i = oi; }
}
VJ_HQ2_HD void head_seed(float& v, uint32_t& i, uint32_t row0) { v = -INFINITY; i = row0; }

// ---------------------------------------------------------------------------------------------------------
// Offline CPU replay of the kernel arithmetic (host builds and tests/test_ds41_head_q2_cpu.cpp)
// ---------------------------------------------------------------------------------------------------------
#if VJ_HQ2_CPU

inline int32_t rne_local(float v) { return static_cast<int32_t>(nearbyintf(v)); }

// Mirror the kernel's activation staging: 64-lane wave RMS sum (c = lane; c < dim; c += 64, fmaf) and
// per-32 Sub4 quantisation: d = max|v| / 7, code = rne(clamp(v * (7/mx), -8, 7)),
// q byte = (even & 0xf) | (odd & 0xf) << 4, sc = {d, d * sum(codes)}.
inline void head_cpu_activation(const vjds41spec::HeadArgs& a, uint32_t* xwords, float* xsc) {
    const uint32_t dim = a.dim, nb = dim >> 5;
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.x));
    const float* g = a.gamma ? reinterpret_cast<const float*>(static_cast<uintptr_t>(a.gamma)) : nullptr;
    float lanes[64];
    for (uint32_t l = 0; l < 64u; ++l) {
        float ss = 0.0f;
        for (uint32_t c = l; c < dim; c += 64u) ss = fmaf(x[c], x[c], ss);
        lanes[l] = ss;
    }
    for (uint32_t mask = 32u; mask != 0u; mask >>= 1u) {
        float tmp[64];
        for (uint32_t l = 0; l < 64u; ++l) tmp[l] = lanes[l] + lanes[l ^ mask];
        for (uint32_t l = 0; l < 64u; ++l) lanes[l] = tmp[l];
    }
    const float inv = 1.0f / sqrtf(lanes[0] / static_cast<float>(dim) + a.eps);
    uint8_t* bytes = reinterpret_cast<uint8_t*>(xwords);
    for (uint32_t b = 0; b < nb; ++b) {
        float v[32];
        float mx = 0.0f;
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t c = (b << 5) + s;
            float val = (x[c] * inv);
            if (g) val = val * g[c];
            v[s] = val;
            const float av = fabsf(val);
            if (av > mx) mx = av;
        }
        const float d = mx * (1.0f / 7.0f);
        const float id = mx > 0.0f ? (7.0f / mx) : 0.0f;
        int32_t code[32];
        float sum = 0.0f;
        for (uint32_t s = 0; s < 32u; ++s) {
            int32_t c = rne_local(v[s] * id);
            if (c > 7) c = 7;
            if (c < -8) c = -8;
            code[s] = c;
            sum += static_cast<float>(c);
        }
        for (uint32_t s = 0; s < 32u; s += 2u) {
            const uint32_t lo = static_cast<uint32_t>(code[s]) & 0xFu;
            const uint32_t hi = static_cast<uint32_t>(code[s + 1u]) & 0xFu;
            bytes[b * 16u + (s >> 1)] = static_cast<uint8_t>(lo | (hi << 4));
        }
        xsc[2u * b] = d;
        xsc[2u * b + 1u] = d * sum;
    }
}

// Mirror one output row dot over the planar VJ_Q2_DOT8 image [w code plane | ws metadata plane].
inline float head_cpu_row(const vjds41spec::HeadArgs& a, const uint32_t* xwords, const float* xsc, uint32_t row) {
    const uint32_t dim = a.dim, nb = dim >> 5;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(a.w));
    const uint32_t* m = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(a.ws));
    const uint32_t* wr = w + static_cast<size_t>(row) * nb * 2u;
    const uint32_t* mr = m + static_cast<size_t>(row) * (nb >> 1);
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t w0 = wr[2u * b], w1 = wr[2u * b + 1u];
        const uint32_t* xb = xwords + b * 4u;
        const int32_t dot = q2_dot_block(w0, w1, xb[0], xb[1], xb[2], xb[3]);
        acc = q2_block_acc(mr[b >> 1], xsc[2u * b], xsc[2u * b + 1u], dot, acc);
    }
    return acc;
}

inline void head_cpu_local_pair(const vjds41spec::HeadArgs& a, float* best_v, uint32_t* best_i) {
    uint32_t xwords[256u * 4u];
    float xsc[256u * 2u];
    head_cpu_activation(a, xwords, xsc);
    float v;
    uint32_t i;
    head_seed(v, i, a.row0);
    for (uint32_t r = 0; r < a.rows; ++r) head_merge(v, i, head_cpu_row(a, xwords, xsc, r), a.row0 + r);
    *best_v = v;
    *best_i = i;
}

// Select the top-k pairs of a score row [rows] with global ids row0+r, ordered by head_key64
// descending (the exact order of the device radix-select / rank-sort stage).
inline void head_cpu_select_top_rows(const float* scores, uint32_t rows, uint32_t row0, uint32_t topk,
                                     float* out_v, uint32_t* out_id) {
    const uint32_t n = rows < topk ? rows : topk;
    uint64_t prev = 0ull;
    bool first = true;
    for (uint32_t k = 0; k < n; ++k) {
        uint64_t best = 0ull;
        uint32_t bi = row0;
        float bv = -INFINITY;
        bool have = false;
        for (uint32_t r = 0; r < rows; ++r) {
            const float v = scores[r];
            const uint32_t id = row0 + r;
            const uint64_t key = head_key64(v, id);
            if (!first && key >= prev) continue;
            if (!have || key > best) { have = true; best = key; bi = id; bv = v; }
        }
        out_v[k] = bv;
        out_id[k] = bi;
        prev = best;
        first = false;
    }
}

// Merge arbitrary (value, global id) candidate lists (e.g. the tp_n rank local top-k lists)
// into the global top-k with the same head_key64 order.
inline void head_cpu_select_top_pairs(const float* in_v, const uint32_t* in_id, uint32_t n, uint32_t topk,
                                      float* out_v, uint32_t* out_id) {
    const uint32_t m = n < topk ? n : topk;
    uint64_t prev = 0ull;
    bool first = true;
    for (uint32_t k = 0; k < m; ++k) {
        uint64_t best = 0ull;
        uint32_t bi = 0u;
        float bv = -INFINITY;
        bool have = false;
        for (uint32_t r = 0; r < n; ++r) {
            const uint64_t key = head_key64(in_v[r], in_id[r]);
            if (!first && key >= prev) continue;
            if (!have || key > best) { have = true; best = key; bi = in_id[r]; bv = in_v[r]; }
        }
        out_v[k] = bv;
        out_id[k] = bi;
        prev = best;
        first = false;
    }
}

// Offline CPU replay of one rank's screen pass for position m: Sub4 activation + Q2 row scores.
inline void head_cpu_screen_local(const vjds41spec::HeadArgs& a, uint32_t m, float* logits_out) {
    vjds41spec::HeadArgs am = a;
    am.x = a.x + static_cast<uint64_t>(m) * static_cast<uint64_t>(a.dim) * 4ull;
    uint32_t xwords[256u * 4u];
    float xsc[256u * 2u];
    head_cpu_activation(am, xwords, xsc);
    for (uint32_t r = 0; r < a.rows; ++r) logits_out[r] = head_cpu_row(am, xwords, xsc, r);
}

inline void head_cpu_screen_local_top(const vjds41spec::HeadArgs& a, uint32_t m, uint32_t topk,
                                      float* logits_scratch, float* out_v, uint32_t* out_id) {
    head_cpu_screen_local(a, m, logits_scratch);
    head_cpu_select_top_rows(logits_scratch, a.rows, a.row0, topk, out_v, out_id);
}
#endif  // VJ_HQ2_CPU

#if !VJ_HQ2_CPU
using SRD = __amdgpu_buffer_rsrc_t;
using GPF = float __attribute__((address_space(1)))*;
using GPCF = const float __attribute__((address_space(1)))*;
using GPU = uint32_t __attribute__((address_space(1)))*;
using GPCU = const uint32_t __attribute__((address_space(1)))*;

VJ_HQ2_DEV uint32_t umul24(uint32_t a, uint32_t b) { return __umul24(a, b); }
VJ_HQ2_DEV SRD make_srd(uint64_t va) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
}
VJ_HQ2_DEV uint2 ld64_stream(SRD r, uint32_t off) {
    return __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(r, off, 0u, 3u));
}
VJ_HQ2_DEV uint32_t ld32_stream(SRD r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0u, 3u);
}
template <int P>
VJ_HQ2_DEV float swz32(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), P));
}
VJ_HQ2_DEV float warp32_sum(float x) {
    x += swz32<0x401F>(x); x += swz32<0x201F>(x);
    x += swz32<0x101F>(x); x += swz32<0x081F>(x);
    return x + swz32<0x041F>(x);
}
VJ_HQ2_DEV float warp32_max(float x) {
    x = fmaxf(x, swz32<0x401F>(x)); x = fmaxf(x, swz32<0x201F>(x));
    x = fmaxf(x, swz32<0x101F>(x)); x = fmaxf(x, swz32<0x081F>(x));
    return fmaxf(x, swz32<0x041F>(x));
}
VJ_HQ2_DEV float wave_sum64(float x) {
    x += __shfl_xor(x, 32, 64); x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 8, 64);  x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 2, 64);  x += __shfl_xor(x, 1, 64);
    return x;
}
VJ_HQ2_DEV void note_timeout(uint64_t status_va, uint32_t site, uint32_t tag, uint32_t expected, uint32_t observed) {
    if (!status_va) return;
    GPU st = reinterpret_cast<GPU>(status_va);
    if (atomicCAS(st + 11u, 0u, (site << 24) | ((tag & 0xffu) << 16) | (expected & 0xffffu)) == 0u)
        atomicExch(st + 12u, observed);
    atomicOr(st, 2u);
}
VJ_HQ2_DEV bool abort_requested(uint64_t status_va) {
    if (!status_va) return false;
    return (__builtin_nontemporal_load(reinterpret_cast<GPCU>(status_va)) & 2u) != 0u;
}

// One-slot glc grid barrier (128 B: counter at +0, release sense at +64). All work-groups must call it.
__device__ __noinline__ void head_q2_grid_barrier(uint64_t bar_va, uint32_t nwg, uint32_t sense, uint64_t status_va) {
    GPU bar = reinterpret_cast<GPU>(bar_va);
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    if (threadIdx.x == 0u) {
        __threadfence();
        const uint32_t arrived = atomicAdd(bar, 1u) + 1u;
        if (arrived == nwg) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicExch(bar + 16u, sense);
        } else {
            const uint64_t t0 = vegajet::vmar::ar_clock();
            #pragma nounroll
            for (uint32_t spin = 0u;; ++spin) {
                const uint32_t cur = __builtin_nontemporal_load(bar + 16u);
                if (cur == sense) break;
                if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks ||
                    ((spin & 63u) == 63u && abort_requested(status_va))) {
                    note_timeout(status_va, vegajet::vmar::kSiteGridBarrier, 0u, sense, cur);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
}

// Release sequence: drain every store to the peer BAR0 mailbox, then a system-scope fence, THEN the UC flag.
VJ_HQ2_DEV void publish_pair(const vjds41spec::HeadArgs& a, float gv, uint32_t gi) {
    const uint32_t epoch = a.epoch, tp_n = a.tp_n, me = a.me;
    const uint64_t off = (static_cast<uint64_t>((epoch & 1u) * tp_n) + me) * 8ull;
    for (uint32_t c = 0u; c < tp_n; ++c) {
        const uint64_t dst = a.peer_pair[c] + off;
        vegajet::bar0::store_nt4(dst, as_u32(gv));
        vegajet::bar0::store_nt4(dst + 4ull, gi);
    }
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
    __threadfence_system();
    for (uint32_t c = 0u; c < tp_n; ++c)
        vegajet::bar0::store_nt4(a.peer_flag[c] + static_cast<uint64_t>(me) * 4ull, epoch);
    vegajet::bar0::drain_own_stores();
}

VJ_HQ2_DEV bool wait_and_fold(const vjds41spec::HeadArgs& a, float& gv, uint32_t& gi) {
    const uint32_t epoch = a.epoch, tp_n = a.tp_n, me = a.me;
    const uint64_t t0 = vegajet::vmar::ar_clock();
    for (uint32_t c = 0u; c < tp_n; ++c) {
        const uint64_t fva = a.peer_flag[me] + static_cast<uint64_t>(c) * 4ull;
        #pragma nounroll
        for (uint32_t spin = 0u;; ++spin) {
            const uint32_t fv = vegajet::bar0::load_nt4(fva);
            if (static_cast<int32_t>(fv - epoch) >= 0) break;
            if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks ||
                ((spin & 63u) == 63u && abort_requested(a.status))) {
                note_timeout(a.status, vegajet::vmar::kSiteHeadPeer, c, epoch, fv);
                return false;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __threadfence_system();
    const uint64_t rx = a.peer_pair[me] + static_cast<uint64_t>(epoch & 1u) * tp_n * 8ull;
    float bv = -INFINITY;
    uint32_t bi = 0xffffffffu;
    for (uint32_t c = 0u; c < tp_n; ++c) {
        const uint32_t vb = vegajet::bar0::load_nt4(rx + static_cast<uint64_t>(c) * 8ull);
        const uint32_t ib = vegajet::bar0::load_nt4(rx + static_cast<uint64_t>(c) * 8ull + 4ull);
        head_merge(bv, bi, as_f32(vb), ib);
    }
    gv = bv;
    gi = bi;
    return true;
}

extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_head_q2(const vjds41spec::HeadArgs a) {
    __shared__ __align__(16) uint4 s_act[kMaxBlocks];
    __shared__ float s_xsc[kMaxBlocks * 2u];
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];

    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t dim = a.dim, nb = dim >> 5, rows = a.rows, row0 = a.row0;

    if (dim == 0u || (dim & 63u) != 0u || dim > 8192u || nb > kMaxBlocks || a.x == 0ull || a.w == 0ull ||
        a.ws == 0ull || a.part == 0ull || a.out_next == 0ull || a.bar == 0ull || a.status == 0ull ||
        a.tp_n == 0u || a.tp_n > 4u || a.me >= a.tp_n) {
        if (tid == 0u && a.status) atomicOr(reinterpret_cast<GPU>(a.status), 1u);
        return;
    }
    if (a.tp_n > 1u && (a.peer_pair[a.me] == 0ull || a.peer_flag[a.me] == 0ull)) {
        for (uint32_t c = 0u; c < a.tp_n; ++c)
            if (a.peer_pair[c] == 0ull || a.peer_flag[c] == 0ull) {
                if (tid == 0u && a.status) atomicOr(reinterpret_cast<GPU>(a.status), 1u);
                return;
            }
    }

    // ---- activation: RMSNorm(hidden, gamma) -> Sub4 int4 codes + {scale, scale*sum} per 32 into LDS ----
    const GPCF xp = reinterpret_cast<GPCF>(a.x);
    const GPCF gp = a.gamma ? reinterpret_cast<GPCF>(a.gamma) : nullptr;
    const uint32_t lane64 = tid & 63u;
    float ss = 0.0f;
    for (uint32_t c = lane64; c < dim; c += 64u) {
        const float xv = __builtin_nontemporal_load(xp + c);
        ss = fmaf(xv, xv, ss);
    }
    const float inv = rsqrtf(wave_sum64(ss) / static_cast<float>(dim) + a.eps);
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < dim) {
            const float xv = __builtin_nontemporal_load(xp + c);
            v = xv * inv;
            if (gp) v = v * gp[c];
        }
        const float mx = warp32_max(fabsf(v));
        const float d = mx * (1.0f / 7.0f);
        const float id = mx > 0.0f ? (7.0f / mx) : 0.0f;
        int32_t code = 0;
        if (c < dim) {
            code = __float2int_rn(v * id);
            code = code > 7 ? 7 : (code < -8 ? -8 : code);
        }
        const uint32_t odd = __shfl_down(static_cast<uint32_t>(code) & 0xFu, 1u, 32u);
        float sum = static_cast<float>(code);
        sum += __shfl_xor(sum, 16, 32u);
        sum += __shfl_xor(sum, 8, 32u);
        sum += __shfl_xor(sum, 4, 32u);
        sum += __shfl_xor(sum, 2, 32u);
        sum += __shfl_xor(sum, 1, 32u);
        if ((sub & 1u) == 0u) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(&s_act[b]);
            dst[sub >> 1] = static_cast<uint8_t>((static_cast<uint32_t>(code) & 0xFu) | (odd << 4));
        }
        if (sub == 0u) {
            s_xsc[2u * b] = d;
            s_xsc[2u * b + 1u] = d * sum;
        }
    }
    __syncthreads();

    // ---- persistent row stream: VJ_Q2_DOT8 code + metadata planes, 0-LUT bit-plane dot, local argmax ----
    const SRD sw = make_srd(a.w);
    const SRD sm = make_srd(a.ws);
    const uint32_t wrow = dim >> 2;   // nb * 8 B
    const uint32_t mrow = dim >> 4;   // (nb / 2) * 4 B
    const uint32_t rstep = nwg << 3;
    const uint32_t wstep = umul24(rstep, wrow), mstep = umul24(rstep, mrow);
    uint32_t r = (wg << 3) + hw;
    uint32_t roff = umul24(r, wrow), moff = umul24(r, mrow);
    float bv = -INFINITY;
    uint32_t bi = 0xffffffffu;
    #pragma unroll 1
    for (; r < rows; r += rstep, roff += wstep, moff += mstep) {
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t b = sub; b < nb; b += 32u) {
            const uint2 wc = ld64_stream(sw, roff + (b << 3));
            const uint32_t meta = ld32_stream(sm, moff + ((b >> 1) << 2));
            const uint4 xa = s_act[b];
            const int32_t dot = q2_dot_block(wc.x, wc.y, xa.x, xa.y, xa.z, xa.w);
            acc = q2_block_acc(meta, s_xsc[2u * b], s_xsc[2u * b + 1u], dot, acc);
        }
        acc = warp32_sum(acc);
        if (sub == 0u) head_merge(bv, bi, acc, row0 + r);
    }

    // ---- per-work-group winner -> scratch -> grid barrier ------------------------------------------------
    if (sub == 0u) { s_bv[hw] = bv; s_bi[hw] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float wv;
        uint32_t wi;
        head_seed(wv, wi, row0);
        for (uint32_t k = 0u; k < 8u; ++k) head_merge(wv, wi, s_bv[k], s_bi[k]);
        GPF pv = reinterpret_cast<GPF>(a.part);
        GPU pi = reinterpret_cast<GPU>(a.part + static_cast<uint64_t>(nwg) * 4ull);
        pv[wg] = wv;
        pi[wg] = wi;
    }
    head_q2_grid_barrier(a.bar, nwg, a.epoch, a.status);
    if (wg != 0u) return;

    // ---- work-group 0 reduces every partial pair in parallel, then thread 0 does the BAR0 tropical fold ----
    float lv;
    uint32_t li;
    head_seed(lv, li, row0);
    {
        const GPCF pv = reinterpret_cast<GPCF>(a.part);
        const GPCU pi = reinterpret_cast<GPCU>(a.part + static_cast<uint64_t>(nwg) * 4ull);
        for (uint32_t i = tid; i < nwg; i += kThreads) {
            const float cv = __builtin_nontemporal_load(pv + i);
            const uint32_t ci = __builtin_nontemporal_load(pi + i);
            head_merge(lv, li, cv, ci);
        }
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
        const float ov = __shfl_xor(lv, static_cast<int>(off), 32);
        const uint32_t oi = __shfl_xor(li, static_cast<int>(off), 32);
        head_merge(lv, li, ov, oi);
    }
    if (sub == 0u) { s_bv[hw] = lv; s_bi[hw] = li; }
    __syncthreads();
    if (tid == 0u) {
        float gv;
        uint32_t gi;
        head_seed(gv, gi, row0);
        for (uint32_t k = 0u; k < 8u; ++k) head_merge(gv, gi, s_bv[k], s_bi[k]);
        if (a.tp_n > 1u) {
            const float local_v = gv;
            const uint32_t local_i = gi;
            publish_pair(a, local_v, local_i);
            if (!wait_and_fold(a, gv, gi)) {
                if (a.status) atomicOr(reinterpret_cast<GPU>(a.status), 2u);
                return;
            }
        }
        vegajet::bar0::store_nt4(a.out_next, gi);
        vegajet::bar0::store_nt4(a.out_next + 52ull, as_u32(gv));  // IoBlock::reserved[11] = top-1 logit
        vegajet::bar0::drain_own_stores();
    }
}

// ---------------------------------------------------------------------------------------------------------
// Stage 1 of the two-stage lossless 2-bit screening head (VJ_DS41_HEAD_Q2_SCREEN=1):
// vj_ds41_head_q2_screen accepts M = 1..6 hidden rows, streams this rank's VJ_Q2_DOT8 vocab shard once
// per position (Sub4 activation + zero-LUT bit-plane dot, ~2x less head weight traffic than the exact
// VJ_Q4_DOT8 head), selects the top-256 (logit, global_vocab_id) pairs per position with the same
// tropical key64 order (NaN loses, ties break by smallest global id), and, for tp_n > 1, merges the
// rank-local top-256 lists through the peer BAR0 payload/flags into the global top-256 per position.
union HeadScreenShared {
    struct { uint4 act[kScreenMaxBlocks]; float xsc[kScreenMaxBlocks * 2u]; } p1;
    struct { uint64_t key[kScreenTopK]; uint64_t pay[kScreenTopK]; uint32_t hist[kScreenTopK]; uint32_t cnt; } sel;
    struct { uint64_t pair[4u * kScreenTopK]; } mrg;
};

VJ_HQ2_DEV uint64_t screen_pair_key(uint64_t pair) {
    return head_key64(as_f32(static_cast<uint32_t>(pair >> 32)), static_cast<uint32_t>(pair));
}

extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_head_q2_screen(const vjds41spec::HeadQ2ScreenArgs a) {
    __shared__ __align__(16) HeadScreenShared sh;

    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t dim = a.dim, nb = dim >> 5, rows = a.rows, row0 = a.row0, M = a.M;
    const uint32_t tp_n = a.tp_n, me = a.me;

    if (dim == 0u || (dim & 63u) != 0u || dim > 5120u || nb > kScreenMaxBlocks || M == 0u || M > kScreenMaxM ||
        rows < kScreenTopK || a.x == 0ull || a.w == 0ull || a.ws == 0ull || a.logits == 0ull ||
        a.cand == 0ull || a.bar == 0ull || a.status == 0ull || tp_n == 0u || tp_n > 4u || me >= tp_n) {
        if (tid == 0u && a.status) atomicOr(reinterpret_cast<GPU>(a.status), 1u);
        return;
    }
    if (tp_n > 1u) {
        for (uint32_t c = 0u; c < tp_n; ++c)
            if (a.peer_cand[c] == 0ull || a.peer_rx[c] == 0ull || a.peer_flag[c] == 0ull) {
                if (tid == 0u && a.status) atomicOr(reinterpret_cast<GPU>(a.status), 1u);
                return;
            }
    }

    const SRD sw = make_srd(a.w);
    const SRD sm = make_srd(a.ws);
    const uint32_t wrow = dim >> 2;   // nb * 8 B
    const uint32_t mrow = dim >> 4;   // (nb / 2) * 4 B
    const uint32_t rstep = nwg << 3;
    const uint32_t wstep = umul24(rstep, wrow), mstep = umul24(rstep, mrow);
    const GPCF gp = a.gamma ? reinterpret_cast<GPCF>(a.gamma) : nullptr;
    const GPF lp = reinterpret_cast<GPF>(a.logits);
    const uint32_t lane64 = tid & 63u;

    // ---- phase 1: screen score rows for positions m = 0..M-1 (Sub4 activation + Q2 bit-plane dot) ----
    #pragma unroll 1
    for (uint32_t m = 0u; m < M; ++m) {
        const GPCF xp = reinterpret_cast<GPCF>(a.x + static_cast<uint64_t>(m) * static_cast<uint64_t>(dim) * 4ull);
        float ss = 0.0f;
        for (uint32_t c = lane64; c < dim; c += 64u) {
            const float xv = __builtin_nontemporal_load(xp + c);
            ss = fmaf(xv, xv, ss);
        }
        const float inv = rsqrtf(wave_sum64(ss) / static_cast<float>(dim) + a.eps);
        for (uint32_t b = hw; b < nb; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            float v = 0.0f;
            if (c < dim) {
                const float xv = __builtin_nontemporal_load(xp + c);
                v = xv * inv;
                if (gp) v = v * gp[c];
            }
            const float mx = warp32_max(fabsf(v));
            const float d = mx * (1.0f / 7.0f);
            const float id = mx > 0.0f ? (7.0f / mx) : 0.0f;
            int32_t code = 0;
            if (c < dim) {
                code = __float2int_rn(v * id);
                code = code > 7 ? 7 : (code < -8 ? -8 : code);
            }
            const uint32_t odd = __shfl_down(static_cast<uint32_t>(code) & 0xFu, 1u, 32u);
            float sum = static_cast<float>(code);
            sum += __shfl_xor(sum, 16, 32u);
            sum += __shfl_xor(sum, 8, 32u);
            sum += __shfl_xor(sum, 4, 32u);
            sum += __shfl_xor(sum, 2, 32u);
            sum += __shfl_xor(sum, 1, 32u);
            if ((sub & 1u) == 0u) {
                uint8_t* dst = reinterpret_cast<uint8_t*>(&sh.p1.act[b]);
                dst[sub >> 1] = static_cast<uint8_t>((static_cast<uint32_t>(code) & 0xFu) | (odd << 4));
            }
            if (sub == 0u) {
                sh.p1.xsc[2u * b] = d;
                sh.p1.xsc[2u * b + 1u] = d * sum;
            }
        }
        __syncthreads();
        uint32_t r = (wg << 3) + hw;
        uint32_t roff = umul24(r, wrow), moff = umul24(r, mrow);
        #pragma unroll 1
        for (; r < rows; r += rstep, roff += wstep, moff += mstep) {
            float acc = 0.0f;
            #pragma unroll 1
            for (uint32_t b = sub; b < nb; b += 32u) {
                const uint2 wc = ld64_stream(sw, roff + (b << 3));
                const uint32_t meta = ld32_stream(sm, moff + ((b >> 1) << 2));
                const uint4 xa = sh.p1.act[b];
                const int32_t dot = q2_dot_block(wc.x, wc.y, xa.x, xa.y, xa.z, xa.w);
                acc = q2_block_acc(meta, sh.p1.xsc[2u * b], sh.p1.xsc[2u * b + 1u], dot, acc);
            }
            acc = warp32_sum(acc);
            if (sub == 0u) lp[static_cast<uint64_t>(m) * rows + r] = acc;
        }
        __syncthreads();
    }

    // Two barrier senses per launch, disjoint from every later epoch's pair.
    const uint32_t sbase = a.epoch * 2u;
    head_q2_grid_barrier(a.bar, nwg, sbase, a.status);

    // ---- phase 2: per-position top-256 selection by work-group wg < M (radix select + rank sort) ----
    if (wg < M) {
        const uint32_t m = wg;
        const GPCF lm = lp + static_cast<uint64_t>(m) * rows;
        for (uint32_t i = tid; i < kScreenTopK; i += kThreads) sh.sel.hist[i] = 0u;
        __syncthreads();
        uint64_t prefix = 0ull;
        uint32_t rem = kScreenTopK;
        #pragma unroll 1
        for (int pos = 7; pos >= 0; --pos) {
            for (uint32_t i = tid; i < kScreenTopK; i += kThreads) sh.sel.hist[i] = 0u;
            __syncthreads();
            const uint64_t mask_hi = (pos == 7) ? 0ull : (~0ull << ((pos + 1) * 8));
            const uint32_t shift = static_cast<uint32_t>(pos) * 8u;
            for (uint32_t i = tid; i < rows; i += kThreads) {
                const uint64_t key = head_key64(__builtin_nontemporal_load(lm + i), row0 + i);
                if ((key & mask_hi) == prefix) {
                    const uint32_t byte = static_cast<uint32_t>((key >> shift) & 0xFFull);
                    atomicAdd(&sh.sel.hist[byte], 1u);
                }
            }
            __syncthreads();
            uint32_t cum = 0u, chosen = 0u, above = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = sh.sel.hist[b];
                if (cum + c >= rem) { chosen = static_cast<uint32_t>(b); above = cum; break; }
                cum += c;
            }
            prefix |= static_cast<uint64_t>(chosen) << shift;
            rem -= above;
            __syncthreads();
        }
        if (tid == 0u) sh.sel.cnt = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < rows; i += kThreads) {
            const float v = __builtin_nontemporal_load(lm + i);
            const uint32_t id = row0 + i;
            const uint64_t key = head_key64(v, id);
            if (key >= prefix) {
                const uint32_t slot = atomicAdd(&sh.sel.cnt, 1u);
                if (slot < kScreenTopK) {
                    sh.sel.key[slot] = key;
                    sh.sel.pay[slot] = (static_cast<uint64_t>(as_u32(v)) << 32) | static_cast<uint64_t>(id);
                }
            }
        }
        __syncthreads();
        const uint64_t my_key = sh.sel.key[tid];
        const uint64_t my_pay = sh.sel.pay[tid];
        uint32_t rank = 0u;
        for (uint32_t j = 0u; j < kScreenTopK; ++j)
            if (sh.sel.key[j] > my_key) ++rank;
        GPU cp = reinterpret_cast<GPU>(a.cand + (static_cast<uint64_t>(m) * kScreenTopK + rank) * 8ull);
        cp[0] = static_cast<uint32_t>(my_pay >> 32);
        cp[1] = static_cast<uint32_t>(my_pay);
    }

    if (tp_n <= 1u) return;

    // ---- TP merge: publish every rank's local top-256 lists into peer BAR0 payload slots ----
    head_q2_grid_barrier(a.bar, nwg, sbase + 1u, a.status);
    if (wg != 0u) return;

    const uint32_t bank_off = (a.epoch & 1u) ? static_cast<uint32_t>(kScreenPeerBankBytes) : 0u;
    const uint32_t total_pairs = M * kScreenTopK;
    const GPCU lc = reinterpret_cast<GPCU>(a.cand);
    for (uint32_t idx = tid; idx < total_pairs; idx += kThreads) {
        const uint32_t vu = __builtin_nontemporal_load(lc + idx * 2u);
        const uint32_t id = __builtin_nontemporal_load(lc + idx * 2u + 1u);
        for (uint32_t c = 0u; c < tp_n; ++c) {
            const uint64_t dst = a.peer_cand[c] + static_cast<uint64_t>(bank_off) + static_cast<uint64_t>(idx) * 8ull;
            vegajet::bar0::store_nt4(dst, vu);
            vegajet::bar0::store_nt4(dst + 4ull, id);
        }
    }
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    if (tid == 0u) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __threadfence_system();
        for (uint32_t c = 0u; c < tp_n; ++c)
            vegajet::bar0::store_nt4(a.peer_flag[c] + static_cast<uint64_t>(me) * 4ull, a.epoch);
        vegajet::bar0::drain_own_stores();
        const uint64_t t0 = vegajet::vmar::ar_clock();
        for (uint32_t c = 0u; c < tp_n; ++c) {
            const uint64_t fva = a.peer_flag[me] + static_cast<uint64_t>(c) * 4ull;
            #pragma nounroll
            for (uint32_t spin = 0u;; ++spin) {
                const uint32_t fv = vegajet::bar0::load_nt4(fva);
                if (static_cast<int32_t>(fv - a.epoch) >= 0) break;
                if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks ||
                    ((spin & 63u) == 63u && abort_requested(a.status))) {
                    note_timeout(a.status, vegajet::vmar::kSiteHeadPeer, c, a.epoch, fv);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    // ---- global top-256 merge per position (tp_n <= 4 sorted local lists) ----
    #pragma unroll 1
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t npairs = tp_n * kScreenTopK;
        for (uint32_t idx = tid; idx < npairs; idx += kThreads) {
            const uint32_t src = idx / kScreenTopK;
            const uint32_t i = idx - src * kScreenTopK;
            const uint64_t base = a.peer_rx[src] + static_cast<uint64_t>(bank_off) +
                                  (static_cast<uint64_t>(m) * kScreenTopK + i) * 8ull;
            const uint32_t vu = vegajet::bar0::load_nt4(base);
            const uint32_t id = vegajet::bar0::load_nt4(base + 4ull);
            sh.mrg.pair[idx] = (static_cast<uint64_t>(vu) << 32) | static_cast<uint64_t>(id);
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t ix0 = 0u, ix1 = 0u, ix2 = 0u, ix3 = 0u;
            bool a0 = true, a1 = tp_n > 1u, a2 = tp_n > 2u, a3 = tp_n > 3u;
            uint64_t p0 = sh.mrg.pair[0];
            uint64_t p1 = a1 ? sh.mrg.pair[kScreenTopK] : 0ull;
            uint64_t p2 = a2 ? sh.mrg.pair[2u * kScreenTopK] : 0ull;
            uint64_t p3 = a3 ? sh.mrg.pair[3u * kScreenTopK] : 0ull;
            uint64_t k0 = a0 ? screen_pair_key(p0) : 0ull;
            uint64_t k1 = a1 ? screen_pair_key(p1) : 0ull;
            uint64_t k2 = a2 ? screen_pair_key(p2) : 0ull;
            uint64_t k3 = a3 ? screen_pair_key(p3) : 0ull;
            GPU cp = reinterpret_cast<GPU>(a.cand + static_cast<uint64_t>(m) * kScreenTopK * 8ull);
            #pragma unroll 1
            for (uint32_t o = 0u; o < kScreenTopK; ++o) {
                uint32_t bests = 4u;
                uint64_t bestk = 0ull;
                bool have = false;
                if (a0 && (!have || k0 > bestk)) { have = true; bestk = k0; bests = 0u; }
                if (a1 && (!have || k1 > bestk)) { have = true; bestk = k1; bests = 1u; }
                if (a2 && (!have || k2 > bestk)) { have = true; bestk = k2; bests = 2u; }
                if (a3 && (!have || k3 > bestk)) { have = true; bestk = k3; bests = 3u; }
                uint64_t bp = 0ull;
                if (bests == 0u) bp = p0;
                else if (bests == 1u) bp = p1;
                else if (bests == 2u) bp = p2;
                else if (bests == 3u) bp = p3;
                cp[2u * o] = static_cast<uint32_t>(bp >> 32);
                cp[2u * o + 1u] = static_cast<uint32_t>(bp);
                if (bests == 0u) {
                    if (++ix0 < kScreenTopK) { p0 = sh.mrg.pair[ix0]; k0 = screen_pair_key(p0); } else a0 = false;
                } else if (bests == 1u) {
                    if (++ix1 < kScreenTopK) { p1 = sh.mrg.pair[kScreenTopK + ix1]; k1 = screen_pair_key(p1); } else a1 = false;
                } else if (bests == 2u) {
                    if (++ix2 < kScreenTopK) { p2 = sh.mrg.pair[2u * kScreenTopK + ix2]; k2 = screen_pair_key(p2); } else a2 = false;
                } else if (bests == 3u) {
                    if (++ix3 < kScreenTopK) { p3 = sh.mrg.pair[3u * kScreenTopK + ix3]; k3 = screen_pair_key(p3); } else a3 = false;
                }
            }
        }
        __syncthreads();
    }
    vegajet::bar0::drain_own_stores();
}

#endif  // !VJ_HQ2_CPU

}  // namespace vjds41headq2
