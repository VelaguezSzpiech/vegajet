// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_head -- fast standalone DS41 straight LM head (gfx906, VJ_DS41_FAST_HEAD=1).
//
// One launch per rank per token replaces the bytecode
//   RmsF32(hcur, output_norm.weight) -> Q8_1
//   GemvQ4A8(output.weight, hq, hs)  -> !logits
//   ReduceArgmax(!logits)            -> IoBlock::next
// for the DS41 LM head shard.  Geometry: 8 half-waves per 256-thread work-group, one vocabulary row per
// half-wave (32 lanes, one 32-element block per lane, ascending b + 32), persistent grid up to 360 work-groups
// (60 CUs x 6 WGs = 6 waves/SIMD at <= 40 VGPR).  Each row streams the VJ_Q4_DOT8 nibble plane and FP16 scale
// plane with two-deep raw_buffer_load_b128 / b16 glc|slc (aux 3) requests.  The normalised activation is
// produced in-kernel with the exact VM RmsF32 / quant_block order and staged in 10 KiB LDS (SoA chunks,
// pre-permuted for the XOR-8 nibble dot), so no activation or logits ever round-trip through HBM.
//
// Argmax semantics are the tropical (max, +) semiring over 8-byte (float max_val, uint32_t global_vocab_idx)
// records (tests/test_tropical_argmax.cpp): a NaN loses to every number, two NaNs tie by smaller index, and
// equal values (including -0.0 == +0.0) tie by the globally smallest vocabulary index.  The local seed is
// {-inf, row0} (so an all -inf / all NaN shard reports its first row).  Work-groups reduce their local winners
// through a 128 B glc grid barrier, then rank 0 work-group publishes the local pair into every peer's BAR0
// mailbox bank (epoch & 1), waits wrap-safely for all peer epochs, and folds the 8-byte pairs in rank order.
//
// Offline CPU replay: build with -DVJ_DS41_HEAD_CPU_EMU and call head_cpu_local_pair(args) / the shared
// head_wins helpers (tests/test_ds41_head_cpu.cpp).
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#include "ops/kernels/vj_ds41_spec_abi.hpp"

#if defined(VJ_DS41_HEAD_CPU_EMU)
#include <string.h>
#define VJ_HEAD_DEV inline
#define VJ_HEAD_CPU 1
#else
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "ops/kernels/vj_vm_ar.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#define VJ_HEAD_DEV __device__ __forceinline__
#define VJ_HEAD_CPU 0
#endif

namespace vjds41head {

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kMaxBlocks = 256u;   // cols <= 8192
constexpr uint32_t kMaxWgs = 360u;
constexpr uint64_t kTimeoutTicks = 200000000ull;

VJ_HEAD_DEV uint32_t as_u32(float f) {
#if VJ_HEAD_CPU
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
#else
    return __float_as_uint(f);
#endif
}
VJ_HEAD_DEV float as_f32(uint32_t u) {
#if VJ_HEAD_CPU
    float f;
    memcpy(&f, &u, 4);
    return f;
#else
    return __uint_as_float(u);
#endif
}

// The tropical semiring comparison of tests/test_tropical_argmax.cpp::wins over the 8-byte wire record.
VJ_HEAD_DEV bool head_wins(float av, uint32_t ai, float bv, uint32_t bi) {
    const uint32_t ab = as_u32(av), bb = as_u32(bv);
    const bool an = (ab & 0x7fffffffu) > 0x7f800000u;
    const bool bn = (bb & 0x7fffffffu) > 0x7f800000u;
    if (an || bn) return an != bn ? bn : ai < bi;
    return av > bv || (av == bv && ai < bi);
}
VJ_HEAD_DEV void head_merge(float& v, uint32_t& i, float ov, uint32_t oi) {
    if (head_wins(ov, oi, v, i)) { v = ov; i = oi; }
}
// Local shard seed: the rank's first row at -inf; every candidate folds into it in ascending row order.
VJ_HEAD_DEV void head_seed(float& v, uint32_t& i, uint32_t row0) { v = -INFINITY; i = row0; }

#if VJ_HEAD_CPU
// ---- offline CPU replay of the kernel's arithmetic (shared by tests/test_ds41_head_cpu.cpp) ----------------
inline uint16_t rne_clamp_i8(float v) {
    int32_t q = static_cast<int32_t>(nearbyintf(v));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<uint16_t>(static_cast<int8_t>(q));
}
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0x1fu) return as_f32(sign | 0x7f800000u | (m << 13));
    if (e == 0u) {
        if (m == 0u) return as_f32(sign);
        e = 113u;
        while ((m & 0x400u) == 0u) { m <<= 1u; --e; }
        return as_f32(sign | (e << 23) | ((m & 0x3ffu) << 13));
    }
    return as_f32(sign | ((e + 112u) << 23) | (m << 13));
}
inline double f16_to_f64(uint16_t h) { return static_cast<double>(f16_to_f32(h)); }

// Mirrors the kernel's activation staging: duplicated four-wave 64-lane RMS sum + per-32 canonical Q8_1.
inline void head_cpu_activation(const vjds41spec::HeadArgs& a, int8_t* q, float* xd) {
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
    for (uint32_t b = 0; b < nb; ++b) {
        float v[32];
        float mx = 0.0f;
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t c = (b << 5) + s;
            float val = x[c] * inv;
            if (g) val = val * g[c];
            v[s] = val;
            const float av = fabsf(val);
            if (av > mx || (av != av && mx == mx)) mx = fmaxf(mx, av);
        }
        // NaN propagation of warp32_max: fmaxf(NaN, x) returns x, so NaN is ignored unless all are NaN;
        // deterministic test inputs are finite.  Keep the same max over finite values.
        const float d = mx * (1.0f / 127.0f);
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        xd[b] = d;
        for (uint32_t s = 0; s < 32u; ++s)
            q[(b << 5) + s] = static_cast<int8_t>(rne_clamp_i8(v[s] * id));
    }
}

// Mirrors one lane's dot + the kernel's block accumulation order over a single row (serial ascending b order
// for the reference score; the kernel sums lanes in a 32-lane butterfly, identical integer block dots).
inline float head_cpu_row(const vjds41spec::HeadArgs& a, const int8_t* q, const float* xd, uint32_t row) {
    const uint32_t dim = a.dim, nb = dim >> 5;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(a.w));
    const uint16_t* ws = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(a.ws));
    const uint32_t* wr = w + static_cast<uint64_t>(row) * (dim >> 3);
    const uint16_t* sr = ws + static_cast<uint64_t>(row) * nb;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        int32_t d = 0;
        const uint32_t* wb = wr + b * 4u;
        for (uint32_t ww = 0; ww < 4u; ++ww) {
            const uint32_t word = wb[ww];
            for (uint32_t k = 0; k < 8u; ++k) {
                uint32_t nib = (word >> (4u * k)) & 0xfu;
                int32_t sv = static_cast<int32_t>(nib);
                if (sv & 8) sv -= 16;
                d += sv * static_cast<int32_t>(q[(b << 5) + ww * 8u + k]);
            }
        }
        acc = fmaf(static_cast<float>(d), f16_to_f32(sr[b]) * xd[b], acc);
    }
    return acc;
}

// Complete local-shard argmax replay (activation + all rows + tropical fold with the rank seed).
inline void head_cpu_local_pair(const vjds41spec::HeadArgs& a, float* best_v, uint32_t* best_i) {
    int8_t q[8192];
    float xd[256];
    head_cpu_activation(a, q, xd);
    float v;
    uint32_t i;
    head_seed(v, i, a.row0);
    for (uint32_t r = 0; r < a.rows; ++r) head_merge(v, i, head_cpu_row(a, q, xd, r), a.row0 + r);
    *best_v = v;
    *best_i = i;
}
#endif  // VJ_DS41_HEAD_CPU

#if !VJ_HEAD_CPU
using SRD = __amdgpu_buffer_rsrc_t;
using GPF = float __attribute__((address_space(1)))*;
using GPCF = const float __attribute__((address_space(1)))*;
using GPU = uint32_t __attribute__((address_space(1)))*;
using GPCU = const uint32_t __attribute__((address_space(1)))*;

VJ_HEAD_DEV float h2f(uint32_t h) { return __half2float(__ushort_as_half(static_cast<unsigned short>(h))); }
VJ_HEAD_DEV int32_t dot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
VJ_HEAD_DEV uint32_t perm32(uint32_t a, uint32_t b, uint32_t sel) {
    return __builtin_amdgcn_perm(a, b, sel);
}
VJ_HEAD_DEV uint4 perm_x16_for_w4(uint4 x) {
    return make_uint4(perm32(x.y, x.x, 0x06040200u), perm32(x.y, x.x, 0x07050301u),
                      perm32(x.w, x.z, 0x06040200u), perm32(x.w, x.z, 0x07050301u));
}
VJ_HEAD_DEV int32_t w4_xor_dot_corr(const uint4 wv, const uint4 xa, const uint4 xb, int32_t sx8) {
    const uint32_t m = 0x0F0F0F0Fu;
    uint32_t u = wv.x ^ 0x88888888u;
    int32_t d = dot4(u & m, xa.x, 0);
    d = dot4((u >> 4) & m, xa.y, d);
    u = wv.y ^ 0x88888888u;
    d = dot4(u & m, xa.z, d);
    d = dot4((u >> 4) & m, xa.w, d);
    u = wv.z ^ 0x88888888u;
    d = dot4(u & m, xb.x, d);
    d = dot4((u >> 4) & m, xb.y, d);
    u = wv.w ^ 0x88888888u;
    d = dot4(u & m, xb.z, d);
    d = dot4((u >> 4) & m, xb.w, d);
    return d - sx8;
}
VJ_HEAD_DEV SRD make_srd(uint64_t va) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
}
VJ_HEAD_DEV uint4 ld128_stream(SRD r, uint32_t off) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 3));
}
VJ_HEAD_DEV uint32_t ld16_stream(SRD r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, 3);
}
VJ_HEAD_DEV uint32_t umul24(uint32_t a, uint32_t b) { return __umul24(a, b); }

template <int P> VJ_HEAD_DEV float swz32(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), P));
}
VJ_HEAD_DEV float warp32_sum(float x) {
    x += swz32<0x401F>(x); x += swz32<0x201F>(x);
    x += swz32<0x101F>(x); x += swz32<0x081F>(x);
    return x + swz32<0x041F>(x);
}
VJ_HEAD_DEV float warp32_max(float x) {
    x = fmaxf(x, swz32<0x401F>(x)); x = fmaxf(x, swz32<0x201F>(x));
    x = fmaxf(x, swz32<0x101F>(x)); x = fmaxf(x, swz32<0x081F>(x));
    return fmaxf(x, swz32<0x041F>(x));
}
VJ_HEAD_DEV float wave_sum64(float x) {
    x += __shfl_xor(x, 32, 64); x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 8, 64);  x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 2, 64);  x += __shfl_xor(x, 1, 64);
    return x;
}
VJ_HEAD_DEV void note_timeout(uint64_t status_va, uint32_t site, uint32_t tag, uint32_t expected, uint32_t observed) {
    if (!status_va) return;
    GPU st = reinterpret_cast<GPU>(status_va);
    if (atomicCAS(st + 11u, 0u, (site << 24) | ((tag & 0xffu) << 16) | (expected & 0xffffu)) == 0u)
        atomicExch(st + 12u, observed);
    atomicOr(st, 2u);
}
VJ_HEAD_DEV bool abort_requested(uint64_t status_va) {
    if (!status_va) return false;
    return (__builtin_nontemporal_load(reinterpret_cast<GPCU>(status_va)) & 2u) != 0u;
}

// One-slot glc grid barrier (128 B: counter at +0, release sense at +64). All work-groups must call it.
#if defined(VJ_DS41_HEAD_INLINE_BARRIER)
__device__ __forceinline__
#else
__device__ __noinline__
#endif
void head_grid_barrier(uint64_t bar_va, uint32_t nwg, uint32_t sense, uint64_t status_va) {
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

VJ_HEAD_DEV void publish_pair(const vjds41spec::HeadArgs& a, float gv, uint32_t gi) {
    const uint32_t epoch = a.epoch, tp_n = a.tp_n, me = a.me;
    const uint64_t off = (static_cast<uint64_t>((epoch & 1u) * tp_n) + me) * 8ull;
    for (uint32_t c = 0u; c < tp_n; ++c) {
        const uint64_t dst = a.peer_pair[c] + off;
        vegajet::bar0::store_nt4(dst, as_u32(gv));
        vegajet::bar0::store_nt4(dst + 4ull, gi);
    }
    vegajet::bar0::drain_own_stores();
    __threadfence_system();
    for (uint32_t c = 0u; c < tp_n; ++c)
        vegajet::bar0::store_nt4(a.peer_flag[c] + static_cast<uint64_t>(me) * 4ull, epoch);
    vegajet::bar0::drain_own_stores();
}

VJ_HEAD_DEV bool wait_and_fold(const vjds41spec::HeadArgs& a, float& gv, uint32_t& gi) {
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

#ifndef VJ_DS41_HEAD_NO_KERNEL
extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_head(const vjds41spec::HeadArgs a) {
    __shared__ uint4 s_xlo[kMaxBlocks];
    __shared__ uint4 s_xhi[kMaxBlocks];
    __shared__ float s_xd[kMaxBlocks];
    __shared__ int32_t s_xsum8[kMaxBlocks];
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];

    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t dim = a.dim, nb = dim >> 5, rows = a.rows, row0 = a.row0;

    if (dim == 0u || (dim & 31u) != 0u || dim > 8192u || nb > kMaxBlocks || a.x == 0ull || a.w == 0ull ||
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

    // ---- activation: VM RmsF32(hcur, output_norm.weight) -> canonical Q8_1 staged in LDS --------------------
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
        const float d = mx * (1.0f / 127.0f);
        const float id = mx > 0.0f ? (127.0f / mx) : 0.0f;
        int32_t code = __float2int_rn(v * id);
        code = code > 127 ? 127 : (code < -127 ? -127 : code);
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(code)));
        const uint32_t b1 = __shfl_down(b0, 1, 32), b2 = __shfl_down(b0, 2, 32), b3 = __shfl_down(b0, 3, 32);
        if ((sub & 3u) == 0u) {
            const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint32_t* base = reinterpret_cast<uint32_t*>(sub < 16u ? &s_xlo[b] : &s_xhi[b]);
            base[(sub & 15u) >> 2] = packed;
        }
        if (sub == 0u) s_xd[b] = d;
        int32_t sm = code;
        sm += __shfl_xor(sm, 16, 32); sm += __shfl_xor(sm, 8, 32);
        sm += __shfl_xor(sm, 4, 32);  sm += __shfl_xor(sm, 2, 32);
        sm += __shfl_xor(sm, 1, 32);
        if (sub == 0u) s_xsum8[b] = sm << 3;
    }
    __syncthreads();
    for (uint32_t b = tid; b < nb; b += kThreads) {
        s_xlo[b] = perm_x16_for_w4(s_xlo[b]);
        s_xhi[b] = perm_x16_for_w4(s_xhi[b]);
    }
    __syncthreads();

    // ---- persistent row stream: 2-deep b128 glc|slc W4 nibbles + b16 scales, XOR-8 dot, local argmax ----
    const SRD sw = make_srd(a.w);
    const SRD ssc = make_srd(a.ws);
    const uint32_t wrow = dim >> 1, srow = nb << 1;
    const uint32_t rstep = nwg << 3;
    const uint32_t wstep = umul24(rstep, wrow), sstep = umul24(rstep, srow);
    uint32_t r = (wg << 3) + hw;
    uint32_t roff = umul24(r, wrow), soff = umul24(r, srow);
    float bv = -INFINITY;
    uint32_t bi = 0xffffffffu;
    for (; r < rows; r += rstep, roff += wstep, soff += sstep) {
        float acc = 0.0f;
        uint32_t b = sub;
        for (; b + 32u < nb; b += 64u) {
            const uint32_t b1 = b + 32u;
            const uint4 w0 = ld128_stream(sw, roff + (b << 4));
            const uint4 w1 = ld128_stream(sw, roff + (b1 << 4));
            const uint32_t q0 = ld16_stream(ssc, soff + (b << 1));
            const uint32_t q1 = ld16_stream(ssc, soff + (b1 << 1));
            const int32_t d0 = w4_xor_dot_corr(w0, s_xlo[b], s_xhi[b], s_xsum8[b]);
            acc = fmaf(static_cast<float>(d0), h2f(q0) * s_xd[b], acc);
            const int32_t d1 = w4_xor_dot_corr(w1, s_xlo[b1], s_xhi[b1], s_xsum8[b1]);
            acc = fmaf(static_cast<float>(d1), h2f(q1) * s_xd[b1], acc);
        }
        if (b < nb) {
            const uint4 w0 = ld128_stream(sw, roff + (b << 4));
            const uint32_t q0 = ld16_stream(ssc, soff + (b << 1));
            const int32_t d0 = w4_xor_dot_corr(w0, s_xlo[b], s_xhi[b], s_xsum8[b]);
            acc = fmaf(static_cast<float>(d0), h2f(q0) * s_xd[b], acc);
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
    head_grid_barrier(a.bar, nwg, a.epoch, a.status);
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
#endif  // VJ_DS41_HEAD_NO_KERNEL

#endif  // !VJ_HEAD_CPU

}  // namespace vjds41head
