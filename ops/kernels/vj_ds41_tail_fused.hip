// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_SHARD_ENGRAM_AND_TAIL=1 (opt-in, default OFF): fused raw M=1 non-core tail.
//
// vj_ds41_idx_front_fused (grid <= 360 WGs of 256):
//   One heterogeneous persistent launch computes every independent index-source projection:
//     * indexer.attn_q_b.weight  (W4A4 or Q8)  -> iq  (full-row tiles, exact vj_ds41_trunk_gemv_b row math)
//     * indexer.proj.weight      (Q8)          -> iw  (Split-K, exact vj_ds41_trunk_gemv_sk chunk math)
//     * attn_comp_kv.weight      (Q8, pool)    -> cv
//     * attn_comp_gate.weight    (Q8, optional)-> cg
//   The compressor and indexer projections share the hidden activation arq/ars and the Q8 format.
//
// vj_ds41_idx_tail_fused (64 WGs of 256 when has_index, else 1 WG):
//   [has_pool] WG0 runs the complete compressed-KV tail sequentially: pool -> Q8 quant -> indexer.attn_k
//              (one WG, exact vj_ds41_trunk_gemv_b Q8 row math) -> k_norm RMS -> RoPE -> fp4(ikey, mode0)
//              and RoPE(cln) -> fp4(cmp, mode1). No host launch separates these dependent tiny steps.
//   [has_index] A monotonic grid barrier (128 B scratch, no host epoch) precedes:
//              fp4(iq, mode0) -> idx_score over ikey[src] -> idx_select_fast (cached keys, 64-lane threshold).
//   Every phase reuses the same byte-exact arithmetic primitives as the unfused kernels.
//
// Offline CPU replay: compile with -DVJ_DS41_TAIL_CPU_EMU and call
// vj_ds41_idx_front_fused_cpu() / vj_ds41_idx_tail_fused_cpu(). Both call the same block math / reference
// entry points as tests/test_ds41_engram_shard_tail_cpu.cpp.
#pragma once

#if defined(VJ_DS41_TAIL_CPU_EMU)
#ifndef VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#endif
#ifndef VJ_DS41_RMS_QUANT_CPU_EMU
#define VJ_DS41_RMS_QUANT_CPU_EMU 1
#endif
#ifndef VJ_DS41_CSA_CPU_EMU
#define VJ_DS41_CSA_CPU_EMU 1
#endif
#define VJ_TAIL_CPU 1
#else
#define VJ_TAIL_CPU 0
#endif

#define VJ_DS41_ATTN_CHAIN_ONLY 1
#include "ops/kernels/vj_ds41_trunk_gemv_b.hip"
#undef VJ_DS41_ATTN_CHAIN_ONLY
#define VJ_DS41_RMS_QUANT_ROW_ONLY 1
#include "ops/kernels/vj_ds41_rms_quant.hip"
#undef VJ_DS41_RMS_QUANT_ROW_ONLY
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include "ops/kernels/vj_ds41_tail_abi.hpp"

#if !VJ_TAIL_CPU
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#endif

namespace vjds41tail_impl {
using namespace vegajet::vjds41tail;
using namespace ::vjds41trunk_b;

#if !VJ_TAIL_CPU
using TPF = float __attribute__((address_space(1)))*;
using TCPF = const float __attribute__((address_space(1)))*;
using TPU8 = uint8_t __attribute__((address_space(1)))*;
using TPU32 = uint32_t __attribute__((address_space(1)))*;
using TPI32 = int32_t __attribute__((address_space(1)))*;

__device__ __forceinline__ void tail_drain_all() {
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
}

// Monotonic grid barrier over one 128 B scratch line (counter at +0, generation at +64 B). No host epoch
// patch is needed: the generation advances forever and every launch waits for a change from the value it read
// before its own arrival. Bounded timeout/status handling matches the other fused DS41 kernels.
__device__ __forceinline__ bool tail_grid_barrier(uint64_t bar_va, uint64_t status_va) {
    __shared__ uint32_t ok;
    __threadfence();  // every wave's global stores are ordered before the arrival
    __syncthreads();
    if (threadIdx.x == 0u) {
        TPU32 bar = reinterpret_cast<TPU32>(bar_va);
        const uint32_t nwg = gridDim.x;
        const uint32_t old = __builtin_nontemporal_load(bar + 16u);
        __threadfence();
        const uint32_t arrived = __atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL) + 1u;
        bool ready = true;
        if (arrived == nwg) {
            __atomic_store_n(bar, 0u, __ATOMIC_RELAXED);
            __threadfence();
            __atomic_store_n(bar + 16u, old + 1u, __ATOMIC_RELEASE);
        } else {
            const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
            #pragma nounroll
            for (uint32_t spin = 0u;; ++spin) {
                const uint32_t cur = __builtin_nontemporal_load(bar + 16u);
                if (cur != old) break;
                const uint32_t st = status_va ? __builtin_nontemporal_load(reinterpret_cast<TPU32>(status_va)) : 0u;
                if ((__builtin_amdgcn_s_memrealtime() - t0) >= 200000000ull || ((spin & 63u) == 63u && (st & 2u))) {
                    if (status_va) __atomic_fetch_or(reinterpret_cast<TPU32>(status_va), 2u, __ATOMIC_RELAXED);
                    ready = false;
                    break;
                }
                if (spin >= 32u) __builtin_amdgcn_s_sleep(1);
            }
        }
        __threadfence_system();  // acquire invalidate: no CU holds a pre-flag payload line
        ok = ready ? 1u : 0u;
    }
    __syncthreads();
    return ok != 0u;
}

template <uint32_t FMT>
__device__ __forceinline__ void tail_stage_act(uint64_t x_va, uint64_t xs_va, uint32_t cols,
                                               uint4* s_xlo, uint4* s_xhi, float* s_xs, int32_t* s_xsum8,
                                               uint32_t tid) {
    const TrunkSrd sx = tb_make_srd(x_va);
    const TrunkSrd sxs = tb_make_srd(xs_va);
    const uint32_t nb = cols >> 5;
    if constexpr (FMT == kQ8) {
        for (uint32_t b = tid; b < nb; b += 256u) {
            s_xlo[b] = tb_ld128_cached(sx, b << 5);
            s_xhi[b] = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
        }
    } else if constexpr (FMT == kW4A8) {
        for (uint32_t b = tid; b < nb; b += 256u) {
            const uint4 lo = tb_ld128_cached(sx, b << 5);
            const uint4 hi = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xlo[b] = tb_perm_x16_for_w4(lo);
            s_xhi[b] = tb_perm_x16_for_w4(hi);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
            const uint32_t one = 0x01010101u;
            int32_t sm = tb_dot4(one, lo.x, 0);
            sm = tb_dot4(one, lo.y, sm);
            sm = tb_dot4(one, lo.z, sm);
            sm = tb_dot4(one, lo.w, sm);
            sm = tb_dot4(one, hi.x, sm);
            sm = tb_dot4(one, hi.y, sm);
            sm = tb_dot4(one, hi.z, sm);
            sm = tb_dot4(one, hi.w, sm);
            s_xsum8[b] = sm << 3;
        }
    } else {  // kW4A4
        for (uint32_t b = tid; b < nb; b += 256u) {
            s_xlo[b] = tb_ld128_cached(sx, b << 4);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 3));
        }
    }
    __syncthreads();
}

template <uint32_t FMT>
__device__ __forceinline__ void tail_run_split_task(uint64_t w_va, uint64_t ws_va, uint64_t y_va,
                                                    uint64_t partials_va, uint64_t counters_va,
                                                    uint32_t local_task, uint32_t rows, uint32_t cols,
                                                    uint32_t split, uint32_t chunks,
                                                    const uint4* s_xlo, const uint4* s_xhi, const float* s_xs,
                                                    const int32_t* s_xsum8, uint32_t tid, int32_t* s_last) {
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t tile = local_task / split;
    const uint32_t sp = local_task - tile * split;
    const uint32_t c0 = (sp * chunks) / split;
    const uint32_t c1 = ((sp + 1u) * chunks) / split;
    const uint32_t r = (tile << 3) + hw;
    const bool rok = r < rows;
    const uint32_t wrow = (FMT == kQ8) ? cols : (cols >> 1);
    const uint32_t kShift = (FMT == kQ8) ? 4u : 3u;
    const uint32_t roff = rok ? r * wrow : 0u;
    const uint32_t soff = rok ? (roff >> kShift) : 0u;
    const uint32_t nb = cols >> 5;
    const TrunkSrd sw = tb_make_srd(w_va);
    const TrunkSrd ssc = tb_make_srd(ws_va);
    using GPF = float __attribute__((address_space(1)))*;
    using GPU = uint32_t __attribute__((address_space(1)))*;
    GPF partials = reinterpret_cast<GPF>(partials_va);
    GPU counters = reinterpret_cast<GPU>(counters_va);
    for (uint32_t c = c0; c < c1; ++c) {
        float v = 0.0f;
        if (rok) v = tb_lane_chunk<FMT>(sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, roff, soff, sub, c, nb);
        v = tb_half_sum(v);
        if (rok && sub == 0u) partials[static_cast<uint64_t>(c) * rows + r] = v;
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        const uint32_t prev = __atomic_fetch_add(counters + tile, 1u, __ATOMIC_RELAXED);
        s_last[0] = (prev + 1u == split) ? 1 : 0;
    }
    __syncthreads();
    if (s_last[0]) {
        __threadfence();
        if (tid < 8u) {
            const uint32_t rr = (tile << 3) + tid;
            if (rr < rows) {
                float sum = 0.0f;
                for (uint32_t c = 0; c < chunks; ++c)
                    sum += __builtin_nontemporal_load(partials + static_cast<uint64_t>(c) * rows + rr);
                reinterpret_cast<GPF>(y_va)[rr] = sum;
            }
        }
        __syncthreads();
        if (tid == 0u) __atomic_store_n(counters + tile, 0u, __ATOMIC_RELAXED);
    }
    __syncthreads();
}

__device__ __forceinline__ void tail_pool_phase(const IdxTailArgs& a, uint4* sm, uint32_t tid) {
    const uint32_t dim = a.pool_dim, ratio = a.ratio, pos = a.pos;
    TCPF value = reinterpret_cast<TCPF>(a.cv);
    TCPF gate = reinterpret_cast<TCPF>(a.cg);
    TCPF norm = reinterpret_cast<TCPF>(a.norm_w);
    TPF pool = reinterpret_cast<TPF>(a.pool);
    TPF lat = reinterpret_cast<TPF>(a.lat);
    float* red = reinterpret_cast<float*>(sm);
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    bool complete = true;
    if (ratio == 1u) {
        float acc = 0.0f;
        for (uint32_t d = tid; d < dim; d += 256u) { const float v = value[d]; acc += v * v; }
#pragma unroll
        for (uint32_t m = 32u; m >= 1u; m >>= 1) acc += __shfl_xor(acc, static_cast<int>(m), 64);
        if (lane == 0u) red[wave] = acc;
        __syncthreads();
        const float sum = red[0] + red[1] + red[2] + red[3];
        const float rstd = vj_csa::rsqrtf_local(sum / (float)dim + a.eps);
        for (uint32_t d = tid; d < dim; d += 256u) lat[d] = value[d] * rstd * norm[d];
    } else {
        const uint32_t slot = pos % ratio;
        const size_t base = (size_t)slot * 2u * dim;
        for (uint32_t d = tid; d < dim; d += 256u) {
            pool[base + d] = value[d];
            pool[base + dim + d] = gate[d];
        }
        __syncthreads();
        if (((pos + 1u) % ratio) != 0u) complete = false;
        if (complete) {
            float acc = 0.0f;
            for (uint32_t d = tid; d < dim; d += 256u) {
                float mg = pool[dim + d];
                for (uint32_t s = 1u; s < ratio; ++s) {
                    const float g = pool[(size_t)s * 2u * dim + dim + d];
                    if (g > mg) mg = g;
                }
                float den = 0.0f;
                for (uint32_t s = 0u; s < ratio; ++s) {
                    const float g = pool[(size_t)s * 2u * dim + dim + d];
                    den += expf(g - mg);
                }
                float pv = 0.0f;
                for (uint32_t s = 0u; s < ratio; ++s) {
                    const float g = pool[(size_t)s * 2u * dim + dim + d];
                    const float v = pool[(size_t)s * 2u * dim + d];
                    pv += (expf(g - mg) / den) * v;
                }
                lat[d] = pv;
                acc += pv * pv;
            }
#pragma unroll
            for (uint32_t m = 32u; m >= 1u; m >>= 1) acc += __shfl_xor(acc, static_cast<int>(m), 64);
            if (lane == 0u) red[wave] = acc;
            __syncthreads();
            const float sum = red[0] + red[1] + red[2] + red[3];
            const float rstd = vj_csa::rsqrtf_local(sum / (float)dim + a.eps);
            for (uint32_t d = tid; d < dim; d += 256u) lat[d] = lat[d] * rstd * norm[d];
        }
    }
    (void)complete;
}

// Pure canonical Q8 quantisation of cln -> clq/cls (mode 4 quant_aux math, same warp max order).
__device__ __forceinline__ void tail_quant_q8_phase(const IdxTailArgs& a, uint32_t tid) {
    const uint32_t dim = a.pool_dim;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t nb = dim >> 5;
    TCPF x = reinterpret_cast<TCPF>(a.lat);
    using RQI8 = int8_t __attribute__((address_space(1)))*;
    RQI8 q = reinterpret_cast<RQI8>(a.clq);
    TPF sc = reinterpret_cast<TPF>(a.cls);
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        const float v = c < dim ? x[c] : 0.0f;
        const float mx = vjrmsq::warp32_max(vj_csa::absf(v));
        const float d = mx / 127.0f;
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        if (c < dim) {
            int32_t code = __float2int_rn(v * id);
            code = code > 127 ? 127 : (code < -127 ? -127 : code);
            q[c] = static_cast<int8_t>(code);
        }
        if (sub == 0u) sc[b] = d;
    }
    __threadfence();
    __syncthreads();
}

__device__ __forceinline__ void tail_rope_phase(uint64_t va, uint32_t rows, uint32_t dim, uint32_t pos,
                                                uint64_t table_va, uint32_t tid) {
    if (dim < 64u) return;
    csa_gf32* x = reinterpret_cast<csa_gf32*>(va);
    csa_gcf32* tab = reinterpret_cast<csa_gcf32*>(table_va);
    for (uint32_t g = tid; g < rows * 32u; g += 256u) {
        const uint32_t r = g >> 5, pair = g & 31u;
        const size_t at = (size_t)r * dim + (dim - 64u) + 2u * pair;
        const float angle = (float)pos * tab[pair];
        float s, c;
        vj_csa::sincosf_local(angle, &s, &c);
        const float x0 = x[at], x1 = x[at + 1u];
        x[at] = x0 * c - x1 * s;
        x[at + 1u] = x0 * s + x1 * c;
    }
}

__device__ __forceinline__ void tail_fp4_e8m0_phase(uint64_t src_va, uint64_t dst_va, uint32_t rows,
                                                    uint32_t dim, uint32_t tid) {
    const uint32_t nb = dim >> 5;
    const uint32_t total = rows * nb;
    const uint32_t lane = tid & 31u;
    csa_gcf32* src = reinterpret_cast<csa_gcf32*>(src_va);
    csa_gf32* dst = reinterpret_cast<csa_gf32*>(dst_va);
    for (uint32_t group = tid >> 5; group < total; group += 8u) {
        const uint32_t r = group / nb, b = group - r * nb;
        const csa_gcf32* srow = src + (size_t)r * dim + b * 32u;
        csa_gf32* drow = dst + (size_t)r * dim + b * 32u;
        const float x = srow[lane];
        float amax = vj_csa::absf(x);
#pragma unroll
        for (uint32_t off = 16u; off >= 1u; off >>= 1) {
            const float o = __shfl_xor(amax, static_cast<int>(off), 32);
            if (o > amax) amax = o;
        }
        const float floor_v = 6.0f * vj_csa::pow2i(-126);
        if (amax < floor_v) amax = floor_v;
        float s;
        vj_csa::e8m0_ceil_byte(amax * (1.0f / 6.0f), &s);
        float t = x / s;
        if (t > 6.0f) t = 6.0f;
        if (t < -6.0f) t = -6.0f;
        drow[lane] = vj_csa::e2m1_dec(vj_csa::e2m1_enc(t)) * s;
    }
}

__device__ __forceinline__ void tail_fp4_e4m3_phase(uint64_t src_va, uint64_t dst_va, uint32_t rows,
                                                    uint32_t dim, uint32_t tid) {
    const uint32_t nb = dim >> 4;
    const uint32_t total = rows * nb;
    const uint32_t row_bytes = (dim >> 1) + (dim >> 4);
    const uint32_t lane = tid & 15u;
    csa_gcf32* src = reinterpret_cast<csa_gcf32*>(src_va);
    TPU8 dst = reinterpret_cast<TPU8>(dst_va);
    for (uint32_t group = tid >> 4; group < total; group += 16u) {
        const uint32_t r = group / nb, b = group - r * nb;
        const csa_gcf32* srow = src + (size_t)r * dim + b * 16u;
        const float x = srow[lane];
        float amax = vj_csa::absf(x);
#pragma unroll
        for (uint32_t off = 8u; off >= 1u; off >>= 1) {
            const float o = __shfl_xor(amax, static_cast<int>(off), 16);
            if (o > amax) amax = o;
        }
        const float floor_v = 6.0f * vj_csa::pow2i(-9);
        if (amax < floor_v) amax = floor_v;
        const uint8_t sc = vj_csa::e4m3_enc(amax / 6.0f);
        const float sv = vj_csa::e4m3_dec(sc);
        float t = x / sv;
        if (t > 6.0f) t = 6.0f;
        if (t < -6.0f) t = -6.0f;
        const uint8_t c = vj_csa::e2m1_enc(t);
        const uint8_t c1 = static_cast<uint8_t>(__shfl_xor(c, 1, 16));
        TPU8 drow = dst + (size_t)r * row_bytes;
        if ((lane & 1u) == 0u) drow[b * 8u + (lane >> 1)] = (uint8_t)((c & 0x0fu) | ((c1 & 0x0fu) << 4));
        if (lane == 0u) drow[(dim >> 1) + b] = sc;
    }
}

__device__ __forceinline__ uint32_t block_key_dev(csa_gcf32* score, uint32_t n, uint32_t bs, uint32_t b, uint32_t last) {
    if (b == last) return 0xff800000u;
    float mx = vj_csa::neg_inf_f();
    const uint32_t lo = b * bs;
    uint32_t hi = lo + bs;
    if (hi > n) hi = n;
    for (uint32_t t = lo; t < hi; ++t) {
        const float v = score[t];
        if (v > mx) mx = v;
    }
    return vj_csa::float_key(mx);
}

__device__ __forceinline__ uint32_t score_key_dev(csa_gcf32* score, TPU8 cand_mask, uint32_t t, uint32_t flags) {
    float f = score[t];
    if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
    return vj_csa::float_key(f);
}

__device__ __forceinline__ void tail_select_fast_dev(csa_gcf32* score, TPI32 sel, TPU8 cand_mask, uint32_t n,
                                                     uint32_t flags, uint32_t block_size, uint32_t topk_blocks,
                                                     uint32_t* hist, uint32_t* shv, int32_t* slist) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    if ((flags & 1u) && cand_mask && n > 0u) {
        const uint32_t bs = block_size ? block_size : 8u;
        const uint32_t kblocks = topk_blocks ? topk_blocks : 2048u;
        const uint32_t nb = (n + bs - 1u) / bs;
        const uint32_t last = (n - 1u) / bs;
        const uint32_t kb = kblocks < nb ? kblocks : nb;
        uint32_t prefix = 0u, remaining = kb;
        for (int pass = 3; pass >= 0; --pass) {
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t sh = (uint32_t)pass * 8u;
            for (uint32_t b = tid; b < nb; b += 256u) {
                const uint32_t key = block_key_dev(score, n, bs, b, last);
                const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
                if (match) atomicAdd(&hist[(key >> sh) & 255u], 1u);
            }
            __syncthreads();
            if (tid < 64u) {
                const uint32_t g = hist[4u * tid] + hist[4u * tid + 1u] + hist[4u * tid + 2u] + hist[4u * tid + 3u];
                uint32_t p = g;
#pragma unroll
                for (uint32_t off = 1u; off < 64u; off <<= 1) {
                    const uint32_t v = __shfl_up(p, static_cast<int>(off), 64);
                    if (tid >= off) p += v;
                }
                const uint32_t total = __shfl(p, 63, 64);
                const uint32_t target = total - remaining;
                const uint32_t prev = p - g;
                if (p > target && prev <= target) {
                    uint32_t acc = prev;
                    uint32_t d = 4u * tid;
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        acc += hist[4u * tid + i];
                        if (acc > target) { d = 4u * tid + i; break; }
                    }
                    shv[0] = d;
                    shv[1] = acc - target;
                }
            }
            __syncthreads();
            prefix = (prefix << 8) | shv[0];
            remaining = shv[1];
        }
        const uint32_t thr = prefix;
        const uint32_t rem = remaining;
        uint32_t tie_seen = 0u;
        for (uint32_t b0 = 0u; b0 < nb; b0 += 256u) {
            const uint32_t b = b0 + tid;
            const bool valid = b < nb;
            uint32_t key = 0u;
            if (valid) key = block_key_dev(score, n, bs, b, last);
            const bool tie = valid && (key == thr);
            const uint64_t bt = __ballot(tie);
            const uint32_t before = (uint32_t)__popcll(bt & ((1ull << lane) - 1ull));
            if (lane == 0u) hist[wave] = (uint32_t)__popcll(bt);
            __syncthreads();
            uint32_t off = 0u, total = 0u;
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (w < wave) off += hist[w];
                total += hist[w];
            }
            __syncthreads();
            if (valid) {
                const bool keep = !((key == 0x007fffffu) ||
                                    !((key > thr) || (tie && (tie_seen + off + before < rem))));
                const uint32_t lo = b * bs;
                for (uint32_t i = 0u; i < bs; ++i) {
                    const uint32_t pt = lo + i;
                    if (pt < n) cand_mask[pt] = keep ? 1u : 0u;
                }
            }
            tie_seen += total;
            __syncthreads();
        }
    }

    if (n == 0u) {
        for (uint32_t j = tid; j < 512u; j += 256u) sel[j] = -1;
        return;
    }

    const uint32_t kth = n < 512u ? n : 512u;
    uint32_t prefix = 0u, remaining = kth;
    for (int pass = 3; pass >= 0; --pass) {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t sh = (uint32_t)pass * 8u;
        for (uint32_t t = tid; t < n; t += 256u) {
            const uint32_t key = score_key_dev(score, cand_mask, t, flags);
            const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
            if (match) atomicAdd(&hist[(key >> sh) & 255u], 1u);
        }
        __syncthreads();
        if (tid < 64u) {
            const uint32_t g = hist[4u * tid] + hist[4u * tid + 1u] + hist[4u * tid + 2u] + hist[4u * tid + 3u];
            uint32_t p = g;
#pragma unroll
            for (uint32_t off = 1u; off < 64u; off <<= 1) {
                const uint32_t v = __shfl_up(p, static_cast<int>(off), 64);
                if (tid >= off) p += v;
            }
            const uint32_t total = __shfl(p, 63, 64);
            const uint32_t target = total - remaining;
            const uint32_t prev = p - g;
            if (p > target && prev <= target) {
                uint32_t acc = prev;
                uint32_t d = 4u * tid;
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc += hist[4u * tid + i];
                    if (acc > target) { d = 4u * tid + i; break; }
                }
                shv[0] = d;
                shv[1] = acc - target;
            }
        }
        __syncthreads();
        prefix = (prefix << 8) | shv[0];
        remaining = shv[1];
    }
    const uint32_t thr = prefix;
    const uint32_t rem = remaining;
    uint32_t tie_seen = 0u, list_cnt = 0u;
    for (uint32_t c0 = 0u; c0 < n; c0 += 256u) {
        const uint32_t t = c0 + tid;
        const bool valid = t < n;
        uint32_t key = 0u;
        if (valid) key = score_key_dev(score, cand_mask, t, flags);
        const bool tie = valid && (key == thr);
        const uint64_t bt = __ballot(tie);
        const uint32_t before_t = (uint32_t)__popcll(bt & ((1ull << lane) - 1ull));
        if (lane == 0u) hist[wave] = (uint32_t)__popcll(bt);
        __syncthreads();
        uint32_t off_t = 0u, total_t = 0u;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (w < wave) off_t += hist[w];
            total_t += hist[w];
        }
        __syncthreads();
        const bool take = valid && ((key > thr) || (tie && (tie_seen + off_t + before_t < rem)));
        const uint64_t bs = __ballot(take);
        const uint32_t before_s = (uint32_t)__popcll(bs & ((1ull << lane) - 1ull));
        if (lane == 0u) hist[wave] = (uint32_t)__popcll(bs);
        __syncthreads();
        uint32_t off_s = 0u, total_s = 0u;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (w < wave) off_s += hist[w];
            total_s += hist[w];
        }
        if (take) {
            const uint32_t pos = list_cnt + off_s + before_s;
            if (pos < 512u) slist[pos] = (int32_t)t;
        }
        list_cnt += total_s;
        tie_seen += total_t;
        __syncthreads();
    }
    for (uint32_t j = tid; j < 512u; j += 256u) sel[j] = (j < list_cnt) ? slist[j] : -1;
}

// ---------------------------------------------------------------------------------------------------- device entries
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_idx_front_fused(uint64_t desc_va) {
    using Descriptor = const IdxFrontArgs __attribute__((address_space(1)))*;
    const Descriptor p = reinterpret_cast<Descriptor>(desc_va);
    __shared__ uint4 smem[640];  // 10,240 B: xlo[256] xhi[256] xs[256] xsum8[256]
    __shared__ int32_t s_last;
    uint4* s_xlo = smem;
    uint4* s_xhi = smem + 256;
    float* s_xs = reinterpret_cast<float*>(smem + 512);
    int32_t* s_xsum8 = reinterpret_cast<int32_t*>(smem + 576);
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;

    // Phase A: indexer.attn_q_b full-row W4A4 tiles. Kept in its own loop so the q_b row math does not share
    // a live range with the hidden Split-K task parameters (this is what keeps the kernel at 40 VGPR, 0 spills).
    {
        const uint32_t rows_qb = p->rows_pack0 & 0xffffu;
        const uint32_t cols_qb = p->cols_qb;
        const uint32_t tiles = (rows_qb + 7u) >> 3;
        if (blockIdx.x < tiles) {
            tail_stage_act<kW4A4>(p->x_qb, p->xs_qb, cols_qb, s_xlo, s_xhi, s_xs, s_xsum8, tid);
            for (uint32_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
                const uint32_t r = (tile << 3) + hw;
                if (r < rows_qb) {
                    const uint64_t w_qb = p->w_qb;
                    const TrunkSrd sw = tb_make_srd(w_qb);
                    const TrunkSrd ssc = tb_make_srd(w_qb + uint64_t(rows_qb) * (cols_qb >> 1));
                    const uint32_t roff = r * (cols_qb >> 1), soff = roff >> 3;
                    float acc = tb_row_lane<kW4A4>(sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, roff, soff, sub, cols_qb >> 5);
                    acc = tb_half_sum(acc);
                    if (sub == 0u) tb_store_f32(p->y_qb, r, acc);
                }
            }
        }
    }

    // Phase B: hidden-activation Q8 projections (proj / comp_kv / comp_gate) with exact Split-K chunks.
    {
        const uint32_t rows_proj = p->rows_pack0 >> 16;
        const uint32_t rp1 = p->rows_pack1;
        const uint32_t rows_ckv = rp1 & 0xffffu, rows_cgate = rp1 >> 16;
        const uint32_t spk = p->split_pack;
        const uint32_t split_proj = spk & 15u, split_ckv = (spk >> 4) & 15u;
        const uint32_t split_gate = (spk >> 8) & 15u, chunks_hid = (spk >> 12) & 15u;
        const uint32_t p_end = ((rows_proj + 7u) >> 3) * split_proj;
        const uint32_t c_end = p_end + ((rows_ckv + 7u) >> 3) * split_ckv;
        const uint32_t g_end = c_end + (rows_cgate ? ((rows_cgate + 7u) >> 3) * split_gate : 0u);
        if (blockIdx.x < g_end) {
            tail_stage_act<kQ8>(p->x_hid, p->xs_hid, p->cols_hid, s_xlo, s_xhi, s_xs, s_xsum8, tid);
            for (uint32_t task = blockIdx.x; task < g_end; task += gridDim.x) {
                uint64_t w_va, y_va, p_va, c_va;
                uint32_t rows, split, local;
                if (task < p_end) {
                    w_va = p->w_proj; y_va = p->y_proj; p_va = p->scratch + kProjPartialsOff;
                    c_va = p->scratch + kProjCountersOff; rows = rows_proj; split = split_proj; local = task;
                } else if (task < c_end) {
                    w_va = p->w_ckv; y_va = p->y_ckv; p_va = p->scratch + kCkvPartialsOff;
                    c_va = p->scratch + kCkvCountersOff; rows = rows_ckv; split = split_ckv; local = task - p_end;
                } else {
                    w_va = p->w_cgate; y_va = p->y_cgate; p_va = p->scratch + kCgatePartialsOff;
                    c_va = p->scratch + kCgateCountersOff; rows = rows_cgate; split = split_gate; local = task - c_end;
                }
                tail_run_split_task<kQ8>(w_va, w_va + uint64_t(rows) * p->cols_hid, y_va, p_va, c_va, local,
                                         rows, p->cols_hid, split, chunks_hid, s_xlo, s_xhi, s_xs, s_xsum8, tid, &s_last);
            }
        }
    }
    __syncthreads();
    tail_drain_all();
}

__device__ __forceinline__ void tail_body(const IdxTailArgs& a) {
    // 640 uint4 = 10,240 B (6 WGs/CU): gemv staging aliases the select hist/slist/hs workspace.
    __shared__ uint4 smem_u4[640];
    uint4* s_xlo = smem_u4;
    uint4* s_xhi = smem_u4 + 256;
    float* s_xs = reinterpret_cast<float*>(smem_u4 + 512);
    int32_t* s_xsum8 = reinterpret_cast<int32_t*>(smem_u4 + 576);
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_u4);
    uint32_t* s_shv = s_hist + 256;
    int32_t* s_slist = reinterpret_cast<int32_t*>(s_shv + 8);
    float* s_hs = reinterpret_cast<float*>(s_slist + 512);
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;

    if (a.has_pool && blockIdx.x == 0u) {
        tail_pool_phase(a, smem_u4, tid);
        __threadfence();
        __syncthreads();
        tail_quant_q8_phase(a, tid);
        tail_stage_act<kQ8>(a.clq, a.cls, a.cols_ak, s_xlo, s_xhi, s_xs, s_xsum8, tid);
        const TrunkSrd sw = tb_make_srd(a.w_ak);
        const TrunkSrd ssc = tb_make_srd(a.ws_ak);
        tb_rows<kQ8, 256>(a.ik, sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, a.rows_ak, a.cols_ak, 0u, 1u, sub, hw);
        __threadfence();
        __syncthreads();
        vjds41spec::RmsQuantArgs r{};
        r.x = a.ik; r.w = a.k_norm; r.out = a.ikn; r.cols = a.idx_dim; r.mode = 2; r.eps = a.eps;
        vjrmsq::rms_quant_row<true>(r);
        __threadfence();
        __syncthreads();
        const uint32_t rope_pos = a.pos + 1u - a.ratio;
        tail_rope_phase(a.ikn, 1u, a.idx_dim, rope_pos, a.rope_table, tid);
        __syncthreads();
        tail_fp4_e8m0_phase(a.ikn, a.ikey_base, 1u, a.idx_dim, tid);
        tail_rope_phase(a.lat, 1u, a.pool_dim, rope_pos, a.rope_table, tid);
        __syncthreads();
        tail_fp4_e4m3_phase(a.lat, a.cmp_base, 1u, a.pool_dim, tid);
        __threadfence();
    }
    if (!a.has_index) return;

    if (a.has_pool) {
        __syncthreads();
        if (!tail_grid_barrier(a.bar, a.status)) return;
    }

    // Phase 1: iq -> iqf (E8M0-32 fp4 mode 0, 128 lane-groups over the head x block grid).
    {
        const uint32_t nb = a.idx_dim >> 5;
        const uint32_t total = a.idx_heads * nb;
        const uint32_t lane = tid & 31u;
        csa_gcf32* src = reinterpret_cast<csa_gcf32*>(a.iq);
        csa_gf32* dst = reinterpret_cast<csa_gf32*>(a.iqf);
        const uint32_t group = blockIdx.x * 8u + hw;
        if (group < total) {
            const uint32_t r = group / nb, b = group - r * nb;
            const csa_gcf32* srow = src + (size_t)r * a.idx_dim + b * 32u;
            csa_gf32* drow = dst + (size_t)r * a.idx_dim + b * 32u;
            const float x = srow[lane];
            float amax = vj_csa::absf(x);
#pragma unroll
            for (uint32_t off = 16u; off >= 1u; off >>= 1) {
                const float o = __shfl_xor(amax, static_cast<int>(off), 32);
                if (o > amax) amax = o;
            }
            const float floor_v = 6.0f * vj_csa::pow2i(-126);
            if (amax < floor_v) amax = floor_v;
            float s;
            vj_csa::e8m0_ceil_byte(amax * (1.0f / 6.0f), &s);
            float t = x / s;
            if (t > 6.0f) t = 6.0f;
            if (t < -6.0f) t = -6.0f;
            drow[lane] = vj_csa::e2m1_dec(vj_csa::e2m1_enc(t)) * s;
        }
    }
    if (!tail_grid_barrier(a.bar, a.status)) return;

    // Phase 2: idx_score over ikey_src[0..n). Same per-row reduction order as vj_ds41_idx_score.
    {
        csa_gcf32* iqf = reinterpret_cast<csa_gcf32*>(a.iqf);
        csa_gcf32* ikey = reinterpret_cast<csa_gcf32*>(a.ikey_src);
        csa_gcf32* iw = reinterpret_cast<csa_gcf32*>(a.iw);
        csa_gf32* score = reinterpret_cast<csa_gf32*>(a.score);
        const uint32_t head_lane = tid >> 3;
        const uint32_t lane8 = tid & 7u;
        for (uint32_t t = blockIdx.x; t < a.n; t += gridDim.x) {
            float my = 0.0f;
            for (uint32_t hb = 0u; hb < a.idx_heads; hb += 32u) {
                const uint32_t h = hb + head_lane;
                float dot = 0.0f;
                if (h < a.idx_heads) {
                    const csa_gcf32* q = iqf + (size_t)h * a.idx_dim;
                    const csa_gcf32* k = ikey + (size_t)t * a.idx_dim;
                    for (uint32_t d = lane8; d < a.idx_dim; d += 8u) dot += q[d] * k[d];
                }
                dot += __shfl_xor(dot, 1, 64);
                dot += __shfl_xor(dot, 2, 64);
                dot += __shfl_xor(dot, 4, 64);
                if (h < a.idx_heads && lane8 == 0u) my += (dot > 0.0f ? dot : 0.0f) * iw[h];
            }
            if (lane8 == 0u) s_hs[head_lane] = my;
            __syncthreads();
            if (tid == 0u) {
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < 32; ++h) s += s_hs[h];
                const float factor = 1.0f / sqrtf((float)a.idx_dim * (float)a.idx_heads);
                score[t] = s * factor;
            }
            __syncthreads();
        }
    }
    if (!tail_grid_barrier(a.bar, a.status)) return;

    // Phase 3: WG0 only executes idx_select_fast; the remaining work-groups are done after the last barrier.
    if (blockIdx.x == 0u) {
        tail_select_fast_dev(reinterpret_cast<csa_gcf32*>(a.score), reinterpret_cast<TPI32>(a.sel),
                             reinterpret_cast<TPU8>(a.cand_mask), a.n, a.flags, a.block_size, a.topk_blocks,
                             s_hist, s_shv, s_slist);
    }
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_idx_tail_fused(const IdxTailArgs a) {
    tail_body(a);
    __syncthreads();
    tail_drain_all();
}

#else  // VJ_TAIL_CPU: sequential replay of the exact arithmetic

static inline int32_t tail_rne(float v) { return static_cast<int32_t>(nearbyintf(v)); }

static void tail_pool_cpu(const IdxTailArgs& a) {
    const uint32_t dim = a.pool_dim, ratio = a.ratio, pos = a.pos;
    const float* value = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.cv));
    const float* gate = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.cg));
    const float* norm = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.norm_w));
    float* pool = reinterpret_cast<float*>(static_cast<uintptr_t>(a.pool));
    float* lat = reinterpret_cast<float*>(static_cast<uintptr_t>(a.lat));
    if (ratio == 1u) {
        float acc = 0.0f;
        for (uint32_t d = 0u; d < dim; ++d) acc += value[d] * value[d];
        const float rstd = vj_csa::rsqrtf_local(acc / (float)dim + a.eps);
        for (uint32_t d = 0u; d < dim; ++d) lat[d] = value[d] * rstd * norm[d];
        return;
    }
    const uint32_t slot = pos % ratio;
    const size_t base = (size_t)slot * 2u * dim;
    for (uint32_t d = 0u; d < dim; ++d) { pool[base + d] = value[d]; pool[base + dim + d] = gate[d]; }
    if (((pos + 1u) % ratio) != 0u) return;
    float acc = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d) {
        float mg = pool[dim + d];
        for (uint32_t s = 1u; s < ratio; ++s) {
            const float g = pool[(size_t)s * 2u * dim + dim + d];
            if (g > mg) mg = g;
        }
        float den = 0.0f;
        for (uint32_t s = 0u; s < ratio; ++s) den += expf(pool[(size_t)s * 2u * dim + dim + d] - mg);
        float pv = 0.0f;
        for (uint32_t s = 0u; s < ratio; ++s) {
            const float g = pool[(size_t)s * 2u * dim + dim + d];
            const float v = pool[(size_t)s * 2u * dim + d];
            pv += (expf(g - mg) / den) * v;
        }
        lat[d] = pv;
        acc += pv * pv;
    }
    const float rstd = vj_csa::rsqrtf_local(acc / (float)dim + a.eps);
    for (uint32_t d = 0u; d < dim; ++d) lat[d] = lat[d] * rstd * norm[d];
}

static void tail_quant_q8_cpu(const IdxTailArgs& a) {
    const uint32_t dim = a.pool_dim, nb = dim >> 5;
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.lat));
    int8_t* q = reinterpret_cast<int8_t*>(static_cast<uintptr_t>(a.clq));
    float* sc = reinterpret_cast<float*>(static_cast<uintptr_t>(a.cls));
    for (uint32_t b = 0u; b < nb; ++b) {
        float mx = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float av = fabsf(x[b * 32u + j]);
            if (av > mx) mx = av;
        }
        const float d = mx / 127.0f;
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            int32_t code = tail_rne(x[b * 32u + j] * id);
            code = code > 127 ? 127 : (code < -127 ? -127 : code);
            q[b * 32u + j] = static_cast<int8_t>(code);
        }
        sc[b] = d;
    }
}

static void tail_rope_cpu(uint64_t va, uint32_t rows, uint32_t dim, uint32_t pos, uint64_t table_va) {
    if (dim < 64u) return;
    float* x = reinterpret_cast<float*>(static_cast<uintptr_t>(va));
    const float* tab = reinterpret_cast<const float*>(static_cast<uintptr_t>(table_va));
    for (uint32_t r = 0u; r < rows; ++r) vj_csa::rope_tail_row(x + (size_t)r * dim, dim, pos, tab, 1);
}

static uint32_t block_key_cpu(const float* score, uint32_t n, uint32_t bs, uint32_t b, uint32_t last) {
    if (b == last) return 0xff800000u;
    float mx = vj_csa::neg_inf_f();
    const uint32_t lo = b * bs;
    uint32_t hi = lo + bs;
    if (hi > n) hi = n;
    for (uint32_t t = lo; t < hi; ++t) { const float v = score[t]; if (v > mx) mx = v; }
    return vj_csa::float_key(mx);
}

static void tail_select_fast_cpu(const float* score, int32_t* sel, uint8_t* cand_mask, uint32_t n,
                                 uint32_t flags, uint32_t block_size, uint32_t topk_blocks) {
    uint32_t keys[kIdxKeyCap];
    if ((flags & 1u) && cand_mask && n > 0u) {
        const uint32_t bs = block_size ? block_size : 8u;
        const uint32_t kblocks = topk_blocks ? topk_blocks : 2048u;
        const uint32_t nb = (n + bs - 1u) / bs;
        const uint32_t last = (n - 1u) / bs;
        const uint32_t kb = kblocks < nb ? kblocks : nb;
        const bool cache_blocks = nb <= kIdxKeyCap;
        if (cache_blocks)
            for (uint32_t b = 0u; b < nb; ++b) keys[b] = block_key_cpu(score, n, bs, b, last);
        uint32_t hist[256], prefix = 0u, remaining = kb;
        for (int pass = 3; pass >= 0; --pass) {
            for (int i = 0; i < 256; ++i) hist[i] = 0u;
            const uint32_t sh = (uint32_t)pass * 8u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t key = cache_blocks ? keys[b] : block_key_cpu(score, n, bs, b, last);
                const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
                if (match) ++hist[(key >> sh) & 255u];
            }
            uint32_t total = 0u;
            for (int i = 0; i < 256; ++i) total += hist[i];
            const uint32_t target = total - remaining;
            uint32_t acc = 0u, d = 0u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                acc += hist[i];
                if (acc > target) { d = i; break; }
            }
            prefix = (prefix << 8) | d;
            remaining = acc - target;
        }
        const uint32_t thr = prefix, rem = remaining;
        uint32_t tie_seen = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t key = cache_blocks ? keys[b] : block_key_cpu(score, n, bs, b, last);
            const bool tie = key == thr;
            bool keep = (key > thr) || (tie && (tie_seen < rem));
            if (key == 0x007fffffu) keep = false;
            const uint32_t lo = b * bs;
            for (uint32_t i = 0u; i < bs; ++i) {
                const uint32_t pt = lo + i;
                if (pt < n) cand_mask[pt] = keep ? 1u : 0u;
            }
            if (tie) ++tie_seen;
        }
    }
    if (n == 0u) {
        for (uint32_t j = 0u; j < 512u; ++j) sel[j] = -1;
        return;
    }
    const bool cache_keys = n <= kIdxKeyCap;
    if (cache_keys) {
        for (uint32_t t = 0u; t < n; ++t) keys[t] = vj_csa::float_key(score[t]);
        if ((flags & 2u) && cand_mask)
            for (uint32_t t = 0u; t < n; ++t)
                if (!cand_mask[t]) keys[t] = 0x007fffffu;
    }
    const uint32_t kth = n < 512u ? n : 512u;
    uint32_t hist[256], prefix = 0u, remaining = kth;
    for (int pass = 3; pass >= 0; --pass) {
        for (int i = 0; i < 256; ++i) hist[i] = 0u;
        const uint32_t sh = (uint32_t)pass * 8u;
        for (uint32_t t = 0u; t < n; ++t) {
            uint32_t key;
            if (cache_keys) key = keys[t];
            else {
                float f = score[t];
                if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
                key = vj_csa::float_key(f);
            }
            const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
            if (match) ++hist[(key >> sh) & 255u];
        }
        uint32_t total = 0u;
        for (int i = 0; i < 256; ++i) total += hist[i];
        const uint32_t target = total - remaining;
        uint32_t acc = 0u, d = 0u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            acc += hist[i];
            if (acc > target) { d = i; break; }
        }
        prefix = (prefix << 8) | d;
        remaining = acc - target;
    }
    const uint32_t thr = prefix, rem = remaining;
    uint32_t tie_seen = 0u, list_cnt = 0u;
    for (uint32_t t = 0u; t < n; ++t) {
        uint32_t key;
        if (cache_keys) key = keys[t];
        else {
            float f = score[t];
            if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
            key = vj_csa::float_key(f);
        }
        const bool tie = key == thr;
        const bool take = (key > thr) || (tie && (tie_seen < rem));
        if (take && list_cnt < 512u) sel[list_cnt++] = (int32_t)t;
        if (tie) ++tie_seen;
    }
    for (uint32_t j = list_cnt; j < 512u; ++j) sel[j] = -1;
}

extern "C" void vj_ds41_idx_front_fused_cpu(const IdxFrontArgs& a) {
    const uint32_t rows_qb = a.rows_pack0 & 0xffffu;
    const uint32_t rows_proj = a.rows_pack0 >> 16;
    const uint32_t rows_ckv = a.rows_pack1 & 0xffffu;
    const uint32_t rows_cgate = a.rows_pack1 >> 16;
    const uint32_t split_proj = a.split_pack & 15u;
    const uint32_t split_ckv = (a.split_pack >> 4) & 15u;
    const uint32_t split_gate = (a.split_pack >> 8) & 15u;
    const uint32_t chunks_hid = (a.split_pack >> 12) & 15u;
    if (!rows_qb || !a.cols_qb || !rows_proj || !rows_ckv) return;
    {
        TrunkGemvBArgs q{};
        q.w = a.w_qb; q.ws = a.w_qb + uint64_t(rows_qb) * (a.cols_qb >> 1);
        q.x = a.x_qb; q.xs = a.xs_qb; q.y = a.y_qb;
        q.rows = rows_qb; q.cols = a.cols_qb; q.format = kW4A4; q.flags = 0; q.reserved = 0;
        vj_ds41_trunk_gemv_b_cpu(q, vj_ds41_trunk_gemv_b_grid(rows_qb));
    }
    auto run_sk = [&](uint64_t w, uint64_t y, uint32_t rows, uint32_t split, uint32_t poff, uint32_t coff) {
        TrunkGemvSplitArgs sp{};
        sp.w = w; sp.ws = w + uint64_t(rows) * a.cols_hid; sp.x = a.x_hid; sp.xs = a.xs_hid; sp.y = y;
        sp.rows = rows; sp.cols = a.cols_hid; sp.format = kQ8; sp.flags = 0u;
        sp.partials = a.scratch + poff; sp.counters = a.scratch + coff;
        sp.chunks = chunks_hid; sp.split_k = split;
        vj_ds41_trunk_gemv_sk_cpu(sp);
    };
    run_sk(a.w_proj, a.y_proj, rows_proj, split_proj, kProjPartialsOff, kProjCountersOff);
    run_sk(a.w_ckv, a.y_ckv, rows_ckv, split_ckv, kCkvPartialsOff, kCkvCountersOff);
    if (rows_cgate)
        run_sk(a.w_cgate, a.y_cgate, rows_cgate, split_gate, kCgatePartialsOff, kCgateCountersOff);
}

extern "C" void vj_ds41_idx_tail_fused_cpu(const IdxTailArgs& a) {
    if (a.has_pool) {
        tail_pool_cpu(a);
        tail_quant_q8_cpu(a);
        {
            TrunkGemvBArgs q{};
            q.w = a.w_ak; q.ws = a.ws_ak; q.x = a.clq; q.xs = a.cls; q.y = a.ik;
            q.rows = a.rows_ak; q.cols = a.cols_ak; q.format = kQ8; q.flags = 0; q.reserved = 0;
            vj_ds41_trunk_gemv_b_cpu(q, vj_ds41_trunk_gemv_b_grid(a.rows_ak));
        }
        {
            vjds41spec::RmsQuantArgs r{};
            r.x = a.ik; r.w = a.k_norm; r.out = a.ikn; r.cols = a.idx_dim; r.mode = 2; r.eps = a.eps;
            vjrmsq::vj_ds41_rms_quant_cpu(r);
        }
        const uint32_t rope_pos = a.pos + 1u - a.ratio;
        tail_rope_cpu(a.ikn, 1u, a.idx_dim, rope_pos, a.rope_table);
        vj_csa::fp4_e8m0_row(reinterpret_cast<const float*>(static_cast<uintptr_t>(a.ikn)),
                             reinterpret_cast<float*>(static_cast<uintptr_t>(a.ikey_base)), a.idx_dim);
        tail_rope_cpu(a.lat, 1u, a.pool_dim, rope_pos, a.rope_table);
        vj_csa::fp4_e4m3_pack_row(reinterpret_cast<const float*>(static_cast<uintptr_t>(a.lat)),
                                  reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(a.cmp_base)), a.pool_dim);
    }
    if (!a.has_index) return;
    const float* iq = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.iq));
    float* iqf = reinterpret_cast<float*>(static_cast<uintptr_t>(a.iqf));
    for (uint32_t r = 0u; r < a.idx_heads; ++r)
        vj_csa::fp4_e8m0_row(iq + (size_t)r * a.idx_dim, iqf + (size_t)r * a.idx_dim, a.idx_dim);
    const float* ikey = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.ikey_src));
    const float* iw = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.iw));
    float* score = reinterpret_cast<float*>(static_cast<uintptr_t>(a.score));
    const float factor = 1.0f / sqrtf((float)a.idx_dim * (float)a.idx_heads);
    for (uint32_t t = 0u; t < a.n; ++t) {
        float s = 0.0f;
        for (uint32_t h = 0u; h < a.idx_heads; ++h) {
            float dot = 0.0f;
            const float* q = iqf + (size_t)h * a.idx_dim;
            const float* k = ikey + (size_t)t * a.idx_dim;
            for (uint32_t d = 0u; d < a.idx_dim; ++d) dot += q[d] * k[d];
            s += (dot > 0.0f ? dot : 0.0f) * iw[h];
        }
        score[t] = s * factor;
    }
    tail_select_fast_cpu(score, reinterpret_cast<int32_t*>(static_cast<uintptr_t>(a.sel)),
                         reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(a.cand_mask)), a.n, a.flags,
                         a.block_size, a.topk_blocks);
}

#endif
}  // namespace vjds41tail_impl
